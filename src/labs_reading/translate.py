"""段落级对照翻译（术语表注入 + 内容寻址缓存 + 预算降级）。

用量控制要点（实测支撑）：
  - thinking=off：同句翻译 0.6s/13 token，而默认思考模式 1.2s/132 reasoning token（≈10 倍）；
  - 缓存键含 (块文本, 目标语言, 术语表哈希, 模型, 提示词版本) → 重复打开同一页 0 调用；
  - 只翻当前可见页 + 预取下一页，绝不整库批翻。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F
from labs_llm import budget, prompts
from labs_reading import _writes
from labs_reading import layout as layout_mod


# ---------------------------------------------------------------------------
# 术语表
# ---------------------------------------------------------------------------

_TERMS_TRIED: set[str] = set()      # v1.33.0：每篇术语建模"只试一次"（失败不反复烧钱）
# **必须有上限**（v1.39.0 第三十九轮 P4）：这个集合**只增不减**，全库 1,452 篇都翻过一次
# 就是 1,452 个永久 doc_id。单条很小，但它属于"只增不减"这一类，与本项目
# "缓存必须有界"的自律冲突。上限 512，超限时丢掉一半（"再试一次建模"是可接受代价）；
# **保留原语义**：失败也标记，绝不反复烧钱。
_TERMS_TRIED_MAX = 512
# 第四十五轮 E6（用户："全文翻译时本文术语未自动代入（需手动开）"）：
# 旧实现"失败也记进 `_TERMS_TRIED`"⇒ 该篇在**整个进程生命周期内永不重试**，
# 一次网络抖动就把这篇的术语表永久废掉，用户只能手动点开 —— 现场看到的就是"没自动代入"。
# 现在改成**失败计数**：同一篇连续失败 3 次才放弃（成功则不计数，进程重启后清零）。
_TERMS_FAILS: dict[str, int] = {}
TERMS_MAX_FAILS = 3


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.translate", "_TERMS_TRIED", "术语建模已尝试集合"),
    ("zjnote.reading.translate", "_REALIGN_CACHE", "译文重对齐缓存"),
]


def _terms_tried_add(doc_id: str) -> None:
    if len(_TERMS_TRIED) >= _TERMS_TRIED_MAX and doc_id not in _TERMS_TRIED:
        for _k in list(_TERMS_TRIED)[: _TERMS_TRIED_MAX // 2]:
            _TERMS_TRIED.discard(_k)
            _TERMS_FAILS.pop(_k, None)
    _TERMS_TRIED.add(doc_id)


def terms_should_build(doc_id: str) -> bool:
    """这篇还要不要尝试建模术语表（失败 ≤TERMS_MAX_FAILS 次都继续试）。"""
    return int(_TERMS_FAILS.get(doc_id) or 0) < TERMS_MAX_FAILS


def terms_build_failed(doc_id: str) -> None:
    """记一次失败（供重试判据用；成功后 `terms_build_ok` 清零）。"""
    _TERMS_FAILS[doc_id] = int(_TERMS_FAILS.get(doc_id) or 0) + 1
    _terms_tried_add(doc_id)


def terms_build_ok(doc_id: str) -> None:
    _TERMS_FAILS.pop(doc_id, None)


# v1.47.0（B3-01）：**同篇术语建模单飞锁**。
# 为什么必须有：`_terms_context` 的同步分支是"没有表就建一次"。整篇导入/批量是**页级并行**
# （`import_.translate_all_pages` 用 ThreadPoolExecutor，多个页线程同时进 `_terms_context`），
# 句级路径接上文档术语表后，4–8 个页线程会同时看到 `has=False` 各自建模一遍
# （每篇实测 14.9–21.2 s 一次）⇒ 白烧 4–8 倍的建模调用。
# 这里用 per-doc 锁 + 双检：第一个线程建表，其余线程进来时已 `ready`，直接读。
_TERMS_BUILD_LOCKS: dict[str, threading.Lock] = {}
_TERMS_BUILD_LOCKS_GUARD = threading.Lock()
_TERMS_BUILD_LOCKS_MAX = 512


def _terms_build_lock(doc_id: str) -> threading.Lock:
    with _TERMS_BUILD_LOCKS_GUARD:
        lk = _TERMS_BUILD_LOCKS.get(doc_id)
        if lk is None:
            if len(_TERMS_BUILD_LOCKS) >= _TERMS_BUILD_LOCKS_MAX:
                for _k in list(_TERMS_BUILD_LOCKS)[: _TERMS_BUILD_LOCKS_MAX // 2]:
                    _TERMS_BUILD_LOCKS.pop(_k, None)
            lk = threading.Lock()
            _TERMS_BUILD_LOCKS[doc_id] = lk
        return lk


def glossary(settings: Settings, domain: str | None = None,
             doc_id: str | None = None) -> dict[str, str]:
    """读取库级术语表：domains/glossary.md（全局）+ domains/<domain>/glossary.md。

    支持两种写法（宽松）：
        | English | 中文 | 备注 |
        English = 中文
        English: 中文
    """
    out: dict[str, str] = {}
    cands = [settings.domains_dir / "glossary.md"]
    if domain:
        cands.append(settings.domains_dir / domain / "glossary.md")
    for p in cands:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] and not set(cells[0]) <= set("-: "):
                    if cells[0].lower() in ("english", "en", "术语", "term"):
                        continue
                    out[cells[0]] = cells[1]
                continue
            for sep in (" = ", "＝", ":", "："):
                if sep in line:
                    a, _, b = line.partition(sep)
                    a, b = a.strip(), b.strip()
                    if a and b:
                        out[a] = b
                    break
    # v1.33.0（第 32 轮·D）：**文档级术语表**（默认开，`translate.doc_terms=false` 关闭）。
    # 文档表**覆盖**领域表（同一术语以该篇的译法为准），段落与图内翻译都经由本函数 → 自动同源。
    # 关闭时**不读任何文档级内容**，行为与 v1.32.0 逐字相同（门禁用 prompt 快照比对）。
    if doc_id:
        try:
            from labs_reading import docterms as _dt
            if _dt.enabled(settings):
                for _t, _v in (_dt.load(settings, doc_id).get("terms") or {}).items():
                    _zh = str((_v or {}).get("zh") or "").strip()
                    if _t and _zh:
                        out[str(_t)] = _zh
        except Exception:
            pass
    return out


def glossary_for(text: str, terms: dict[str, str], limit: int = 40) -> str:
    """只注入文本里真的出现的术语（省 token，也避免模型乱套术语）。

    `__reviewer_note__` 是**给模型的补充说明**（用户重译意见 / 文本层缺空格提示），
    它不可能出现在正文里，所以必须**无条件附加**，否则这条通道等于没接
    （v1.13.0 实测：只塞进 terms 的字典，glossary_for 按"是否出现在正文"过滤把它丢了）。
    """
    low = (text or "").lower()
    note = str(terms.get("__reviewer_note__") or "").strip()
    hits = [(k, v) for k, v in terms.items()
            if not k.startswith("__") and k.lower() in low]
    body = ""
    if hits:
        hits.sort(key=lambda kv: -len(kv[0]))
        body = "\n".join(f"- {k} → {v}" for k, v in hits[:limit])
    if note:
        body = (body + "\n\n【补充说明】\n" + note).strip()
    return body or "（本库未配置术语表，按领域通行译法处理）"


def glossary_for_figure(text: str, terms: dict[str, str], *,
                        doc_limit: int = 60, max_chars: int = 1200) -> str:
    """**图内文字**用的术语注入（v1.38.0 · F2）：两级，而不是只认"图上出现过的"。

    为什么要两级（用户 2026-11-19 的原话："术语翻译只对那张被特别指出的图有效，
    其它图依旧不好，这个应用似乎只是定点优化、不具备普适扩展水平"）：
    图内文字是 `accuracy` / `cost` / `greedy` / `threshold θ` 这类**短标签**，而
    `glossary_for` 的判据是"术语原文出现在这段文本里"——短标签几乎命不中。
    实测某文术语表 38 条、它 p9 的 25 条图内文字**只命中 20 字符**（约一条），
    等于图内翻译在**没有术语表**的情况下裸翻。整篇术语表只有 37–38 条（~700 字符），
    全量注入 `FIGURE_TRANSLATE` 的 `{glossary}` 段完全承受得起。

    一级 = 图上真的出现的（最相关，排最前）；二级 = 该篇术语表的其余条目（截断）。
    截断按"条数 60 / 字符 1200"双上限，避免长术语表的文档把 prompt 撑爆。
    **只给图内用**：正文翻译仍走 `glossary_for`，一行不改（那里短句多、命中率高，
    全量注入反而会引入无关术语）。
    """
    low = (text or "").lower()
    note = str(terms.get("__reviewer_note__") or "").strip()
    plain = [(k, v) for k, v in terms.items() if not k.startswith("__")]
    hit = [(k, v) for k, v in plain if k.lower() in low]
    hit.sort(key=lambda kv: -len(kv[0]))
    seen = {k for k, _ in hit}
    rest = [(k, v) for k, v in plain if k not in seen]
    rest.sort(key=lambda kv: -len(kv[0]))
    lines = [f"- {k} → {v}" for k, v in hit]
    used = sum(len(x) + 1 for x in lines)
    for k, v in rest:                              # 二级：整篇术语表补齐
        if len(lines) >= doc_limit:
            break
        add = len(k) + len(v) + 6
        if used + add > max_chars:
            break
        lines.append(f"- {k} → {v}")
        used += add
    body = "\n".join(lines)
    if note:
        body = (body + "\n\n【补充说明】\n" + note).strip()
    return body or "（本库未配置术语表，按领域通行译法处理）"


def glossary_hash(terms: dict[str, str]) -> str:
    return hashlib.sha1(json.dumps(terms, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# 翻译
# ---------------------------------------------------------------------------

# 只有"真正不需要翻译"的元信息才跳过。历史上这里错误地把 abstract / 机构名也算进来，
# 导致摘要整段显示英文（用户实测反馈）。按 2026-10-30 决策：
#   摘要必译；机构/部门/城市必译；人名保留原文；仅跳过邮箱/URL/arXiv 号/日期/页码。
_META_INST_RE = re.compile(
    r"(university|institute|laborator|department|school|college|academy|"
    r"inc\.|ltd|gmbh|corp\.|research|centre|center|bengaluru|beijing|shanghai|india|"
    r"china|japan|korea|germany|usa|united states)", re.I)
_META_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_META_URL_RE = re.compile(r"https?://|www\.", re.I)
_META_ID_RE = re.compile(r"^(arxiv:\s*)?\d{4}\.\d{4,5}(v\d+)?$", re.I)
_META_NUM_RE = re.compile(r"^[\d\s.,:/–—-]{1,20}$")
_META_DATE_RE = re.compile(
    r"^\s*(january|february|march|april|may|june|july|august|september|october|"
    r"november|december)[a-z]*\s+\d{1,2},?\s*\d{4}\s*$", re.I)


def _name_like(w: str) -> bool:
    core = w.strip(".,;:")
    if not core or not core[0].isalpha():
        return False
    return core[0].isupper() and (len(core) == 1 or core[1:].islower() or "-" in core)


def is_author_or_meta(text: str) -> bool:
    """是否需要"保留原文不译"。

    规则（按用户决策）：
      - **摘要永远要译**（含 abstract/摘要 直接返回 False）
      - 邮箱 / URL / arXiv 号 / 纯日期页码 / 纯符号 → 跳过
      - 纯人名行（≥2 个 NameCase 词、无数字、无机构词）→ 跳过（人名保留原文）
      - 其余（含机构/部门/城市行）→ **要译**
    """
    t = (text or "").strip()
    if not t:
        return True
    low = t.lower()
    if "abstract" in low or "摘要" in t:
        return False
    # 邮箱/URL 只有出现在**短行**里才判"元信息不译"。v1.13.0 视觉复核实测：
    # 2501.07451 p1 的整段摘要因为文末带一个 GitHub 链接被判 meta，卡片上只剩
    # 「原文保留（作者/邮箱行）」占位符，1322 字摘要**一个字都没译**。
    if len(t) <= 240 and (_META_EMAIL_RE.search(t) or _META_URL_RE.search(t)):
        return True
    if _META_ID_RE.match(t) or _META_NUM_RE.match(t) or _META_DATE_RE.match(t):
        return True
    if _META_INST_RE.search(t):
        return False                      # 机构行必须翻译
    # 纯人名行（v1.13.0 收紧）：旧规则"前 6 个词都像人名 + 无数字"会把**整段摘要**判成人名行 ——
    # 实测 `2501.07451` p1 的 "Furthermore, we argue that Dynamic Neural Networks are
    # particularly beneficial…"（438 字）被判 meta → **整段没译文**（用户报的"内容缺失"一类）。
    # 收紧判据：整行 ≤8 词、逐词都像人名、无小写虚词、无句末标点、无逗号分句。
    words = [w for w in t.replace(",", " ").split() if w]
    FUNC = {"we", "our", "the", "of", "to", "that", "with", "and", "are", "is", "was", "were",
            "this", "these", "in", "for", "by", "as", "on", "from", "it", "its", "can", "which",
            "while", "across", "between", "however", "moreover", "furthermore", "here", "there"}
    # 逗号分段的作者串（"Fabio Montello, Ronja Güldenring, Simone S."）仍算人名行：
    # 只要每段都"全词像人名"、总词数 ≤12、无小写虚词、无句末标点。
    parts = [p.strip() for p in t.split(",") if p.strip()]
    if (2 <= len(words) <= 12 and parts
            and not re.search(r"[\d，。；：]", t)
            and not t.rstrip().endswith((".", "?", "!", "。"))
            and not any(w.lower().strip("()[]") in FUNC for w in words)
            and all(_name_like(w) for p2 in parts for w in p2.split())):
        return True                       # 纯人名行（含逗号分隔的作者串）
    return False


_MATH_SYMS = set("=∈≤≥∑∫×·±∇∂αβγδεθλμνπρστφχψωΔΣΩ√∞≈≠≡→←↔⊂⊃∪∩⟨⟩∘⊗")


def is_formula(text: str) -> bool:
    """公式/符号行判定：这类行应当**原样保留**，既不该翻译，也不该被当成"文字层损坏"。

    判据：数学符号 ≥2 个；或大写字母占比高且含数字；或非字母字符占比 > 25%。
    真实案例：FlashAttention 里的 "(d ≤ d) ∈ R^{N×N}, P=softmax(QK^T)" 曾被误判为乱码。
    """
    t = (text or "").strip()
    if not t:
        return False
    # 列表项（"• PSO: 367 259 ± 3 647 MWh/yr…"）是句子，不是公式行
    if t[:1] in "•-·*" or t.startswith(("1)", "2)", "3)", "a)", "b)", "c)")):
        if sum(ch.isalpha() for ch in t) >= 12:
            return False
    # 长段落绝不可能是"公式行"（实测：含 τ = Ku 的整段摘要被误判 → 摘要显示英文）
    if len(t) > 300:
        return False
    letters = sum(1 for c in t if c.isalpha())
    upper = sum(1 for c in t if c.isupper())
    digits = sum(1 for c in t if c.isdigit())
    syms = sum(1 for c in t if c in _MATH_SYMS)
    words = [w for w in t.split() if any(ch.isalpha() for ch in w)]
    # 「有实词、成句子」的文本一律不是公式行：真病因是"数学符号 ≥2 个"这条规则，
    # 把 "1) Problem Formulation: … D = 252 m" 这类正常段落判成公式 → 整块不译
    # （实测 2609.30914 因此漏译 5 块、2610.02240 漏译 5 块）。
    if len(words) >= 8 and letters >= 12:
        return False
    if syms >= 2:
        return True
    if letters and digits and upper / letters > 0.45:
        return True
    non_word = len(t) - letters - digits - sum(1 for c in t if c.isspace())
    return non_word > 0.25 * len(t) and syms + digits > 0


def is_garbled(text: str) -> bool:
    """判定"文字层真的坏了"。

    注意（2026-10-29 实测教训）：**缺空格的粘连英文不算坏**——
    "Inthiswork,weintroduceKimiK2,a1.04trillion-parameter..." 这类文本模型能正确断词并翻译，
    若一律跳过反而丢掉可读内容。真正该跳过的是乱码（控制符/符号汤、元音比例异常）。
    """
    t = (text or "").strip()
    if len(t) < 30:
        return False
    if any("\u4e00" <= ch <= "\u9fff" for ch in t):
        return False
    letters = [ch for ch in t if ch.isalpha()]
    if len(letters) < 20:
        return False
    vowels = sum(1 for ch in letters if ch.lower() in "aeiouy")
    if vowels / len(letters) < 0.18:                 # 正常英文 ≈0.38~0.42
        return True
    weird = sum(1 for ch in t if not (ch.isalnum() or ch in " \t\n.,;:()[]{}-/%+*'\"?!<>=~_&@#"))
    if weird / len(t) > 0.22:
        return True
    return False


def _lang_name(settings: Settings, code: str) -> str:
    return (settings.translate.get("languages") or {}).get(code, code)


def _log_translate_error(*, source_target: str, err: str, tb: str = "",
                         settings: Settings | None = None) -> None:
    import time as _t
    try:
        from pathlib import Path as _P
        # v1.53.11：错误日志必须落**当前库的 data 目录**，不能写安装目录 `zjnote/../data/logs`
        # （Windows 全链路实测：译文部分失败 → 在包根生成 data/logs/translate_errors.log →
        #  L5 包指纹 892→893；只读安装目录还会直接写失败/丢日志）。
        _base = getattr(settings, "data_dir", None) if settings is not None else None
        log = (_P(_base) if _base else _P("data")) / "logs" / "translate_errors.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{_t.strftime('%Y-%m-%dT%H:%M:%S')}\t{source_target}\t{err[:300]}\n")
            if tb:
                f.write(tb.replace("\n", " | ")[:1200] + "\n")
    except Exception:
        pass


def translate_text(settings: Settings, llm, text: str, *, target: str = "zh", source: str = "en",
                   terms: dict[str, str] | None = None, force: bool = False) -> dict:
    """翻译一段文本（带缓存）。返回 {text, cached, model, tokens_out, error}

    `force=True`（v1.30.0 / P4）：**绕过 LLM 缓存**（`use_cache=False`），用于批量"强制重译"。
    缓存键本来就含 prompt 版本 + 词表哈希，所以普通重跑是免费的；强制重译必须显式关缓存，
    否则用户勾了"强制重译"却拿到一模一样的旧译文（测试会覆盖这条）。
    """
    text = (text or "").strip()
    if not text:
        return {"text": "", "cached": True, "error": None}
    terms = terms or {}
    prompt = prompts.get("TRANSLATE").format(
        target_lang=_lang_name(settings, target),
        glossary=glossary_for(text, terms),
        text=text,
    )
    tpl_ver = f"{prompts.version_of('TRANSLATE')}|{source}>{target}|g{glossary_hash(terms)}"
    last_err = None
    for attempt in range(2):          # 偶发的底层异常（实测出现过 SystemError）重试一次即可
        try:
            res = llm.chat("translate", [{"role": "user", "content": prompt}],
                           prompt_version=tpl_ver, use_cache=not force,
                           cache_meta={"doc_lang": f"{source}>{target}"})
            break
        except budget.BudgetExceeded as e:
            return {"text": "", "cached": False, "error": f"预算限制：{e.reason}"}
        except Exception as e:
            last_err = e
            import traceback as _tb
            _log_translate_error(source_target=f"{source}>{target}",
                                 err=f"{type(e).__name__}: {e}",
                                 tb=_tb.format_exc()[-1200:], settings=settings)
            if attempt == 0:
                import time as _t
                _t.sleep(0.8)
                continue
            return {"text": "", "cached": False,
                    "error": f"{type(e).__name__}: {str(e)[:160]}"}
    else:
        return {"text": "", "cached": False,
                "error": f"{type(last_err).__name__}: {str(last_err)[:160]}"}
    return {"text": res.text.strip(), "cached": res.cached, "model": res.model,
            "tokens_out": res.tokens_out, "error": None}


def is_code_like_text(text: str) -> bool:
    """块级路径用的"像代码"轻量判定（正文里出现 f(x, y) 不算）。"""
    t = text or ""
    return bool(re.search(r"[A-Za-z_]\w*\.[A-Za-z_]\w*\(|\)\s*;", t))


# ---------------------------------------------------------------------------
# v1.47.0（第 49 轮 B3-05 / MC05-H3 + MC06-H5）：**语言判据（中文跳译）**
# ---------------------------------------------------------------------------
# 病灶（机制卡实测）：全链路没有源语言判据。目标 `zh` 时中文块、中文图表标签照旧送模型，
# 真库 3 篇中文文献抽样 73 块全部发过 `en>zh` 翻译调用（55 块被"改写"）。
# 这里把判据收成**一个出口**，页级 / 块级 / 图内三处共用同一套函数：
#   `cjk_ratio`   → CJK 字数 / (CJK+拉丁字母)（分母只算语言字符；数字/标点/空白不算）
#   `doc_lang`    → 前 2 页文本汇总后的文档语言（zh / en / ""=判不出）
#   `is_zh_text`  → 中文块（CJK≥12 且占比≥0.60）
#   `is_zh_label` → 图内中文标签（标签本来就短：CJK≥1 且占比≥0.60）
# 三条"不许跳"的例外（红线）：块里有**连续英文词**（≥2 个拉丁词且 ≥8 字符，中英混排要翻
# 英文部分）、含**公式**、像**代码** ⇒ 交给原管线（该译就译），绝不当成"中文块"跳过。
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# 连续英文词：≥2 个以空白分隔的拉丁词（允许撇号/连字符/数字混排，如 "self-attention layers"）
_LATIN_PHRASE_RE = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*(?:\s+[A-Za-z][A-Za-z0-9'’\-]*)+")
# 公式提示：数学关系符/希腊字母/运算符号（`=`、`≤`、`≈`、`∑`、`×` 等）
_FORMULA_HINT_RE = re.compile(r"[=<>≤≥≈≠≡∑∫√∞±×·∇∂αβγδεθλμνπρστφχψωΔΣΩ]")

ZH_RATIO = 0.60            # CJK / (CJK+拉丁) ≥ 0.60 ⇒ 判中文
ZH_MIN_CJK_BLOCK = 12      # 块级：CJK 至少 12 字（短标签/页码不算，避免误跳）
ZH_MIN_CJK_LABEL = 1       # 图内标签短，以占比为主
LATIN_PHRASE_MIN_WORDS = 2
LATIN_PHRASE_MIN_CHARS = 8

# 文档语言缓存：语言是文档的**稳定属性**，读前 2 页版面有成本（9p 上每页几十毫秒），
# 逐块/逐批翻译都判一遍会白付。只缓存**判得出**的结论（判不出不缓存，避免扫描件被钉死）。
# 有界 + 不进 `CACHES`（语言判据不是"数据缓存"，不改 `qa meminfo` 报告口径）。
_DOC_LANG_CACHE: dict[str, str] = {}
_DOC_LANG_CACHE_MAX = 1024


def cjk_ratio(text: str) -> tuple[int, int, float]:
    """返回 (CJK 字数, 拉丁字母数, CJK 占比)；没有任何语言字符时占比为 0.0。"""
    t = text or ""
    cjk = len(_CJK_RE.findall(t))
    latin = len(_LATIN_RE.findall(t))
    denom = cjk + latin
    return cjk, latin, (cjk / denom if denom else 0.0)


def has_latin_phrase(text: str, *, min_words: int = LATIN_PHRASE_MIN_WORDS,
                     min_chars: int = LATIN_PHRASE_MIN_CHARS) -> bool:
    """含**连续英文词**（≥2 个拉丁词且整体 ≥8 字符）？

    中英混排块要翻英文部分（红线：不许跳英文块），所以这类块不进中文跳过分支。
    """
    for m in _LATIN_PHRASE_RE.finditer(text or ""):
        s = m.group(0)
        if len(s.split()) >= min_words and len(s) >= min_chars:
            return True
    return False


def has_formula_hint(text: str) -> bool:
    """含公式/代码提示？这类块交给原管线（公式由 `is_formula` 判、代码由角色/`is_code_like_text` 判）。"""
    t = text or ""
    return bool(_FORMULA_HINT_RE.search(t)) or is_code_like_text(t)


def is_zh_text(text: str, *, min_cjk: int = ZH_MIN_CJK_BLOCK,
               ratio: float = ZH_RATIO) -> bool:
    """块级"中文为主"判据：CJK≥min_cjk 且 CJK/(CJK+拉丁)≥ratio。"""
    cjk, _latin, r = cjk_ratio(text)
    return cjk >= min_cjk and r >= ratio


def is_zh_label(text: str, *, min_cjk: int = ZH_MIN_CJK_LABEL,
                ratio: float = ZH_RATIO) -> bool:
    """图内标签"中文为主"判据（标签短，不要求 12 字，以占比为主）。"""
    return is_zh_text(text, min_cjk=min_cjk, ratio=ratio)


def zh_skip_block(text: str) -> bool:
    """块级兜底：这块可以按"中文→中文"跳过吗？

    三条同时成立才跳：中文为主 + 无连续英文词 + 无公式/代码；任一条不成立 ⇒ 走原管线
    （`target` 与翻译质量与旧版**逐字节一致**，红线见模块注释）。
    """
    t = text or ""
    return (is_zh_text(t) and not has_latin_phrase(t) and not has_formula_hint(t))


def doc_lang(settings: Settings, doc_id: str, *, pages: int = 2,
             known: "dict[int, list] | None" = None) -> str:
    """文档语言（`zh` / `en` / `""`=判不出）：前 `pages` 页文本汇总后按 CJK 占比判。

    `known`：调用方已拿到的页块（`{page: blocks}`），避免为判语言再读一遍版面。
    判不出（语言字符 < 20 的空页/扫描件）⇒ 返回 `""` 且**不缓存**，交给块级兜底。
    """
    cached = _DOC_LANG_CACHE.get(doc_id)
    if cached:
        return cached
    chunks: list[str] = []
    for p in range(1, max(1, int(pages)) + 1):
        blocks = (known or {}).get(p)
        if blocks is None:
            try:
                blocks = layout_mod.page_blocks(settings, doc_id, p).get("blocks") or []
            except Exception:                                    # noqa: BLE001
                blocks = []
        for b in blocks or []:
            if not isinstance(b, dict):
                continue
            t = b.get("text") or b.get("raw") or ""
            if t:
                chunks.append(str(t))
    cjk, latin, ratio = cjk_ratio("\n".join(chunks))
    if cjk + latin < 20:          # 语言字符太少 ⇒ 不下结论（也不缓存）
        return ""
    lang = "zh" if (cjk >= ZH_MIN_CJK_BLOCK and ratio >= ZH_RATIO) else "en"
    if len(_DOC_LANG_CACHE) >= _DOC_LANG_CACHE_MAX:
        for _k in list(_DOC_LANG_CACHE)[: _DOC_LANG_CACHE_MAX // 2]:
            _DOC_LANG_CACHE.pop(_k, None)
    _DOC_LANG_CACHE[doc_id] = lang
    return lang


def stale_pages(settings: Settings, *, limit: int = 0, only_doc: str = "",
                skip_skipped: bool = True, files: "list | None" = None) -> list[dict]:
    """列出**译文落后于版面**的页（v1.18.0，R17-⑤）。

    判据：页面已有译文 sidecar，但按当前版面重算后，存在"可见块（body/heading/title/abstract）
    在 sidecar 里找不到非空译文"。实测全库 211 个已译页里有 **29 页**属于这种（缺 64 块）——
    典型来源是版面规则升级后块重新切分，而旧 sidecar 仍按老 block_id 存着。
    """
    from pathlib import Path as _P
    out: list[dict] = []
    # v1.30.0（P4）：`files` 允许调用方把"一次 glob 的结果"传进来——
    # 批量计划要按篇判缺译，逐篇重新 glob 1108 个文件会慢到不可接受（实测 100 篇 × 全库 glob）。
    _files = files if files is not None else sorted(
        _P(settings.data_dir, "translations").glob("*/p*.json"))
    for f in _files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        doc = str(d.get("doc_id") or f.parent.name.replace("__", "/"))
        if only_doc and doc != only_doc:
            continue
        page = int(d.get("page") or 0)
        if not page:
            continue
        try:
            pb = layout_mod.page_blocks(settings, doc, page)
        except Exception:
            continue
        vis = [b for b in pb.get("blocks") or []
               if (b.get("role") or "") in ("body", "heading", "title", "abstract")
               and not b.get("junk")]
        if not vis:
            continue
        # v1.18.0（R17-⑤）：**只统计"真正该有译文却没有"的块**。
        # sidecar 里带 `skip_reason` 的条目（机构行/公式/乱码/表格/代码）是**故意**留空的，
        # 把它们算成"缺译"会永远修不完（实测 29 页里多一半是这种假缺口）。
        tgt: dict[str, dict] = {str(b.get("block_id")): b
                                for b in d.get("blocks") or [] if b.get("block_id")}
        miss = []
        for b in vis:
            ent = tgt.get(str(b["block_id"]))
            if ent is None:
                miss.append(b["block_id"])
                continue
            if str(ent.get("target") or ent.get("zh") or "").strip():
                continue
            if skip_skipped and (ent.get("skipped") or ent.get("skip_reason")):
                continue
            # 到这里 = 有条目、无 skip_reason、但译文为空（含报错/模型返回空）→ 算缺译。
            # 旧实现只认 `error` 字段，于是"空译文但没报错"的块永远修不到
            # （实测 model-perf/2205.14135 p24 的 b14 就是这样漏掉的）。
            miss.append(b["block_id"])
        if miss:
            out.append({"doc_id": doc, "page": page, "missing": miss,
                        "visible": len(vis), "file": str(f)})
        if limit and len(out) >= limit:
            break
    return out


def retranslate_stale(settings: Settings, llm, *, limit: int = 0, target: str = "zh",
                      only_doc: str = "") -> dict:
    """把落后页**整页重翻**（v1.18.0，R17-⑤）。

    为什么整页而不是只补缺块：整页重翻会复用长期缓存（未变的块是 cache hit，几乎不花钱），
    而且能保证同一页的译文**上下文一致**（只补缺块容易出现前后术语不一致）。
    """
    todo = stale_pages(settings, limit=limit, only_doc=only_doc)
    fixed = failed = 0
    blocks_filled = 0
    errors: list[str] = []
    for item in todo:
        try:
            before = len(item["missing"])
            # blocks=None = 按**当前版面**重算块 → 新块被翻译，未变的块走 LLM 长期缓存。
            # v1.30.0（P4）：翻+存收口到 `translate_and_save`（批量翻译用同一个入口）。
            res = translate_and_save(settings, llm, item["doc_id"], item["page"],
                                     target=target)
            if not res:
                failed += 1
                errors.append(f"{item['doc_id']} p{item['page']}: 翻译返回空")
                continue
            fixed += 1
            blocks_filled += before
            print(f"  ✓ {item['doc_id']} p{item['page']}（补 {before} 块）", flush=True)
        except Exception as e:                              # noqa: BLE001
            failed += 1
            errors.append(f"{item['doc_id']} p{item['page']}: {type(e).__name__}: {str(e)[:80]}")
            print(f"  ✗ {errors[-1]}", flush=True)
    left = stale_pages(settings, only_doc=only_doc)
    return {"checked": len(todo), "fixed": fixed, "failed": failed,
            "blocks_filled": blocks_filled, "pages_still_stale": len(left),
            "errors": errors[:8]}


APPENDIX_HEAD_RE = re.compile(r"^\s*(?:appendix|appendices|附录)\b", re.I)


def scope_skip_map(settings: Settings, blocks: list[dict]) -> dict[int, str]:
    """返回 {块下标: 跳过原因}（v1.19.0，R18-⑥）。

    用户第 3 条："参考文献/附录要不要翻应该加一个可选开关（有些用户想要，有些不想）"。
    本轮运行把 `translate.skip_refs / skip_appendix` 置 true（不翻这两类）：
      · `role=reference` 的块 → `reference`；
      · 从 `Appendix/附录` 开头的 heading 起、到本页末尾（含其中的段落/图题）→ `appendix`。
    默认值仍是 false（全篇照翻），不改变既有行为。
    """
    try:
        skip_refs = bool(settings.translate.get("skip_refs", False))
        skip_app = bool(settings.translate.get("skip_appendix", False))
    except Exception:
        return {}
    out: dict[int, str] = {}
    in_app = False
    for i, b in enumerate(blocks):
        role = str(b.get("role") or "")
        txt = str(b.get("text") or "")
        if skip_app and role in ("heading", "title") and APPENDIX_HEAD_RE.match(txt.strip()):
            in_app = True
        if skip_app and in_app:
            out[i] = "appendix"
            continue
        if skip_refs and role == "reference":
            out[i] = "reference"
    return out


def _terms_context(settings: Settings, llm, doc_id: str, *, target: str = "zh",
                   terms_wait: bool = True, make_llm=None) -> tuple:
    """术语表上下文（**单一来源**：整页翻译与增量块翻译都走这里）。

    返回 `(terms, explain_first, terms_sig, terms_pending)`：
      · `terms`：领域表 + 文档表合并后的 `{en: zh}`（术语注入用）；
      · `explain_first`：`{"<page>:<block_id>": [(term, zh, note)]}` 首现解释指令；
      · `terms_sig`：这页译文按哪版术语表翻的（写侧车，供 `doc_report` 判 stale）；
      · `terms_pending`：**这一轮没等到文档术语表**（P2-B 后台建模中/失败/关闭）——
        口径是"本轮译文没有用上文档表"；就绪后重译该页可补齐首现解释。

    两条路（P2-B）：
      · `terms_wait=True`（批量导入 / 整页 API 的旧语义）：与 v1.46.0 **逐字相同**——
        没有表就同步建（一次建模供全篇，质量优先）；
      · `terms_wait=False`（交互增量路径）：没有表就**后台建**（`docterms.ensure_build`，
        同篇单飞），本次立刻用领域表先翻，不再白等 15–21 s 的建模（before 实测 14.9/18.9/21.2 s）。
    """
    domain, _pid = F.split_doc_id(doc_id)
    terms = glossary(settings, domain, doc_id)
    explain_first: dict = {}
    terms_sig = ""
    terms_pending = False
    _dt = None
    try:
        from labs_reading import docterms as _dt
        if _dt.enabled(settings):
            _thinking = (settings.translate or {}).get("doc_terms_thinking") or None
            has = bool((_dt.load(settings, doc_id) or {}).get("terms"))
            if terms_wait or not _dt.async_enabled(settings):
                # —— 旧同步路径（v1.46.0 行为，逐字保留）——
                # 懒建模：**每篇最多一次**（成功即缓存；失败计数，超过上限不再重试）。
                # v1.47.0（B3-01）：外面套 per-doc 单飞锁 + 双检 —— 页级并行导入时
                # 只能有一个线程真去建模（否则 N 个页线程各建一遍，见 `_terms_build_lock`）。
                if not has and terms_should_build(doc_id):
                    with _terms_build_lock(doc_id):
                        has = bool((_dt.load(settings, doc_id) or {}).get("terms"))
                        if not has and doc_id not in _TERMS_TRIED \
                                and terms_should_build(doc_id):
                            try:
                                _r = _dt.build_terms(settings, llm, doc_id, thinking=_thinking)
                                if _r and (_r.get("count") or (_r.get("terms") or {})):
                                    terms_build_ok(doc_id)
                                else:
                                    terms_build_failed(doc_id)
                            except Exception:                            # noqa: BLE001
                                terms_build_failed(doc_id)
                        has = bool((_dt.load(settings, doc_id) or {}).get("terms"))
                terms_pending = not has
            else:
                # —— P2-B：第一页不再同步等建模 ——
                if not has:
                    try:
                        _st = _dt.ensure_build(settings, doc_id, make_llm=make_llm,
                                               thinking=_thinking)
                        terms_pending = _st.get("state") != "ready"
                    except Exception:                            # noqa: BLE001
                        terms_pending = True
            # key 形如 "<page>:<block_id>"（页内 block_id 会跨页重号，必须带页码）
            explain_first = (_dt.explain_map(settings, doc_id, target=target) or {}).get("first") or {}
            terms_sig = _dt.sig(settings, doc_id)
    except Exception:                                            # noqa: BLE001
        explain_first = {}
    return terms, explain_first, terms_sig, terms_pending


def _base_entry(b: dict, *, target_text: str = "", cached: bool = True,
                skipped: bool = False, skip_reason: str | None = None,
                error: str | None = None) -> dict:
    """块条目的公共字段（整页/增量两条路径**同构**，否则侧车契约会分叉）。"""
    return {
        "block_id": b.get("block_id"),
        "line_from": b.get("line_from"), "line_to": b.get("line_to"),
        "char_start": b.get("char_start"), "char_end": b.get("char_end"),
        "rect": b.get("rect"), "role": b.get("role"),
        "source": b.get("raw") or b.get("text") or "",
        "target": target_text, "cached": cached,
        "skipped": True if skipped else False,
        "skip_reason": skip_reason, "error": error,
    }


def _translate_one_block(settings: Settings, llm, doc_id: str, page: int,
                         blocks: list[dict], i: int, *, target: str = "zh",
                         source: str = "en", terms: dict | None = None,
                         explain_first: dict | None = None, force: bool = False,
                         scope_reason: str | None = None, explain_note=None,
                         existing_target: str | None = None,
                         do_translate: bool = True) -> dict:
    """翻**一个块**（P2-B 抽出的**单一来源**：整页翻译与增量块翻译共用）。

    为什么要抽：P2-B 要"只翻指定块"（真增量），但**绝对不允许**两条路径慢慢长歪——
    跳过规则（角色/junk/meta/乱码/公式/过短）、`must_translate` 白名单、首现解释注入、
    机构行本地化必须逐条一致，否则同一页"整页翻"与"分批翻"会产出不同译文。

    `do_translate=False`（增量路径里**没被选中**的块）：只做**分类**不调模型——
    跳过规则与翻译路径完全一致；该译却还没译文的块返回 `existing_target` 或
    空 target + `pending=True`（供 `complete` 判定与前端"还剩哪些块"）。
    """
    b = blocks[i] if 0 <= i < len(blocks) else {}
    txt = (b.get("text") or "").strip()
    role = str(b.get("role") or "")

    def _skip(reason: str | None, *, tgt: str = "", src: str | None = None) -> dict:
        e = _base_entry(b, target_text=tgt, cached=True, skipped=True, skip_reason=reason)
        if src is not None:
            e["source"] = src
        return e

    # ① 翻译范围（参考文献/附录）——用户可选；本轮置 true 即跳过
    if scope_reason:
        return _skip(scope_reason, src=b.get("raw") or txt)
    # ② junk 块不翻（图内刻度/公式碎片/表号/被撤下的假块）：阅读器本来就不显示
    if b.get("junk") or role == "junk":
        return _skip("junk", src=b.get("text") or "")
    # ②-b v1.53.2：图卡内部短文本（_hidden_inside_figure；阅读器已隐藏、由 hover 承载）不翻。
    # 否则图内数值/标签会以 body 进入侧车：既产生假译文机会，又让 complete 永远 False（DS p1）。
    if b.get("_hidden_inside_figure") or b.get("fig") or role == "figure":
        return _skip("figure_text", src=b.get("raw") or b.get("text") or "")
    # v1.53.3：无运算符的数学符号片段（`c 𝑡 𝐾𝑉` 等；layout 标 _formula_skip）不送 LLM，
    # 避免模型返回 `[无法翻译]`；原文展示（formula 角色整块走 group_formula_fragments）。
    if b.get("_formula_skip"):
        return _skip("formula", src=b.get("raw") or b.get("text") or "")
    if role in ("code", "table", "figure_text", "formula"):
        # 表格/代码：**保留原始换行**（块文本是空格拼的，压成一行后表格结构就没了）
        return _skip({"code": "code", "table": "table", "figure_text": "figure_text",
                      "formula": "formula"}.get(role, "skip"),
                     src=b.get("raw") or b.get("text") or "")
    # ③ 机构行/题注/小标题/标题：必须翻译，不再让文本启发式否决
    # ⚠️ 变量名不能叫 `force`：`force` 是"强制重译（绕开 LLM 缓存）"的参数，同名会把它遮蔽掉。
    if role == "contact":
        return _skip("contact", src=b.get("raw") or txt)
    must_translate = role in ("affiliation", "caption", "heading", "title")
    # 版面里会混进上标、页码、单字母标签；翻译它们纯属浪费且噪声大 → 原样透传
    meta = (not must_translate) and is_author_or_meta(txt)
    garbled = (not must_translate) and is_garbled(txt)
    if meta or garbled:
        return _skip("meta" if meta else "garbled", src=txt)
    if len(txt) < 2 or not re.search(r"[A-Za-z\u4e00-\u9fff]", txt):
        return _skip(None, tgt=txt, src=txt)
    # 纯公式行跳过；但标题/题注即使含 "=" 也要译（"TABLE IX … (0◦ = NORTH)" 是题注）
    if (not must_translate) and is_formula(txt) and not is_code_like_text(txt):
        return _skip("formula", src=txt)

    # ④-zh v1.47.0（B3-05 / MC05-H3）：**块级兜底**——目标中文而这块本来就是中文
    # （CJK≥12、占比≥0.60）⇒ 不调模型，`target` **逐字节等于原文**，记 `skip_reason="zh"`。
    # 例外（红线）：含连续英文词/公式/代码的块不在此列（`zh_skip_block` 已把三条排掉），
    # 它们照旧走下面的翻译管线——中英混排要翻英文部分，翻译质量不受影响。
    if str(target) == "zh" and zh_skip_block(txt):
        # `target` 必须与侧车 `source` **逐字节相同**（`raw` 优先，含原始换行/空格），
        # 不能用 strip 后的 `txt` —— 否则"原样保留"会在空白处被改写，逐字节断言就挂了。
        return _skip("zh", tgt=b.get("raw") or b.get("text") or "")

    # ⑤ 需要翻译的块
    if not do_translate:
        e = _base_entry(b, target_text=(existing_target or ""), cached=True,
                        skipped=False, skip_reason=None)
        e["pending"] = not bool(existing_target)
        e["source"] = b.get("text", "")
        return e

    # ⑤ 首现解释：把指令塞进该块的"补充说明"通道（`__reviewer_note__` 无条件附加）
    _terms_b = dict(terms or {})
    _exp = (explain_first or {}).get(f"{page}:{b.get('block_id')}")
    if _exp and callable(explain_note):
        # 指令必须**明确**"这一次要写括号解释"（实测 v1.33.0：只说"首次出现"时模型会漏写）。
        # 文案与单块重译**同源**（`docterms.explain_note`），避免两条路径说法不一致。
        _instr = explain_note(settings, doc_id, page, str(b.get("block_id") or ""))
        if _instr:
            _terms_b["__reviewer_note__"] = (_terms_b.get("__reviewer_note__") or "") + " " + _instr
    r = translate_text(settings, llm, txt, target=target, source=source,
                       terms=_terms_b, force=force)
    if role == "affiliation" and r.get("text"):
        r["text"] = localize_affiliation(r["text"])
    e = _base_entry(b, target_text=r.get("text", ""), cached=r.get("cached", False),
                    skipped=False, skip_reason=None, error=r.get("error"))
    e["source"] = b.get("text", "")
    if _exp:
        # 审计用：本块**被指令**做首现解释的术语（与译文是否真带括号无关，确定性可审计）
        e["explain"] = [{"term": t, "zh": zh} for t, zh, _n in _exp]
    return e


def _zh_block_entry(b: dict) -> dict:
    """中文块的跳过条目：`target` **逐字节等于** `source`（原样保留，不许改写原文）。"""
    src = str(b.get("raw") or b.get("text") or "")
    e = _base_entry(b, target_text=src, cached=True, skipped=True, skip_reason="zh")
    e["source"] = str(b.get("raw") or b.get("text") or "")
    return e


def _zh_page_payload(doc_id: str, page: int, blocks: list[dict], *,
                     target: str, source: str) -> dict:
    """整页中文短路（页级前置门）：所有块 `skipped` + `skip_reason="zh"`，**0 次模型调用**。"""
    entries = [_zh_block_entry(b) for b in (blocks or [])]
    n = len(entries)
    return {
        "doc_id": doc_id, "page": page, "target": target, "source": source,
        "blocks": entries,
        "stats": {"blocks": n, "translated": 0, "cached": 0, "skipped": n,
                  "skipped_zh": n, "garbled": 0, "meta": 0, "reference": 0,
                  "appendix": 0, "failed": 0},
        "explain_ver": 0, "terms_sig": "", "terms_pending": False,
        # 观测字段（只增）：本页为什么一条都没翻（前端可据此显示"中文原文，无需翻译"）
        "lang_skip": "zh", "doc_lang": "zh",
    }


def _zh_blocks_payload(doc_id: str, page: int, blocks: list[dict], *, target: str,
                       source: str, requested: "list[int] | None" = None) -> dict:
    """整页中文短路（增量块路径）：与 `_zh_page_payload` 同构 + 半页 sidecar 契约字段。"""
    out = _zh_page_payload(doc_id, page, blocks, target=target, source=source)
    out["stats"].update({"translated_now": 0, "pending": 0})
    out.update({"complete": True, "partial": False, "pending_ids": [],
                "requested": list(requested or [])})
    return out


def _zh_sentence_payload(doc_id: str, page: int, blocks: list[dict], pb: dict, *,
                         target: str, source: str) -> dict:
    """整页中文短路（句级路径）：块载荷与 `block_payload` 同构（`source_kind="zh"`），0 调用。

    `target` 逐字节等于 `source`（块文本与每句文本都原样回填）——前端拿到"中文原文"，
    不会出现"中文被模型改写成另一种措辞"。
    """
    entries: list[dict] = []
    sent_n = 0
    for b in blocks or []:
        src = str(b.get("text") or "")
        sents = b.get("sentences") or []
        sent_n += len(sents)
        entries.append({
            "block_id": b.get("block_id"), "role": b.get("role"),
            "col": b.get("col"), "order": b.get("order"),
            "line_from": b.get("line_from"), "line_to": b.get("line_to"),
            "char_start": b.get("char_start"), "char_end": b.get("char_end"),
            "rect": b.get("rect"), "size": b.get("size"),
            "source": src, "target": src,
            "sentences": [{"i": s.get("i"), "source": s.get("text"),
                           "target": s.get("text"), "from": s.get("from"),
                           "to": s.get("to"), "line_from": s.get("line_from"),
                           "line_to": s.get("line_to"), "rects": s.get("rects")}
                          for s in sents],
            "cached": True, "error": None, "source_kind": "zh",
            "skipped": True, "skip_reason": "zh",
        })
    n = len(entries)
    return {
        "doc_id": doc_id, "page": page, "target": target, "source": source,
        "columns": pb.get("columns"), "width": pb.get("width"),
        "height": pb.get("height"), "lv": pb.get("lv"),
        "blocks": entries,
        "stats": {"blocks": n, "translated": 0, "cached": 0, "failed": 0,
                  "sentences": sent_n, "sentences_translated": 0,
                  "skipped": n, "skipped_zh": n},
        "explain_ver": 0, "terms_sig": "", "terms_pending": False,
        "lang_skip": "zh", "doc_lang": "zh",
    }


def translate_page(settings: Settings, llm, doc_id: str, page: int, *, target: str = "zh",
                   source: str = "en", blocks: list[dict] | None = None,
                   force: bool = False, terms_wait: bool = True,
                   make_llm=None) -> dict:
    """翻一页（逐块并行受 concurrency 限制；返回与 blocks 对齐的译文列表）。

    `force=True`（v1.30.0 / P4）：强制重译——透传到 `translate_text` 绕开缓存。
    `terms_wait=False`（P2-B）：本请求**不在热路径同步建文档术语表**（改后台建，本次先用领域表）；
      交互端点（`/doc/translate/blocks`）用它；批量导入 / `/doc/translate` 保持默认 True。
    `make_llm`（P2-B）：后台建表时用的客户端工厂（请求里的 `llm` 在响应结束会被 close，
      后台线程不能复用）。

    v1.47.0（B3-05 / MC05-H3）：**页级前置门**——先判 `doc_lang`（前 2 页文本汇总，
    `CJK/(CJK+拉丁) ≥ 0.60` 判 zh）；文档语言 == 目标语言时整页短路（0 调用、不建术语表）。
    """
    from concurrent.futures import ThreadPoolExecutor

    if blocks is None:
        pb = layout_mod.page_blocks(settings, doc_id, page)
        blocks = pb["blocks"]
    if not blocks:
        return {"doc_id": doc_id, "page": page, "target": target, "blocks": [],
                "terms_pending": False, "skipped": 0, "skipped_zh": 0}
    # v1.47.0（B3-05）：**页级前置门**（必须在 `_terms_context` 之前：中文页连术语表都不建）
    _dl = doc_lang(settings, doc_id, known={page: blocks})
    if _dl and _dl == str(target):
        return _zh_page_payload(doc_id, page, blocks, target=target, source=_dl)
    terms, _explain_first, _terms_sig, _terms_pending = _terms_context(
        settings, llm, doc_id, target=target, terms_wait=terms_wait, make_llm=make_llm)

    concurrency = int(settings.translate.get("concurrency", 4) or 4)
    results: list[dict] = [{} for _ in blocks]
    _scope = scope_skip_map(settings, blocks)
    _note_fn = None
    try:                       # 单一来源：与 `retranslate_block` 同一条解释文案
        from labs_reading import docterms as _dtn
        _note_fn = _dtn.explain_note
    except Exception:                                            # noqa: BLE001
        _note_fn = None

    def work(i: int) -> None:
        results[i] = _translate_one_block(
            settings, llm, doc_id, page, blocks, i, target=target, source=source,
            terms=terms, explain_first=_explain_first, force=force,
            scope_reason=_scope.get(i), explain_note=_note_fn)

    if concurrency <= 1:
        for i in range(len(blocks)):
            work(i)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            list(ex.map(work, range(len(blocks))))

    # v1.47.0（B3-05）：中文跳过块 `target` 等于原文（不算"翻译产出"），单独计入 `skipped_zh`；
    # `translated` 只数真正送模型翻出来的块（英文页上两者与旧版逐字节一致）。
    _zh_n = sum(1 for r in results if r.get("skip_reason") == "zh")
    ok = sum(1 for r in results if r.get("target") and r.get("skip_reason") != "zh")
    return {
        "doc_id": doc_id, "page": page, "target": target, "source": source,
        "blocks": results,
        "stats": {"blocks": len(blocks), "translated": ok,
                  "cached": sum(1 for r in results if r.get("cached") and not r.get("skipped")),
                  "skipped": sum(1 for r in results if r.get("skipped")),
                  "skipped_zh": _zh_n,
                  "garbled": sum(1 for r in results if r.get("skip_reason") == "garbled"),
                  "meta": sum(1 for r in results if r.get("skip_reason") == "meta"),
                  "reference": sum(1 for r in results
                                   if r.get("skip_reason") == "reference"),
                  "appendix": sum(1 for r in results if r.get("skip_reason") == "appendix"),
                  "failed": sum(1 for r in results if r.get("error"))},
        # v1.33.0：这页译文是按哪版术语表翻的（审计"解释为什么没出现"时唯一可靠依据）
        "explain_ver": 1 if _explain_first else 0,
        "terms_sig": _terms_sig,
        # P2-B：本轮没能用上文档术语表（后台建模中/失败）——前端可提示"就绪后重译补齐"
        "terms_pending": bool(_terms_pending),
    }


def _normalize_indices(indices, n: int) -> list[int]:
    """版面块下标归一化：只收整数、去重（保留请求顺序）、丢弃越界。"""
    out: list[int] = []
    seen: set[int] = set()
    for x in indices or []:
        try:
            k = int(x)
        except (TypeError, ValueError):  # r48-silent-ok: indices 归一化丢弃非法项（防御性；越界/非整数由调用方校验并报 4xx）
            continue
        if k < 0 or k >= n or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def _compute_complete(blocks: list[dict]) -> tuple[bool, list[str]]:
    """`complete` = **所有该译块**都有非空 target（跳过的块天然算完成）。"""
    pending: list[str] = []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        if b.get("skipped") or b.get("skip_reason"):
            continue
        if _target_of(b):
            continue
        pending.append(str(b.get("block_id") or ""))
    return (not pending), [x for x in pending if x]


def translate_blocks(settings: Settings, llm, doc_id: str, page: int, indices, *,
                     target: str = "zh", source: str = "en", force: bool = False,
                     terms_wait: bool = True, make_llm=None,
                     first_n: int = 0) -> dict:
    """**真增量块翻译**（P2-B）：只翻 `indices` 指定的版面块；返回与整页 blocks **对齐**的 payload。

    语义（半页 sidecar 契约见 `write_sidecar`）：
      · 选中的块：走 `_translate_one_block`（与整页路径**同一条**管线 ⇒ 逐块等价）；
      · 未选中的块：走**同一套分类**（只分类、不调模型），并按 `source` 从已有侧车回填译文；
        该译却还没有译文的块标 `pending=True`；
      · `complete`：合并后**所有该译块**都有非空 target 才 True（从不信任请求参数）；
      · 重入幂等：同一 indices 重放 → `llm_cache` 命中 ⇒ 逐块 target 相同、`complete` 不变。

    v1.47.0（B3-05 / MC05-H3）：与 `translate_page` **同一条页级前置门**（中文文献整页短路，
    0 调用、不建术语表）；非短路页的逐块判定由 `_translate_one_block` 统一兜底。
    """
    blocks = layout_mod.page_blocks(settings, doc_id, page).get("blocks") or []
    if not blocks:
        return {"doc_id": doc_id, "page": page, "target": target, "source": source,
                "blocks": [], "stats": {"blocks": 0, "translated": 0, "skipped_zh": 0},
                "complete": False, "partial": False, "pending_ids": [], "requested": [],
                "terms_pending": False, "terms_sig": "", "explain_ver": 0}
    # v1.47.0（B3-05）：页级前置门（在 `_terms_context` 之前：中文页连术语表都不建）
    _dl = doc_lang(settings, doc_id, known={page: blocks})
    if _dl and _dl == str(target):
        return _zh_blocks_payload(doc_id, page, blocks, target=target, source=_dl,
                                  requested=_normalize_indices(indices, len(blocks)))
    terms, _explain_first, _terms_sig, _terms_pending = _terms_context(
        settings, llm, doc_id, target=target, terms_wait=terms_wait, make_llm=make_llm)
    _scope = scope_skip_map(settings, blocks)
    wanted = _normalize_indices(indices, len(blocks))
    if not wanted and first_n > 0:
        # P2-B：`/doc/translate` 的预取用"按版面顺序前 N 个**该译块**"
        # （跳过块不占名额：机构行/公式/乱码等本来就不会有译文）
        for i, b in enumerate(blocks):
            if b.get("junk"):
                continue
            _e = _translate_one_block(settings, None, doc_id, page, blocks, i, target=target,
                                      source=source, terms={}, explain_first={}, force=False,
                                      scope_reason=_scope.get(i), explain_note=None,
                                      existing_target=None, do_translate=False)
            if _e.get("skipped"):
                continue
            wanted.append(i)
            if len(wanted) >= int(first_n):
                break
    _note_fn = None
    try:
        from labs_reading import docterms as _dtn
        _note_fn = _dtn.explain_note
    except Exception:                                            # noqa: BLE001
        _note_fn = None
    old = load_overrides(settings, doc_id, page) or {}
    old_by_id: dict[str, dict] = {}
    for ent in old.get("blocks") or []:
        if isinstance(ent, dict) and ent.get("block_id"):
            old_by_id[str(ent["block_id"])] = ent
    old_by_src = _old_targets_by_source(settings, doc_id, page)

    results: list[dict] = [{} for _ in blocks]
    concurrency = int(settings.translate.get("concurrency", 4) or 4)

    def _work(i: int) -> None:                         # ① 选中的块：真翻（与整页路径同并发）
        results[i] = _translate_one_block(
            settings, llm, doc_id, page, blocks, i, target=target, source=source,
            terms=terms, explain_first=_explain_first, force=force,
            scope_reason=_scope.get(i), explain_note=_note_fn)

    # ⚠️ 必须并发：这里串行会直接毁掉"增量块"的收益（实测 8 块页 7.9 s → 21.5 s，2.7×）。
    if len(wanted) > 1 and concurrency > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(concurrency, len(wanted))) as ex:
            list(ex.map(_work, wanted))
    else:
        for i in wanted:
            _work(i)
    for i, b in enumerate(blocks):                      # ② 未选中的块：分类 + 侧车回填
        if results[i]:
            continue
        src = str(b.get("text") or b.get("source") or "").strip()
        ent = old_by_id.get(str(b.get("block_id"))) or {}
        existing = _target_of(ent) or old_by_src.get(src) or ""
        results[i] = _translate_one_block(
            settings, None, doc_id, page, blocks, i, target=target, source=source,
            terms=terms, explain_first=_explain_first, force=False,
            scope_reason=_scope.get(i), explain_note=None,
            existing_target=existing, do_translate=False)

    complete, pending_ids = _compute_complete(results)
    _zh_n = sum(1 for r in results if r.get("skip_reason") == "zh")
    # v1.47.0（B3-05）：中文跳过块不记入 `translated`（`target`=原文），单独计 `skipped_zh`
    translated = sum(1 for r in results if _target_of(r) and r.get("skip_reason") != "zh")
    skipped_n = sum(1 for r in results if r.get("skipped"))
    return {
        "doc_id": doc_id, "page": page, "target": target, "source": source,
        "blocks": results,
        "stats": {"blocks": len(blocks), "translated": translated,
                  "translated_now": len([i for i in wanted
                                         if _target_of(results[i])
                                         and results[i].get("skip_reason") != "zh"]),
                  "pending": len(pending_ids), "skipped": skipped_n,
                  "skipped_zh": _zh_n,
                  "failed": sum(1 for r in results if r.get("error"))},
        "complete": bool(complete),
        "partial": not complete,
        "pending_ids": pending_ids,
        "requested": wanted,
        "explain_ver": 1 if _explain_first else 0,
        "terms_sig": _terms_sig,
        "terms_pending": bool(_terms_pending),
    }


def translate_and_save(settings: Settings, llm, doc_id: str, page: int, *,
                       target: str = "zh", force: bool = False,
                       terms_wait: bool = True, make_llm=None) -> dict:
    """**翻一页并落盘**（v1.30.0 / P4 抽出：批量翻译与 stale 修补共用这一处）。

    历史教训：`translate_page` 只返回结果**不写 sidecar**，谁忘了写就会出现
    "界面还是旧译文"（v1.18.0 R17-⑤ 已踩过一次）。所以"翻+存"必须只有一个归属。
    `force=True` → 强制重译（绕开 LLM 缓存）。
    `terms_wait=False`（P2-B）：术语表后台建、本请求不等（交互路径用；批量导入保持默认 True）。
    """
    # v1.53.0：完整侧车短路（G0.4）——已全部有译文的页不再因预取/自动补译重新调用模型。
    # 现场：Qwen p4 在 provider 冷却期被重译，中文被 carry 回来、error/pending/partial 却写进侧车。
    if not force:
        try:
            _old = load_overrides(settings, doc_id, page) or {}
            _ob = [b for b in (_old.get("blocks") or []) if isinstance(b, dict)]
            _ok = (_old.get("complete") is True
                   and not (_old.get("pending_ids") or [])
                   and any(_target_of(b) for b in _ob))
            if _ok and not any(b.get("error") for b in _ob):
                _old = dict(_old); _old["from_sidecar"] = True
                return _old
        except Exception:
            pass
    res = translate_page(settings, llm, doc_id, page, target=target, force=force,
                         terms_wait=terms_wait, make_llm=make_llm)
    if res and res.get("blocks") is not None:
        write_sidecar(settings, doc_id, page, res)
    return res


def prefetch_pages(settings: Settings, llm, doc_id: str, pages: list[int], *,
                   target: str = "zh") -> dict:
    """顺序预取若干页（供前端点开下一页前预热缓存）。"""
    out = []
    for p in pages:
        out.append(translate_page(settings, llm, doc_id, p, target=target))
    return {"pages": out}


def translated_text(result: dict) -> str:
    return "\n\n".join((b.get("target") or "") for b in result.get("blocks", []) if b.get("target"))


# 机构行里"必须中文化"的地名（人名保留）——模型有时整行原样返回，这里做确定性兜底
_PLACE_ZH = {
    "bengaluru": "班加罗尔", "bangalore": "班加罗尔", "india": "印度", "beijing": "北京",
    "shanghai": "上海", "shenzhen": "深圳", "hangzhou": "杭州", "china": "中国",
    "tokyo": "东京", "japan": "日本", "seoul": "首尔", "korea": "韩国",
    "singapore": "新加坡", "germany": "德国", "munich": "慕尼黑", "berlin": "柏林",
    "usa": "美国", "united states": "美国", "california": "加州", "seattle": "西雅图",
    "uk": "英国", "london": "伦敦", "france": "法国", "paris": "巴黎",
    "zurich": "苏黎世", "switzerland": "瑞士", "toronto": "多伦多", "canada": "加拿大",
}


def localize_affiliation(text: str) -> str:
    """把机构行里的国名/城市替换为中文（人名保持原样）。"""
    out = text or ""
    for en, zh in sorted(_PLACE_ZH.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(rf"(?<![A-Za-z]){re.escape(en)}(?![A-Za-z])", zh, out, flags=re.I)
    return out


def _strip_skipped_targets(payload: dict) -> dict:
    """把"跳过块"的 target（原样等于 source）清空，避免下游把英文当译文。

    历史问题：跳过路径给 target 填了 source，sidecar 落盘后 `qa reader` 的
    G8（机构行是否已译）会把它当成"已译的英文"，从而误判。保留 skip_reason 供追溯。
    """
    for b in payload.get("blocks") or []:
        if b.get("skip_reason") in ("meta", "garbled", "formula", "contact", "code", "table", "figure_text", "junk"):
            b["target"] = ""
            # 跳过块必须带 skipped=True：A/B/覆盖率/前端都按 skipped 区分“故意留空”与“漏译”。
            # （v1.53.3：句级路径的 formula/code/table/meta 分支原先只写 skip_reason，导致
            #  侧车重生成后 empty_target 假回退 0→112。）
            b["skipped"] = True
        # v1.53.4（P0-09）：模型偶尔把不可译公式/符号返回 `[无法翻译]`；占位绝不落盘/上屏。
        # 统一回退为原文（target 空 + skipped）；配合 formula 角色分类，公式走原样展示。
        if "无法翻译" in str(b.get("target") or ""):
            b["target"] = ""
            b["skipped"] = True
            b["skip_reason"] = "untranslatable"
        # v1.53.4：图卡/公式原图卡（role=figure/fig）无译文是“故意留空”，必须带 skipped，
        # 否则页级 complete=False（att p4 b6 公式原图卡）。
        if (b.get("fig") or str(b.get("role") or "") == "figure") and not str(b.get("target") or "").strip():
            b["target"] = ""
            b["skipped"] = True
            b["skip_reason"] = b.get("skip_reason") or "figure_text"
    return payload


def _target_of(b: dict) -> str:
    return str(b.get("target") or "").strip()


def _old_targets_by_source(settings: Settings, doc_id: str, page: int) -> dict[str, str]:
    """已有侧车里 `source → target` 的映射（只收**非空** target）。

    键用源文内容而不是 `block_id`：版面重抽后块编号会整体挪位，按 id 搬会把"A 段的译文"
    贴到"B 段"上（v1.16.0 已踩过，`realign_sidecar` 就是为此而生）；按 source 搬则天然免疫。
    """
    old = load_overrides(settings, doc_id, page)
    out: dict[str, str] = {}
    for b in old.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        src = str(b.get("source") or "").strip()
        tgt = _target_of(b)
        if src and tgt:
            out.setdefault(src, tgt)
    return out


def write_sidecar(settings: Settings, doc_id: str, page: int, payload: dict) -> Path:
    """把整页译文另存一份（便于导出/离线查看/质量评估）。

    路径与 `sidecar_path()` 保持一致（data/translations/<doc>/p<n>.json）——
    人工修订与批量结果共用同一目录，**文件即真相**：清缓存不会丢。

    v1.39.0（第三十九轮 B2）：**空载荷必须显式失败、写盘必须原子**。
     · 老实现直接 `json.dumps(_strip_skipped_targets(payload))`：`payload=None` 时在
       `_strip_skipped_targets` 里抛 `AttributeError`，报错点离调用方很远 —— 导入侧
       只看见"翻译中断"，看不出根因是"上游没给译文"；
     · 老实现用 `write_text` 直接覆盖：批量翻译与单块重译共用同一文件
       （`save_override` 是读-改-写），进程被杀会留下半截 JSON。
       同目录的 `docterms.save` 早就是 `tmp + os.replace`，这里对齐。

    第四十八轮 P1-6（扫描 C-09：防护不能只有图内文字那一个闭包）：
     · **只读区间不落盘**（`_writes.readonly_active()`）——`analyze_page(persist=False)`
       / `page_blocks(write=False)` 这类隔离路径不可能顺手改写用户译文；
     · **译文只增不减**：LLM 失败/断网时 `translate_page` 会返回 `target=""` 的整页结果，
       旧实现照写不误 ⇒ 一页已译好的 30 段中文被"空译文"整体冲掉（与图内文字 V43 事故同类）。
       现在按 `source` 把旧译文并回空条目；若新结果**一条译文都没有**而旧侧车有，
       直接拒绝写盘（原文件原样保留，返回响应里带的是并回来的旧译文）。

    第四十八轮 P2-B：**半页 sidecar 契约**（只**新增**字段，旧读路径不受影响）：
      · `blocks` 永远覆盖写盘时整页版面块（对齐 `layout.blocks` 下标），未翻块
        `target=""` + `pending:true`；跳过块带 `skipped/skip_reason`；
      · `complete`：**全部该译块**都有非空 target 才 true；`partial`：本文件至少被
        "按块增量"写过一次；`pending_ids`：还需翻译的块 id。
      · `complete/pending_ids` **每次写盘从合并后的内容重算**，从不信任请求参数；
      · 读-合并-写全程持 `_override_lock`（与 `save_override` 同一把锁）⇒ 并发分批
        不丢更新、重入幂等、乱序分批可交换；
      · 全页路径（`translate_page` / 批量 / 导入）写出的文件：`complete=true`、`partial=false`。
    """
    p = sidecar_path(settings, doc_id, page)
    # P1-6：只读区间（隔离/试算）一律不写用户数据
    if _writes.readonly_active():
        print(f"[translate] 只读区间跳过写侧车：{doc_id} p{page}", flush=True)
        return p
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"空译文载荷（doc={doc_id} page={page} "
                         f"type={type(payload).__name__}）——拒绝写盘，避免覆盖既有译文")
    # P2-B：读-合并-写全程持锁（与 `save_override` 共用同一把 RLock）⇒ 并发分批不丢更新
    with _override_lock(str(p)):
        blocks = payload.get("blocks") or []
        new_n = sum(1 for b in blocks if isinstance(b, dict) and _target_of(b))
        old_data = load_overrides(settings, doc_id, page) or {}
        old_blocks = [e for e in (old_data.get("blocks") or []) if isinstance(e, dict)]
        old_by_id = {str(e.get("block_id")): e for e in old_blocks if e.get("block_id")}
        if new_n == 0:
            old_n = sum(1 for b in old_blocks if _target_of(b))
            if old_n:
                # 全页空译文 + 磁盘上已有译文 ⇒ 绝不覆盖（与 figures "拒绝写空侧车"同一条纪律）
                print(f"[translate] **拒绝写空侧车** {doc_id} p{page}: 新结果 0 条译文、"
                      f"磁盘已有 {old_n} 条 ⇒ 保留旧侧车", flush=True)
                return p
            # 旧侧车也没有译文（首次就是空译）：照旧写，让前端看到"这页没译出来"
        else:
            # 部分/全部空条目：把旧译文搬回来（块 id 优先、再退回 source；只填"本该有译文
            # 却没译出来"的条目；skip_reason 命中的块保持空——它们本来就不该有译文）
            old_map = _old_targets_by_source(settings, doc_id, page)
            if old_map or old_by_id:
                _carried = 0
                for b in blocks:
                    if not isinstance(b, dict) or _target_of(b):
                        continue
                    if b.get("skip_reason"):
                        continue
                    # v1.53.4：旧 block_id 只有在**源文相容**时才允许 carry；版面重抽后 id 挪位
                    # 会把 A 块旧译贴到 B 块（DS p12 b1 首行"计算"、p50 b1 错译）。
                    _ob = old_by_id.get(str(b.get("block_id"))) or {}
                    _t = _target_of(_ob)
                    if _t:
                        _ns = _norm_src(str(b.get("source") or ""))
                        _os = _norm_src(str(_ob.get("source") or ""))
                        _okcarry = bool(_ns and _os and (
                            _ns == _os
                            or (min(len(_ns), len(_os)) >= 8 and (_ns in _os or _os in _ns))
                            or _dice(_ns, _os) >= 0.82))
                        if not _okcarry:
                            _t = ""
                    t = _t
                    if not t:
                        t = old_map.get(str(b.get("source") or "").strip()) or ""
                    if t:
                        b["target"] = t
                        _carried += 1
                if _carried:
                    payload.setdefault("stats", {})["carried_from_old"] = _carried
        p.parent.mkdir(parents=True, exist_ok=True)
        # v1.53.0（G0.4）：**carry 之后必须清错误/重算统计**。
        # 现场：Qwen p4 8 块中文已由 carry 回来，却带着 `error=…600s 冷却` + stats
        # translated=2/pending=8/failed=8 + partial=true + complete=true，UI 显示失败/待补。
        # 规则：有 target 的块 = 已译成，清 pending/error/failed；stats 只按合并后的真实状态重算；
        # complete 页不再标 partial；全部块都有 target 时清顶层 error。
        _bl = [b for b in (payload.get("blocks") or []) if isinstance(b, dict)]
        _carried2 = 0
        _skipped2 = 0
        _failed2 = 0
        for _b in _bl:
            if not isinstance(_b, dict):
                continue
            _tgt = str(_b.get("target") or "").strip()
            if _tgt:
                if _b.get("error") or _b.get("pending") or _b.get("failed"):
                    _carried2 += 1
                _b.pop("error", None)
                _b.pop("pending", None)
                _b.pop("failed", None)
            elif _b.get("skip_reason"):
                _skipped2 += 1
            elif _b.get("error"):
                _failed2 += 1
        # P2-B：`complete/pending_ids` 从**合并后的内容**重算（不信任请求参数）
        clean = _strip_skipped_targets(payload)
        _complete, _pending_ids = _compute_complete(clean.get("blocks") or [])
        clean["complete"] = bool(_complete)
        clean["pending_ids"] = _pending_ids
        clean["partial"] = bool(not _complete)
        _st = clean.setdefault("stats", {})
        _n_ok = sum(1 for _b in (clean.get("blocks") or []) if isinstance(_b, dict) and _target_of(_b))
        _n_skip = sum(1 for _b in (clean.get("blocks") or []) if isinstance(_b, dict) and _b.get("skip_reason"))
        _n_fail = sum(1 for _b in (clean.get("blocks") or []) if isinstance(_b, dict)
                      and not _target_of(_b) and _b.get("error") and not _b.get("skip_reason"))
        _st["blocks"] = len(clean.get("blocks") or [])
        _st["translated"] = int(_n_ok)
        _st["pending"] = len(_pending_ids or [])
        _st["skipped"] = int(_n_skip)
        _st["failed"] = int(_n_fail)
        if _carried2:
            _st["errors_cleared_on_carry"] = _st.get("errors_cleared_on_carry", 0) + _carried2
        if _complete and not _n_fail:
            clean.pop("error", None)
        body = json.dumps(clean, ensure_ascii=False, indent=1)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, p)
    return p


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


# ---------------------------------------------------------------------------
# 句级翻译（阅读器 v2 的对齐单元）
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_KEEP_RE = re.compile(r"\[[0-9,\s-]{1,12}\]|Eq\.?s?\.?\s*\(?\d+\)?|Fig\.?s?\.?\s*\d+|"
                      r"Table\s*\d+|https?://\S+|\$[^$]{1,120}\$")


def sidecar_path(settings: Settings, doc_id: str, page: int) -> Path:
    safe = doc_id.replace("/", "__")
    return settings.data_dir / "translations" / safe / f"p{page}.json"


def load_overrides(settings: Settings, doc_id: str, page: int) -> dict:
    p = sidecar_path(settings, doc_id, page)
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            return {}
        # v1.53.4（P0-09）：`[无法翻译]` 占位**禁入 UI**。旧侧车（含全库存量）在读取时
        # 统一清洗为目标空 + skipped（阅读器回退原文/原图），不把占位当译文展示；
        # 数据文件不改写（只读兜底），重生成时会彻底消失。
        _dirty = False
        for _b in d.get("blocks") or []:
            if not isinstance(_b, dict):
                continue
            _t = str(_b.get("target") or "")
            if "无法翻译" in _t:
                _b["target"] = ""
                _b["skipped"] = True
                _b["skip_reason"] = "untranslatable"
                _dirty = True
        if _dirty:
            d["_untranslatable_sanitized"] = True
        return d
    except Exception:
        return {}


# v1.39.1（第三十九轮 B6）：`save_override` 是**读-改-写**，与批量翻译的 `write_sidecar`
# 共用同一个 `p<N>.json`。旧实现无锁也没有原子写 —— 两个请求交错时后者会覆盖前者的人工修订，
# 进程被杀还会留半截 JSON。这里按 sidecar 路径加一把**进程内互斥**（线程级足够：
# 本项目的写者都在同一进程的线程池里），并用"临时名 + os.replace"原子落盘。
_OVERRIDE_LOCKS: dict[str, threading.RLock] = {}
_OVERRIDE_LOCKS_GUARD = threading.Lock()


def _override_lock(key: str) -> threading.RLock:
    with _OVERRIDE_LOCKS_GUARD:
        lk = _OVERRIDE_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _OVERRIDE_LOCKS[key] = lk
        return lk


def save_override(settings: Settings, doc_id: str, page: int, block_id: str,
                  targets: list[str], *, feedback: str = "", model: str = "") -> Path:
    """单块重译结果落盘（文件即真相：清缓存不会丢人工修订）。

    v1.39.1（B6）：读-改-写全程持锁 + 原子替换，避免与 `write_sidecar` 交错时丢修订。
    P1-6：只读区间（隔离/试算）不落盘——否则"只读回归"会偷偷改用户的人工修订。
    """
    p = sidecar_path(settings, doc_id, page)
    if _writes.readonly_active():
        print(f"[translate] 只读区间跳过写人工修订：{doc_id} p{page} {block_id}", flush=True)
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    with _override_lock(str(p)):
        data = load_overrides(settings, doc_id, page)
        data[block_id] = {"targets": targets, "feedback": feedback, "model": model,
                          "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        body = json.dumps(data, ensure_ascii=False, indent=1)
        tmp = p.with_name(p.name + f".ovr{os.getpid()}")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, p)
    return p


def _sent_numbers_ok(src: str, tgt: str) -> tuple[bool, list[str]]:
    """数字/A 保真检查：原文里的数字必须在译文中全部出现。"""
    missing = [n for n in _NUM_RE.findall(src) if n not in tgt]
    return (not missing), missing


def _keep_tokens_ok(src: str, tgt: str) -> tuple[bool, list[str]]:
    missing = [t for t in _KEEP_RE.findall(src) if t not in tgt]
    return (not missing), missing


def translate_sentences(settings: Settings, llm, sents: list[str], *, target: str = "zh",
                        source: str = "en", terms: dict[str, str] | None = None,
                        prev: str = "", nxt: str = "") -> dict:
    """翻译一组句子，保证输出与输入**等长且对齐**。

    返回 {targets:[...], cached, error, missing:[i...], numbers_missing:bool}
    失败时 targets 为空列表，调用方可回退到块级翻译。
    """
    sents = [s for s in (sents or [])]
    if not sents:
        return {"targets": [], "cached": True, "error": None}
    if len(sents) > 8:            # 单次最多 8 句：控制延迟与 JSON 稳定性
        out: list[str] = []
        any_cached = True
        for i in range(0, len(sents), 8):
            part = translate_sentences(settings, llm, sents[i:i + 8], target=target,
                                       source=source, terms=terms,
                                       prev=prev if i == 0 else sents[i - 1],
                                       nxt=nxt if i + 8 >= len(sents) else sents[i + 8])
            if not part.get("targets"):
                return part
            out.extend(part["targets"])
            any_cached = any_cached and bool(part.get("cached"))
        return {"targets": out, "cached": any_cached, "error": None}
    terms = terms or {}
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents))
    prompt = prompts.get("TRANSLATE_SENT").format(
        target_lang=_lang_name(settings, target),
        count=len(sents),
        glossary=glossary_for("\n".join(sents), terms),
        sentences=numbered,
        prev=(prev or "").strip()[:400] or "（无）",
        next=(nxt or "").strip()[:400] or "（无）",
    )
    pv = (f"{prompts.version_of('TRANSLATE_SENT')}|{source}>{target}"
          f"|g{glossary_hash(terms)}|n{len(sents)}")
    err = None
    for attempt in range(2):
        try:
            data, res = llm.chat_json("translate", [{"role": "user", "content": prompt}],
                                      prompt_version=pv,
                                      cache_meta={"doc_lang": f"{source}>{target}",
                                                  "kind": "sentence"})
        except budget.BudgetExceeded as e:
            return {"targets": [], "cached": False, "error": f"预算限制：{e.reason}"}
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:160]}"
            _log_translate_error(source_target=f"{source}>{target}/sent", err=err, settings=settings)
            if attempt == 0:
                time.sleep(0.8)
                continue
            return {"targets": [], "cached": False, "error": err}

        targets = data.get("s") if isinstance(data, dict) else None
        if not isinstance(targets, list):
            # 模型偶尔返回 {"sentences":[...]} 或裸数组
            if isinstance(data, list):
                targets = data
            elif isinstance(data, dict):
                for k in ("sentences", "zh", "译文"):
                    if isinstance(data.get(k), list):
                        targets = data[k]
                        break
        if isinstance(targets, list) and len(targets) == len(sents):
            targets = [str(t).strip() for t in targets]
            bad_num = [i for i, (s, t) in enumerate(zip(sents, targets))
                       if not _sent_numbers_ok(s, t)[0] or not _keep_tokens_ok(s, t)[0]]
            if not bad_num:
                return {"targets": targets, "cached": res.cached, "error": None}
            # 数字/公式丢失：带缺失清单重试一次
            if attempt == 0:
                prompt += ("\n\n上一次输出丢失了这些原文中的数字或公式，请**原样保留**并重新输出完整 JSON："
                           + "; ".join(f"[{i}] " + ", ".join(_NUM_RE.findall(sents[i])[:6]) for i in bad_num[:6]))
                continue
            return {"targets": targets, "cached": res.cached, "error": None,
                    "numbers_missing": bad_num}
        # 长度不一致：重试一次，并明确指出条数
        if attempt == 0:
            got = len(targets) if isinstance(targets, list) else 0
            prompt += f"\n\n上一次返回了 {got} 条，必须恰好 {len(sents)} 条，请重新输出完整 JSON。"
            continue
        # v1.26.0：**部分救回**。旧实现到这里直接 `targets: []` —— 一个句子都不落盘，
        # 用户看到的就是"句数不匹配（期望 7，得到 6）"之后**什么译文都没有**。
        # 现在保留模型已给出的**连续前缀**（顺序是对齐的），缺的句子逐句单独重试（最多 3 句），
        # 能救回多少就先落多少，并带 partial=True / missing=[...] 让前端提示"点此补齐"。
        _got_list = [str(t).strip() for t in targets] if isinstance(targets, list) else []
        _prefix = _got_list[:len(sents)]
        _missing: list[int] = list(range(len(_prefix), len(sents)))
        for _i in _missing[:3]:
            try:
                _one = translate_sentences(
                    settings, llm, [sents[_i]], target=target, source=source, terms=terms,
                    prev=(sents[_i - 1] if _i > 0 else prev),
                    nxt=(sents[_i + 1] if _i + 1 < len(sents) else nxt))
            except Exception:
                _one = {}
            if _one.get("targets"):
                _prefix.append(str(_one["targets"][0]).strip())
                _missing = [j for j in _missing if j != _i]
        if _prefix:
            return {"targets": _prefix, "cached": False, "error": None,
                    "partial": True, "missing": _missing}
        return {"targets": [], "cached": False,
                "error": f"句数不匹配（期望 {len(sents)}，得到 {len(targets) if isinstance(targets, list) else 'N/A'}）"}
    return {"targets": [], "cached": False, "error": err or "未知错误"}


def translate_sentence_batch(settings: Settings, llm, items: list[tuple[str, str]], *,
                            target: str = "zh", source: str = "en",
                            terms: dict[str, str] | None = None,
                            prev: str = "", nxt: str = "") -> dict:
    """把多块的句子合成**一次**调用翻译（key -> 译文），保持逐句对齐。

    为什么这样做：逐块调用时一页 15 块 ≈ 15 次往返（每次 3–6 s），整页要 1–2 分钟；
    合成一次后一页通常 1–2 次调用，延迟降到 10–20 s，且同一提示内术语更一致。
    返回 {targets: {...}, cached, error, missing:[key]}
    """
    items = [(k, v) for k, v in items if (v or "").strip()]
    if not items:
        return {"targets": {}, "cached": True, "error": None}
    terms = terms or {}
    numbered = "\n".join(f"[{i}] {t}" for i, (_k, t) in enumerate(items))
    prompt = prompts.get("TRANSLATE_SENT").format(
        target_lang=_lang_name(settings, target),
        count=len(items),
        glossary=glossary_for("\n".join(t for _k, t in items), terms),
        sentences=numbered,
        prev=(prev or "").strip()[:400] or "（无）",
        next=(nxt or "").strip()[:400] or "（无）",
    )
    pv = (f"{prompts.version_of('TRANSLATE_SENT')}|{source}>{target}"
          f"|g{glossary_hash(terms)}|n{len(items)}|batch")
    err = None
    for attempt in range(2):
        try:
            data, res = llm.chat_json("translate", [{"role": "user", "content": prompt}],
                                      prompt_version=pv, max_tokens=3000,
                                      cache_meta={"doc_lang": f"{source}>{target}", "kind": "batch"})
        except budget.BudgetExceeded as e:
            return {"targets": {}, "cached": False, "error": f"预算限制：{e.reason}"}
        except Exception as e:
            import traceback as _tb
            err = f"{type(e).__name__}: {str(e)[:160]}"
            _log_translate_error(source_target=f"{source}>{target}/batch", err=err,
                                 tb=_tb.format_exc()[-1800:], settings=settings)
            if attempt == 0:
                time.sleep(0.8)
                continue
            return {"targets": {}, "cached": False, "error": err}
        got = data.get("s") if isinstance(data, dict) else (data if isinstance(data, list) else None)
        if isinstance(got, list) and len(got) == len(items):
            out = {}
            bad = []
            for (k, src), tgt in zip(items, got):
                tgt = str(tgt).strip()
                out[k] = tgt
                if not _sent_numbers_ok(src, tgt)[0] or not _keep_tokens_ok(src, tgt)[0]:
                    bad.append(k)
            if not bad:
                return {"targets": out, "cached": res.cached, "error": None}
            if attempt == 0:
                idxs = [i for i, (k, _t) in enumerate(items) if k in bad][:8]
                prompt += ("\n\n上一次输出丢了这些句子的数字/公式，请原样保留后重新输出完整 JSON。"
                           + "; ".join(f"[{i}]" for i in idxs))
                continue
            return {"targets": out, "cached": res.cached, "error": None, "numbers_missing": bad}
        if attempt == 0:
            n = len(got) if isinstance(got, list) else 0
            prompt += f"\n\n上一次返回 {n} 条，必须恰好 {len(items)} 条，请重新输出。"
            continue
        # 两次都条数不符：二分切成两半各自重试（比整块失败更稳）
        if len(items) > 6:
            mid = len(items) // 2
            left = translate_sentence_batch(settings, llm, items[:mid], target=target,
                                            source=source, terms=terms, prev=prev,
                                            nxt=items[mid][1])
            right = translate_sentence_batch(settings, llm, items[mid:], target=target,
                                             source=source, terms=terms,
                                             prev=items[mid - 1][1], nxt=nxt)
            merged = dict(left.get("targets") or {})
            merged.update(right.get("targets") or {})
            if merged:
                return {"targets": merged, "cached": False,
                        "error": None if len(merged) == len(items) else "部分句缺失"}
        return {"targets": {}, "cached": False, "error": "句数不匹配"}
    return {"targets": {}, "cached": False, "error": err or "未知"}


def _norm_key(t: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", (t or "").lower())[:32]


def migrate_targets(blocks: list[dict], sidecar_blocks: list[dict]) -> dict[str, str]:
    """块边界变化后，把旧译文按"文本前缀最长公共"迁到新块。

    返回 {block_id: 拼接后的旧译文}。实测：切分规则调整后译文覆盖率掉到 59%–69%，
    但**内容其实翻过**，只是块 id/边界变了 —— 迁移能救回大部分，避免重翻花钱。
    """
    old: list[tuple[str, str]] = []
    for b in sidecar_blocks or []:
        src = _norm_key(b.get("source") or "")
        tgt = (b.get("target") or "").strip()
        if src and tgt:
            old.append((src, tgt))
    if not old:
        return {}
    out: dict[str, str] = {}
    for b in blocks or []:
        key = _norm_key(b.get("text") or "")
        if not key:
            continue
        best, best_len = "", 0
        for src, tgt in old:
            n = 0
            for a, c in zip(src, key):
                if a != c:
                    break
                n += 1
            if n > best_len:
                best, best_len = tgt, n
        # 短文本（标题/题注）归一化后可能只有十几个字符——"≥20 前缀"永远达不到，
        # 于是 'A. Computational Model' 这类标题译文明明存在却被判成"未覆盖"
        # （实测两篇锚点各有 13 个标题被漏计，覆盖率凭空掉 8pp）。短文本要求**完全相等**。
        if best_len >= 20 or (len(key) <= 24 and best_len == len(key)):
            out[b.get("block_id") or ""] = best
    return out


def translate_page_sentences(settings: Settings, llm, doc_id: str, page: int, *,
                             target: str = "zh", source: str = "en",
                             only: list[int] | None = None,
                             terms_wait: bool = True, make_llm=None) -> dict:
    """整页句级翻译：返回每块的句子对照 + 块级聚合译文（阅读器 v2 主路径）。

    与 translate_page 的差别：翻译单元是**句子**，因此译文与原文逐句可对齐；
    块级译文由句子拼接得到，兼容旧前端与导出。

    v1.47.0（B3-01）：术语上下文与首现解释与块级路径**同源**（`_terms_context` +
    `docterms.explain_note`），payload 落 `explain_ver`/`terms_sig`/`terms_pending`
    （与 `translate_page` 同名字段同义）。`terms_wait`/`make_llm` 语义也与块级一致：
    默认 `terms_wait=True`（导入/CLI 等"整篇翻"的场景同步等术语表，质量优先）。

    v1.47.0（B3-05 / MC05-H3）：页级前置门 + 逐块兜底与块级路径**同一套判据**
    （`doc_lang`/`zh_skip_block`）——中文文献导入/CLI 整篇翻译不再发 `zh>zh` 调用。
    """
    from concurrent.futures import ThreadPoolExecutor

    pb = layout_mod.page_blocks(settings, doc_id, page)
    blocks = pb["blocks"]
    if not blocks:
        return {"doc_id": doc_id, "page": page, "target": target, "source": source,
                "columns": pb.get("columns"), "blocks": [],
                "stats": {"blocks": 0, "translated": 0, "cached": 0, "failed": 0,
                          "sentences": 0, "sentences_translated": 0,
                          "skipped": 0, "skipped_zh": 0},
                "explain_ver": 0, "terms_sig": "", "terms_pending": False}
    # v1.47.0（B3-05）：页级前置门（在 `_terms_context` 之前：中文页连术语表都不建）
    _dl = doc_lang(settings, doc_id, known={page: blocks})
    if _dl and _dl == str(target):
        return _zh_sentence_payload(doc_id, page, blocks, pb, target=target, source=_dl)
    # v1.47.0（B3-01 / MC05-H1+H4）：句级路径**接上文档术语表 + 首现解释**。
    # 旧实现只读 `glossary(settings, domain)`（领域表），于是"导入即翻译 / reading translate CLI"
    # 这条整篇翻译主路径：没有文档级术语、没有首现解释、侧车也没有 `terms_sig`/`explain_ver`
    # —— 同一篇"导入时翻的"和"阅读器里重译的"术语与解释必然不一致，且导入翻过的整篇
    # 永远不会再有解释（真库 65% 老侧车无 `terms_sig` 的持续来源）。
    # 现在与块级路径共用**同一个** `_terms_context`（术语 = 领域表 ∪ 文档表）和**同一个**
    # `docterms.explain_note`（解释指令唯一来源），落盘字段与块级同名同义。
    terms, _explain_first, _terms_sig, _terms_pending = _terms_context(
        settings, llm, doc_id, target=target, terms_wait=terms_wait, make_llm=make_llm)
    _note_fn = None
    try:                       # 单一来源：与 `translate_page` / `retranslate_block` 同一条解释文案
        from labs_reading import docterms as _dtn_s
        _note_fn = _dtn_s.explain_note
    except Exception:                                            # noqa: BLE001
        _note_fn = None
    overrides = load_overrides(settings, doc_id, page)
    concurrency = int(settings.translate.get("concurrency", 4) or 4)
    results: list[dict] = [{} for _ in blocks]
    by_block: dict[int, dict[int, str]] = {}       # block_idx -> {sent_idx: target}
    todo = list(range(len(blocks))) if not only else [i for i in only if 0 <= i < len(blocks)]

    def _terms_for_block(i: int) -> tuple[dict, list]:
        """该块要用的术语上下文 + 首现解释条目（与块级 `_translate_one_block` 同源）。

        · 术语 = `_terms_context` 给出的领域表 ∪ 文档表；
        · 首现解释 = `_explain_first[f"{page}:{block_id}"]`，指令文本经 `docterms.explain_note`
          生成（**单一来源**：句级/块级/单块重译说法完全一致）；
        · `text_broken` 的"原文缺空格"提示也在这里注入（旧实现只在 `work()` 里加，
          进批量调用的块会静默丢掉这条提示）。
        """
        b = blocks[i]
        exp = list((_explain_first or {}).get(f"{page}:{b.get('block_id')}") or [])
        tt: dict = terms
        if b.get("text_broken"):
            tt = dict(terms)
            tt["__reviewer_note__"] = ("原文可能缺空格（PDF 字符间距丢失、单词粘连），"
                                       "请按语义断词理解后再翻译，不要逐字硬译。")
        if exp and callable(_note_fn):
            _instr = _note_fn(settings, doc_id, page, str(b.get("block_id") or ""))
            if _instr:
                if tt is terms:
                    tt = dict(terms)
                tt["__reviewer_note__"] = ((tt.get("__reviewer_note__") or "")
                                           + " " + _instr).strip()
        return tt, exp

    def block_payload(i: int, b: dict, sents: list[dict], targets: list[str],
                      *, cached: bool, error: str | None, source_kind: str,
                      explain: list | None = None) -> dict:
        # 机构行：读路径兜底把地名/国名中文化（人名保留）。
        # 放在这里而不是写盘时：批量写盘有多条分支，读路径是唯一的出口。
        if b.get("role") == "affiliation":
            targets = [localize_affiliation(t) for t in targets]
        pairs = []
        for s, t in zip(sents, targets):
            pairs.append({"i": s["i"], "source": s["text"], "target": t,
                          "from": s["from"], "to": s["to"],
                          "line_from": s["line_from"], "line_to": s["line_to"],
                          "rects": s["rects"]})
        out = {
            "block_id": b.get("block_id"), "role": b.get("role"),
            "col": b.get("col"), "order": b.get("order"),
            "line_from": b.get("line_from"), "line_to": b.get("line_to"),
            "char_start": b.get("char_start"), "char_end": b.get("char_end"),
            "rect": b.get("rect"), "size": b.get("size"),
            "source": b.get("text", ""),
            "target": "\n".join(targets).strip(),
            "sentences": pairs,
            "cached": cached, "error": error, "source_kind": source_kind,
        }
        if explain:
            # 审计用：本块**被指令**做首现解释的术语（与块级 `_translate_one_block` 同字段同义）
            out["explain"] = [{"term": t, "zh": zh} for t, zh, _n in explain]
        return out

    def _zh_sentence_block(i: int, b: dict) -> dict:
        """v1.47.0（B3-05）：中文块的句级载荷——不调模型，块/句 `target` **逐字节等于原文**。

        与块级 `_translate_one_block` 的 `skip_reason="zh"` 同口径；`source_kind="zh"` 让
        `repair_page`（只修"空译/截断/漏数字"）不会把它当作待修文本再送模型。
        """
        sents = b.get("sentences") or []
        e = block_payload(i, b, sents, [s["text"] for s in sents],
                          cached=True, error=None, source_kind="zh")
        e["target"] = b.get("text") or ""
        e["skipped"] = True
        e["skip_reason"] = "zh"
        return e

    _scope_s = scope_skip_map(settings, blocks)

    def work(i: int) -> None:
        b = blocks[i]
        txt = (b.get("text") or "").strip()
        sents = b.get("sentences") or []
        if not txt:
            results[i] = block_payload(i, b, [], [], cached=True, error=None, source_kind="empty")
            return
        # v1.19.0（R18-⑥）：翻译范围（参考文献/附录）——句级主路径同样生效
        if i in _scope_s:
            results[i] = block_payload(i, b, sents, ["" for _ in sents], cached=True,
                                       error=None, source_kind="asis")
            results[i]["skip_reason"] = _scope_s[i]
            results[i]["target"] = ""
            return
        # 代码/表格：不是句子，翻出来是假文本 → 原样返回（阅读器按等宽块展示）
        # v1.27.0：**junk 块不翻**（junk = 图内刻度/公式碎片/表号/被撤下的假块）。
        # 翻出来就是 "表 I" / "9.732" 这种假译文：实测 V12 探针把 `TABLE I` 的译文渲染出来、
        # y 偏移 44 px 判红；T5 也把 junk 当成"该有译文的块"。阅读器本来就不显示 junk。
        if b.get("_hidden_inside_figure") or b.get("fig") or str(b.get("role") or "") == "figure":
            results[i] = block_payload(i, b, sents, ["" for _ in sents], cached=True,
                                       error=None, source_kind="asis")
            results[i]["skipped"] = True
            results[i]["skip_reason"] = "figure_text"
            results[i]["target"] = ""
            return                        # work() 内单块处理：跳过
        if b.get("junk") or str(b.get("role") or "") == "junk":
            results[i] = {"block_id": b.get("block_id"), "line_from": b.get("line_from"),
                          "line_to": b.get("line_to"), "char_start": b.get("char_start"),
                          "char_end": b.get("char_end"), "rect": b.get("rect"),
                          "role": b.get("role"), "source": b.get("text") or "", "target": "",
                          "cached": True, "skipped": True, "skip_reason": "junk", "error": None}
            return
        if b.get("role") in ("code", "table", "formula"):
            results[i] = block_payload(
                i, b, sents, [s["text"] for s in sents], cached=True, error=None,
                source_kind="asis")
            results[i]["skip_reason"] = {"code": "code", "table": "table", "formula": "formula"}[str(b.get("role"))]
            return
        # 版面层已判定的"要翻译"角色 → 必须翻译，不再让文本启发式否决：
        # 机构行（人名/邮箱另行处理）、图表题注（全大写+数字常被误判成公式）、小标题。
        force_translate = b.get("role") in ("affiliation", "caption", "heading")
        if (not force_translate) and (is_author_or_meta(txt) or is_garbled(txt) or is_formula(txt)):
            kind = ("meta" if is_author_or_meta(txt)
                    else ("garbled" if is_garbled(txt) else "formula"))
            results[i] = block_payload(
                i, b, sents, [s["text"] for s in sents], cached=True, error=None,
                source_kind=kind)
            results[i]["skip_reason"] = kind
            return
        if len(txt) < 2 or not re.search(r"[A-Za-z\u4e00-\u9fff]", txt):
            results[i] = block_payload(i, b, sents, [s["text"] for s in sents],
                                       cached=True, error=None, source_kind="asis")
            return
        # v1.47.0（B3-05 / MC05-H3）：**块级兜底**——目标中文而这块本来就是中文 ⇒ 不调模型，
        # `target` 逐字节等于原文、`skip_reason="zh"`。含连续英文词/公式/代码的块不在此列
        # （`zh_skip_block` 已排除），中英混排照旧翻英文部分（红线：不改混排翻译质量）。
        if str(target) == "zh" and zh_skip_block(txt):
            results[i] = _zh_sentence_block(i, b)
            return
        # 人工修订优先
        ov = overrides.get(b.get("block_id") or "")
        if ov and isinstance(ov.get("targets"), list) and len(ov["targets"]) == len(sents):
            results[i] = block_payload(i, b, sents, [str(x) for x in ov["targets"]],
                                       cached=True, error=None, source_kind="override")
            results[i]["override"] = True
            return

        # T6（v1.13.0）：文本层缺空格（字符位置重叠）的块，给模型一句显式提示——
        # 否则它会把 "WereviewrecentAItechniques…" 当生词硬译，产出质量崩。
        # ⚠️ v1.19.0 修：这里原来是 `terms = dict(terms)`——在 `work()` 内部**赋值**会把
        # `terms` 变成局部变量，于是任何没进这个 if 的块在使用 `terms` 时抛
        # `UnboundLocalError`（句级翻译整条路径不可用）。现在改用独立局部名 `terms_use`。
        # v1.47.0（B3-01）：`terms_use` 现在由 `_terms_for_block` 统一给出——它在缺空格提示之外
        # **还注入首现解释指令**（`docterms.explain_note`，与块级路径同一来源）。
        terms_use, _exp_use = _terms_for_block(i)
        prev_tail = (blocks[i - 1].get("text") or "")[-300:] if i > 0 else ""
        next_head = (blocks[i + 1].get("text") or "")[:300] if i + 1 < len(blocks) else ""
        if sents:
            r = translate_sentences(settings, llm, [s["text"] for s in sents],
                                    target=target, source=source, terms=terms_use,
                                    prev=prev_tail, nxt=next_head)
            if r.get("targets"):
                results[i] = block_payload(i, b, sents, r["targets"],
                                           cached=bool(r.get("cached")),
                                           error=None, source_kind="sentence",
                                           explain=_exp_use)
                return
            # 句级失败 → 块级兜底（仍给出句级近似对齐：按字数比例分配）
            bt = translate_text(settings, llm, txt, target=target, source=source,
                                terms=terms_use)
            if bt.get("text"):
                approx = _distribute(bt["text"], [len(s["text"]) for s in sents])
                results[i] = block_payload(i, b, sents, approx,
                                           cached=bool(bt.get("cached")),
                                           error=r.get("error"), source_kind="block_fallback",
                                           explain=_exp_use)
                return
            results[i] = block_payload(i, b, sents, [], cached=False,
                                       error=bt.get("error") or r.get("error"),
                                       source_kind="failed", explain=_exp_use)
            return
        # 没有句子（极少见）→ 块级
        bt = translate_text(settings, llm, txt, target=target, source=source,
                            terms=terms_use)
        results[i] = block_payload(i, b, [], [bt.get("text", "")] if bt.get("text") else [],
                                   cached=bool(bt.get("cached")), error=bt.get("error"),
                                   source_kind="block", explain=_exp_use)

    # 先把"可批量"的块挑出来（跳过 meta/公式/乱码/人工修订），整页合并成少量大调用
    batchable: list[tuple[int, int, str, str]] = []   # (block_idx, sent_idx, key, text)
    for i in todo:
        b = blocks[i]
        txt = (b.get("text") or "").strip()
        sents = b.get("sentences") or []
        if not txt or not sents:
            continue
        # 代码/表格：不是句子，翻出来是假文本 → 原样返回（阅读器按等宽块展示）
        # v1.27.0：**junk 块不翻**（junk = 图内刻度/公式碎片/表号/被撤下的假块）。
        # 翻出来就是 "表 I" / "9.732" 这种假译文：实测 V12 探针把 `TABLE I` 的译文渲染出来、
        # y 偏移 44 px 判红；T5 也把 junk 当成"该有译文的块"。阅读器本来就不显示 junk。
        if b.get("_hidden_inside_figure") or b.get("fig") or str(b.get("role") or "") == "figure":
            results[i] = block_payload(i, b, sents, ["" for _ in sents], cached=True,
                                       error=None, source_kind="asis")
            results[i]["skipped"] = True
            results[i]["skip_reason"] = "figure_text"
            results[i]["target"] = ""
            continue                      # 批量循环内跳过：必须 continue（return 会整页返回 None）
        if b.get("_formula_skip"):
            results[i] = block_payload(i, b, sents, ["" for _ in sents], cached=True,
                                       error=None, source_kind="asis")
            results[i]["skipped"] = True
            results[i]["skip_reason"] = "formula"
            results[i]["target"] = ""
            continue
        if b.get("junk") or str(b.get("role") or "") == "junk":
            results[i] = {"block_id": b.get("block_id"), "line_from": b.get("line_from"),
                          "line_to": b.get("line_to"), "char_start": b.get("char_start"),
                          "char_end": b.get("char_end"), "rect": b.get("rect"),
                          "role": b.get("role"), "source": b.get("text") or "", "target": "",
                          "cached": True, "skipped": True, "skip_reason": "junk", "error": None}
            # v1.39.0（第三十九轮 B1 热修）：这里原来是 `return` —— 但它在
            # `for i in todo:` 的**循环体内**，`return` 会把整个 `translate_page_sentences`
            # 提前结束并返回 `None`。后果链（已复现）：junk 块在真实论文页里极常见
            # （抽 3 篇 3 中：6/18、1/11、1/8），于是"导入即翻译 / reading translate CLI /
            # 批处理脚本"这条链路，只要遇到第一个 junk 块就整页返回 None →
            # `write_sidecar(payload=None)` → `_strip_skipped_targets(None)` 抛 AttributeError
            # → 被导入侧的 `except Exception` 吞掉只打印"翻译中断"，而 `pages_translated` 仍 +1，
            # 用户看到"导入成功"却一个字都没翻。
            # 正确写法与本函数 `code/table` 分支一致：**for 循环里的跳过必须 continue**。
            continue
        if b.get("role") in ("code", "table", "formula"):
            results[i] = block_payload(
                i, b, sents, [s["text"] for s in sents], cached=True, error=None,
                source_kind="asis")
            results[i]["skip_reason"] = {"code": "code", "table": "table", "formula": "formula"}[str(b.get("role"))]
            continue                      # 这是 for 循环里的跳过，不能 return（会中断整页）
        # 版面层已判定的"要翻译"角色 → 必须翻译，不再让文本启发式否决：
        # 机构行（人名/邮箱另行处理）、图表题注（全大写+数字常被误判成公式）、小标题。
        force_translate = b.get("role") in ("affiliation", "caption", "heading")
        if (not force_translate) and (is_author_or_meta(txt) or is_garbled(txt) or is_formula(txt)):
            continue
        if overrides.get(b.get("block_id") or ""):
            continue
        # v1.47.0（B3-05 / MC05-H3）：中文块**不进批量**（0 调用）；与 `work()` 同一条判据，
        # 保证"批量路径"和"逐块路径"对同一页给出同样的中文跳过集合。
        if str(target) == "zh" and zh_skip_block(txt):
            results[i] = _zh_sentence_block(i, b)
            continue
        # v1.47.0（B3-01）：**带"块级补充说明"的块不进批量**。
        # 批量调用把多块句子合成**一次**提示，而 `__reviewer_note__` 是**针对某一个块**的指令
        # （首现解释 / 缺空格提示）：塞进批量提示会把"这块要解释"错加到别的块的句子上，
        # 或让模型在整批里到处补括号。这类块交给 `work()`（逐块一调用，带补充说明）。
        # 代价有限：首现解释每篇只落在少数块上（0–3 块/页），相对"整页一两次批量调用"的增量很小，
        # 换来的是句级与块级**同一个解释来源、同一份解释指令**。
        _tt_b, _exp_b = _terms_for_block(i)
        if _exp_b or b.get("text_broken"):
            continue
        for s0 in sents:
            if (s0.get("text") or "").strip():
                batchable.append((i, s0["i"], f"{b.get('block_id')}#{s0['i']}", s0["text"]))
    CHUNK = 16
    chunks = [batchable[start:start + CHUNK] for start in range(0, len(batchable), CHUNK)]

    def fill(items: list[tuple[int, int, str, str]], size: int) -> None:
        """补齐缺句：整片 → 4 句 → 逐句。宁可多几次调用，也不留空译文。"""
        for start in range(0, len(items), size):
            sub = items[start:start + size]
            r = translate_sentence_batch(settings, llm, [(k, t) for _i, _s, k, t in sub],
                                         target=target, source=source, terms=terms)
            got = r.get("targets") or {}
            for (i, si, key, _t) in sub:
                if key in got:
                    by_block.setdefault(i, {})[si] = got[key]
            left = [x for x in sub if x[2] not in got]
            if left and size > 1:
                fill(left, max(1, size // 4))

    def run_chunk(part: list[tuple[int, int, str, str]]) -> None:
        r = translate_sentence_batch(settings, llm, [(k, t) for _i, _s, k, t in part],
                                     target=target, source=source, terms=terms)
        got = r.get("targets") or {}
        for (i, si, key, _t) in part:
            if key in got:
                by_block.setdefault(i, {})[si] = got[key]
        left = [x for x in part if x[2] not in got]
        if left:
            fill(left, 4)
        # v1.47.0（B3-01 / MC05-H7 真 bug 修复）：旧代码
        #   `still = [x for x in part if x[2] not in (by_block.get(x[0]) or {})]`
        # 用**字符串 key**（`"b0#0"`）去查以 **int 句号**为键的 `by_block[i]` ⇒ 判据恒真 ⇒
        # 每个**批量已全部成功**的 chunk 仍会对其每个块再跑一遍 `work()`（句级/块级各一次，
        # 实测同页 43 次调用 vs 块级 9 次）。而且这一步即便真跑出结果，也会被下面
        # "把批量结果装配成载荷"同块覆盖 —— 纯浪费（块内的部分缺失句已由 `fill()` 逐级重试）。
        # 现在：批量没拿到任何句子的块由下面的 `remaining` 统一走 `work()`（同一条兜底），
        # 这里不再重复触发。

    if chunks:
        if concurrency <= 1 or len(chunks) == 1:
            for part in chunks:
                run_chunk(part)
        else:
            with ThreadPoolExecutor(max_workers=min(concurrency, len(chunks))) as ex:
                list(ex.map(run_chunk, chunks))

    # 逐块调用：只处理"批量没覆盖"的块（meta/公式/人工修订/批量失败）
    remaining = [i for i in todo if not by_block.get(i)]
    if remaining:
        if concurrency <= 1:
            for i in remaining:
                work(i)
        else:
            with ThreadPoolExecutor(max_workers=min(concurrency, max(1, len(remaining)))) as ex:
                list(ex.map(work, remaining))

    # 把批量结果装配成与 work() 相同结构的载荷
    for i, sent_map in by_block.items():
        b = blocks[i]
        sents = b.get("sentences") or []
        targets = [sent_map.get(s0["i"], "") for s0 in sents]
        if any(targets):
            results[i] = block_payload(i, b, sents, targets, cached=False, error=None,
                                       source_kind="sentence")
    results = [r for r in results if r]

    sent_total = sum(len(r.get("sentences") or []) for r in results)
    sent_ok = sum(1 for r in results for s in (r.get("sentences") or []) if s.get("target"))
    # v1.47.0（B3-05）：中文跳过块不记入 `translated`（`target`=原文），单独计 `skipped_zh`
    _zh_n = sum(1 for r in results if r.get("skip_reason") == "zh")
    return {
        "doc_id": doc_id, "page": page, "target": target, "source": source,
        "columns": pb.get("columns"), "width": pb.get("width"), "height": pb.get("height"),
        "lv": pb.get("lv"),
        "blocks": results,
        "stats": {"blocks": len(blocks),
                  "translated": sum(1 for r in results
                                    if r.get("target") and r.get("skip_reason") != "zh"),
                  "cached": sum(1 for r in results if r.get("cached")),
                  "failed": sum(1 for r in results if r.get("error")),
                  "override": sum(1 for r in results if r.get("override")),
                  "skipped": sum(1 for r in results if r.get("skipped")),
                  "skipped_zh": _zh_n,
                  "sentences": sent_total, "sentences_translated": sent_ok},
        # v1.47.0（B3-01）：与 `translate_page`/`translate_blocks` **同名字段同义**
        # （侧车落盘后 `docterms.doc_report` 才能审计"这页按哪版术语表翻的、有没有过首现解释"）。
        "explain_ver": 1 if _explain_first else 0,
        "terms_sig": _terms_sig,
        "terms_pending": bool(_terms_pending),
    }


def _distribute(text: str, weights: list[int]) -> list[str]:
    """把整块译文按源句字数比例切给各句（句级失败时的近似对齐）。"""
    text = (text or "").strip()
    if not weights:
        return [text] if text else []
    total = sum(weights) or 1
    out: list[str] = []
    pos = 0
    for i, w in enumerate(weights):
        if i == len(weights) - 1:
            out.append(text[pos:].strip())
            break
        take = max(1, round(len(text) * w / total))
        end = min(len(text), pos + take)
        # 尽量落在标点上
        for j in range(end, min(len(text), end + 12)):
            if text[j] in "，。；！？,.!?;":
                end = j + 1
                break
        out.append(text[pos:end].strip())
        pos = end
    return out


def repair_page(settings: Settings, llm, doc_id: str, page: int, *, target: str = "zh",
                source: str = "en") -> dict:
    """定点修复：只重译有缺陷的句子（空译 / 明显截断 / 数字或公式丢失）。

    为什么不做整页重译：整页要 20–30 s 且要重付费用；一页缺陷通常 <10 句，
    定点修复既快又不会把已经正确的译文改坏（其余句子保持原样）。
    """
    p = sidecar_path(settings, doc_id, page)
    if not p.is_file():
        return {"ok": False, "error": "该页还没有译文"}
    if _writes.readonly_active():        # P1-6：只读区间不写用户译文（连 LLM 都不必调）
        return {"ok": True, "page": page, "flagged": 0, "fixed": 0,
                "skipped": "readonly"}
    data = json.loads(p.read_text(encoding="utf-8"))
    domain, _ = F.split_doc_id(doc_id)
    terms = glossary(settings, domain)
    flagged: list[tuple[str, str, str]] = []      # (key, source, reason)
    for b in (data.get("blocks") or []):
        for s in (b.get("sentences") or []):
            src = (s.get("source") or "")
            tgt = (s.get("target") or "").strip()
            if not src.strip():
                continue
            if b.get("source_kind") in ("meta", "formula", "garbled") or s.get("skip_reason"):
                continue
            reason = ""
            if not tgt:
                reason = "空译"
            elif len(tgt) < max(6, 0.22 * len(src)):
                reason = "译文明显过短（可能被截断）"
            elif [n for n in _NUM_RE.findall(src) if n not in tgt]:
                reason = "漏掉原文中的数字"
            elif [t for t in _KEEP_RE.findall(src) if t not in tgt]:
                reason = "漏掉原文中的公式/引用号"
            if reason:
                flagged.append((f"{b.get('block_id')}#{s.get('i')}", src, reason))
    if not flagged:
        return {"ok": True, "page": page, "flagged": 0, "fixed": 0}

    fixed = 0
    numbered = "\n".join(f"[{i}] {src}" for i, (_k, src, _r) in enumerate(flagged))
    hints = "；".join(f"[{i}] {r}" for i, (_k, _s, r) in enumerate(flagged))
    prompt = prompts.get("TRANSLATE_SENT").format(
        target_lang=_lang_name(settings, target), count=len(flagged),
        glossary=glossary_for("\n".join(x[1] for x in flagged), terms),
        sentences=numbered, prev="（无）", next="（无）")
    prompt += ("\n\n注意：下面这些句子上一次翻译有问题，这次必须**完整译出、不得截断**，"
               f"并原样保留数字/公式/引用号：{hints}")
    try:
        d, _res = llm.chat_json("translate", [{"role": "user", "content": prompt}],
                                prompt_version=f"{prompts.version_of('TRANSLATE_SENT')}|repair",
                                max_tokens=3000,
                                cache_meta={"doc_lang": f"{source}>{target}", "kind": "repair"})
        got = d.get("s") if isinstance(d, dict) else None
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "flagged": len(flagged)}
    if isinstance(got, list) and len(got) == len(flagged):
        newmap = {flagged[i][0]: str(got[i]).strip() for i in range(len(flagged))}
        for b in (data.get("blocks") or []):
            for s in (b.get("sentences") or []):
                key = f"{b.get('block_id')}#{s.get('i')}"
                if key in newmap and newmap[key]:
                    s["target"] = newmap[key]
                    fixed += 1
            # 同步块级聚合译文
            tgt = [x.get("target") or "" for x in (b.get("sentences") or [])]
            if any(tgt):
                b["target"] = "\n".join(t for t in tgt if t)
        data["stats"] = {**(data.get("stats") or {}),
                         "sentences_translated": sum(1 for b in (data.get("blocks") or [])
                                                     for s in (b.get("sentences") or [])
                                                     if (s.get("target") or "").strip())}
        data["repaired_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        F.atomic_write_json(p, data, indent=1, newline=False)
    return {"ok": True, "page": page, "flagged": len(flagged), "fixed": fixed}


def retranslate_block(settings: Settings, llm, doc_id: str, page: int, block_index: int, *,
                      target: str = "zh", source: str = "en",
                      feedback: str = "", force: bool = False) -> dict:
    """重译单块（可带用户意见），结果写入 sidecar，永久生效。"""
    pb = layout_mod.page_blocks(settings, doc_id, page)
    blocks = pb["blocks"]
    if not (0 <= block_index < len(blocks)):
        return {"error": f"块下标越界：{block_index}"}
    b = blocks[block_index]
    sents = b.get("sentences") or []
    domain, _ = F.split_doc_id(doc_id)
    # v1.33.0（第 32 轮·D）：单块重译**也要**用文档级术语表 + 首现解释，
    # 否则"重算一块"会把同一个术语译成另一种写法（用户抱怨的正是这种不一致）。
    terms = glossary(settings, domain, doc_id)
    try:
        from labs_reading import docterms as _dt_rb
        _note_rb = _dt_rb.explain_note(settings, doc_id, page, str(b.get("block_id") or ""))
        if _note_rb:
            terms = dict(terms)
            terms["__reviewer_note__"] = (str(terms.get("__reviewer_note__") or "") + " "
                                          + _note_rb).strip()
    except Exception:
        pass
    texts = [s["text"] for s in sents]
    if not texts:
        return {"error": "该块没有可翻译的句子"}
    prev = (blocks[block_index - 1].get("text") or "")[-300:] if block_index > 0 else ""
    nxt = (blocks[block_index + 1].get("text") or "")[:300] if block_index + 1 < len(blocks) else ""
    if feedback:
        terms = dict(terms)
        terms["__reviewer_note__"] = feedback        # 提示词术语区会带上用户意见
    # v1.26.0（S4 尾）：**强制翻译**。用户手动点"强制翻译"时，等于他判定这段是正文，
    # 需要模型忽略任何"这像代码/公式"的观感，按正文语义翻译（旧实现没有这个开关，
    # 用户手输"强制翻译"后仍拿到"句数不匹配"然后一句译文都没有）。
    if force:
        terms = dict(terms)
        terms["__reviewer_note__"] = (str(terms.get("__reviewer_note__") or "") +
                                      " 【用户判定：这段是正文，请按正文语义完整翻译；"
                                      "不要因为是代码/公式样式就跳过或改写结构。】").strip()
    r = translate_sentences(settings, llm, texts, target=target, source=source,
                            terms=terms, prev=prev, nxt=nxt)
    if not r.get("targets"):
        return {"error": r.get("error") or "重译失败"}
    p = save_override(settings, doc_id, page, b.get("block_id") or f"b{block_index}",
                      r["targets"], feedback=feedback)
    # v1.26.0：把"部分救回"的事实一起回给前端（缺的句子可点此补齐），
    # 而不是像旧实现那样把已经翻出来的句子也一起丢掉。
    return {"ok": True, "block_id": b.get("block_id"), "targets": r["targets"],
            "cached": r.get("cached"), "sidecar": str(p),
            "partial": bool(r.get("partial")), "missing": r.get("missing") or [],
            "translated": len(r["targets"]), "total": len(texts)}


class TranslateStringsPartial(RuntimeError):
    """批量短串翻译**部分失败**（第四十四轮 B3）。

    携带已经翻好的结果，便于调用方：①仍然落盘已完成部分；②把剩余条目标成
    `untranslated`，让 UI 显示"N 处未译（可重试）"，而不是静默显示原文。
    """

    def __init__(self, partial: list[str], *, done: int = 0, total: int = 0):
        super().__init__(f"批量短串翻译部分失败：{done}/{total}")
        self.partial = partial
        self.done = done
        self.total = total


def translate_strings(settings: Settings, llm, items: list[str], *, target: str = "zh",
                      domain: str = "", prompt_version: str = "tblhdr-v1") -> list[str]:
    """批量短串翻译（v1.10.0，A 档：只译表头列名与图表关键词）。

    为什么单开一个入口：表头是 2–6 个短词，走整块翻译会把"表格"当正文译出长句；
    这里让模型只做"术语对齐式"直译，JSON 进 JSON 出，按 prompt 版本缓存（同文本重跑基本免费）。
    """
    items = [str(x or "").strip() for x in (items or [])]
    todo = [x for x in items if x]
    if not todo:
        return items
    # 第四十四轮 B3：**分批 + 动态预算 + 失败上抛**。
    # 事故现场（用户反馈①）：48–144 条文本的 JSON 响应在固定 `max_tokens=600` 下被截断
    # ⇒ `JSONParseError`（日志 8 条）⇒ 旧实现 `except: return items` **静默返回原文**，
    # 于是"图内文字 48 处一处都没翻译"，而页 `stage` 仍写 `translated`，UI 完全看不出。
    sys_p = ("你是学术论文的图表表头翻译器。只把给出的表格列名翻译成简体中文，"
             "保持术语准确、简短（通常 2–8 字），不要加解释、不要合并、不要改顺序。"
             "只输出 JSON：{\"zh\": [\"…\", …]}，数组长度必须与输入一致。")
    _BATCH = 20

    def _chunk_zh(chunk: list[str], depth: int = 0) -> list[str] | None:
        """翻一批；**长度不匹配/抛错时对半拆开重试**（第四十四轮 A5n）。

        现场（2026-11-25，恢复图内文字译文时）：个别页整批 `0/N` 全失败——模型对
        "重复条目/OCR 碎词"（`case.` 出现多次）会**合并或漏掉**，返回数组长度与输入不等，
        旧实现把整批判失败 ⇒ 那一页的所有条目都没译文（用户看到的"48 处一处没译"同源）。
        现在：先整批试 2 次；仍不匹配就**对半拆**递归（最多 4 层），单条兜底。
        """
        payload = json.dumps({"headers": chunk}, ensure_ascii=False)
        usr = f"领域：{domain or '通用'}\n{payload}"
        _mt = max(600, min(4000, 60 * len(chunk) + 200))
        for _try in range(2):
            try:
                data, _res = llm.chat_json(
                    "translate", [{"role": "system", "content": sys_p},
                                  {"role": "user", "content": usr}],
                    prompt_version=prompt_version, cache_meta={"kind": "tblhdr"},
                    max_tokens=_mt + (800 if _try else 0))
                got = (data or {}).get("zh") if isinstance(data, dict) else None
                if isinstance(got, list) and len(got) == len(chunk):
                    return [str(z).strip() for z in got]
            except Exception:
                if _try == 0:
                    time.sleep(1.0)
        if len(chunk) > 1 and depth < 4:
            mid = len(chunk) // 2
            left = _chunk_zh(chunk[:mid], depth + 1)
            right = _chunk_zh(chunk[mid:], depth + 1)
            if left is None and right is None:
                return None
            return (left or [""] * mid) + (right or [""] * (len(chunk) - mid))
        return None

    zh_all: list[str] = []
    for _i in range(0, len(todo), _BATCH):
        chunk = todo[_i:_i + _BATCH]
        zh_chunk = _chunk_zh(chunk)
        if zh_chunk is None:
            # **不再静默返回原文**：把已翻好的先返回，剩余位置留空串，由调用方记 `untranslated`
            raise TranslateStringsPartial(zh_all + [""] * (len(todo) - len(zh_all)),
                                          done=len(zh_all), total=len(todo))
        zh_all.extend(zh_chunk)
    out, k = [], 0
    for x in items:
        if not x:
            out.append("")
        else:
            out.append(str(zh_all[k]).strip())
            k += 1
    return out


# ---------------------------------------------------------------------------
# sidecar 与当前版面的**内容级对齐**（v1.16.0，R14-P1）
# ---------------------------------------------------------------------------
def _norm_src(t: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (t or "").lower())[:64]


def _dice(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    from collections import Counter
    ga = Counter(a[i:i + 2] for i in range(len(a) - 1))
    gb = Counter(b[i:i + 2] for i in range(len(b) - 1))
    inter = sum(min(v, gb.get(k, 0)) for k, v in ga.items())
    return 2.0 * inter / (len(a) + len(b) - 2)


def _similar(old: str, new: str) -> float:
    """源文相似度：**包含优先** + Dice 兜底（与前端 match.js 同口径）。

    为什么包含优先：sidecar 里存的题注常缺前缀（`EXECUTION MODES SUPPORTED BY THE …` 而版面里是
    `TABLE I EXECUTION MODES SUPPORTED BY THE …`）。只算 Dice 会掉到 0.7 以下被丢弃，
    结果是"表格题注没有中文"（W12b 实测 1/2 张缺译文）。
    """
    a, b = _norm_src(old), _norm_src(new)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    # v1.53.4：短源（"PP" 等 2 字符）不得用包含匹配拿 0.95；短源只允许相等或 ≥8 字符包含。
    if (a in b or b in a) and min(len(a), len(b)) >= 8:
        return 0.95
    return _dice(a, b)


def realign_sidecar(sidecar: dict, layout_blocks: list[dict], *, threshold: float = 0.72) -> dict:
    """把 sidecar 里的译文**按源文内容**重新贴到当前版面的块上。

    为什么必须做：sidecar 是按 `block_id`（`b0/b1/…`，位置编号）存的，而版面每次重抽
    （或 junk 判定变化）都会让编号整体挪位。实测 DDR5 `2609.36111` p3：sidecar 的 b4 才是
    Fig.1 题注的译文，当前版面的 b3 才是题注 → 旧逻辑把**上一段正文的中文**贴到图卡上，
    用户看到的就是"图与题注分家 / Fig.2 出现了两次"。

    做法：源文归一化后做 Dice 相似度匹配（贪心、一对一），阈值 0.75；
    匹配上的块用**当前** block_id 与 rect 覆盖；匹配不上的丢弃（宁可不显示，也不贴错）。
    """
    old = [b for b in (sidecar.get("blocks") or []) if isinstance(b, dict)]
    if not old or not layout_blocks:
        return sidecar
    used: set[int] = set()
    out: list[dict] = []
    for nb in layout_blocks:
        want = _norm_src(nb.get("text") or "")
        if not want:
            continue
        best_i, best_s = -1, 0.0
        for i, ob in enumerate(old):
            if i in used:
                continue
            s = _similar(ob.get("source") or "", nb.get("text") or "")
            if s > best_s:
                best_i, best_s = i, s
        if best_i < 0 or best_s < threshold:
            continue
        used.add(best_i)
        ob = old[best_i]
        item = {**ob,
                "block_id": nb.get("block_id"),
                "role": nb.get("role") or ob.get("role"),
                "rect": nb.get("rect") or ob.get("rect"),
                "source": nb.get("text") or ob.get("source"),
                "realigned_from": ob.get("block_id"),
                "realign_score": round(best_s, 3)}
        # 句级数据必须与**新块**同源：否则前端 `srcOf()` 优先取 sentences，
        # 又回到"按旧文本匹配"的老问题（实测 b3 明明有译文却显示成骨架屏）。
        sents = item.get("sentences") or []
        if sents:
            joined = " ".join(str(x.get("source") or "") for x in sents if isinstance(x, dict))
            if _similar(joined, item.get("source") or "") < 0.9:
                item.pop("sentences", None)
        out.append(item)
    new = dict(sidecar)
    new["blocks"] = out
    new["realigned"] = True
    new["realign_dropped"] = max(0, len(old) - len(out))
    return new


# 译文重对齐的进程内缓存（v1.16.0，R14-P1b）
# 为什么需要：`/doc/translation` 首跳要求毫秒级（V24 门禁 <500ms），而重对齐要跑一次
# `page_blocks`（0.5–1.4s）。用 (sidecar mtime, page_layout.lv) 做戳，变了就重算。
_REALIGN_CACHE: dict[tuple, dict] = {}
_REALIGN_MAX = 64


def realign_cached(settings: Settings, doc_id: str, page: int) -> dict:
    """带缓存的"按内容重对齐"（首跳毫秒级；版面或 sidecar 变了才重算）。"""
    import sqlite3 as _sq
    p = sidecar_path(settings, doc_id, page)
    if not p.is_file():
        return {}
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        mt = 0
    lv = 0
    try:
        from labs_core import store as _store
        conn = _store.connect(settings)
        try:
            row = conn.execute("SELECT lv FROM page_layout WHERE doc_id=? AND page=?"
                               " ORDER BY lv DESC LIMIT 1", (doc_id, int(page))).fetchone()
            lv = int((row[0] if row else 0) or 0)
        finally:
            conn.close()
    except Exception:
        lv = 0
    key = (doc_id, int(page))
    hit = _REALIGN_CACHE.get(key)
    stamp = (mt, lv)
    if hit and hit.get("stamp") == stamp:
        return hit["data"]
    side = load_overrides(settings, doc_id, page)
    if not side.get("blocks"):
        return side
    try:
        from labs_reading import layout as _lay
        pb = _lay.page_blocks(settings, doc_id, int(page), with_cont=False)
        data = realign_sidecar(side, pb.get("blocks") or [])
    except Exception:
        data = side
    if len(_REALIGN_CACHE) >= _REALIGN_MAX:
        _REALIGN_CACHE.clear()
    _REALIGN_CACHE[key] = {"stamp": stamp, "data": data}
    return data


def realign_with_blocks(settings: Settings, doc_id: str, page: int, blocks: list[dict]) -> dict:
    """把已知的版面块直接用于重对齐并写缓存（供 `/doc/layout` 顺手预热，省一次 page_blocks）。"""
    side = load_overrides(settings, doc_id, page)
    if not side.get("blocks") or not blocks:
        return side or {}
    try:
        data = realign_sidecar(side, blocks)
    except Exception:
        return side
    p = sidecar_path(settings, doc_id, page)
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        mt = 0
    lv = 0
    try:
        from labs_core import store as _store
        conn = _store.connect(settings)
        try:
            row = conn.execute("SELECT lv FROM page_layout WHERE doc_id=? AND page=?"
                               " ORDER BY lv DESC LIMIT 1", (doc_id, int(page))).fetchone()
            lv = int((row[0] if row else 0) or 0)
        finally:
            conn.close()
    except Exception:
        lv = 0
    if len(_REALIGN_CACHE) >= _REALIGN_MAX:
        _REALIGN_CACHE.clear()
    _REALIGN_CACHE[(doc_id, int(page))] = {"stamp": (mt, lv), "data": data}
    return data
