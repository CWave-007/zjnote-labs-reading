"""**每篇一个术语表**（文档级术语统一，v1.33.0 / 第三十二轮）。

## 用户的蓝图（2026-11-14）

> "希望每一篇文章都能有一个专属的贯穿上下文的术语统一表，上下文中出现的同一个术语，
>  不要出现不同的翻译结果（包括图内翻译，也可以调用该术语表）；
>  然后该术语在译文中第一次出现时，可以对该术语做一次深入浅出的解释。"

## 现有管线（为什么这件事**不需要**改翻译结构）

- `translate.glossary(settings, domain)` 读库级 `domains/glossary.md` + 领域 `domains/<d>/glossary.md`；
- `translate.glossary_for(text, terms, limit=40)` **只注入正文里真的出现过的**术语（省 token）；
- 段落翻译（`translate_page` → `translate_text`）与**图内文字翻译**（`figures` 里两处）**都已**经过它。

所以"每篇一个术语表"= 新增**文档级**表并**合并覆盖**领域表 → 段落与图内**自动同源**。

## 本模块做什么

1. `build_terms()`：读该篇标题 + 摘要 + 前两页正文（**本地文本，不额外抓取**），
   一次 LLM 调用产出 `{term: {zh, note, freq}}`（≤ `MAX_TERMS` 条）；落
   `data/glossary/<doc>__<pid>.json`（带 prompt 版本，命中即复用，**翻页/重算 0 成本**）。
2. `first_occurrence()`：**预扫描**全文块，为每个术语算出"文档内第一次出现"的
   `(page, block_id)` —— 这样"哪里加解释"是**确定性**的，与翻译顺序无关（可缓存、可复现）。
3. `explain_map()`：给 `translate_page` 用：`{block_id: [(term, zh, note), ...]}`，
   只有"首次出现"的那个块才带解释；其余块只带统一译法。
4. `verify_explanations()`：生成后核对"每个术语恰好被解释 1 次"，返回偏差清单（供度量/门禁）。

## 开关与预算

- 默认**开**（用户 2026-11-14 决策）；`settings.translate.doc_terms = false` 可关；
  关闭时 `glossary()` 的行为与 v1.32.0 **逐字相同**（门禁用 prompt 快照比对）。
- 每篇 **1 次** 调用；失败/超时 → 退回领域表，**不阻塞翻译**。
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path

from labs_core.config import Settings

MAX_TERMS = 40
PROMPT_VERSION = "docterms.v1"
_CACHE_NAME = ".termcache"          # 目录级标记（版本号写在这里，便于整体失效）


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.docterms", "_FIRST_CACHE", "首现扫描缓存"),
    ("zjnote.reading.docterms", "_ASYNC_JOBS", "术语表后台建模任务（有界：按篇，最多 256）"),
]


def _dir(settings: Settings, doc_id: str) -> Path:
    return Path(settings.data_dir) / "glossary"


def _path(settings: Settings, doc_id: str) -> Path:
    return _dir(settings, doc_id) / (doc_id.replace("/", "__") + ".json")


def enabled(settings: Settings) -> bool:
    """文档级术语表是否启用（默认开；`translate.doc_terms=false` 关闭）。"""
    cfg = settings.translate or {}
    v = cfg.get("doc_terms", True)
    # `None` 必须当成"没配"→ 默认开。实测坑：门禁里 `settings.translate["doc_terms"] = None`
    # 之后 `bool(None)` 为 False，于是同一进程里后面的门禁全跑在"关闭档"上（假红）。
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip().lower() not in {"0", "false", "no", "off"}
    return bool(v)


def load(settings: Settings, doc_id: str) -> dict:
    """读文档术语表；版本不符/读取失败返回 {}（调用方自动退回领域表）。"""
    p = _path(settings, doc_id)
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if str(d.get("prompt_version") or "") != PROMPT_VERSION:
        return {}
    if not isinstance(d.get("terms"), dict):
        return {}
    return d


def save(settings: Settings, doc_id: str, data: dict) -> Path:
    p = _path(settings, doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dict(data)
    data["prompt_version"] = PROMPT_VERSION
    data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = p.with_suffix(f".json.{__import__('os').getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    __import__("os").replace(tmp, p)
    return p


def _source_text(settings: Settings, doc_id: str, *, pages: int = 2, limit: int = 6000) -> str:
    """该篇"标题+摘要+前 N 页正文"的本地文本（只读版面缓存，不联网、不OCR）。"""
    from labs_core import files as F
    from labs_reading import layout as layout_mod

    chunks: list[str] = []
    try:
        dom, pid = F.split_doc_id(doc_id)
        meta = F.load_json(F.paper_dir(settings, dom, pid) / "meta.json", {}) or {}
        if meta.get("title"):
            chunks.append(str(meta["title"]))
        if meta.get("abstract"):
            chunks.append(str(meta["abstract"])[:1500])
    except Exception:
        pass
    for p in range(1, max(1, pages) + 1):
        try:
            pb = layout_mod.page_blocks(settings, doc_id, p)
        except Exception:
            continue
        for b in pb.get("blocks") or []:
            if str(b.get("role") or "") in ("body", "abstract", "heading", "title"):
                chunks.append(str(b.get("text") or ""))
        if sum(len(c) for c in chunks) >= limit:
            break
    return "\n".join(chunks)[:limit]


def _parse_terms(raw: str) -> dict:
    """解析模型输出（容忍 ```json 围栏与多余说明）。返回 {term: {zh, note, freq}}。"""
    raw = (raw or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except Exception:
        return {}
    items = d.get("terms") if isinstance(d, dict) else d
    out: dict[str, dict] = {}
    if isinstance(items, dict):
        items = [{"en": k, **(v if isinstance(v, dict) else {"zh": v})} for k, v in items.items()]
    if not isinstance(items, list):
        return {}
    for it in items:
        if not isinstance(it, dict):
            continue
        en = str(it.get("en") or it.get("term") or "").strip()
        zh = str(it.get("zh") or "").strip()
        if not en or not zh or len(en) > 80 or len(zh) > 40:
            continue
        note = str(it.get("note") or "").strip()[:60]
        out[en] = {"zh": zh, "note": note}
        if len(out) >= MAX_TERMS:
            break
    return out


PROMPT = """你是论文翻译的术语管理员。下面是一篇论文的标题、摘要与开头正文。

请列出 **{maxn} 个以内**必须统一译法的**领域术语/方法名/系统名/指标名**（不要列普通名词、不要列数学符号），
并为每个术语给出：
- `zh`：简洁、准确、在全文通用的中文译法（2–12 字；系统名/模型名若业界不通译，保留英文原文）；
- `note`：**第一次出现**时给读者的一句话解释（≤20 字，讲清它是什么，不要重复译名）。

只输出 JSON：{{"terms":[{{"en":"...","zh":"...","note":"..."}}]}}

【原文】
{text}
"""


def build_terms(settings: Settings, llm, doc_id: str, *, thinking: str | None = None,
                pages: int = 2, force: bool = False) -> dict:
    """建模（**每篇一次**，成功后缓存）。返回 `{terms, model, at, cached}`。

    `thinking`（v1.33.0）：可选 low/high，仅作用于**这一次术语建模调用**（不影响正文翻译的既有档位）。
    """
    if not force:
        cached = load(settings, doc_id)
        if cached:
            return {**cached, "cached": True}
    text = _source_text(settings, doc_id, pages=pages)
    if not text.strip():
        return {"terms": {}, "error": "没有可用正文（版面未就绪）", "cached": False}
    prompt = PROMPT.format(maxn=MAX_TERMS, text=text)
    kw = {}
    if thinking:
        kw["thinking"] = thinking
    try:
        res = llm.chat("translate", [{"role": "user", "content": prompt}],
                       prompt_version=f"{PROMPT_VERSION}|{MAX_TERMS}", **kw)
    except Exception as e:                                       # noqa: BLE001
        return {"terms": {}, "error": f"{type(e).__name__}: {str(e)[:120]}", "cached": False}
    terms = _parse_terms(getattr(res, "text", "") or "")
    data = {"doc_id": doc_id, "terms": terms, "model": getattr(res, "model", ""),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        save(settings, doc_id, data)
    except Exception:
        pass
    data["cached"] = False
    return data


def _variants(term: str) -> list[str]:
    """术语的可匹配写法：全称、括号前长名、括号内缩写。

    为什么需要：`Large Language Model (LLM)` 这种"全称（缩写）"术语，**正文里几乎
    从不会逐字出现**（正文写 `LLMs`/`large language models`）。实测
    `ml.training/2509.05258`：39 条术语里有 1 条因此**永远定位不到**、也就永远不加解释。
    """
    out = [term]
    m = re.match(r"^(.*?)\s*[\(（]([^)）]+)[\)）]\s*$", term)
    if m:
        stem, abbr = m.group(1).strip(), m.group(2).strip()
        if stem:
            out.append(stem)
        if abbr and len(abbr) >= 2:
            out.append(abbr)
    return [x.lower() for x in out if x]


def _skippable(b: dict) -> bool:
    """这一块**不会被翻译**吗？（解释只能落在真的会出译文的地方）

    实测反例（`ml.training/2509.05258`）：`BERT` 的首现落在**机构行**（作者列表里含
    "BERT" 的子串），`tokenization`/`package manager` 的首现落在**参考文献/元信息**块，
    于是 `explain_map` 把解释指到一块没有译文的块上 → 全文**一次都没解释**。
    这里复刻 `translate_page` 的**确定性**跳过规则（角色/meta/garbled/formula/过短），
    顺序扫描时直接跳过，解释自动落到"下一个真的会译的块"。
    """
    from labs_reading import translate as tr
    role = str(b.get("role") or "")
    if b.get("junk") or role in ("junk", "code", "table", "reference", "appendix"):
        return True
    txt = str(b.get("text") or "").strip()
    if len(txt) < 2 or not re.search(r"[A-Za-z\u4e00-\u9fff]", txt):
        return True
    must = role in ("affiliation", "caption", "heading")
    if not must and (tr.is_author_or_meta(txt) or tr.is_garbled(txt)):
        return True
    if not must and tr.is_formula(txt) and not tr.is_code_like_text(txt):
        return True
    return False


# ---------------------------------------------------------------------------
# 后台建模（P2-B / v1.46.x）：**把 build_terms 移出第一页的热路径**
# ---------------------------------------------------------------------------
#
# 现场（第四十八轮 P2-B 实测，无新增 LLM，从 before 测量的 llm_calls 复原）：
#   冷页首块翻译前要同步 `build_terms` —— 14.9 s / 18.9 s / 21.2 s（三页，占整页 28–50%）。
#   于是"进阅读器 → 第一段中文"被这 15–21 s 白等。
#
# 做法：交互路径（`/doc/translate/blocks`）改成**不阻塞**：
#   · 已有术语表 → 直接用；
#   · 没有 → `ensure_build()` 起一个 daemon 线程去建（**同篇单飞**，失败沿用 translate.py 的
#     `terms_should_build/terms_build_failed` 三次退避），本次请求立刻用**领域术语表**先翻；
#   · 建完**顺手**把 `first_occurrence` 首现扫描也算好（另一段 0.4–1.3 s 的热路径），
#     后续页 `explain_map()` 就是纯缓存。
#
# 开关：
#   · `translate.doc_terms_async`（默认 **true**）—— false ⇒ 所有路径退回旧同步建表行为；
#   · `translate.doc_terms_wait`（默认 **false**）—— true ⇒ 交互路径也同步等表（严格质量优先）。
# 只读区间（隔离/试算）**绝不派后台写**：`_writes.readonly_active()` 为真直接 skipped。

_ASYNC_JOBS: dict[str, dict] = {}
_ASYNC_LOCK = threading.Lock()


def _flag(settings: Settings, key: str, default: bool) -> bool:
    """读一个布尔开关（字符串 "0/false/no/off" 当 False；None 当没配）。"""
    cfg = settings.translate or {}
    v = cfg.get(key, default)
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in {"0", "false", "no", "off"}
    return bool(v)


def async_enabled(settings: Settings) -> bool:
    """术语表是否走**后台建模**（默认开；`translate.doc_terms_async=false` 回旧同步行为）。"""
    return _flag(settings, "doc_terms_async", True)


def wait_terms(settings: Settings) -> bool:
    """交互路径是否**同步等**术语表（默认不等；`translate.doc_terms_wait=true` 严格质量优先）。"""
    return _flag(settings, "doc_terms_wait", False)


def _prime_first_occurrence(settings: Settings, doc_id: str, terms: dict) -> None:
    """把首现扫描预热进 `_FIRST_CACHE`（失败静默：它只是加速，不是正确性前提）。"""
    if not terms:
        return
    try:
        first_occurrence(settings, doc_id, terms)
    except Exception:                                            # noqa: BLE001  r48-silent-ok: 后台建表任务状态读取失败=视为无任务（下次请求会重试，单飞表有界）
        pass


def build_status(settings: Settings, doc_id: str) -> dict:
    """术语表状态（`GET /doc/terms/status` 用；只读、毫秒级）。"""
    data = load(settings, doc_id) or {}
    terms = data.get("terms") or {}
    with _ASYNC_LOCK:
        job = dict(_ASYNC_JOBS.get(doc_id) or {})
    if terms:
        state = "ready"
    elif job.get("state") == "building":
        state = "building"
    elif job.get("state") == "failed":
        state = "failed"
    elif job.get("state") == "skipped":
        state = "skipped"
    else:
        state = "missing"
    return {
        "doc_id": doc_id, "state": state, "enabled": enabled(settings),
        "async": async_enabled(settings), "cached": bool(terms),
        "count": len(terms), "sig": sig(settings, doc_id) if terms else "",
        "error": str(job.get("error") or "")[:200],
        "age_s": (round(time.time() - float(job["t0"]), 1) if job.get("t0") else None),
    }


def _build_worker(settings: Settings, doc_id: str, make_llm, thinking, pages: int) -> None:
    """后台线程体：建模 → 预热首现扫描 → 记状态。**自己建 LLM 并关闭**。"""
    from labs_reading import translate as _tr
    llm = None
    ok, err = False, ""
    try:
        llm = make_llm() if make_llm else _real_llm(settings)
        r = build_terms(settings, llm, doc_id, thinking=thinking, pages=pages)
        terms = (r or {}).get("terms") or {}
        ok = bool(terms)
        err = str((r or {}).get("error") or "")
        if ok:
            _tr.terms_build_ok(doc_id)
            _prime_first_occurrence(settings, doc_id, terms)
        else:
            _tr.terms_build_failed(doc_id)
    except Exception as e:                                       # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:160]}"
        try:
            _tr.terms_build_failed(doc_id)
        except Exception:                                        # noqa: BLE001  r48-silent-ok: 同上：状态轮询失败按'未完成'处理，调用方有超时与回退
            pass
    finally:
        try:
            if llm is not None and hasattr(llm, "close"):
                llm.close()
        except Exception:                                        # noqa: BLE001  r48-silent-ok: 同上：任务表清理失败不影响建表结果，_ASYNC_JOBS 有界 256
            pass
        with _ASYNC_LOCK:
            job = _ASYNC_JOBS.get(doc_id)
            if job is not None:
                job.update({"state": "ready" if ok else "failed",
                            "done_at": time.time(), "error": err})


def _real_llm(settings: Settings):
    """后台线程用的真实客户端（**不能复用请求里的 llm**：请求结束就 close 了）。"""
    from labs_llm.client import LLM
    return LLM(settings)


def ensure_build(settings: Settings, doc_id: str, *, make_llm=None,
                 thinking: str | None = None, pages: int = 2,
                 allow_write: bool = True) -> dict:
    """**非阻塞**保证"这篇最终会有术语表"（幂等 + 同篇单飞）。

    返回 `{state, started, cached}`：
      · `ready`   已有表（顺手预热首现扫描）；
      · `building` 已派/正在跑；
      · `failed`  连续失败达上限（不反复烧钱）；
      · `skipped` 只读区间/不允许写；
      · `disabled` 文档级术语表开关关着。
    """
    if not enabled(settings):
        return {"state": "disabled", "started": False, "cached": False}
    if (load(settings, doc_id) or {}).get("terms"):
        # 已有表就直接 ready（**不**在这里同步预热首现扫描：那会让交互请求多等 0.4–1.3 s；
        # 预热由后台 worker 建表时顺带做，进程重启后的第一页最差多扫一次，可接受）
        return {"state": "ready", "started": False, "cached": True}
    if not allow_write or _readonly_active():
        return {"state": "skipped", "started": False,
                "reason": "只读区间不派后台建模（隔离/试算不写用户数据）"}
    from labs_reading import translate as _tr
    if not _tr.terms_should_build(doc_id):
        return {"state": "failed", "started": False, "cached": False,
                "reason": f"连续失败 {_tr.TERMS_MAX_FAILS} 次，本次不再重试"}
    with _ASYNC_LOCK:
        if len(_ASYNC_JOBS) > 256:            # 有界：只留最近 128 个已完成的（可重试，代价低）
            for _k in [k for k, v in _ASYNC_JOBS.items()
                       if v.get("state") != "building"][:128]:
                _ASYNC_JOBS.pop(_k, None)
        job = _ASYNC_JOBS.get(doc_id)
        if job and job.get("state") == "building":
            return {"state": "building", "started": False, "cached": False}
        job = {"state": "building", "t0": time.time(), "error": "", "started_by": "ensure_build"}
        _ASYNC_JOBS[doc_id] = job
        t = threading.Thread(target=_build_worker,
                             args=(settings, doc_id, make_llm, thinking, pages),
                             name=f"docterms:{doc_id}", daemon=True)
        job["thread"] = t
        t.start()
    return {"state": "building", "started": True, "cached": False}


# ---------------------------------------------------------------------------
# 顺序不变量（B3-03 / MC05-H6）：**全篇翻译入口在翻译之前同步确保术语表**
# ---------------------------------------------------------------------------
#
# 现场（MC-05 §6）：导入/CLI 的整篇翻译（`import_.translate_all_pages`）与术语建模
# 是**并发**的 —— 页线程翻到哪儿算哪儿，术语表在后台慢慢建。后果：
#   · 当次没建成表 ⇒ 每页 `terms_pending=True`，整篇是"裸翻"（没有统一译法、没有首现解释）；
#   · 之后**没有任何路径**会回头补译这些页（`doc_report` 只报 stale，无人消费）；
#   · 真库 1,614 个侧车里 1,048 个（65%）无 `terms_sig`，就是这个洞的存量。
#
# 修法（顺序不变量）：**建表 → 翻译（`terms_wait=True`）**。
#   · 正常路径（表已就绪）：本函数毫秒级返回 `built`，翻译调用数与输出**逐字节不变**；
#   · 建表失败/超时：**不阻断**翻译（降级），返回 `failed`/`pending`，页侧车照旧
#     `terms_pending=True`；随后由 `retranslate_stale()`（篇尾自动 / `translate stale --apply`）
#     在表就绪后补译。
DEFAULT_WAIT_S = 60.0          # 同步等待上限（实测建表 14.9–21.2 s，留 ≥2× 余量）


def wait_timeout(settings: Settings, override: float | None = None) -> float:
    """同步等待上限：显式参数 > `translate.doc_terms_wait_timeout` > 60 s。"""
    if override is not None:
        try:
            v = float(override)
            if v > 0:
                return v
        except (TypeError, ValueError):  # r48-silent-ok: 配置非法值回退默认（不是数据丢失）
            pass
    try:
        v = (settings.translate or {}).get("doc_terms_wait_timeout")
        if v is not None and float(v) > 0:
            return float(v)
    except (TypeError, ValueError):      # r48-silent-ok: 同上：配置非法值回退默认
        pass
    return DEFAULT_WAIT_S


def _built(settings: Settings, doc_id: str, *, cached: bool, waited_s: float = 0.0,
           via: str = "") -> dict:
    return {"state": "built", "cached": bool(cached), "waited_s": round(waited_s, 2),
            "sig": sig(settings, doc_id), "via": via, "error": ""}


def ensure_build_wait(settings: Settings, doc_id: str, *, llm=None, make_llm=None,
                      thinking: str | None = None, pages: int = 2,
                      timeout: float | None = None, allow_write: bool = True) -> dict:
    """**同步**确保"这篇有术语表"（整篇翻译入口翻译前的顺序不变量）。

    返回 `{state, cached, waited_s, sig, via, error}`，`state`：
      · `built`   已有表，或本次同步建成（`cached=True` 表示本来就有）；
      · `pending` 超时未就绪 —— 翻译继续（页侧车标 `terms_pending=True`），稍后补译；
      · `failed`  建表失败（`translate.terms_build_failed` 计数；达 3 次才彻底放弃）；
      · `skipped` 只读区间 / 不允许写；`disabled` 文档级术语表关着。

    两条实现路径（都由**同篇单飞**保证只建一次）：
      · 传了 `llm`（批量/导入这种"调用方已持有客户端"）：**就地**在子线程里建，
        超时只放弃等待、不取消任务（建好后表自然落盘，后续页/补译可用）；
      · 没传 `llm`：走 `ensure_build()` 后台任务（它自建并自关客户端），这里轮询等它。
    """
    from labs_reading import translate as _tr
    if not enabled(settings):
        return {"state": "disabled", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "", "error": ""}
    if (load(settings, doc_id) or {}).get("terms"):
        return _built(settings, doc_id, cached=True, via="existing")
    if not allow_write or _readonly_active():
        return {"state": "skipped", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "", "error": "只读区间不建表（隔离/试算不写用户数据）"}
    if not _tr.terms_should_build(doc_id):
        return {"state": "failed", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "", "error": f"连续失败 {_tr.TERMS_MAX_FAILS} 次，本次不再重试"}
    limit = wait_timeout(settings, timeout)
    t0 = time.time()

    if llm is not None:
        # 调用方持有客户端：就地建（**不**新建/不关闭调用方的 llm）
        box: dict = {}

        def _run() -> None:
            try:
                with _tr._terms_build_lock(doc_id):
                    if (load(settings, doc_id) or {}).get("terms"):
                        box["terms"] = dict(load(settings, doc_id).get("terms") or {})
                        return
                    box["r"] = build_terms(settings, llm, doc_id, thinking=thinking,
                                           pages=pages)
            except Exception as e:                               # noqa: BLE001
                box["err"] = f"{type(e).__name__}: {str(e)[:160]}"

        th = threading.Thread(target=_run, daemon=True, name=f"docterms-sync:{doc_id}")
        th.start()
        th.join(limit)
        waited = time.time() - t0
        if th.is_alive():
            return {"state": "pending", "cached": False, "waited_s": round(waited, 2),
                    "sig": "", "via": "inline",
                    "error": f"建表超时（>{limit:.1f}s），翻译先继续（晚点补译）"}
        terms = box.get("terms")
        if terms is None:
            terms = (((box.get("r") or {}).get("terms")) or {})
        if terms:
            _tr.terms_build_ok(doc_id)
            _prime_first_occurrence(settings, doc_id, terms)
            return _built(settings, doc_id, cached=False, waited_s=waited, via="inline")
        _tr.terms_build_failed(doc_id)
        err = str((box.get("r") or {}).get("error") or box.get("err") or "建表无结果")
        return {"state": "failed", "cached": False, "waited_s": round(waited, 2),
                "sig": "", "via": "inline", "error": err[:200]}

    # 没给客户端：走后台任务（同篇单飞 + 失败退避 + 自己管客户端生命周期）
    st = ensure_build(settings, doc_id, make_llm=make_llm, thinking=thinking,
                      pages=pages, allow_write=allow_write)
    state = str(st.get("state") or "")
    if state == "ready":
        return _built(settings, doc_id, cached=True, via="async")
    if state == "skipped":
        return {"state": "skipped", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "async", "error": str(st.get("reason") or "")}
    if state == "disabled":
        return {"state": "disabled", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "async", "error": ""}
    if state == "failed":
        return {"state": "failed", "cached": False, "waited_s": 0.0, "sig": "",
                "via": "async", "error": str(st.get("reason") or "")}
    # building：轮询到就绪/失败/超时
    while True:
        if (load(settings, doc_id) or {}).get("terms"):
            return _built(settings, doc_id, cached=False,
                          waited_s=time.time() - t0, via="async")
        with _ASYNC_LOCK:
            job = dict(_ASYNC_JOBS.get(doc_id) or {})
        if job.get("state") == "ready":
            return _built(settings, doc_id, cached=False,
                          waited_s=time.time() - t0, via="async")
        if job.get("state") == "failed":
            return {"state": "failed", "cached": False,
                    "waited_s": round(time.time() - t0, 2), "sig": "", "via": "async",
                    "error": str(job.get("error") or "")[:200]}
        if time.time() - t0 >= limit:
            return {"state": "pending", "cached": False,
                    "waited_s": round(time.time() - t0, 2), "sig": "", "via": "async",
                    "error": f"建表超时（>{limit:.1f}s），翻译先继续（晚点补译）"}
        time.sleep(0.05)


def _readonly_active() -> bool:
    try:
        from labs_reading import _writes
        return bool(_writes.readonly_active())
    except Exception:                                            # noqa: BLE001
        return False


_FIRST_CACHE: dict[tuple[str, int], dict] = {}


def sig(settings: Settings, doc_id: str) -> str:
    """这份文档术语表的**指纹**（写进译文侧车，用来判断"这页是按哪版术语表翻的"）。"""
    data = load(settings, doc_id) or {}
    terms = data.get("terms") or {}
    if not terms:
        return ""
    blob = json.dumps({k: (v or {}).get("zh") for k, v in terms.items()},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def first_occurrence(settings: Settings, doc_id: str, terms: dict,
                     *, max_pages: int = 60) -> dict:
    """**预扫描**：给每个术语定位"文档内第一次（**会译的**）出现"的 `(page, block_id)`。

    用版面块文本（本地、只读），与翻译顺序无关 ⇒ 解释落在哪一块是**确定性**的。
    跳过不会产生译文的块（见 `_skippable`），并支持"全称（缩写）"术语的三种写法。
    """
    # 进程内缓存：扫描全篇版面是"每篇一次"的成本，但 `explain_note()` 会在**每个块**上问一次；
    # 不缓存的话一页 20 块 = 扫 20 遍（实测 ~1.4 s/块，翻一页多花 30 s）。
    try:
        key = (doc_id, int((settings.data_dir / "glossary" /
                            (doc_id.replace("/", "__") + ".json")).stat().st_mtime_ns))
    except Exception:
        key = (doc_id, 0)
    hit = _FIRST_CACHE.get(key)
    if hit is not None:
        return hit
    from labs_reading import layout as layout_mod
    # 用**词边界**匹配：缩写 `BERT` 会在 `alBERT Reuther` 里被误命中（实测）
    # 复数容错 `(?:e?s)?`：实测 `downstream task` / `token` / `attention mask` 在正文里
    # 只以复数形式出现，不允许复数就会**永远定位不到**（4/39 命中过这个问题）。
    variants = {t: [re.compile(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?:e?s)?(?![A-Za-z0-9])", re.I)
                    for v in _variants(t)] for t in terms if t}
    found: dict[str, dict] = {}
    if not variants:
        return {}
    for p in range(1, max_pages + 1):
        try:
            pb = layout_mod.page_blocks(settings, doc_id, p)
        except Exception:
            break
        blocks = pb.get("blocks") or []
        if not blocks:
            break
        for b in blocks:
            text = str(b.get("text") or "")
            if not text or _skippable(b):
                continue
            for t, vs in variants.items():
                if t in found:
                    continue
                if any(v.search(text) for v in vs):
                    found[t] = {"page": p, "block_id": str(b.get("block_id") or "")}
        if len(found) >= len(variants):
            break
    if len(_FIRST_CACHE) > 64:                 # 别让长跑进程无限攒
        _FIRST_CACHE.clear()
    _FIRST_CACHE[key] = found
    return found


def explain_map(settings: Settings, doc_id: str, *, target: str = "zh") -> dict:
    """给翻译用的两张表：`{"<page>:<block_id>": [(term, zh, note)]}` 与 `{term: zh}`。

    ⚠️ 键**必须带页码**（v1.33.0 实测事故）：`block_id` 是**页内编号**（`b0`、`b1`…），
    每页都从 `b0` 开始。只按 `block_id` 索引，就会让**每一页的同号块**都收到同一条
    "首现解释"指令 —— 实测 `ml.training/2509.05258`：37/39 个术语被指令了 2–3 次
    （p1 定位的 `b0` 与 p2/p3 的 `b0` 撞车），译文里同一术语被解释了多遍。
    """
    data = load(settings, doc_id)
    terms = data.get("terms") or {}
    if not terms:
        return {"first": {}, "zh": {}}
    first = first_occurrence(settings, doc_id, terms)
    out: dict[str, list] = {}
    for t, loc in first.items():
        note = str((terms.get(t) or {}).get("note") or "")
        zh = str((terms.get(t) or {}).get("zh") or "")
        if not zh:
            continue
        out.setdefault(f"{loc['page']}:{loc['block_id']}", []).append((t, zh, note))
    return {"first": out, "zh": {t: str((v or {}).get("zh") or "") for t, v in terms.items()}}


def _instr_text(items: list, *, figure: bool = False) -> str:
    """把 `[(term, zh, note), …]` 拼成"首现解释"指令（**正文与图内共用同一措辞来源**）。

    为什么要抽（B3-07 / D9）：正文块级与图内是两条注入路径，措辞必须同源；否则同一术语
    在正文与图内会得到两种解释指令（"译名（解释）" vs "译名(解释)"之类），模型产出会漂。
    图内分支（`figure=True`）只改三条：解释长度上限（`FIG_NOTE_MAX`）、"图内第一次出现"、
    以及明确"之后的图/同图其它位置只写译名"（D9 的图内只解释 1 次）。
    """
    items = [it for it in (items or []) if it and it[0]]
    if not items:
        return ""
    if figure:
        parts = []
        for t, zh, note in items:
            n = str(note or "").strip()[:FIG_NOTE_MAX]
            parts.append(f"{t} → {zh}（{n}）" if n else f"{t} → {zh}")
        return ("图内术语首次出现：下面这些术语在**全文正文里还没有解释过**，且这是它们在"
                "**图内**第一次出现，**必须**译成“译名（简短解释）”这一形式，"
                f"解释**不超过 {FIG_NOTE_MAX} 字**（图表空间有限，要短、面向非本领域读者）；"
                "同一术语在本图其它标签里、以及后续图里再出现，只写译名，**不再加括号** —— "
                + "; ".join(parts))
    return ("术语首次出现：下面这些术语在本文是**第一次**出现，**必须**译成"
            "“译名（简短解释）”这一形式（解释要短、面向非本领域读者）；"
            "同术语之后再出现只写译名，不再加括号 —— " + "; ".join(
                f"{t} → {zh}（{note}）" if note else f"{t} → {zh}" for t, zh, note in items))


def explain_note(settings: Settings, doc_id: str, page: int, block_id: str) -> str:
    """该块要加的"首现解释"指令（没有就返回空串）。

    **单一来源**：整页翻译（`translate_page`）与单块重译（`retranslate_block`）都调它，
    否则"重算/重译一块"会把首现解释弄丢，或者给出与整页翻译不一致的译名。

    指令文案（与 `TRANSLATE`/`TRANSLATE_SENT` 的约定同口径）：首现译成
    **「译名（简短解释）」**，其后只写译名、不再加括号；措辞本身收敛在 `_instr_text()` 里
    （图内分支 `figure_explain_plan()` 共用同一份，D9-b 只改长度/首现口径，不改正文键）。
    """
    try:
        if not enabled(settings):
            return ""
        first = explain_map(settings, doc_id)["first"].get(f"{page}:{block_id}") or []
    except Exception:
        return ""
    return _instr_text(first)


# ---------------------------------------------------------------------------
# 自动补译（B3-03 / MC05-H5）：**stale 页检测 + 重译**
# ---------------------------------------------------------------------------
#
# 现场（MC-05 §10 E6）：术语表重建/换版后，旧页仍显示旧译文与旧（或无）解释；
# `translate.stale_pages()` 只判"可见块缺非空译文"，**看不到 `terms_sig` 变旧**
# ⇒ 唯一入口看不见它，用户只能手工整页重译；`doc_report` 能判 stale 但没人消费。
#
# 本段补上第二判据与"谁来补"：
#   · `stale_pages(settings, doc_id)`：毫秒级、**不读版面**（只读侧车 + 术语表指纹）；
#   · `stale_docs(settings)`：全库"应补译未补"清单（真库只读存量统计用）；
#   · `retranslate_stale(settings, llm, doc_id)`：把 stale 页按当前术语表重译
#     （预算内、可撤销、失败逐页可见、审计可落盘）。
STALE_MAX_ATTEMPTS = 2        # 单页最多自动补译 2 次；仍失败则不再重复烧钱（转"需人工"）
_STALE_REASONS = ("terms_pending", "terms_sig", "explain_ver_missing", "explain_ver_zero")


def _sidecar_iter(settings: Settings, doc_id: str):
    """按页序产出 `(page, data)`（只读；坏文件跳过，不静默当"无译文"）。"""
    root = Path(settings.data_dir) / "translations" / doc_id.replace("/", "__")
    if not root.is_dir():
        return
    for f in sorted(root.glob("p*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                            # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        try:
            page = int(str(d.get("page") or f.name.lstrip("p").split(".")[0]))
        except (TypeError, ValueError):              # r48-silent-ok: 文件名/字段都坏 => 不判这页（不是数据丢失）
            continue
        if page <= 0:
            continue
        yield page, d


def _stale_reasons_of(d: dict, cur_sig: str) -> list[str]:
    """一页侧车的 stale 理由（空列表 = 这页没问题）。判据见 `stale_pages` docstring。"""
    if str(d.get("lang_skip") or "") == "zh":
        return []          # 中文原文页：不翻译，也就没有"解释"可补（B3-05 页级短路）
    out: list[str] = []
    if d.get("terms_pending"):
        out.append("terms_pending")
    if str(d.get("terms_sig") or "") != cur_sig:
        out.append("terms_sig")
    if "explain_ver" not in d:
        out.append("explain_ver_missing")
    elif not d.get("explain_ver"):
        # 表就绪、sig 相同，却一页解释都没有：要么模型/管线漏了，要么这页确实不该有解释。
        # 后者无法从侧车本身区分 ⇒ 给 `STALE_MAX_ATTEMPTS` 次机会，之后不再列入
        # （否则"永远补不上的页"会被无限重译；`stale_exhausted_pages` 里仍可见）。
        if int(d.get("retranslate_attempts") or 0) < STALE_MAX_ATTEMPTS:
            out.append("explain_ver_zero")
    return out


def stale_pages(settings: Settings, doc_id: str, *, limit: int = 0) -> list[dict]:
    """**应补译**的页（B3-03 第二判据；毫秒级、只读、不读版面）。

    一页命中任一即列入（`reasons` 给出全部命中项）：
      ① `terms_pending=True` —— 翻的时候术语表没就绪（本轮的顺序不变量就是为了消灭它）；
      ② `terms_sig != 当前术语表 sig` —— 按旧版表翻的（首次建表/换表/重建都会命中）；
      ③ `explain_ver` **字段缺失** —— v1.33 之前的老侧车，永远补不上首现解释（真库主力）；
      ④ `explain_ver=0` 且表就绪 —— 应该有解释却没有；同一页最多自动补
         `STALE_MAX_ATTEMPTS` 次，仍为 0 就不再列入（`stale_exhausted_pages()` 可见）。

    前提：**当前文档有术语表**（`sig != ""`）；没有表时返回 `[]`——此时该做的是"先建表"
    （顺序不变量/`translate stale --apply` 都会先建），而不是在裸翻页上反复重译。
    """
    cur = sig(settings, doc_id)
    if not cur or not enabled(settings):
        return []
    out: list[dict] = []
    for page, d in _sidecar_iter(settings, doc_id):
        reasons = _stale_reasons_of(d, cur)
        if not reasons:
            continue
        out.append({"doc_id": doc_id, "page": page, "reasons": reasons,
                    "terms_sig": str(d.get("terms_sig") or ""),
                    "explain_ver": d.get("explain_ver"),
                    "attempts": int(d.get("retranslate_attempts") or 0),
                    "file": str(Path(settings.data_dir) / "translations"
                                / doc_id.replace("/", "__") / f"p{page}.json")})
        if limit and len(out) >= int(limit):
            break
    return out


def stale_exhausted_pages(settings: Settings, doc_id: str) -> list[int]:
    """补了 `STALE_MAX_ATTEMPTS` 次仍 `explain_ver=0` 的页（**可见**，但不再自动重译）。"""
    cur = sig(settings, doc_id)
    if not cur:
        return []
    out: list[int] = []
    for page, d in _sidecar_iter(settings, doc_id):
        if str(d.get("lang_skip") or "") == "zh":
            continue
        if "explain_ver" in d and not d.get("explain_ver") \
                and int(d.get("retranslate_attempts") or 0) >= STALE_MAX_ATTEMPTS:
            out.append(page)
    return out


def stale_docs(settings: Settings, *, limit: int = 0, only_doc: str = "") -> dict:
    """全库"应补译未补"清单（**只读**，真库存量统计/`translate stale --dry-run` 用）。

    返回 `{scanned, stale_docs, stale_pages, docs:[{doc_id, stale, pages, reasons}],
    needs_build:[{doc_id, pages}]}`：
      · `docs`：有术语表、但有 stale 页的文档；
      · `needs_build`：有译文侧车、**却没有术语表**的文档（先建表才能补；这些就是
        MC05-H6 的"裸翻存量"——本轮的顺序不变量保证新导入不再制造）。
    """
    trans = Path(settings.data_dir) / "translations"
    if only_doc:
        cands = [only_doc]
    else:
        cands = sorted({str(f.parent.name).replace("__", "/")
                        for f in trans.glob("*/p*.json")})
    docs: list[dict] = []
    needs_build: list[dict] = []
    total = 0
    for did in cands:
        cur = sig(settings, did)
        if not cur:
            pages = [p for p, _d in _sidecar_iter(settings, did)]
            if pages:
                needs_build.append({"doc_id": did, "pages": pages[:200]})
            continue
        st = stale_pages(settings, did, limit=limit)
        if st:
            counts: dict[str, int] = {}
            for x in st:
                for r in x["reasons"]:
                    counts[r] = counts.get(r, 0) + 1
            docs.append({"doc_id": did, "stale": len(st),
                         "pages": [x["page"] for x in st],
                         "reasons": counts, "sig": cur})
            total += len(st)
    docs.sort(key=lambda x: (-x["stale"], x["doc_id"]))
    return {"scanned": len(cands), "stale_docs": len(docs), "stale_pages": total,
            "docs": docs, "needs_build": needs_build}


def retranslate_stale(settings: Settings, llm, doc_id: str, *, limit: int = 0,
                      target: str = "zh", should_stop=None, progress=None,
                      audit_dir: Path | str | None = None) -> dict:
    """把**应补译页**按当前术语表整页重译（B3-03 自动补译的执行体）。

    纪律：
      · **预算内**：`limit` 限页数（0=全部），调用方（整篇翻译末尾/CLI）另加撤销检查；
      · **可撤销**：`should_stop()` 为真即停，已补的页保留（结果里 `cancelled=True`）；
      · **失败可见**：逐页 `errors`、`failed` 计数；结果里 `stale_left` 是补完仍 stale 的页数；
      · **审计可落盘**：`audit_dir` 给定时**先开审计文件再动数据**（打不开 ⇒ 中止本次补译，
        一页都不写），每页一行 before/after（与 B2-03 `meta backfill` 同一纪律）；
      · 侧车只**新增**字段：`retranslate_attempts` / `stale_retried_at` / `stale_reasons`。
    """
    from labs_reading import translate as _tr

    say = progress or (lambda msg: None)
    todo = stale_pages(settings, doc_id, limit=limit)
    out = {"doc_id": doc_id, "stale": len(todo), "retranslated": 0, "failed": 0,
           "stale_left": 0, "errors": [], "cancelled": False, "audit": "", "ok": True}
    if not todo:
        return out
    audit_path: Path | None = None
    fh = None
    if audit_dir is not None:
        adir = Path(audit_dir) / "audit"
        try:
            adir.mkdir(parents=True, exist_ok=True)
            audit_path = adir / f"translate-stale-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            fh = open(audit_path, "a", encoding="utf-8")
        except Exception as e:                                   # noqa: BLE001
            out["ok"] = False
            out["error"] = (f"审计文件不可写（已中止，未改任何译文）："
                            f"{type(e).__name__}: {e}")
            return out
    try:
        for item in todo:
            if should_stop and should_stop():
                out["cancelled"] = True
                break
            page = int(item["page"])
            try:
                old = _tr.load_overrides(settings, doc_id, page) or {}
                attempts = int(old.get("retranslate_attempts") or 0)
                # 与原侧车同粒度的重译：句级侧车用句级路径，块级侧车用块级路径
                # （两条路径的 explain/sig 落盘字段同源，见 B3-01）。
                has_sents = any(isinstance(b, dict) and b.get("sentences")
                                for b in (old.get("blocks") or []))
                if has_sents:
                    res = _tr.translate_page_sentences(
                        settings, llm, doc_id, page, target=target, terms_wait=True)
                else:
                    res = _tr.translate_page(
                        settings, llm, doc_id, page, target=target, terms_wait=True)
                res["retranslate_attempts"] = attempts + 1
                res["stale_retried_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                res["stale_reasons"] = list(item["reasons"])
                _tr.write_sidecar(settings, doc_id, page, res)
                out["retranslated"] += 1
                if fh is not None:
                    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "apply",
                           "doc_id": doc_id, "page": page,
                           "reasons": list(item["reasons"]),
                           "before": {"terms_sig": item.get("terms_sig"),
                                      "explain_ver": item.get("explain_ver"),
                                      "retranslate_attempts": attempts},
                           "after": {"terms_sig": res.get("terms_sig"),
                                     "explain_ver": res.get("explain_ver"),
                                     "retranslate_attempts": attempts + 1,
                                     "terms_pending": bool(res.get("terms_pending"))}}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                say(f"补译 {doc_id} p{page}（{'+'.join(item['reasons'])}）")
            except Exception as e:                               # noqa: BLE001
                out["failed"] += 1
                msg = f"{doc_id} p{page}: {type(e).__name__}: {str(e)[:120]}"
                out["errors"].append(msg)
                say(f"补译失败 {msg}")
        out["stale_left"] = len(stale_pages(settings, doc_id))
        out["ok"] = out["failed"] == 0 and not out["cancelled"]
        out["audit"] = str(audit_path) if fh is not None else ""
    finally:
        if fh is not None:
            try:
                fh.flush()
                os = __import__("os")
                os.fsync(fh.fileno())
                fh.close()
            except Exception:                                    # noqa: BLE001  r48-silent-ok: 审计句柄关闭失败不影响已落盘的行（每行 flush 过）
                pass
    return out


def doc_report(settings: Settings, doc_id: str) -> dict:
    """整篇审计：**指令级（硬）+ 渲染级（软）**。

    为什么分两层（2026-11-14 实测教训）：只数"`译名（`"根本判不准——论文自己的括号
    （`二进制代码（202M 预训练样本）`、`前沿人工智能（AI）研究公司`）会被误判成"解释了两次"，
    而模型把解释挂在复合词上（`nixpkgs（…）包管理器`）又会被误判成"没解释"。

    所以：
    - **硬**：`explain` 字段（`translate_page` 落的）→ 每个术语在**整篇**被指令**恰好 1 次**；
    - **软**：译文里 `译名（…）` 命中的术语数（只作质量观察，不作门禁）。
    """
    data = load(settings, doc_id) or {}
    terms = data.get("terms") or {}
    first = first_occurrence(settings, doc_id, terms)
    safe = doc_id.replace("/", "__")
    root = settings.data_dir / "translations" / safe
    gpath = settings.data_dir / "glossary" / (safe + ".json")
    g_mtime = gpath.stat().st_mtime if gpath.is_file() else 0.0
    cur_sig = sig(settings, doc_id)
    stale: set[int] = set()          # 比术语表**更早**生成的译页：解释不可能有，要重算才会补
    instr: dict[str, int] = {}
    texts: list[str] = []
    pages = 0
    if root.is_dir():
        for f in sorted(root.glob("p*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            pages += 1
            try:
                _pg = int(str(d.get("page") or f.name.lstrip("p").split(".")[0]))
            except Exception:
                _pg = 0
            # 这页是不是"术语表机制之前"翻的？两个判据：
            #   ① 侧车里没有 `explain_ver`（v1.33.0 之前写的侧车没有这个字段）；
            #   ② 或侧车里的 `terms_sig` 与当前术语表不同（术语表重建过）。
            # 光看 mtime 不够：实测 p1 在术语表之后、机制之前被重算过，mtime 骗人。
            if not d.get("explain_ver") or (d.get("terms_sig") or "") != cur_sig:
                stale.add(_pg)
            for b in d.get("blocks") or []:
                texts.append(str(b.get("target") or ""))
                for e in b.get("explain") or []:
                    t = str(e.get("term") or "")
                    if t:
                        instr[t] = instr.get(t, 0) + 1
    text = "\n".join(texts)
    dup = sorted(t for t, n in instr.items() if n > 1)
    never = sorted(t for t in terms if t not in first)
    # 只把"翻译发生在术语表之后、却仍没被指令"的算**真漏**；更早的译页归 `legacy_pending`
    not_done = sorted(t for t, loc in first.items()
                      if loc["page"] <= pages and loc["page"] not in stale
                      and instr.get(t, 0) == 0)
    legacy = sorted(t for t, loc in first.items()
                    if loc["page"] <= pages and loc["page"] in stale)
    rendered = [t for t, v in terms.items()
                if (v.get("zh") or "") and f"{v['zh']}（" in text]
    # B3-03：把"应补译未补"接进审计（`qa tasks`/报告可直接列出；旧字段语义不变）
    _stale_detail: list[dict] = []
    _pending_pages: list[int] = []
    try:
        _st = stale_pages(settings, doc_id)
        _stale_detail = [{"page": x["page"], "reasons": list(x["reasons"])} for x in _st]
        _pending_pages = [x["page"] for x in _st if "terms_pending" in x["reasons"]]
    except Exception:                                            # noqa: BLE001  r48-silent-ok: 审计附加信息失败不影响老字段（主结论已算完）
        _stale_detail = []
    return {
        "doc_id": doc_id, "pages": pages, "terms": len(terms),
        "located": len(first), "located_missing": never,
        "instructed": sum(1 for t in instr if instr[t] == 1),
        "instructed_dup": dup, "instructed_not_done": not_done,
        "stale_pages": sorted(stale), "legacy_pending": legacy,
        "rendered": len(rendered),
        "ok": not dup and not not_done,
        # B3-03（只增字段）：应补译清单 + 补到上限仍失败的页 + 术语表没就绪时翻的页
        "stale_detail": _stale_detail,
        "stale_count": len(_stale_detail),
        "terms_pending_pages": _pending_pages,
        "stale_exhausted_pages": stale_exhausted_pages(settings, doc_id),
    }


def annotate_count(text: str, terms: dict) -> dict:
    """统计每个**译名**后面紧跟括号的次数（= 被"解释"了几次），按 `{zh: n}` 返回。

    两个必须处理好的真实坑（都由 2026-11-14 的实测产出反推出来）：

    1. **长译名优先**：`Processing-in-memory` 译「存内计算」，`Processing-using-DRAM` 译
       「存内计算（DRAM）」。若先数「存内计算（」，前者会被误判成"解释了两次"。
       ⇒ 按 `zh` 长度**降序**匹配，并把已匹配的区间标掉（重叠的短匹配直接跳过）。
    2. **译名自带括号**：上面那条的 `（DRAM）` 是**译名的一部分**，不是解释；真正的解释是
       它**后面**那一对括号（`存内计算（DRAM）（用DRAM阵列做运算）`）。
       ⇒ 以"`zh` + 左括号"为锚点匹配，自带括号的译名自然吃满整段，不会提前截断。
    """
    zhs = sorted({str((v or {}).get("zh") or "") for v in (terms or {}).values()} - {""},
                 key=len, reverse=True)
    counts: dict[str, int] = {}
    if not zhs or not text:
        return counts
    taken: list[tuple[int, int]] = []
    for zh in zhs:
        for m in re.finditer(re.escape(zh) + r"[（(]", text):
            s0, e0 = m.start(), m.start() + len(zh)
            if any(s0 < ce and cs < e0 for cs, ce in taken):
                continue                      # 已被更长的译名吃掉
            taken.append((s0, e0))
            counts[zh] = counts.get(zh, 0) + 1
    return counts


def verify_explanations(text: str, terms: dict) -> dict:
    """核对"每个术语被解释恰好 1 次"（**文档级**：传入整篇译文）。

    返回 `{ok, missing, dup}`；`missing`/`dup` 是**英文术语名**清单。
    """
    counts = annotate_count(text, terms)
    missing, dup = [], []
    for t, v in (terms or {}).items():
        zh = str((v or {}).get("zh") or "")
        if not zh:
            continue
        n = int(counts.get(zh, 0))
        if n == 0:
            missing.append(t)
        elif n > 1:
            dup.append(t)
    return {"ok": not missing and not dup, "missing": missing[:12], "dup": dup[:12]}


# ---------------------------------------------------------------------------
# 图内首现解释（B3-07 / D9-b）：正文没解释过的术语，在图内**首个**出现处加短解释
# ---------------------------------------------------------------------------
#
# 决策 D9 = (b)：术语首次出现在图内时，在该图首次出现处加**短**括号解释（note ≤12 字）；
# **正文已解释过 → 图内只写译名**；同一术语在**图内只解释 1 次**。
#
# 与正文的分工（不改正文键）：
#   · 正文的"首现"由 `explain_map()` 决定（键 `<page>:<block_id>`，扫 `layout.page_blocks`）；
#   · 图内的"首现"由 `figure_explain_plan()` 决定（键 `region_idx → {text_idx: items}`，
#     扫**图内 sidecar 的 `texts[].source`**）。两者共用 `_instr_text()` 的措辞与
#     `load()` 的术语表，但**互不改对方的键**（D9 明确要求）。
#
# 确定性（为什么不是"翻到哪张图算哪张"）：
#   ① 正文是否解释过 = `explain_map()["first"]` 里有没有这个术语（与翻译顺序无关）；
#   ② 图内是否已解释 = **其它页**图内侧车里 `texts[].explain` 已记录的术语
#      （本页排除，保证同一页重译幂等）；
#   ③ 本页之内按 `regions` 顺序 + `texts` 顺序扫，第一个命中的条目拿解释。
#   于是：同一份术语表 + 同一批 sidecar ⇒ 解释落点**可复现**；后续页/重译不会重复解释。
FIG_NOTE_MAX = 12          # 图内解释长度上限（D9-b：图表空间有限）


def _fig_dir(settings: Settings, doc_id: str) -> Path:
    return Path(settings.data_dir) / "figures" / doc_id.replace("/", "__")


def _fig_sidecars(settings: Settings, doc_id: str, *, target: str = "zh"):
    """按页序产出 `(page, data)`（只读；坏文件跳过 —— 坏侧车由 figures 的丢失检测管）。"""
    root = _fig_dir(settings, doc_id)
    if not root.is_dir():
        return
    for f in sorted(root.glob(f"p*.{target}.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:                                        # noqa: BLE001
            continue
        if not isinstance(d, dict):
            continue
        try:
            page = int(str(d.get("page") or f.name.lstrip("p").split(".")[0]))
        except (TypeError, ValueError):                          # r48-silent-ok: 页码坏 ⇒ 不判这页（不是数据丢失）
            continue
        if page > 0:
            yield page, d


def figure_claimed_terms(settings: Settings, doc_id: str, *, exclude_page: int = 0,
                         target: str = "zh") -> set[str]:
    """图内**已经解释过**的术语（来自其它页 sidecar 的 `texts[].explain`）。

    `exclude_page` 用于"本页重译"：本页自己的旧记录不能挡住自己（否则重译一次就再也不会解释了）。
    """
    out: set[str] = set()
    for page, d in _fig_sidecars(settings, doc_id, target=target):
        if int(page) == int(exclude_page or 0):
            continue
        for r in d.get("regions") or []:
            for t in r.get("texts") or []:
                for e in t.get("explain") or []:
                    term = str((e or {}).get("term") or "")
                    if term:
                        out.add(term)
    return out


def _region_idx_loose(reg: dict) -> int:
    """图区序号（`r3` → 3）；解不出时退回 0（调用方按列表顺序传入，0 也是合法键）。"""
    m = re.match(r"\D*(\d+)", str((reg or {}).get("region_id") or ""))
    return int(m.group(1)) if m else 0


def figure_explain_plan(settings: Settings, doc_id: str, page: int, regions: list,
                        *, target: str = "zh") -> dict[int, dict]:
    """该页图区的"首现解释"计划：`{region_idx: {"instr": 指令, "texts": {ti: [items]},
    "by_src": {source: [items]}}}`（没有要解释的 → `{}`）。

    判据（D9-b）：
      · 术语有 `zh`（译名）**且有 `note`** 才解释（没有 note 就不编，只写译名）；
      · 正文**没有**解释过它（不在 `explain_map()["first"]` 里）；
      · 图内**还没**解释过它（其它页 sidecar 的 `explain` 里没有）；
      · 页面内按 regions/texts 顺序取**第一个**命中条目 → 图内只解释 1 次。
    """
    if not regions:
        return {}
    try:
        if not enabled(settings):
            return {}
        terms = (load(settings, doc_id) or {}).get("terms") or {}
        if not terms:
            return {}
        first = (explain_map(settings, doc_id, target=target) or {}).get("first") or {}
    except Exception:                                            # noqa: BLE001
        return {}
    body_explained = {t for items in first.values() for (t, _zh, _note) in items}
    claimed = figure_claimed_terms(settings, doc_id, exclude_page=int(page), target=target)
    pend = [t for t in terms if t and t not in body_explained and t not in claimed]
    if not pend:
        return {}
    variants = {t: [re.compile(r"(?<![A-Za-z0-9])" + re.escape(v) + r"(?:e?s)?(?![A-Za-z0-9])", re.I)
                    for v in _variants(t)] for t in pend}
    plan: dict[int, dict] = {}
    for reg in regions or []:
        ridx = _region_idx_loose(reg)
        for ti, txt in enumerate((reg or {}).get("texts") or []):
            src = str((txt or {}).get("source") or "")
            if not src:
                continue
            for t in list(variants):
                vs = variants.get(t) or []
                if not any(v.search(src) for v in vs):
                    continue
                del variants[t]                      # 图内只解释 1 次
                meta = terms.get(t) or {}
                zh = str(meta.get("zh") or "").strip()
                note = str(meta.get("note") or "").strip()
                if not zh or not note:               # 没有 note → 不解释（不编造解释）
                    continue
                item = (t, zh, note[:FIG_NOTE_MAX])
                slot = plan.setdefault(ridx, {"items": [], "texts": {}, "by_src": {}})
                slot["items"].append(item)
                slot["texts"].setdefault(int(ti), []).append(item)
                slot["by_src"].setdefault(src, []).append(item)
    for slot in plan.values():
        slot["instr"] = _instr_text(slot["items"], figure=True)
    return plan
