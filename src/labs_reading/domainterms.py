"""**领域术语表**（v1.34.0 / 第 33 轮·P3）。

## 用户要什么

> "现在应该每篇文章、每个领域都有专属术语表了，我希望能在阅读器界面中，该篇文章和该领域的
>  术语表均显示点击可看（术语，中文译文，简要说明）……术语表中术语按照首字母排序。"

现状（取证 2026-11-14）：`domains/glossary.md` 与 `domains/<d>/glossary.md` **基本为空**，
真正有内容的是**每篇文档**的术语表（`data/glossary/<domain>__<pid>.json`，随首次翻译懒建模）。
所以"领域术语表"有两条来源，本模块把它们合成一张表：

1. **聚合**（默认，0 模型调用）：把该领域所有**已建模**文档的术语表汇总，
   同一术语取**多数票**中文译法（并列时取更长/更常见的一条），`note` 取信息量最大的一条；
   同时并入人工 md 表（`domains/glossary.md` + `domains/<domain>/glossary.md`），**人工优先**。
2. **生成**（用户点按钮，1 次模型调用）：读该领域 N 篇论文的标题/摘要，一次性产出 ≤60 条领域术语，
   落 `data/glossary/domain__<domain>.json`；聚合时若该文件存在，**优先用它**。

## 为什么聚合要"多数票"

同一篇里 `Processing-in-memory` 译「存内计算」，另一篇译「内存内计算」——聚合时按出现篇数排序，
让用户看到"主流译法"，并把少数派写进 `alts`（不丢信息、也不假装没有分歧）。

## 性能

扫 `data/glossary/` 目录（当前 5 个文件）毫秒级；单篇 JSON 读入后按 mtime+size 记忆 5 分钟。
领域文件多起来（几百篇）时仍然是"读 JSON"，不会碰 PDF。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F

MAX_DOMAIN_TERMS = 60
PROMPT_VERSION = "domainterms.v1"
_CACHE_TTL = 300.0
_CACHE: dict[str, tuple[float, dict]] = {}

PROMPT = """你是 {domain} 领域的术语管理员。下面是该领域若干篇论文的标题与摘要片段。

请列出 **{maxn} 个以内**该领域**必须统一译法**的核心术语/方法名/系统名/指标名
（不要列普通名词、不要列数学符号；跨论文反复出现的优先）：

- `en`：英文术语（与论文原文一致，便于检索）；
- `zh`：简洁、准确、在中文论文里通用的译法（2–12 字；系统名/模型名若业界不通译，保留英文）；
- `note`：一句话解释（≤20 字，讲清它是什么）。

只输出 JSON：{{"terms":[{{"en":"...","zh":"...","note":"..."}}]}}

【论文材料】
{material}
"""


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.domainterms", "_CACHE", "领域术语表缓存"),
]


def _dir(settings: Settings) -> Path:
    return Path(settings.data_dir) / "glossary"


def _domain_path(settings: Settings, domain: str) -> Path:
    return _dir(settings) / f"domain__{domain.replace('/', '__')}.json"


def _norm_domain(domain: str) -> str:
    return (domain or "").strip()


def _doc_glossary_files(settings: Settings, domain: str) -> list[Path]:
    """该领域**已建模**的文档术语表（`<domain>__<pid>.json`，排除 `domain__*.json`）。"""
    d = _dir(settings)
    if not d.is_dir():
        return []
    prefix = f"{domain}__"
    out = []
    for p in d.glob(prefix + "*.json"):
        if p.name.startswith("domain__"):
            continue
        out.append(p)
    return sorted(out)


def _load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _md_terms(settings: Settings, domain: str) -> dict[str, str]:
    """人工术语表（库级 + 领域），复用翻译层同一套宽松解析。"""
    try:
        from labs_reading import translate as tr
        return tr.glossary(settings, domain or None)
    except Exception:
        return {}


def _initial_group(term: str) -> str:
    """排序分组：A–Z（大小写不敏感）→ 归入对应字母；其它（数字/符号/中文开头）→ `#`。"""
    t = (term or "").strip()
    if not t:
        return "#"
    c = t[0]
    if re.match(r"[A-Za-z]", c):
        return c.upper()
    return "#"


def aggregate(settings: Settings, domain: str, *, limit: int = 400,
              use_cache: bool = True) -> dict:
    """**聚合**该领域术语表（0 模型调用）。返回

    `{domain, terms:[{term, zh, note, docs, alts, source}], count, sources:{docs, md, domain_file}, built_at}`

    `source`：`md`（人工表，覆盖）/ `domain`（领域生成文件）/ `doc`（文档术语表聚合）。
    """
    domain = _norm_domain(domain)
    if not domain:
        return {"domain": "", "terms": [], "count": 0, "error": "缺 domain"}
    ck = f"{domain}|{limit}"
    if use_cache:
        hit = _CACHE.get(ck)
        if hit and (time.time() - hit[0]) < _CACHE_TTL:
            return hit[1]

    # term -> {"zh": {翻译: 篇数}, "note": str, "docs": int, "source": str}
    acc: dict[str, dict] = {}

    # 来源权重：人工 md ≫ 领域生成表 ≫ 文档聚合。
    # 为什么要权重而不是"后写覆盖"：同一术语在 20 篇文档里都译「KV 缓存」、人工表里写的是
    # 「键值缓存」时，按"篇数多数票"会盖掉人工结论——那不是用户的意图（人工表是**决定**）。
    W = {"doc": 1, "domain": 100, "md": 1000}

    def _add(term: str, zh: str, note: str, *, src: str, weight: int = 1,
             override: bool = False) -> None:
        term = (term or "").strip()
        zh = (zh or "").strip()
        if not term or not zh:
            return
        row = acc.setdefault(term, {"zh": {}, "note": "", "docs": 0, "source": src})
        _w = weight * W.get(src, 1)
        row["zh"][zh] = row["zh"].get(zh, 0) + _w
        if len(note or "") > len(row["note"] or ""):
            row["note"] = note
        row["docs"] = max(row["docs"], weight) if override else row["docs"] + weight
        if override:                       # 人工/领域文件覆盖来源标记
            row["source"] = src

    # ① 文档术语表（聚合主体）
    n_docs = 0
    for p in _doc_glossary_files(settings, domain):
        d = _load_json(p)
        terms = d.get("terms") or {}
        if not terms:
            continue
        n_docs += 1
        for term, v in terms.items():
            _add(str(term), str((v or {}).get("zh") or ""), str((v or {}).get("note") or ""),
                 src="doc")

    # ② 领域生成文件（若有）
    n_domain_file = 0
    dp = _domain_path(settings, domain)
    if dp.is_file():
        dd = _load_json(dp)
        for t in (dd.get("terms") or []):
            if isinstance(t, dict):
                _add(str(t.get("en") or ""), str(t.get("zh") or ""),
                     str(t.get("note") or ""), src="domain", override=True)
        if dd.get("terms"):
            n_domain_file = 1

    # ③ 人工 md（最高优先）
    md = _md_terms(settings, domain)
    for term, zh in (md or {}).items():
        _add(str(term), str(zh or ""), "", src="md", override=True)
    n_md = len(md or {})

    rows: list[dict] = []
    for term, row in acc.items():
        # 票数优先；同票取**更短**的译名（术语表里更短的那个通常是规范写法），再按字典序稳定
        ranked = sorted(row["zh"].items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))
        if not ranked:
            continue
        zh = ranked[0][0]
        alts = [z for z, _ in ranked[1:4] if z != zh]
        rows.append({"term": term, "zh": zh, "note": row["note"] or "",
                     "docs": int(row["docs"] or 1), "alts": alts,
                     "source": row["source"], "group": _initial_group(term)})
    # 首字母 A→Z，`#` 段最后；同组内按出现篇数降序、再按字母序
    rows.sort(key=lambda r: (r["group"] == "#", r["group"], -r["docs"], r["term"].lower()))
    rows = rows[: max(1, limit)]
    out = {"domain": domain, "terms": rows, "count": len(rows),
           "sources": {"docs": n_docs, "md": n_md, "domain_file": n_domain_file},
           "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _CACHE[ck] = (time.time(), out)
    if len(_CACHE) > 64:
        _CACHE.clear()
    return out


def invalidate(domain: str = "") -> None:
    """清缓存（生成新领域表 / 人工 md 改动后调用）。"""
    if not domain:
        _CACHE.clear()
        return
    for k in list(_CACHE):
        if k.startswith(f"{domain}|"):
            _CACHE.pop(k, None)


def _material(settings: Settings, domain: str, *, max_docs: int = 8) -> tuple[str, int]:
    """取该领域若干篇论文的标题+摘要片段（优先已建术语表的篇目，其次任意文件）。"""
    files = _doc_glossary_files(settings, domain)
    texts: list[str] = []
    n = 0
    for p in files[:max_docs]:
        d = _load_json(p)
        title = str(d.get("title") or "")
        src = str(d.get("source_text") or "")
        if not title and not src:
            # 文档术语表里没存标题/摘要时，退一步用该篇术语本身（也能表达领域主题）
            ts = list((d.get("terms") or {}).keys())
            if ts:
                texts.append("术语：" + "、".join(ts[:25]))
                n += 1
            continue
        texts.append((title + "\n" + src)[:1200])
        n += 1
    return "\n\n---\n\n".join(texts), n


def build(settings: Settings, llm, domain: str, *, force: bool = False,
          thinking: str | None = None, max_docs: int = 8) -> dict:
    """**生成**领域术语表（1 次模型调用，落 `data/glossary/domain__<d>.json`）。

    预算是明示的：单次 ≈4–8k token（材料 ≤8 篇摘要片段，输出 ≤60 条）。
    材料不足（该领域没有任何已建模论文）时**不调用模型**，直接返回原因。
    """
    domain = _norm_domain(domain)
    if not domain:
        return {"ok": False, "error": "缺 domain"}
    dp = _domain_path(settings, domain)
    if dp.is_file() and not force:
        d = _load_json(dp)
        if d.get("terms"):
            return {"ok": True, "cached": True, "count": len(d["terms"]),
                    "at": d.get("at") or "", "path": str(dp)}
    material, n_docs = _material(settings, domain, max_docs=max_docs)
    if not material.strip():
        return {"ok": False, "cached": False, "n_docs": 0,
                "error": "该领域还没有任何已建模的论文术语表：先翻译/建模几篇，再来生成"}
    prompt = PROMPT.format(domain=domain, maxn=MAX_DOMAIN_TERMS, material=material)
    kw = {}
    if thinking:
        kw["thinking"] = thinking
    try:
        res = llm.chat("translate", [{"role": "user", "content": prompt}],
                       prompt_version=f"{PROMPT_VERSION}|{MAX_DOMAIN_TERMS}",
                       max_tokens=6000, **kw)
    except Exception as e:                                       # noqa: BLE001
        return {"ok": False, "cached": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}
    raw = getattr(res, "text", "") or ""
    terms = _parse(raw)
    if not terms:
        return {"ok": False, "cached": False, "error": "模型没有返回可解析的术语", "raw": raw[:300]}
    data = {"domain": domain, "terms": terms, "model": getattr(res, "model", ""),
            "n_docs": n_docs, "prompt_version": PROMPT_VERSION,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        F.atomic_write_json(dp, data, indent=1, newline=False)
    except Exception as e:                                       # noqa: BLE001
        return {"ok": False, "cached": False, "error": f"写盘失败：{type(e).__name__}: {e}"}
    invalidate(domain)
    return {"ok": True, "cached": False, "count": len(terms), "n_docs": n_docs,
            "at": data["at"], "path": str(dp)}


def _parse(raw: str) -> list[dict]:
    """解析模型输出（容忍 ```json 围栏与前后噪声）。返回 `[{en, zh, note}]`。"""
    text = (raw or "").strip()
    m = re.search(r"\{.*\}\s*$", text, re.S)
    if m:
        text = m.group(0)
    try:
        data = json.loads(text)
    except Exception:
        # 围栏/截断兜底：抠出所有 {"en":..,"zh":..,"note":..}
        out = []
        for mm in re.finditer(
                r'\{\s*"en"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"zh"\s*:\s*"((?:[^"\\]|\\.)*)"'
                r'(?:\s*,\s*"note"\s*:\s*"((?:[^"\\]|\\.)*)")?\s*\}', raw or ""):
            out.append({"en": mm.group(1), "zh": mm.group(2), "note": mm.group(3) or ""})
        return out[:MAX_DOMAIN_TERMS]
    items = data if isinstance(data, list) else (data.get("terms") or [])
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        en = str(it.get("en") or it.get("term") or "").strip()
        zh = str(it.get("zh") or "").strip()
        if not en or not zh:
            continue
        out.append({"en": en, "zh": zh, "note": str(it.get("note") or "").strip()})
        if len(out) >= MAX_DOMAIN_TERMS:
            break
    return out
