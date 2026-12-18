"""图内缩写/术语的**离线**来源（v1.35.0 / 第 34 轮 · P2/M1+M2）。

## 为什么需要这个模块

用户 2026-11-15 拿《AgentSSL》p9 的 fig5 举例：*"图中 11 个英文，9 个术语型缩写，
一个没翻译出来，横轴坐标轴名称也没翻译出来"*。实测侧车（`data/figures/ml.agent__2611.17323/p9.zh.json`）：

| 侧车里的标签 | 数量 | 当时的结果 |
|---|---|---|
| `Source` / `Target` | 2 | 译成「源 / 目标」（文档术语表里恰好有） |
| 数据集缩写 `DTD/RESISC45/KITTI/CLEVR/SUN397/Retino` | 9 处（6 个去重） | **原样保留**——术语表里没有，提示词也不许硬译 |
| 数值 `-20.8 / +0.0 …` | 18 | 原样保留（正确） |
| 轴标题 | 0 | **OCR 阶段就没识别到**（旋转文字） |

`glossary_for()` 只会注入"在待译文本里出现过"的条目，所以**数据集名永远进不了术语表** ——
术语表再大也没用。本模块补的就是这一环：把"缩写 → 全称/中文"从**两个可自证的地方**取出来：

1. **文档正文挖掘**（`mine()`，零调用）：`Full Name (ACR)` / `ACR (Full Name)` 模式；
2. **离线词典**（`glossary_dict.json`，随包发布；`data/glossary/dict__global.json` 可本地覆盖），
   每条都带 `source`/`source_kind`（url / doc / standard-gloss），**没有出处就不收**。

## 边界（与 v1.34.0 的 A/B 结论一致）

- 只在**翻译阶段**注入（`figures._figure_glossary` 调用），不参与 OCR/几何/可译判定；
- 注入条目受 `limit` 限制，按"在待译文本里出现"过滤，成本不随词典规模增长；
- **不改变缓存语义**：`prompt_version` 仍不含术语哈希（换词典不会让旧译文失效）。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F

PROMPT_VERSION = "abbrev.v1"
MAX_TERMS = 40

# `Full Name (ACR)`：括号前 1~8 个词（**允许小写内部词**，如 `mean Average Precision`、
# `retrieval-augmented generation`）；正则最左优先 → 自动取"更长的全称"。
_ACR_AFTER = re.compile(
    r"(?P<full>(?:[A-Za-z][A-Za-z0-9\-\u2010-\u2015]{0,19}[ \t]+){1,8})"
    r"\((?P<acr>[A-Z][A-Za-z0-9\-]{1,11})\)")
# 全称开头常见的冠词/连接词，要剥掉
_LEAD_STOP = ("the", "a", "an", "of", "and", "for", "with", "in", "on", "by", "to", "our",
              "we", "this", "these", "that", "its", "their", "using", "via", "from")
# 全称**允许**以小写修饰词开头（`mean Average Precision`、`retrieval-augmented generation`），
# 其余小写开头的词都是上半句残留（`study Agentic …`、`variant of Semi-Supervised …`），要剥掉。
_MODIFIERS = frozenset({"mean", "large", "deep", "dense", "sparse", "tiny", "small", "multi",
                        "cross", "self", "semi", "retrieval", "generative", "low", "high",
                        "long", "short", "mixed", "hybrid", "supervised", "unsupervised",
                        "graph", "vector", "sparse", "adaptive", "dynamic", "static"})
# `ACR (Full Name)`：缩写在前
_ACR_BEFORE = re.compile(
    r"(?<![\w\-])(?P<acr>[A-Z][A-Za-z0-9\-]{1,11})\s*\((?P<full>[A-Z][a-z][A-Za-z0-9\-\s]{3,60})\)")
# 明显不是术语的括号内容（引用、页码、公式）
_BAD_FULL = re.compile(r"^(?:e\.g|i\.e|see|eq|fig|table|appendix|\d)", re.I)


def _clean_full(s: str) -> str:
    return " ".join((s or "").split()).strip(" ,.;:")


def mine(text: str) -> dict[str, str]:
    """从正文挖 `缩写 → 全称`（纯函数，零调用）。

    冲突时**保留更长的全称**（`AP` 在论文里常先出现 `Average Precision`，
    后面又出现 `Access Point`；长的那条通常更具体，且不影响"缩写原样保留"的兜底）。
    """
    out: dict[str, str] = {}
    for m in _ACR_AFTER.finditer(text or ""):
        acr, full = m.group("acr"), _clean_full(m.group("full"))
        if _BAD_FULL.match(full) or len(full) <= len(acr) or not re.search(r"[a-z]{3}", full):
            continue
        toks = full.split()
        # 剥掉开头的冠词/连接词，以及"不在修饰词白名单里的小写词"（上半句残留）
        while toks and (toks[0].lower() in _LEAD_STOP
                        or (toks[0][:1].islower() and toks[0].lower() not in _MODIFIERS)):
            toks.pop(0)
        if len(toks) < 2:
            continue
        # **最后一个词必须大写开头**（否则就是吸进了半句正文：`for managing costs (X)`）
        if not toks[-1][:1].isupper():
            continue
        full = " ".join(toks)
        if len(full) > len(out.get(acr, "")):
            out[acr] = full
    for m in _ACR_BEFORE.finditer(text or ""):
        acr, full = m.group("acr"), _clean_full(m.group("full"))
        if _BAD_FULL.match(full) or len(full) <= len(acr):
            continue
        if len(full) > len(out.get(acr, "")):
            out[acr] = full
    return out


def _cache_path(settings: Settings, doc_id: str) -> Path:
    dom, pid = doc_id.split("/", 1)
    return Path(settings.data_dir) / "glossary" / f"abbrev__{dom}__{pid}.json"


def build(settings: Settings, doc_id: str, text: str) -> dict[str, str]:
    """挖一篇的缩写表并落盘（`data/glossary/abbrev__<dom>__<pid>.json`）。"""
    terms = mine(text)
    payload = {"doc_id": doc_id, "terms": terms, "prompt_version": PROMPT_VERSION,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "text"}
    p = _cache_path(settings, doc_id)
    try:
        # r48 P1-2a（A5/B8）：缩写表是派生缓存，但写盘也走原子写；失败打 stderr 留痕
        # （E-32-1「写不进却显正常」），terms 仍返回给调用方，不抛。
        F.atomic_write_json(p, payload, indent=1)
    except Exception as e:                                    # noqa: BLE001
        print(f"[abbrev] 缩写表写盘失败：{type(e).__name__}: {e}", file=sys.stderr, flush=True)
    return terms


def load(settings: Settings, doc_id: str) -> dict[str, str]:
    p = _cache_path(settings, doc_id)
    if not p.is_file():
        return {}
    try:
        return dict((json.loads(p.read_text(encoding="utf-8")).get("terms") or {}))
    except Exception:
        return {}


def _dict_entries(settings: Settings) -> dict[str, dict]:
    """离线词典：包内 JSON 打底，`data/glossary/dict__global.json` 本地覆盖。"""
    out: dict[str, dict] = {}
    bundled = Path(__file__).with_name("glossary_dict.json")
    candidates = [bundled, Path(settings.data_dir) / "glossary" / "dict__global.json"]
    for p in candidates:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        for e in data.get("entries") or []:
            abbr = str(e.get("abbr") or "").strip()
            if not abbr:
                continue
            if not (e.get("source") or e.get("source_kind") == "standard-gloss"):
                continue          # 没出处的不收（零编造）
            out[abbr] = e
    return out


def lookup(settings: Settings, doc_id: str, labels: list[str]) -> list[dict]:
    """给一批图内标签找术语（只返回**在标签里出现**的，按出现顺序、去重、限量）。

    优先级：**离线词典 > 文档挖掘**（词典带中文译名，直接可用；挖掘只有英文全称）。
    返回 `[{acr, full, zh, kind, source, source_kind, where}]`。
    """
    text = " ".join(str(x) for x in (labels or []))
    if not text.strip():
        return []
    dictmap = _dict_entries(settings)
    mined = load(settings, doc_id)
    out: list[dict] = []
    seen: set[str] = set()
    for abbr, e in dictmap.items():
        if abbr in seen:
            continue
        if not re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(abbr), text):
            continue
        seen.add(abbr)
        out.append({"acr": abbr, "full": e.get("full") or "", "zh": e.get("zh") or "",
                    "kind": e.get("kind") or "", "source": e.get("source") or "",
                    "source_kind": e.get("source_kind") or "", "where": "dict"})
    for acr, full in mined.items():
        if acr in seen or not full:
            continue
        if not re.search(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(acr), text):
            continue
        seen.add(acr)
        out.append({"acr": acr, "full": full, "zh": "", "kind": "",
                    "source": f"doc:{doc_id}", "source_kind": "doc", "where": "text"})
    out.sort(key=lambda x: text.find(x["acr"]))
    return out[:MAX_TERMS]


def glossary_block(terms: list[dict]) -> str:
    """把条目渲染成提示词里的 `<缩写表>` 段（空则返回空串）。"""
    if not terms:
        return ""
    lines = []
    for t in terms:
        zh = t.get("zh") or ""
        full = t.get("full") or ""
        if zh and full:
            lines.append(f"- {t['acr']} = {full} → {zh}")
        elif zh:
            lines.append(f"- {t['acr']} → {zh}")
        elif full:
            lines.append(f"- {t['acr']} = {full}（无中文译名：保留缩写，可加此全称作括注）")
    return "\n".join(lines)
