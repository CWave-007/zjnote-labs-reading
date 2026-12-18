"""引用定位：把 (doc, page, char_start, char_end) 变成页内可高亮的矩形。

这是"引用可反查"的关键一环——不是跳到第几页，而是把被引用的那几行框出来。

两级置信度：
  exact      由 page_layout 的行区间精确解出（索引与版面同源抽取 → 偏移天然对齐）
  matched    行区间对不上时，用引文串在页内行文本里回搜命中
  page_only  只解到页（几何信息缺失/该页无文本层）
"""
from __future__ import annotations

import json
import re
import sqlite3

from labs_core.config import Settings
from labs_core import store


def _lines(conn: sqlite3.Connection, doc_id: str, page: int) -> list[dict]:
    row = conn.execute(
        "SELECT lines_json FROM page_layout WHERE doc_id=? AND page=?", (doc_id, page)).fetchone()
    if not row or not row["lines_json"]:
        return []
    try:
        return json.loads(row["lines_json"])
    except Exception:
        return []


def _rect(l: dict) -> dict:
    return {"x0": l["x0"], "y0": l["y0"], "x1": l["x1"], "y1": l["y1"]}


def merge_rects(rects: list[dict]) -> list[dict]:
    """把同页相邻行框合并成块（垂直间隙小于行高的 60% 视为同一段）。"""
    if not rects:
        return []
    rects = sorted(rects, key=lambda r: (round(r["y0"], 3), r["x0"]))
    out = [dict(rects[0])]
    for r in rects[1:]:
        cur = out[-1]
        h = max(1e-6, cur["y1"] - cur["y0"])
        same_band = r["y0"] <= cur["y1"] + h * 0.6
        if same_band:
            cur["x0"] = min(cur["x0"], r["x0"])
            cur["x1"] = max(cur["x1"], r["x1"])
            cur["y0"] = min(cur["y0"], r["y0"])
            cur["y1"] = max(cur["y1"], r["y1"])
        else:
            out.append(dict(r))
    return [{k: round(v, 4) for k, v in r.items()} for r in out]


def locate(settings: Settings, doc_id: str, page: int, char_start: int, char_end: int,
           *, quote: str | None = None,
           conn: sqlite3.Connection | None = None) -> dict:
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        out = {"doc_id": doc_id, "page": page, "char_start": char_start,
               "char_end": char_end, "rects": [], "confidence": "page_only", "quote": quote or ""}
        if not page:
            return out
        lines = _lines(conn, doc_id, page)
        if not lines:
            return out
        rects = [_rect(l) for l in lines if l["ce"] > char_start and l["cs"] < char_end]
        if rects:
            out["rects"] = merge_rects(rects)
            out["confidence"] = "exact"
            if not out["quote"]:
                out["quote"] = _slice_text(lines, char_start, char_end)
            return out
        # 兜底：用引文串回搜
        if quote:
            hits = _match_quote(lines, quote)
            if hits:
                out["rects"] = merge_rects([_rect(l) for l in hits])
                out["confidence"] = "matched"
                return out
        return out
    finally:
        if own:
            conn.close()


def _slice_text(lines: list[dict], cs: int, ce: int) -> str:
    parts = []
    for l in lines:
        a = max(cs, l["cs"])
        b = min(ce, l["ce"])
        if b <= a:
            continue
        off = a - l["cs"]
        parts.append(l["t"][off: off + (b - a)])
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _match_quote(lines: list[dict], quote: str, min_len: int = 12) -> list[dict]:
    """引文匹配：取引文前 60 字符，容忍空白差异。"""
    q = re.sub(r"\s+", " ", quote).strip()
    if len(q) < min_len:
        q = q[:max(1, len(q))]
    probes = [q[:60], q[:40], q[:24]]
    for probe in probes:
        probe_norm = re.sub(r"\s+", "", probe).lower()
        if len(probe_norm) < 8:
            continue
        hit: list[dict] = []
        cur = ""
        for l in lines:
            norm = re.sub(r"\s+", "", l["t"]).lower()
            if not hit and probe_norm in norm:
                hit.append(l)
            elif hit:
                cur = norm
                break
        if hit:
            return hit
    return []


def locate_many(settings: Settings, items: list[dict],
                conn: sqlite3.Connection | None = None) -> list[dict]:
    """批量定位（问答题某个答案的全部引用一次算完，前端只发一次请求）。"""
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        return [locate(settings, it.get("doc_id", ""), int(it.get("page") or 0),
                       int(it.get("char_start") or 0), int(it.get("char_end") or 0),
                       quote=it.get("quote"), conn=conn)
                for it in items]
    finally:
        if own:
            conn.close()
