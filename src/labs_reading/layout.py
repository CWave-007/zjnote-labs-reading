"""版面块：把行聚成段落块（阅读器左栏对齐 + 翻译单元 + 高亮联动都用它）。

块判定（无 ML、确定性、可复现）：
  1. 字号变化（> 1.5pt）→ 新块；
  2. 垂直间隙 > 行高 0.9 倍 → 新块；
  3. 上一行以句末标点结尾且间隙 > 0.5 倍 → 新块（容忍少量排版噪声）。
标题块用 `role=heading` 标出（字号显著大于本页中位数）。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from statistics import median

from labs_core.config import Settings
from labs_reading import geom as _geom       # 第四十八轮 P1-4：IoU 唯一实现
from labs_core import store
from labs_reading import sentences
from labs_reading import _writes
from labs_reading import merge as _merge
from labs_reading.merge import merge_fragments


_LAYOUT_VERSION = 0          # 惰性导入（避免 reading ↔ rag 循环依赖）


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.layout", "_HEALED", "版面自愈节流表"),
]


def _layout_version() -> int:
    global _LAYOUT_VERSION
    if not _LAYOUT_VERSION:
        try:
            from labs_rag.index import LAYOUT_VERSION as _v
            _LAYOUT_VERSION = int(_v)
        except Exception:
            _LAYOUT_VERSION = 1
    # 第四十五轮：**A/B 需要"同一批页分别用不同开关重抽"**，而页面版面结果缓存在
    # `page_layout.cols_json`/`blocks_json` 里。加一个显式的档位偏移：
    # `ZJNOTE_LAYOUT_AB=1` / `=2` 各自对应一个 lv ⇒ 两组结果互不污染，也不会互相覆盖。
    try:
        import os as _os
        _off = int(str(_os.environ.get("ZJNOTE_LAYOUT_AB") or "0").strip() or 0)
    except Exception:
        _off = 0
    return _LAYOUT_VERSION + max(0, _off)


_HEALED: dict[tuple[str, int], float] = {}
_HEAL_TTL = 600.0            # 同一页 10 分钟内只尝试一次（失败也不反复开 PDF）
# **必须有上限**（v1.39.0 第三十九轮 P5）：`_HEALED` 只按 TTL 判"要不要重抽"，
# **过期的键永远不删** —— 全库 15,625 页各自愈过一次就是 15,625 个永久条目（单条很小，
# 但它是一条只增不减的路径，与本项目"缓存必须有界"的自律冲突）。
# 策略：超过上限时先按 TTL 清掉已过期项，仍超则整表清空（清空的唯一后果是
# "已过期页可能再自愈一次"，与 TTL 语义等价）。
_HEALED_MAX = 2048


def _healed_put(key: tuple[str, int], ts: float) -> None:
    if len(_HEALED) >= _HEALED_MAX:
        dead = [k for k, v in _HEALED.items() if ts - v >= _HEAL_TTL]
        for k in dead:
            _HEALED.pop(k, None)
        if len(_HEALED) >= _HEALED_MAX:
            _HEALED.clear()
    _HEALED[key] = ts


def _heal_page(settings: Settings, doc_id: str, page: int, conn) -> bool:
    """lv 落后时同步重抽该页。批量重抽在跑（锁文件存在）时让路，不抢写。"""
    if _writes.readonly_active():
        return False                     # P1-1 隔离：只读区间不自愈重抽（reflow 会写 page_layout）
    from pathlib import Path as _P
    import time as _t
    key = (doc_id, int(page))
    now = _t.time()
    if now - _HEALED.get(key, 0.0) < _HEAL_TTL:
        return False
    if _P("/tmp/zjnote-reflow.lock").exists():
        return False
    _healed_put(key, now)
    try:
        from labs_rag import index as _idx
        return bool(_idx.reflow_one_page(settings, doc_id, int(page), conn=conn))
    except Exception:
        return False


# ===========================================================================
# v1.54.0（A2 · P0）：PDF 文本层污染的通用检测 + 污染页干净重抽 + 碎片区域原图卡兜底
# ===========================================================================
# 病灶（`ml.training/2611.11238#p3`，v1.53.11 严格验收 P0；同类 `formula_image_partial`
# 1,209 页）：PDF 页内嵌的矢量 Figure Form XObject（作者用 PDF 导出的图）自带另一套
# 坐标系里的文字；pdfminer/pdfplumber 按错误坐标把它们抽进 `page_layout.lines`，与页面
# 正文叠在同一基线/区域 ⇒ 块文本变成 `waiting no longer on on its its…`、
# `1 2 3 4 1 2 3 4…` 的乱序数字墙，公式/图区也没有原图卡承载。
# fitz（PyMuPDF）读同一页的正确文本层（不含图内幽灵文字）。
#
# 机制（**只在明确污染证据时触发**，干净页一行不走、输出不变）：
#   ① `lines_contamination_reason()`：越界坐标 / LaTeXiT-base64 长 payload / 大量相邻
#      重复词 + 同基线重叠行 → 判定文本层被污染；
#   ② `_clean_page_lines_from_pdf()`：只对污染页用 `pdfsrc.fitz_page_words` 单页词框
#      重走 `rag.index._page_layout`（同一套聚行/栏判定）→ 干净 lines；失败/异常则放弃，
#      不替换原 lines（后续仍走碎片区域原图卡兜底，绝不输出乱序词块）；
#   ③ `fragment_region_fallback()`：高风险页（≥2 公式原图卡或大量隐藏图内块）里若仍有
#      连续不可读碎块，隐藏碎块并生成**原页区域裁图卡**（可回源）。
# 红线：不写死文档/页号/key；不改变干净页的 blocks/角色/顺序；不替换全局抽取器。
_CONTAM_NUM_RE = re.compile(
    r"^[+\-−]?\(?\d+(?:[.,]\d+)?%?\)?$|^[+\-−]?\d+(?:\.\d+)?[BMKT]?$")
_PAYLOAD_MIN_LEN = 80          # base64/LaTeXiT 长 payload 的 token 长度下界


def _lines_same_baseline_overlap(lines, *, y_tol: float = 0.008,
                                 x_min: float = 0.08) -> int:
    """统计"同一基线、x 区间互相重叠"的行对（两条文字流叠在一起 = 乱序的强证据）。"""
    n = 0
    rows = []
    for l in lines or []:
        try:
            rows.append(((float(l.get("y0") or 0) + float(l.get("y1") or 0)) / 2,
                         float(l.get("x0") or 0), float(l.get("x1") or 0)))
        except Exception:
            continue
    rows.sort(key=lambda r: r[0])
    for i, (ay, ax0, ax1) in enumerate(rows):
        for by, bx0, bx1 in rows[i + 1:]:
            if by - ay > y_tol:
                break
            if min(ax1, bx1) - max(ax0, bx0) > x_min:
                n += 1
    return n


def lines_contamination_reason(lines) -> str:
    """判断页行是否被 PDF 幽灵文字污染；返回非空原因串（空串 = 干净）。

    只认**强证据**（阈值保守，避免误伤干净页/正常表格页/坐标轴页）：
      · `oob`：行越出页面右/下边界（x1/y1 > 1.02）≥3 行且占比 ≥3%；
      · `latexit`：LaTeXiT 标注 token（`<latexit sha1_base64=…`）≥3 个；
      · `payload`：≥80 字符的超长 token（base64/未展开 LaTeX 载荷）≥3 个；
      · `repeat`：相邻重复词 ≥8 且占 token 数 ≥6%，**并且**同基线重叠行 ≥3。
    """
    try:
        n = len(lines or [])
        if n < 4:
            return ""
        oob = latexit = payload = toks = rep = 0
        for l in lines or []:
            try:
                x1 = float(l.get("x1") or 0)
                y1 = float(l.get("y1") or 0)
            except Exception:
                continue
            if x1 > 1.02 or y1 > 1.02:
                oob += 1
            t = str(l.get("t") or "")
            if "latexit" in t:
                latexit += 1
            ws = t.split()
            toks += len(ws)
            payload += sum(1 for w in ws if len(w) >= _PAYLOAD_MIN_LEN)
            if len(ws) >= 2:
                low = [w.strip(".,;:()[]{}").lower() for w in ws]
                rep += sum(1 for a, b in zip(low, low[1:]) if a and a == b)
        why: list[str] = []
        if oob >= 3 and oob / max(1, n) >= 0.03:
            why.append(f"oob={oob}/{n}")
        if latexit >= 3:
            why.append(f"latexit={latexit}")
        if payload >= 3:
            why.append(f"payload={payload}")
        if rep >= 8 and rep / max(1, toks) >= 0.06:
            ov = _lines_same_baseline_overlap(lines)
            if ov >= 3:
                why.append(f"repeat={rep}/{toks}/overlap={ov}")
        return ",".join(why)
    except Exception:
        return ""


class _CleanFitzPage:
    """把 fitz 单页词框适配成 `rag.index._page_layout` 要的 page 接口。

    `pdfsrc.fitz_page_words` 只给 (x0,y0,x1,y1,text) 五元组；这里用词框高度估字号
    （height≈1.2×size，异常高的字形框回落到 10pt，避免 32pt 的"图内数学斜体"被当标题）。
    `chars=[]`：`_deglue_lines` 在无字符表时安全跳过（不复制去粘连算法）。
    """

    def __init__(self, width: float, height: float, words: list):
        self.width = float(width or 1.0) or 1.0
        self.height = float(height or 1.0) or 1.0
        self._words = words or []
        self.chars: list = []

    def extract_words(self, **_kw) -> list[dict]:
        out = []
        for x0, y0, x1, y1, t in self._words:
            hh = max(0.5, float(y1) - float(y0))
            sz = 10.0 if hh > 20.0 else min(16.0, max(4.0, hh / 1.2))
            out.append({"text": str(t), "x0": float(x0), "x1": float(x1),
                        "top": float(y0), "bottom": float(y1),
                        "size": round(sz, 1), "fontname": "", "upright": True})
        return out


def _clean_page_lines_from_pdf(settings, doc_id: str, page: int):
    """对污染页用 fitz 单页词框重走同一套版面算法；失败返回 None（调用方保留原 lines）。"""
    try:
        from labs_core import files as _files
        from labs_reading import pdfsrc as _pdfsrc
        from labs_rag import index as _idx
        dom, pid = str(doc_id).split("/", 1)
        pdf = _files.pdf_path(settings, dom, pid)
        if pdf is None or not _pdfsrc.fitz_available():
            return None
        item = _pdfsrc.fitz_page_words(str(pdf), int(page))
        if not item or not item.get("words"):
            return None
        page_obj = _CleanFitzPage(item.get("width"), item.get("height"), item.get("words"))
        lines, cols = _idx._page_layout(page_obj)
        if not lines or len(lines) < 3:
            return None
        # 干净结果自检：必须基本落在页内、无 LaTeXiT 残留、文本非空
        bad = chars = 0
        for l in lines:
            t = str(l.get("t") or "")
            chars += len(re.sub(r"\s+", "", t))
            try:
                if (float(l.get("x1") or 0) > 1.06 or float(l.get("y1") or 0) > 1.06
                        or float(l.get("x0") or 0) < -0.06 or float(l.get("y0") or 0) < -0.06):
                    bad += 1
            except Exception:
                bad += 1
            if "latexit" in t:
                bad += 1
        if chars < 30 or bad:
            return None
        # v1.54.0：给行补上 **fitz 文本块边界**（`_fitz_blk`）。fitz 的 block 切分是
        # 原 PDF 的段落/题注/公式分块；`group_lines` 遇到跨块必断，避免"题注+下一段正文"
        # 被并成一块（`2611.11238 p3` clean 重抽后 caption 曾吞掉后面两段正文）。
        try:
            doc = _pdfsrc.fitz_open(str(pdf))
            try:
                pg = doc[int(page) - 1]
                W = float(pg.rect.width) or 1.0
                H = float(pg.rect.height) or 1.0
                bbs = []
                for bi, b in enumerate(pg.get_text("dict").get("blocks") or []):
                    if int(b.get("type") or 0) != 0:
                        continue
                    bb = b.get("bbox")
                    if not bb:
                        continue
                    bbs.append((bi, float(bb[0]) / W, float(bb[1]) / H,
                                float(bb[2]) / W, float(bb[3]) / H))
                for ln in lines:
                    try:
                        cx = (float(ln["x0"]) + float(ln["x1"])) / 2
                        cy = (float(ln["y0"]) + float(ln["y1"])) / 2
                        lx0, ly0, lx1, ly1 = (float(ln["x0"]), float(ln["y0"]),
                                              float(ln["x1"]), float(ln["y1"]))
                    except Exception:
                        continue
                    best = (-1, -1)
                    for bi, bx0, by0, bx1, by1 in bbs:
                        ix = max(0.0, min(lx1, bx1) - max(lx0, bx0))
                        iy = max(0.0, min(ly1, by1) - max(ly0, by0))
                        inside = (bx0 - 0.004 <= cx <= bx1 + 0.004
                                  and by0 - 0.004 <= cy <= by1 + 0.004)
                        if not inside and ix * iy <= 0:
                            continue
                        inter = ix * iy
                        if inter > best[0]:
                            best = (inter, bi)
                    if best[1] >= 0:
                        ln["_fitz_blk"] = int(best[1])
            finally:
                try:
                    doc.close()
                except Exception:
                    pass
        except Exception:
            pass
        return lines, (cols if isinstance(cols, dict) else None)
    except Exception:
        return None


def _frag_text_features(text: str) -> dict:
    ws = str(text or "").split()
    n = len(ws)
    if n < 4:
        return {"n": n, "rep": 0, "num": 0, "single": 0, "uniq": 1.0}
    low = [w.strip(".,;:()[]{}").lower() for w in ws]
    rep = sum(1 for a, b in zip(low, low[1:]) if a and a == b)
    num = sum(1 for w in ws if _CONTAM_NUM_RE.match(w.strip(".,;:()[]")))
    single = sum(1 for w in ws if len(w) == 1 and w.isalpha())
    return {"n": n, "rep": rep, "num": num, "single": single,
            "uniq": len(set(low)) / max(1, n)}


def _fragment_text_evidence(text: str) -> str:
    """文本是否"不可读碎片"（重复词/数字墙/单字拆散/低信息）；空串 = 可读。"""
    f = _frag_text_features(text)
    n = f["n"]
    if n < 6:
        return ""
    if f["rep"] >= 2 and f["rep"] / n >= 0.08:
        return f"repeat={f['rep']}/{n}"
    if f["num"] >= 6 and f["num"] / n >= 0.45:
        return f"numeric={f['num']}/{n}"
    if f["single"] >= 8 and f["single"] / n >= 0.45:
        return f"single={f['single']}/{n}"
    if n >= 10 and f["uniq"] <= 0.35:
        return f"uniq={f['uniq']:.2f}"
    return ""


def _block_fragment_evidence(b: dict) -> str:
    """块级不可读碎片证据（数字墙表/乱序正文/单字拆散）；可读表 raw 不误判。"""
    t = str(b.get("text") or "").strip()
    if not t:
        return ""
    role = str(b.get("role") or "")
    ev = _fragment_text_evidence(t)
    if not ev:
        return ""
    # 结构化/raw 表卡：若文本里已有表头词（字母词 ≥4 个）则视为正常表，不按数字墙处理
    if role == "table":
        alph = sum(1 for w in t.split() if len(w) >= 4 and w.isalpha())
        if alph >= 4 and not str((b.get("tbl") or {}).get("degrade") or "") == "raw":
            return ""
        if alph >= 8:
            return ""
    return ev


# ===========================================================================
# v1.54.0（LAY-07 · P1）：题注占位 token 清洗 + 可信题注锚定归一
# ===========================================================================
# 病灶（DS p10）：图内标签（数学斜体+下标，如 `𝑡𝑡1`）与题注文字同基线，被 pdfplumber
# 并进同一行 → 题注块变成 `Figure 3 | 𝑡𝑡 Illustration 1`（半句 + 占位 token），
# 且图卡 `kind=caption_anchor:junk` 把 `锚定:junk` 暴露给用户。
# 判据：**同字符重复的数学斜体 token**（`𝑡𝑡`/`𝐡𝐡`/`𝑡𝑡2`）才是占位符；合法数学变量
# （`𝐻𝑘𝑣`/`𝑔𝑏𝑠`/`𝑁𝑟`）不匹配，不能误删。若 PDF 可用，优先用 fitz 干净行恢复**完整题注**
# （语义完整优先）；否则退化为占位 token 清理（→ `Figure 3 | Illustration 1`）。
# 可信题注（role=caption 且以 Figure/Table/Algorithm 编号开头）的 `caption_anchor:junk`
# 归一为 `caption_anchor:caption`，`锚定:junk` 不再对外。
_CAPTION_PLACEHOLDER_RE = re.compile(r"^([\U0001D400-\U0001D7FF])\1+(?:\d+)?$")
_CAP_HEAD_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Table|TABLE|Algorithm|Scheme|Chart|图|表)\s*[0-9IVX]+", re.I)
_CAP_LABEL_WORD_RE = re.compile(r"^(?:Figure|Fig\.?|Table|TABLE|Algorithm|Scheme|Chart|图|表)$", re.I)


def _caption_placeholder_tokens(text: str) -> list[str]:
    out = []
    for w in str(text or "").split():
        core = w.strip(".,;:()[]{}|")
        if core and _CAPTION_PLACEHOLDER_RE.match(core):
            out.append(core)
    return out


def clean_caption_text(text: str) -> str:
    """去掉题注里"同字符重复的数学斜体占位 token"（`𝑡𝑡`/`𝐡𝐡`/`𝑡𝑡2`），保留合法数学变量与语义。"""
    t = str(text or "")
    if not t or not _caption_placeholder_tokens(t):
        return t
    kept = []
    for w in t.split():
        core = w.strip(".,;:()[]{}|")
        if core and _CAPTION_PLACEHOLDER_RE.match(core):
            continue
        kept.append(w)
    out = " ".join(kept)
    out = re.sub(r"\(\s*\)", " ", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    out = re.sub(r"\s+([.,;:])", r"\1", out)
    return out


def _caption_head_prefix(text: str) -> str:
    ws = [w for w in str(text or "").split()
          if not _CAPTION_PLACEHOLDER_RE.match(w.strip(".,;:()[]{}|"))]
    if not ws:
        return ""
    if len(ws) >= 2 and _CAP_LABEL_WORD_RE.match(ws[0]):
        return f"{ws[0]} {ws[1].strip('.,;:|')}"
    return ws[0]


def repair_caption_placeholders(blocks: list[dict], settings=None, doc_id: str = "",
                                page: int = 0) -> int:
    """题注占位 token 清洗 + 完整题注恢复 + 可信题注 `caption_anchor:junk` 归一（v1.54.0）。

    返回实际改动的题注/锚定数（0 = 本页无占位污染、无可归一的 junk 锚定）。
    """
    try:
        if not blocks:
            return 0
        targets = []
        for b in blocks:
            t = str(b.get("text") or "").strip()
            f = b.get("fig") or {}
            ct = str(f.get("caption_text") or "")
            role = str(b.get("role") or "")
            if not (role == "caption" or _CAP_HEAD_RE.match(t) or _CAP_HEAD_RE.match(ct)):
                continue
            if _caption_placeholder_tokens(t) or _caption_placeholder_tokens(ct):
                targets.append(b)
        fitz_lines: list[dict] | None = None

        def _get_fitz_lines() -> list[dict]:
            nonlocal fitz_lines
            if fitz_lines is not None:
                return fitz_lines
            fitz_lines = []
            if settings is None or not doc_id:
                return fitz_lines
            try:
                from labs_core import files as _files
                from labs_reading import pdfsrc as _pdfsrc
                dom, pid = str(doc_id).split("/", 1)
                pdf = _files.pdf_path(settings, dom, pid)
                if pdf is not None and _pdfsrc.fitz_available():
                    fitz_lines = _pdfsrc.fitz_page_lines(str(pdf), int(page)) or []
            except Exception:
                fitz_lines = []
            return fitz_lines

        def _recover_from_fitz(b: dict, cur_text: str):
            """用 fitz 干净行恢复完整题注（起点行匹配题注前缀，续行同左缘且行距 ≤0.025）。"""
            lines = _get_fitz_lines()
            if not lines:
                return None
            head = _caption_head_prefix(cur_text)
            if not head:
                return None
            hl = head.lower()
            cands = []
            for i, ln in enumerate(lines):
                lt = clean_caption_text(str(ln.get("t") or ""))
                if lt.lower().startswith(hl):
                    cands.append((i, ln))
            if not cands:
                return None
            ry0 = float((b.get("rect") or {}).get("y0") or 0)
            i, first = min(cands, key=lambda z: abs(float(z[1].get("y0") or 0) - ry0))
            run = [first]
            x0f = float(first.get("x0") or 0)
            for ln in lines[i + 1:]:
                if float(ln.get("y0") or 0) - float(run[-1].get("y1") or 0) > 0.025:
                    break
                if abs(float(ln.get("x0") or 0) - x0f) > 0.04:
                    break
                lt = clean_caption_text(str(ln.get("t") or ""))
                if not lt or _CAP_HEAD_RE.match(lt):
                    break
                run.append(ln)
            txt = " ".join(clean_caption_text(str(l.get("t") or "")) for l in run).strip()
            if not txt or _caption_placeholder_tokens(txt):
                return None
            if not txt.lower().startswith(hl):
                return None
            if len(txt) < len(clean_caption_text(cur_text)) + 4:
                return None
            rect = {"x0": round(min(float(l.get("x0") or 0) for l in run), 4),
                    "y0": round(min(float(l.get("y0") or 0) for l in run), 4),
                    "x1": round(max(float(l.get("x1") or 0) for l in run), 4),
                    "y1": round(max(float(l.get("y1") or 0) for l in run), 4)}
            return txt, rect

        changed = 0
        for b in targets:
            t = str(b.get("text") or "")
            f = b.get("fig") if isinstance(b.get("fig"), dict) else None
            cur = t if _caption_placeholder_tokens(t) else str((f or {}).get("caption_text") or "")
            rec = _recover_from_fitz(b, cur) if (f is not None or _CAP_HEAD_RE.match(t)) else None
            new_text, new_rect = (rec if rec else (None, None))
            if new_text is None:
                new_text = clean_caption_text(cur)
                if new_text == cur or not new_text:
                    new_text = None
            if new_text:
                if new_text != t:
                    b["text"] = new_text
                    b["raw"] = new_text
                    b["_caption_repaired"] = "fitz" if rec else "placeholder"
                    b["sentences"] = []
                    if new_rect:
                        b["rect"] = dict(new_rect)
                    changed += 1
                if isinstance(f, dict):
                    f["caption_text"] = new_text
                    f["caption_src"] = "fitz_clean" if rec else "placeholder_clean"
        # 可信题注 + caption_anchor:junk → caption_anchor:caption（`锚定:junk` 不对外）
        for b in blocks:
            f = b.get("fig")
            if not isinstance(f, dict):
                continue
            if str(f.get("kind") or "") != "caption_anchor:junk":
                continue
            if str(b.get("role") or "") != "caption":
                continue
            if not _CAP_HEAD_RE.match(str(b.get("text") or "")):
                continue
            f["kind"] = "caption_anchor:caption"
            f["caption_anchor_fixed"] = "junk->caption"
            ct = str(f.get("caption_text") or "")
            if not ct or _caption_placeholder_tokens(ct):
                f["caption_text"] = str(b.get("text") or "")[:200]
            changed += 1
        return changed
    except Exception:
        return 0


def split_caption_after_running_header(blocks: list[dict], lines: list[dict] | None) -> int:
    """把"页眉行 + 题注"粘成的块拆成 页眉(junk) + 独立题注(caption)（v1.54.0 A3）。

    现场（`2611.17320 p17`）：`Learning When Diffusion Language Models Should Regenerate`
    与 `Table 8: Code benchmarks…`（4 行）被 `group_lines` 并成一块 body → 题注不参与表格
    绑定/题注统计，表头/数据行散落。这里按行拆（**只认单行页眉 + 紧跟的 Table/Figure 题注**，
    且题注文本 ≤700 字）：
      · 页眉行 → 原块保留，role=junk（页面装饰）；
      · 题注行 → 新 caption 块（保留原块文本中题注段的逐字拼接，不改字）。
    不写死页号/文档；不触发条件的块原样保留。
    """
    try:
        if not blocks or not lines:
            return 0
        by_n: dict[int, dict] = {}
        for i, l in enumerate(lines):
            try:
                by_n[int(l.get("n", i))] = l
            except Exception:
                by_n[i] = l
        _cap_re = re.compile(
            r"^\s*(?:Fig(?:ure)?\.?|图|TABLE|Table|LISTING)\s*[0-9IVXivx]+"
            r"\s*(?:[:：.．|｜\-–—]|\s+[A-Z0-9(\[])")
        used_ids = {str(b.get("block_id") or "") for b in blocks}
        out: list[dict] = []
        n = 0
        for b in blocks:
            if str(b.get("role") or "") not in ("body", "heading", "affiliation"):
                out.append(b)
                continue
            if b.get("fig") or b.get("tbl") or b.get("junk"):
                out.append(b)
                continue
            lids = [int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()]
            rows = [by_n[i] for i in lids if i in by_n]
            if len(rows) < 2 or len(rows) > 12:
                out.append(b)
                continue
            pre, cap = rows[0], rows[1:]
            pt = str(pre.get("t") or "").strip()
            ct = " ".join(str(l.get("t") or "").strip() for l in cap).strip()
            try:
                py0, py1 = float(pre.get("y0") or 0), float(pre.get("y1") or 0)
                cy0 = float(cap[0].get("y0") or 0)
            except Exception:
                out.append(b)
                continue
            # 页眉条件：单行、贴页顶、短、非完整句；第二行起是 Table/Figure 题注
            if not (py0 < 0.12 and py1 <= cy0 + 0.005 and 0 < len(pt) <= 160
                    and not pt.endswith((".", "。", "!", "?", "！", "？"))):
                out.append(b)
                continue
            if not _cap_re.match(str(cap[0].get("t") or "")):
                out.append(b)
                continue
            if len(cap) > 8 or len(ct) > 700 or not ct:
                out.append(b)
                continue
            # 题注文本：优先从原块文本里切出（保留原有连字符/空格拼接）
            btxt = re.sub(r"\s+", " ", str(b.get("text") or "")).strip()
            ptxt_n = re.sub(r"\s+", " ", pt).strip()
            if btxt.startswith(ptxt_n):
                cap_txt = btxt[len(ptxt_n):].strip()
            else:
                cap_txt = re.sub(r"\s+", " ", ct).strip()
            if not cap_txt or len(cap_txt) > 900:
                out.append(b)
                continue
            _bbox = lambda rs: {"x0": round(min(float(l.get("x0") or 0) for l in rs), 4),
                                "y0": round(min(float(l.get("y0") or 0) for l in rs), 4),
                                "x1": round(max(float(l.get("x1") or 1) for l in rs), 4),
                                "y1": round(max(float(l.get("y1") or 1) for l in rs), 4)}
            bpre = dict(b)
            bpre.update({"text": pt, "raw": pt, "rect": _bbox([pre]),
                         "line_ids": [int(pre.get("n", 0))], "role": "junk",
                         "junk": True, "sentences": [], "_page_header": True})
            bpre.pop("fig", None)
            bpre.pop("tbl", None)
            bpre.pop("unit", None)
            cid = f"{b.get('block_id') or 'b'}-cap"
            while cid in used_ids:
                cid += "x"
            used_ids.add(cid)
            bcap = {"block_id": cid, "role": "caption", "junk": False,
                    "text": cap_txt, "raw": cap_txt, "rect": _bbox(cap),
                    "line_ids": [int(l.get("n", 0)) for l in cap],
                    "sentences": [], "size": b.get("size"), "page": b.get("page"),
                    "p": b.get("p"), "order": b.get("order", 0),
                    "_from_header_caption_split": True}
            out.extend([bpre, bcap])
            n += 1
        if n:
            blocks[:] = out
        return n
    except Exception:
        return 0


def cover_orphan_math_blocks(blocks: list[dict], settings=None, doc_id: str = "",
                             page: int = 0, lines: list[dict] | None = None) -> int:
    """把**落在图卡/公式卡之外**的隐藏数学碎片补成原图卡（v1.54.0 A2）。

    现场（clean 重抽后的 `2611.11238 p3`）：显示公式区与 Figure 3 图区被墨迹检测合并成一张
    `ink:region` 卡（y .5357–.6477），公式 (1)–(5) 在卡内；但最后一行公式 (6)
    `∆= −U(g) ▷ Compute update,` 落在卡下沿之外（y .65–.67）被标成隐藏 figure_text →
    **公式内容既不在卡里也不可见**。这里把"紧邻已有图/公式卡、但未被卡覆盖的数学碎片"
    聚成一张原图卡（`formula_region`），保证公式内容不丢、可回源；可读正文/题注一律不碰。
    """
    try:
        if not blocks:
            return 0
        cards = []
        for b in blocks:
            f = b.get("fig")
            if isinstance(f, dict):
                try:
                    cards.append((float(f["x0"]), float(f["y0"]),
                                  float(f["x1"]), float(f["y1"])))
                except Exception:
                    continue
        if not cards:
            return 0
        cand = []
        for b in blocks:
            if b.get("fig"):
                continue
            role = str(b.get("role") or "")
            if role not in ("figure_text", "junk", "formula"):
                continue
            t = str(b.get("text") or "").strip()
            if len(t) < 4:
                continue
            # 数学碎片或公式标注行（`▷Compute update,` 这类符号引导的标签与公式同属一行区）
            if not (_MATH_OPS_RE.search(t) or re.search(r"[=∂∆∑∫√]", t)
                    or re.match(r"^[▷▶◁◀→←↑↓⇔]", t)):
                continue
            r = b.get("rect") or {}
            try:
                x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]),
                                  float(r["x1"]), float(r["y1"]))
            except Exception:
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            # 已被既有卡**实际覆盖**（中心在卡内，或与卡重叠≥50% 面积）→ 不重复造卡。
            # （旧写法给中心 ±0.01 容差，会把"卡下沿外 0.002"的公式 (6) 误判成已覆盖）
            covered = False
            for fx0, fy0, fx1, fy1 in cards:
                if fx0 <= cx <= fx1 and fy0 <= cy <= fy1:
                    covered = True
                    break
                ix = max(0.0, min(x1, fx1) - max(x0, fx0))
                iy = max(0.0, min(y1, fy1) - max(y0, fy0))
                a = max(1e-9, (x1 - x0) * (y1 - y0))
                if ix * iy >= 0.5 * a:
                    covered = True
                    break
            if covered:
                continue
            near = False
            for fx0, fy0, fx1, fy1 in cards:
                vgap = 0.0 if (y0 <= fy1 + 0.02 and y1 >= fy0 - 0.02) else min(
                    abs(y0 - fy1), abs(fy0 - y1))
                xgap = 0.0 if (x0 <= fx1 + 0.02 and x1 >= fx0 - 0.02) else min(
                    abs(x0 - fx1), abs(fx0 - x1))
                if vgap <= 0.07 and xgap <= 0.16:
                    near = True
                    break
            if not near:
                continue                     # 不紧邻图/公式区：不凭空造卡
            cand.append((b, x0, y0, x1, y1))
        if not cand:
            return 0
        cand.sort(key=lambda c: (c[2], c[1]))
        groups: list[list[tuple]] = []
        for c in cand:
            if groups and c[2] <= max(g[4] for g in groups[-1]) + 0.02:
                groups[-1].append(c)
            else:
                groups.append([c])
        existing_idx = [int((b.get("fig") or {}).get("idx")) for b in blocks
                        if isinstance(b.get("fig"), dict) and (b.get("fig") or {}).get("idx") is not None]
        nxt = (max(existing_idx) + 1) if existing_idx else 0
        made = 0
        for g in groups:
            txt = " ".join(str(c[0].get("text") or "") for c in g)
            if not (_MATH_OPS_RE.search(txt) or re.search(r"[=∂∆∑∫√]", txt)):
                continue
            y0 = min(c[2] for c in g)
            y1 = max(c[4] for c in g)
            x0 = min(c[1] for c in g)
            x1 = max(c[3] for c in g)
            rect = {"x0": round(max(0.0, x0 - 0.02), 4),
                    "y0": round(max(0.0, y0 - 0.004), 4),
                    "x1": round(min(1.0, x1 + 0.02), 4),
                    "y1": round(min(1.0, y1 + 0.008), 4)}
            # 公式编号（`(6)`）常被 chrome 过滤掉、不在块里；若紧邻本 y 带且在本卡右缘外
            # 0.09 内，扩卡右缘把它一起载入原图（否则用户看到公式缺编号）。
            try:
                for ln in (lines or []):
                    lt = str(ln.get("t") or "").strip()
                    if not re.fullmatch(r"\(\d{1,2}\)", lt):
                        continue
                    ly0, ly1 = float(ln.get("y0") or 0), float(ln.get("y1") or 0)
                    lx0, lx1 = float(ln.get("x0") or 0), float(ln.get("x1") or 0)
                    if ly1 < rect["y0"] - 0.012 or ly0 > rect["y1"] + 0.012:
                        continue
                    if rect["x1"] - 0.01 <= lx0 <= rect["x1"] + 0.09:
                        rect["x1"] = round(min(1.0, lx1 + 0.008), 4)
            except Exception:
                pass
            if rect["y1"] - rect["y0"] < 0.012:
                continue
            # 不得压住可读正文/题注块（公式卡只承载隐藏数学碎片）
            clash = False
            for ob in blocks:
                if ob.get("fig") or ob.get("junk"):
                    continue
                if str(ob.get("role") or "") not in ("body", "heading", "caption",
                                                     "reference", "affiliation"):
                    continue
                orr = ob.get("rect") or {}
                try:
                    ox0, oy0, ox1, oy1 = (float(orr["x0"]), float(orr["y0"]),
                                          float(orr["x1"]), float(orr["y1"]))
                except Exception:
                    continue
                ix = max(0.0, min(rect["x1"], ox1) - max(rect["x0"], ox0))
                iy = max(0.0, min(rect["y1"], oy1) - max(rect["y0"], oy0))
                oa = max(1e-9, (ox1 - ox0) * (oy1 - oy0))
                ra = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
                if ix * iy > 0.12 * ra or ix * iy > 0.20 * oa:
                    clash = True
                    break
            if clash:
                continue
            f = {"idx": nxt, "x0": rect["x0"], "y0": rect["y0"],
                 "x1": rect["x1"], "y1": rect["y1"],
                 "kind": "formula_region", "formula_region": True, "no_caption": True}
            card = {"role": "figure", "unit": "figure", "text": "", "raw": "",
                    "junk": False, "sentences": [], "block_id": f"fm{nxt}",
                    "order": 0, "size": 10.0, "page": page, "p": page,
                    "rect": dict(rect), "fig": f, "_formula_image": True,
                    "_orphan_formula": True,
                    "line_ids": [int(x) for c in g for x in (c[0].get("line_ids") or [])
                                 if str(x).isdigit()]}
            for c in g:
                c[0]["_formula_absorbed"] = True
                c[0]["_hidden_inside_figure"] = True
                if str(c[0].get("role") or "") not in ("figure_text", "figure"):
                    c[0]["role"] = "figure_text"
                c[0]["junk"] = False
            if settings is not None and doc_id:
                try:
                    from labs_reading import figures as _figs
                    _out = _figs.crop_region(settings, doc_id, int(page), nxt, rect)
                    if _out is not None:
                        f["img"] = _out.name
                except Exception as e:                     # noqa: BLE001
                    f["img_error"] = f"{type(e).__name__}: {str(e)[:80]}"
            first = min(blocks.index(c[0]) for c in g)
            blocks.insert(first, card)
            nxt += 1
            made += 1
        if made:
            for i, b in enumerate(blocks):
                b["order"] = i
        return made
    except Exception:
        return 0


def rescue_absorbed_prose(blocks: list[dict]) -> int:
    """把被"相邻图内文字"规则误吸成 junk 的**正文段**还回 body（v1.54.0 A2）。

    现场（clean 重抽后的 `2611.11238 p3`）：公式区上方紧贴的 run-in 引导段
    `A close look at asynchronous pipelining Writing the asynchronous pipeline computation for
    a generic stage and a single micro-batch reveals its characteristic structure:`（2 行、
    高 0.029≤0.03、面积<0.03）被 figbind 的 `absorb_adjacent_table_text` 判成图内文字并
    `absorbed_into_fig`；但它的正文特征（宽、字号、字母占比、长词数）都成立，且图卡最终
    几何已不再覆盖它。这里按排版事实放回正文（幂等；只处理带 `absorbed_into_fig` 的块）。
    """
    try:
        body = [b for b in blocks or []
                if str(b.get("role") or "") in ("body", "heading") and not b.get("junk")
                and (b.get("rect") or {})]
        if not body:
            return 0
        widths = sorted(float(b["rect"]["x1"]) - float(b["rect"]["x0"]) for b in body)
        sizes = sorted(float(b.get("size") or 0) for b in body if float(b.get("size") or 0) > 0)
        wmed = widths[len(widths) // 2] if widths else 0.0
        smed = sizes[len(sizes) // 2] if sizes else 0.0
        fig_boxes = []
        for b in blocks or []:
            f = b.get("fig")
            if isinstance(f, dict):
                try:
                    fig_boxes.append((float(f["x0"]), float(f["y0"]),
                                      float(f["x1"]), float(f["y1"])))
                except Exception:
                    continue
        n = 0
        for b in blocks or []:
            if b.get("fig") or "absorbed_into_fig" not in b:
                continue
            if str(b.get("role") or "") not in ("junk", "table", "body"):
                continue
            t = str(b.get("text") or "").strip()
            if len(t) < 40:
                continue
            r = b.get("rect") or {}
            try:
                x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]),
                                  float(r["x1"]), float(r["y1"]))
                sz = float(b.get("size") or 0)
            except Exception:
                continue
            w = x1 - x0
            if wmed > 0 and w < 0.60 * wmed:
                continue
            if smed > 0 and abs(sz - smed) > 0.6:
                continue
            na = sum(1 for ch in t if ch.isalpha())
            nd = sum(1 for ch in t if ch.isdigit())
            if na / len(t) < 0.70 or nd / len(t) > 0.10:
                continue
            if len(re.findall(r"[A-Za-z]{2,}", t)) < 5:
                continue
            # 图卡最终几何仍覆盖它（中心在图内）→ 由卡承载，不放回
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if any(fx0 - 0.01 <= cx <= fx1 + 0.01 and fy0 - 0.01 <= cy <= fy1 + 0.01
                   for fx0, fy0, fx1, fy1 in fig_boxes):
                continue
            b["role"] = "body"
            b["junk"] = False
            b["_released_from_absorbed"] = True
            b["sentences"] = []
            n += 1
        return n
    except Exception:
        return 0


def fragment_region_fallback(blocks: list[dict], settings=None, doc_id: str = "",
                             page: int = 0) -> int:
    """高风险页的**碎片/乱序区域检测 + 原页区域裁图卡兜底**（v1.54.0 A2）。

    仅当页具备高风险结构（≥2 张公式原图卡 或 ≥10 个隐藏图内块）且存在连续不可读
    碎块时触发：把碎块隐藏（保留原文/行号 → 可回源）并生成一张 `fig.kind=fragment_region`
    的原页裁图卡承载该区域；可读正文/标题保持原样。
    返回新建的区域卡数量（0 = 未触发）。
    """
    try:
        if not blocks:
            return 0
        n_form = sum(1 for b in blocks if b.get("_formula_image"))
        n_hid = sum(1 for b in blocks if b.get("_hidden_inside_figure")
                    or str(b.get("role") or "") == "figure_text")
        if n_form < 2 and n_hid < 15:
            return 0                      # 非高风险页：不做区域图卡兜底
        # 候选 = 可见、非图、非题注/参考文献/标题块
        cand = []
        for b in blocks:
            if b.get("fig") or b.get("junk") or b.get("_hidden_inside_figure"):
                continue
            if str(b.get("role") or "") in ("figure", "figure_text", "junk", "caption",
                                            "reference", "title"):
                continue
            r = b.get("rect") or {}
            try:
                y0, y1 = float(r["y0"]), float(r["y1"])
                x0, x1 = float(r["x0"]), float(r["x1"])
            except Exception:
                continue
            t = str(b.get("text") or "").strip()
            if not t:
                continue
            cand.append({"b": b, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                         "ev": _block_fragment_evidence(b)})
        if len(cand) < 2:
            return 0
        cand.sort(key=lambda c: (c["y0"], c["x0"]))
        anchors = [c for c in cand if c["ev"]]
        if len(anchors) < 2:
            return 0                      # 至少两处不可读碎块才算"连续碎片区域"
        # 必须存在**乱序/重叠**证据（两可见块 y 重叠且 x 重叠）：正常图内标签是分开排布的，
        # 不会互相压叠；这一闸把 187 个"仅图内标签被误判碎片"的页降到 22 个高风险页。
        _ov = False
        for _i, _a in enumerate(cand):
            for _b in cand[_i + 1:]:
                _iy = min(_a["y1"], _b["y1"]) - max(_a["y0"], _b["y0"])
                _ix = min(_a["x1"], _b["x1"]) - max(_a["x0"], _b["x0"])
                if _iy > 0.3 * min(_a["y1"] - _a["y0"], _b["y1"] - _b["y0"]) and _ix > 0.08:
                    _ov = True
                    break
            if _ov:
                break
        if not _ov:
            return 0
        # 只在**碎片锚点**上聚簇（y 间隙 ≤0.06）；再把落在锚点 y 区间内的可见块一并纳入。
        # 这样干净的上/下正文段（如正文首段/小节标题）不会被连坐吞掉。
        aclusters: list[list[dict]] = []
        for c in anchors:
            if aclusters and c["y0"] <= max(x["y1"] for x in aclusters[-1]) + 0.06:
                aclusters[-1].append(c)
            else:
                aclusters.append([c])
        existing_idx = [int((b.get("fig") or {}).get("idx")) for b in blocks
                        if isinstance(b.get("fig"), dict) and (b.get("fig") or {}).get("idx") is not None]
        nxt = (max(existing_idx) + 1) if existing_idx else 0
        made = 0
        for acl in aclusters:
            cy0 = min(c["y0"] for c in acl)
            cy1 = max(c["y1"] for c in acl)
            # 单锚点且证据弱/文本短 → 不兜底（避免误伤单行脚注/普通短句）
            if len(acl) == 1 and not (acl[0]["ev"].startswith(("numeric=", "repeat="))
                                      and len(str(acl[0]["b"].get("text") or "").split()) >= 8):
                continue
            # 簇成员 = 落在锚点 y 区间内的可见块（含区间内的非锚点块，它们与碎块同带、同样不可信）
            cl = [c for c in cand if c["y0"] >= cy0 - 0.012 and c["y1"] <= cy1 + 0.012]
            if not any(c["ev"] for c in cl):
                continue
            y0 = min(c["y0"] for c in cl)
            y1 = max(c["y1"] for c in cl)
            x0 = min(c["x0"] for c in cl)
            x1 = max(c["x1"] for c in cl)
            # 不跨出页面；x 用正文带（0.08–0.96）保证图卡覆盖完整行
            rect = {"x0": round(max(0.0, min(x0, 0.085) - 0.005), 4),
                    "y0": round(max(0.0, y0 - 0.004), 4),
                    "x1": round(min(1.0, max(x1, 0.94) + 0.005), 4),
                    "y1": round(min(1.0, y1 + 0.006), 4)}
            if rect["y1"] - rect["y0"] < 0.02:
                continue
            # 隐藏簇内块（保留原文/line_ids → 可回源）
            for c in cl:
                b = c["b"]
                b["_fragment_absorbed"] = True
                b["_hidden_inside_figure"] = True
                b["role"] = "figure_text"
                b["junk"] = False
                b["_fragment_ev"] = c["ev"] or "cluster"
            # 原页区域裁图卡
            f = {"idx": nxt, "x0": rect["x0"], "y0": rect["y0"],
                 "x1": rect["x1"], "y1": rect["y1"],
                 "kind": "fragment_region", "fragment_region": True, "no_caption": True}
            card = {"role": "figure", "unit": "figure", "text": "", "raw": "",
                    "junk": False, "sentences": [], "block_id": f"fr{nxt}",
                    "order": 0, "size": 10.0, "page": page, "p": page,
                    "rect": dict(rect), "fig": f, "_fragment_image": True,
                    "line_ids": [int(x) for c in cl for x in (c["b"].get("line_ids") or [])
                                 if str(x).isdigit()]}
            if settings is not None and doc_id:
                try:
                    from labs_reading import figures as _figs
                    _out = _figs.crop_region(settings, doc_id, int(page), nxt, rect)
                    if _out is not None:
                        f["img"] = _out.name
                except Exception as e:                     # noqa: BLE001
                    f["img_error"] = f"{type(e).__name__}: {str(e)[:80]}"
            # 插到簇内第一块的位置，保持阅读顺序
            first = min(blocks.index(c["b"]) for c in cl)
            blocks.insert(first, card)
            nxt += 1
            made += 1
        if made:
            for i, b in enumerate(blocks):
                b["order"] = i
        return made
    except Exception:
        return 0


def absorb_figure_text(blocks: list[dict]) -> None:
    """把落在图卡矩形内的**图内文字块**收进卡里（标 junk，不再单独成卡）。

    v1.18.0（R17-①）：从 `page_blocks` 里抽出来，因为绑定路径改成"收尾题注守卫之后"，
    需要**绑定后再吸一次**；抽成函数避免两处逻辑漂移（v1.13.0 的 T7c 原始规则不变）：
      · 面积重叠 ≥60% 才算"在图里"；
      · 题注块不算垃圾（Piper p5 的 `Fig. 1: …` 贴着大图，曾因此丢掉整张卡的题注）；
      · 块的句末标点 ≥2 且长度 >120 视为正文段，保留。
    """
    try:
        figs = [b for b in blocks if b.get("unit") == "figure" and b.get("fig")]
        if not figs:
            return
        for _b in blocks:
            if _b.get("unit") == "figure" or _b.get("role") in ("heading", "title"):
                continue
            r = _b.get("rect") or {}
            if not r:
                continue
            for fb in figs:
                f = fb["fig"]
                ix = max(0.0, min(float(r.get("x1", 0)), float(f.get("x1", 1)))
                         - max(float(r.get("x0", 0)), float(f.get("x0", 0))))
                iy = max(0.0, min(float(r.get("y1", 0)), float(f.get("y1", 1)))
                         - max(float(r.get("y0", 0)), float(f.get("y0", 0))))
                area = max(1e-9, (float(r.get("x1", 0)) - float(r.get("x0", 0)))
                           * (float(r.get("y1", 0)) - float(r.get("y0", 0))))
                if (ix * iy) / area >= 0.6:
                    t = (_b.get("text") or "").strip()
                    if _CAPTION_HEAD_RE.match(t):
                        break
                    _sent = sum(t.count(ch) for ch in ".。!！?？")
                    if len(t) <= 120 or _sent <= 1:
                        _b["role"] = "junk"
                        _b["junk"] = True
                    break
    except Exception:
        pass


def caption_guard(blocks: list[dict]) -> int:
    """**题注不许被吞成 junk**（v1.37.0 续修 · R3f，安全网，幂等）。

    全库 lv 升到 25（行抽取口径变更）后，`qa tasks` 的 W31 立刻抓到三处
    "Figure/Algorithm 题注被判 junk 清掉"：
      · `ml.serving/2605.21100 p10`（Figure 13，左栏 2 行）
      · `ml.serving/2609.25451 p4`（Figure 2，左栏 5 行）
      · `ml.efficiency/2306.14048 p6`（Algorithm 1 行）
    这三块的 rect 都被挂上了 `fig={idx: None, ...}`（**一个已经被撤掉的卡**的残留），
    随后在卡相关工序里被当"卡内碎片"改判 junk。根因在卡绑定/撤卡链路
    （`fig.idx=None` 的卡不该再影响角色），本轮先把**可判定的不变量**钉住：
    文本以 `Figure/Table/Algorithm N` 开头 ⇒ 只能是 caption，不能是 junk。

    放在模块级并**同时作用于缓存命中的块**（见 `page_blocks`），这样不需要为它
    整体失效 blocks 缓存（全库重建一次要 70+ 分钟）。
    """
    n = 0
    try:
        for b in blocks or []:
            if b.get("role") != "junk":
                continue
            if _CAPTION_HEAD_RE.match(str(b.get("text") or "").strip()):
                b["role"] = "caption"
                b["junk"] = False
                n += 1
    except Exception:
        return n
    return n


# 真题注的头部形态：标签后**必须跟分隔符**（`.` `:` `|` `—` `–` `-`）。
# 反例（实测 FEA p4）：`Fig. 5 (a) and fig.5 (b) show the dynamic responses difference …`
# —— 以 `Fig.` 开头、也贴着图卡，但标签后面直接是 `(a)`，是**正文句**在引用图 5。
_CAPTION_HEAD_PUNCT = re.compile(
    r"^\s*(?:fig(?:ure)?\.?\s*\d+[a-z]?|table\s+[IVXL\d]+[a-z]?|algorithm\s*\d+|"
    r"scheme\s*\d+|chart\s*\d+)"
    r"\s*(?:[.:|｜]|[—–-])\s*", re.I)


def looks_like_caption_head(text: str) -> bool:
    """这段文字是不是"题注式开头"（标签 + 分隔符）。"""
    return bool(_CAPTION_HEAD_PUNCT.match(str(text or "")))


def decouple_card_from_body(blocks: list[dict], *, max_cover: float = 0.10) -> int:
    """**图卡不许挂在正文块上**：卡区与块文本几乎不重叠时把卡摘出来（第四十五轮 · A-3，默认关）。

    实测事故（`unclassified/low-power-edge-detection-…` p2）：
      `blocks[0]` 的 `role=body`、文本是正文首句
      「Previous eNVMs-based edge detectors need convolution operations …」，
      却挂着 `fig={x0:0.063, y0:0.046, x1:0.947, y1:0.430, idx:0}`（跨满页的通栏大图，在页面上半部），
      而块自身的文本在下半部 ⇒ 用户看到"fig1 未识别"（图卡没出现在它该在的位置）（阅读器 ⑥）。

    判据（只搬卡，不改角色，最保守）：
      · 块是 `body` 且带 `fig`（有整数 `idx`）；
      · 卡矩形与块矩形的**重叠面积 / 块面积 < `max_cover`**（默认 10%）；
      · 找"真正覆盖卡区"的块（`caption`/`figure`，重叠占卡面积 ≥50%）⇒ 把卡移交过去；
        找不到 ⇒ 在正文块**之前**插一个 `role=figure` 的空文本块承载这张卡。
    开关：`ZJNOTE_CARD_DECOUPLE=1`。幂等：搬完后正文块不再带 `fig`。
    """
    if not _env_on("ZJNOTE_CARD_DECOUPLE", "0"):
        return 0

    def _r(x):
        r = (x or {}).get("rect") or {}
        try:
            return (float(r.get("x0") or 0), float(r.get("y0") or 0),
                    float(r.get("x1") or 1), float(r.get("y1") or 1))
        except Exception:
            return None

    def _cover(inner, outer) -> float:
        ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
        iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
        area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return (ix * iy) / area

    n = 0
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if str(b.get("role") or "") != "body":
            i += 1
            continue
        fig = b.get("fig")
        if not isinstance(fig, dict) or fig.get("idx") is None:
            i += 1
            continue
        try:
            fr = (float(fig.get("x0") or 0), float(fig.get("y0") or 0),
                  float(fig.get("x1") or 1), float(fig.get("y1") or 1))
        except Exception:
            i += 1
            continue
        rb = _r(b)
        if rb is None or _cover(rb, fr) >= max_cover:
            i += 1
            continue                    # 卡确实压在正文块里 ⇒ 不动（例如图内文字块）
        target = None
        for b2 in blocks:
            if b2 is b or str(b2.get("role") or "") not in ("caption", "figure"):
                continue
            r2 = _r(b2)
            if r2 is not None and _cover(fr, r2) >= 0.5:
                target = b2
                break
        if target is not None:
            if not target.get("fig"):
                target["fig"] = fig
            b.pop("fig", None)
            b["_card_moved_to"] = target.get("block_id")
        else:
            nb = {"role": "figure", "text": "",
                  "fig": fig,
                  "rect": {"x0": fr[0], "y0": fr[1], "x1": fr[2], "y1": fr[3]},
                  "block_id": f"{b.get('block_id') or 'b'}-fig",
                  "size": b.get("size"), "page": b.get("page"), "p": b.get("p")}
            b.pop("fig", None)
            b["_card_moved_to"] = nb["block_id"]
            blocks.insert(i, nb)
            i += 1                      # 跳过新插入的块
        n += 1
        i += 1
    return n


def split_figure_text_blocks(blocks: list[dict], lines: list[dict] | None,
                             *, cover: float = 0.8, line_inside: float = 0.6) -> int:
    """**把图卡内部的标签从正文块里拆出去**（第四十五轮 · ⑥，开关默认关）。

    实测事故（`unclassified/low-power-edge-detection-…` p2）：`blocks[0]` 是 `role=body`，
    rect `(0.132–0.898 × 0.130–0.415)` **整个落在**图卡矩形 `(0.063–0.947 × 0.046–0.430)` 里，
    文本却是「Previous eNVMs-based edge detectors need convolution operations
    Convolution output Convolution output Accuracy<100% …」——**正文首句 + 图内标签混在一块**。
    用户看到的是"fig1 未识别"（图卡没出现在该出现的位置）与"图注串味"。

    为什么搬卡（A-3）修不了：卡没挂错，是**行**被混进了同一块。

    做法（按行级几何拆，只拆不改字）：
      1. 取块的 `line_ids` → 映射到本页 `lines`（`n` 字段）；
      2. 逐行判断是否落在该 `fig` 矩形内（覆盖 ≥`line_inside`）；
      3. **连续的前导"行外"行**留在原块（通常 1–2 行正文）；
      4. 其余"行内"行拆成新块 `role="figure_text"`（`translate.py` 会跳过它，不翻成正文）；
      5. 两块按原行序拼回 `text`，`block_id` 用 `<原id>-ft`，`sentences` 清空待重切。
    整块被覆盖 ≥`cover` 才动手（低于此说明是"卡压正文"，交给 A-3 的判据）。
    开关：`ZJNOTE_FIGTEXT_SPLIT=1`。
    """
    if not _env_on("ZJNOTE_FIGTEXT_SPLIT", "1") or not blocks or not lines:
        return 0
    by_n: dict[int, dict] = {}
    for i, l in enumerate(lines):
        try:
            by_n[int(l.get("n", i))] = l
        except Exception:
            by_n[i] = l

    def _rect_of(x) -> tuple | None:
        r = (x or {}).get("rect") or {}
        try:
            return (float(r.get("x0") or 0), float(r.get("y0") or 0),
                    float(r.get("x1") or 1), float(r.get("y1") or 1))
        except Exception:
            return None

    def _cover(inner, outer) -> float:
        ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
        iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
        area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
        return (ix * iy) / area

    n = 0
    for b in list(blocks):
        if str(b.get("role") or "") != "body":
            continue
        rb = _rect_of(b)
        if rb is None:
            continue
        fr = None
        fig = b.get("fig")
        if isinstance(fig, dict) and fig.get("idx") is not None:
            try:
                fr = (float(fig.get("x0") or 0), float(fig.get("y0") or 0),
                      float(fig.get("x1") or 1), float(fig.get("y1") or 1))
            except Exception:
                fr = None
        if fr is None:
            continue
        if _cover(rb, fr) < cover:
            continue                      # 卡只压住一部分 ⇒ 不是"块整个在图里"，交给 A-3
        ids = [int(x) for x in (b.get("line_ids") or [])]
        rows = [by_n[i] for i in ids if i in by_n]
        if len(rows) < 3:
            continue
        flags = []
        for l in rows:
            lr = (float(l.get("x0") or 0), float(l.get("y0") or 0),
                  float(l.get("x1") or 0), float(l.get("y1") or 0))
            flags.append(_cover(lr, fr) >= line_inside)
        if not any(flags):
            continue                      # 全在外：这条 rect 其实不覆盖它的行（交给别的判据）
        if all(flags):
            # 整块行都在图卡里 ⇒ 这就是**图内文字**（实测 FF p2：图占满页面上半部，
            # 块里那句 "Previous eNVMs-based edge detectors need convolution operations"
            # 其实是图内面板的标题，和 `Convolution output` / `Accuracy<100%` 同类）。
            # 换成 `figure_text` 后它不再被当正文翻译，也不会与图注串味。
            b["role"] = "figure_text"
            b["sentences"] = []
            b["_whole_figure_text"] = True
            n += 1
            continue
        head = 0
        while head < len(flags) and not flags[head]:
            head += 1
        if head == 0:
            continue                      # 首行就在图里 ⇒ 整块都是图内文字，另有 pass 处理
        keep, rest = rows[:head], rows[head:]
        # 第四十五轮（第 34 轮的教训落地成守卫）：**拆块必须不改变文字**。
        # 块的 `text` 是 `"\n".join(行文本)`，且连字符跨行合并（`accu-`+`rate`→`accurate`）
        # 是在**行级**做的；用空格重组可能改变字符（实测"机构行拆分"实验里 OP:1 −5、IC:2 +8）。
        # 所以这里先做**去空白逐字比对**，不相等就**不拆**（宁可不修，也不能改字）。
        _keep_txt = " ".join((l.get("t") or "").strip() for l in keep).strip()
        _rest_txt = " ".join((l.get("t") or "").strip() for l in rest).strip()
        _norm = lambda x: re.sub(r"\s+", "", str(x or ""))       # noqa: E731
        if _norm(str(b.get("text") or "")) != _norm(_keep_txt + _rest_txt):
            continue
        b["text"] = _keep_txt
        b["line_ids"] = ids[:head]
        b["sentences"] = []
        nb = {"role": "figure_text", "text": _rest_txt,
              "line_ids": ids[head:], "sentences": [],
              "block_id": f"{b.get('block_id') or 'b'}-ft",
              "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
              "rect": {"x0": min(float(l.get("x0") or 0) for l in rest),
                       "y0": min(float(l.get("y0") or 0) for l in rest),
                       "x1": max(float(l.get("x1") or 0) for l in rest),
                       "y1": max(float(l.get("y1") or 0) for l in rest)},
              "_from_figure_split": True}
        blocks.insert(blocks.index(b) + 1, nb)
        n += 1
    return n







def trim_table_caption_headers(blocks: list[dict]) -> int:
    """v1.53.4（P1）：`Table N:` 题注块若被并入表头碎片（Qwen p15 的 Metric/Tool Used…），
    只保留题注首行（表头已由表卡/raw 承载），避免题注卡混入表头（视觉 P1）。"""
    n = 0
    try:
        for b in blocks or []:
            if b.get("fig") or b.get("tbl") or str(b.get("role") or "") not in ("affiliation", "caption", "body"):
                continue
            t = str(b.get("text") or "").strip()
            if not re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+\s*[:：|｜]", t):
                continue
            lines = [x.strip() for x in t.splitlines() if x.strip()]
            if len(lines) < 2:
                continue
            rest = lines[1:]
            # 其余行都是短表头样（≤8 词、无句末标点、含表头词/↑↓指标）
            _hdr_words = ("metric", "tool", "model", "params", "accuracy", "score", "pass", "result",
                          "benchmark", "length", "↑", "↓", "↑", "↓")
            if all(len(x.split()) <= 8 and not re.search(r"[.!?。！？]\s*$", x)
                   and any(w in x.lower() for w in _hdr_words) for x in rest):
                b["text"] = lines[0]
                b["sentences"] = []
                if str(b.get("role") or "") == "affiliation":
                    b["role"] = "caption"
                n += 1
        return n
    except Exception:
        return 0



def _absorb_blocks_into_rects(blocks: list[dict], lines, rects: list[dict]) -> int:
    """把与给定矩形（公式原图带）重叠的 body 行拆出/隐藏：行内→figure_text，行外保留正文。"""
    if not blocks or not rects:
        return 0
    by_n = {}
    for i, l in enumerate(lines or []):
        try:
            by_n[int(l.get("n", i))] = l
        except Exception:
            by_n[i] = l

    def _cov(r, c):
        ix = max(0.0, min(r[2], c["x1"]) - max(r[0], c["x0"]))
        iy = max(0.0, min(r[3], c["y1"]) - max(r[1], c["y0"]))
        a = max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))
        return (ix * iy) / a

    n = 0
    for b in list(blocks):
        role = str(b.get("role") or "")
        if role not in ("body", "formula") or b.get("fig") or b.get("_hidden_inside_figure"):
            continue
        r = b.get("rect") or {}
        try:
            rb = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
        except Exception:
            continue
        hit = None
        for c in rects:
            if _cov(rb, c) >= 0.25:
                hit = c; break
        if hit is None:
            continue
        ids = [int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()]
        rows = [by_n[i] for i in ids if i in by_n]
        if len(rows) >= 2:
            flags = []
            for l in rows:
                lr = (float(l.get("x0") or 0), float(l.get("y0") or 0),
                      float(l.get("x1") or 0), float(l.get("y1") or 0))
                flags.append(any(_cov(lr, c) >= 0.6 for c in rects))
            if any(flags) and not all(flags):
                keep = [l for l, fl in zip(rows, flags) if not fl]
                drop = [l for l, fl in zip(rows, flags) if fl]
                _kt = " ".join(str(l.get("t") or "").strip() for l in keep).strip()
                _dt = " ".join(str(l.get("t") or "").strip() for l in drop).strip()
                _norm = lambda x: re.sub(r"\s+", "", str(x or ""))  # noqa: E731
                if _kt and _dt and _norm(str(b.get("text") or "")) == _norm(_kt + _dt):
                    b["text"] = _kt
                    b["line_ids"] = [int(l.get("n")) for l in keep if l.get("n") is not None]
                    b["rect"] = {"x0": min(float(l.get("x0") or 0) for l in keep),
                                 "y0": min(float(l.get("y0") or 0) for l in keep),
                                 "x1": max(float(l.get("x1") or 0) for l in keep),
                                 "y1": max(float(l.get("y1") or 0) for l in keep)}
                    b["sentences"] = []
                    blocks.insert(blocks.index(b) + 1, {
                        "role": "figure_text", "text": _dt,
                        "line_ids": [int(l.get("n")) for l in drop if l.get("n") is not None],
                        "sentences": [], "block_id": f"{b.get('block_id') or 'b'}-fx",
                        "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
                        "rect": {"x0": min(float(l.get("x0") or 0) for l in drop),
                                 "y0": min(float(l.get("y0") or 0) for l in drop),
                                 "x1": max(float(l.get("x1") or 0) for l in drop),
                                 "y1": max(float(l.get("y1") or 0) for l in drop)},
                        "junk": False, "_hidden_inside_figure": True, "_formula_overlap": True})
                    n += 1
                    continue
                # 归一化比对失败但正文以公式行结尾（p30 尾黏 `(o|q)A_i,clip`）：按后缀切
                if _dt and _norm(str(b.get("text") or "")).endswith(_norm(_dt)):
                    _raw_t = str(b.get("text") or "").rstrip()
                    _cut_t = _raw_t[: max(0, len(_raw_t) - len(_dt))].rstrip()
                    if _cut_t and len(_cut_t) >= 8:
                        b["text"] = _cut_t
                        b["line_ids"] = [int(l.get("n")) for l in keep if l.get("n") is not None]
                        b["rect"] = {"x0": min(float(l.get("x0") or 0) for l in keep),
                                     "y0": min(float(l.get("y0") or 0) for l in keep),
                                     "x1": max(float(l.get("x1") or 0) for l in keep),
                                     "y1": max(float(l.get("y1") or 0) for l in keep)}
                        b["sentences"] = []
                        blocks.insert(blocks.index(b) + 1, {
                            "role": "figure_text", "text": _dt,
                            "line_ids": [int(l.get("n")) for l in drop if l.get("n") is not None],
                            "sentences": [], "block_id": f"{b.get('block_id') or 'b'}-fx",
                            "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
                            "rect": {"x0": min(float(l.get("x0") or 0) for l in drop),
                                     "y0": min(float(l.get("y0") or 0) for l in drop),
                                     "x1": max(float(l.get("x1") or 0) for l in drop),
                                     "y1": max(float(l.get("y1") or 0) for l in drop)},
                            "junk": False, "_hidden_inside_figure": True, "_formula_overlap": True})
                        n += 1
                        continue
        # 仅“整块几乎都在公式带内”（QKT / 公式碎行）才隐藏；正文与公式带部分重叠时保持正文
        # （p8 "For the attention queries…" 曾被误隐藏 → 丢失正文）。
        if _cov(rb, hit) >= 0.6:
            b["_hidden_inside_figure"] = True
            b["role"] = "figure_text"
            b["junk"] = False
            n += 1
    return n


def formula_cards_to_images(blocks: list[dict], settings=None, doc_id: str = "", page: int = 0, lines=None) -> int:
    """v1.53.4（P0-05 终修）：公式**原图卡**——公式文本含数学斜体/上标/分式，浏览器字体缺字会成 □，
    按 y/x 拼行也难还原分式/上下标顺序；因此把公式整块渲染为原图卡（原始公式图像，可读、无 □、
    无重复），角色 `figure`+`fig`（crop 走既有图卡管线）；文本清空，不再进翻译/对照/正文。
    仅用于 `_formula_from_group`（(26)-(28)、Attention…、p7/p8 公式组）；单个小符号仍留文本/skip。
    """
    if not blocks:
        return 0
    try:
        from labs_reading import figures as _figs
        used = [int((b.get("fig") or {}).get("idx")) for b in blocks
                if isinstance(b.get("fig"), dict) and (b.get("fig") or {}).get("idx") is not None]
        nxt = (max(used) + 1) if used else 0
        n = 0
        for b in list(blocks):
            if str(b.get("role") or "") != "formula" or not b.get("_formula_from_group"):
                continue
            t = str(b.get("text") or "")
            if len(t) < 24:
                continue
            # 无任何数学运算符的“公式组”是图内乱码/残片（p14/p15）→ 不渲染原图卡，直接 junk
            if not re.search(r"[=≤≥≈≠∑∫∏√∞∂∇×·±→←↔∈∉⊂⊃∪∩α-ωΑ-Ω]|\^|_\{|\\[A-Za-z]+", t):
                b["role"] = "junk"; b["junk"] = True; b["_control_garbage"] = True
                continue
            r = b.get("rect") or {}
            try:
                y0, y1 = float(r["y0"]), float(r["y1"])
            except Exception:
                continue
            # 公式带：整栏宽 + 上下 0.008，确保 `) V`/`(1)`/编号/where 都在原图里
            # 公式带：整栏宽；顶只留 0.004（不切上一行正文），底扩 0.03 但不越过下方正文/标题
            _limit = 1.0
            for _o in blocks:
                if _o is b or _o.get("fig") or str(_o.get("role") or "") not in ("body", "heading", "caption", "affiliation"):
                    continue
                _orr = _o.get("rect") or {}
                try:
                    _oy0 = float(_orr.get("y0") or 0); _ox0, _ox1 = float(_orr.get("x0") or 0), float(_orr.get("x1") or 1)
                except Exception:
                    continue
                if _oy0 > y1 - 0.002 and _ox1 > 0.10 and _ox0 < 0.90:
                    _limit = min(_limit, _oy0 - 0.003)
            _y1 = min(1.0, y1 + 0.030, _limit)
            if _y1 < y1 + 0.006:
                _y1 = min(1.0, y1 + 0.006)
            rect = {"x0": 0.085, "y0": round(max(0.0, y0 - 0.004), 4),
                    "x1": 0.94, "y1": round(_y1, 4)}
            idx = nxt; nxt += 1
            f = {"idx": idx, "x0": rect["x0"], "y0": rect["y0"], "x1": rect["x1"], "y1": rect["y1"],
                 "kind": "formula_region", "formula_region": True, "no_caption": True}
            b["role"] = "figure"; b["unit"] = "figure"; b["fig"] = f
            # 公式原图卡不再携带 table 标记（p15 图/公式带被 tablepipe 贴了 tbl → A/B 误算残表页）
            b.pop("tbl", None); b.pop("table", None); b.pop("unit_table", None)
            # 原图卡不再携带公式文本（否则 A/B 会把它当“图内文字泄漏卡”；文本仅留私有字段审计）
            b["text"] = ""; b["raw"] = ""
            b["_formula_image"] = True
            b["_formula_src_text"] = t
            try:
                if settings is not None and doc_id:
                    _out = _figs.crop_region(settings, doc_id, page, idx, rect)
                    try:
                        from pathlib import Path as _Pth
                        import hashlib as _hl
                        _pth = _Pth(_out) if _out else None
                        if _pth is not None and _pth.is_file():
                            f["img"] = _pth.name
                            f["img_sha"] = _hl.sha1(_pth.read_bytes()).hexdigest()[:8]
                    except Exception:
                        pass
            except Exception as e:
                f["img_error"] = f"{type(e).__name__}: {str(e)[:80]}"
            n += 1
        rects = [b.get("fig") for b in blocks if b.get("_formula_image") and isinstance(b.get("fig"), dict)]
        try:
            _absorb_blocks_into_rects(blocks, lines, rects)
        except Exception:
            pass
        # 公式原图卡按 y 回到阅读顺序（p30 导语在公式前；q40 A.2.2 同类）
        try:
            for b in [x for x in blocks if x.get("_formula_image")]:
                r = b.get("rect") or {}
                by = float(r.get("y0") or 0)
                bx0, bx1 = float(r.get("x0") or 0), float(r.get("x1") or 1)
                blocks.remove(b)
                at = len(blocks)
                for j, o in enumerate(blocks):
                    orr = o.get("rect") or {}
                    try:
                        oy = float(orr.get("y0") or 0); ox0, ox1 = float(orr.get("x0") or 0), float(orr.get("x1") or 1)
                    except Exception:
                        continue
                    if ox1 > bx0 and ox0 < bx1 and oy > by + 0.01:
                        at = j; break
                blocks.insert(at, b)
        except Exception:
            pass
        return n
    except Exception:
        return 0




def trim_fig_against_body(blocks: list[dict]) -> int:
    """v1.53.5（P1）：常规图卡顶边不得压进正文/摘要（p1 图区 y0 .5216 吞摘要末行 at .53）。
    若 body/affiliation 自上方伸入图卡顶边且其底边在图卡上半部，则把图卡 y0 收到正文底边下 0.004；
    公式原图卡不参与（其 y 带用于承载公式，不裁）。"""
    n = 0
    try:
        for b in blocks or []:
            f = b.get("fig") or {}
            if f.get("idx") is None or f.get("formula_region") or b.get("_formula_image"):
                continue
            r = b.get("rect") or {}
            try:
                fy0, fy1 = float(f.get("y0") or 0), float(f.get("y1") or 0)
                fx0, fx1 = float(f.get("x0") or 0), float(f.get("x1") or 1)
            except Exception:
                continue
            cut = fy0
            for o in blocks:
                if o is b or o.get("fig") or str(o.get("role") or "") not in ("body", "affiliation"):
                    continue
                orr = o.get("rect") or {}
                try:
                    oy0, oy1 = float(orr.get("y0") or 0), float(orr.get("y1") or 0)
                    ox0, ox1 = float(orr.get("x0") or 0), float(orr.get("x1") or 1)
                except Exception:
                    continue
                if ox1 <= fx0 or ox0 >= fx1:
                    continue
                # 正文从上方伸入图卡、底边在图卡上半部：图卡顶边让位
                if oy0 < fy0 - 0.005 and fy0 < oy1 < fy1 - 0.06 and oy1 > cut:
                    cut = oy1 + 0.004
            if cut > fy0 + 0.01 and cut < fy1 - 0.08:
                f["y0"] = round(cut, 4); f["body_cut"] = True; n += 1
        return n
    except Exception:
        return 0


def cut_caption_from_fig(blocks: list[dict]) -> int:
    """v1.53.5（P1）：图卡 crop 不包含题注（题注卡另显）；图区扩展后再执行一次（p7 Figure2）。"""
    n = 0
    try:
        for b in blocks or []:
            if str(b.get("role") or "") != "caption":
                continue
            f = b.get("fig") or {}
            r = b.get("rect") or {}
            if f.get("idx") is None or not r:
                continue
            try:
                cy0 = float(r.get("y0") or 0)
                fy1 = float(f.get("y1") or 0)
                fy0 = float(f.get("y0") or 0)
                if fy0 < cy0 - 0.004 and fy1 > cy0 - 0.002:
                    nf = round(max(fy0 + 0.02, cy0 - 0.004), 4)
                    if nf < fy1:
                        f["y1"] = nf; f["caption_cut"] = True; n += 1
            except Exception:
                pass
        return n
    except Exception:
        return 0


def drop_control_garbage(blocks: list[dict]) -> int:
    """v1.53.4（P1）：含 NUL/大量控制字符的块是 PDF 私有字体/二进制伪文本（Qwen p13 的 `": LOADING…"`），
    不得作为 code/body 卡上屏；整块标 junk（不参与翻译/对照/覆盖）。少量控制符则剔除后保留。
    """
    n = 0
    try:
        for b in blocks or []:
            t = str(b.get("text") or "")
            if not t:
                continue
            if "\x00" in t or "\ufffd" in t:
                bad = sum(1 for c in t if c == "\x00" or c == "\ufffd" or (ord(c) < 32 and c not in "\n\r\t"))
                if bad >= max(1, int(len(t) * 0.15)):
                    b["role"] = "junk"; b["junk"] = True; b["_control_garbage"] = True
                    b["text"] = ""; b["sentences"] = []
                    n += 1
                else:
                    b["text"] = "".join(ch for ch in t if ch == "\x00" or ch == "\ufffd" or ord(ch) >= 32 or ch in "\n\r\t")
        return n
    except Exception:
        return 0


def mark_formula_skip_neighbors(blocks: list[dict]) -> int:
    """v1.53.4：rescue 之后，紧邻 formula 块的短数学 token（att p4 `QKT`）标 `_formula_skip`。

    group_formula_fragments 在 rescue 之前运行，QKT 彼时仍是 junk/未成 body，故需在 rescue
    后再扫一遍；只收 1–8 个字母、与公式块 y 间隙 ≤0.03 且 x 有重叠的 body，不误伤正文。
    """
    n = 0
    try:
        fbs = [b for b in blocks if str(b.get("role") or "") == "formula"]
        if not fbs:
            return 0
        for b in blocks:
            if str(b.get("role") or "") != "body" or b.get("_formula_skip"):
                continue
            t = str(b.get("text") or "").strip()
            if not re.fullmatch(r"[A-Za-z]{1,8}", t):
                continue
            r = b.get("rect") or {}
            try:
                y0, y1, x0, x1 = float(r["y0"]), float(r["y1"]), float(r["x0"]), float(r["x1"])
            except Exception:
                continue
            for fb in fbs:
                fr = fb.get("rect") or {}
                try:
                    fy0, fy1, fx0, fx1 = float(fr["y0"]), float(fr["y1"]), float(fr["x0"]), float(fr["x1"])
                except Exception:
                    continue
                if not (y1 < fy0 - 0.03 or y0 > fy1 + 0.03) and not (x1 < fx0 - 0.08 or x0 > fx1 + 0.08):
                    b["_formula_skip"] = True
                    n += 1
                    break
        return n
    except Exception:
        return 0


# 只认多级章节号（3.2 / A.2.2 / Appendix X）；单级 `5. xxx` 是编号列表项，不是标题
_EMB_HEAD_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)+\.?|[A-Z]\.\d+(?:\.\d+)*\.?|Appendix\s+[A-Z0-9]+\.?)\s+\S")



def split_numbered_lists(blocks: list[dict], lines: list[dict] | None = None) -> int:
    """v1.53.5（P1）：把并进 affiliation/body 的单级编号列表（`1. … 2. …`，可同一行多项）拆成独立 body 行块，
    逐项翻译/对照（q44 英文计划 1./2. 曾与 GPT-4 混在 affiliation 只译出导语）。"""
    if not blocks:
        return 0
    try:
        n = 0
        for b in list(blocks):
            if str(b.get("role") or "") not in ("affiliation", "body") or b.get("fig"):
                continue
            t = str(b.get("text") or "")
            ms = list(re.finditer(r"(?<![\d.])(\d{1,2})\.\s+(?=[A-Za-z\u4e00-\u9fff])", t))
            if not ms or ms[0].start() <= 0:
                continue
            # 只在首个编号项之前有非列表导语时拆；且编号需连续从 1 或 2 开始（防正文数字误切）
            pos0 = ms[0].start()
            pre = t[:pos0].strip()
            if len(pre.split()) < 2:
                continue
            segs = []
            for k, m in enumerate(ms):
                a = m.start(); z = ms[k + 1].start() if k + 1 < len(ms) else len(t)
                segs.append(t[a:z].strip())
            if not all(segs):
                continue
            b["text"] = pre
            b["sentences"] = []
            b["rect"] = dict(b.get("rect") or {})
            base_i = blocks.index(b)
            for k, seg in enumerate(segs):
                hb = {"role": "body", "text": seg, "line_ids": [],
                      "sentences": [], "block_id": f"{b.get('block_id') or 'b'}-li{k}",
                      "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
                      "rect": dict(b.get("rect") or {}), "junk": False, "_list_from_split": True}
                blocks.insert(base_i + 1 + k, hb)
                n += 1
        return n
    except Exception:
        return 0


def split_embedded_headings(blocks: list[dict], lines: list[dict] | None = None) -> int:
    """v1.53.4：把被并进 affiliation/body/figure_text 的**节标题行**拆成 heading 块。

    现场：DS p12 图例行尾部带 `3.2. Training Framework`（不拆会被 figure 吸收/只译图例）；
    Qwen p40 `A.2.2. …` 与表头/问题混在 affiliation。按 `line_ids` 行级拆，不改字；标题行
    独立成 heading，其余行留原块（role 不变）。
    """
    if not blocks or not lines:
        return 0
    try:
        by_n = {}
        for i, l in enumerate(lines):
            try:
                by_n[int(l.get("n", i))] = l
            except Exception:
                by_n[i] = l
        made = 0
        for b in list(blocks):
            if str(b.get("role") or "") not in ("affiliation", "body", "figure_text"):
                continue
            if b.get("fig"):
                continue
            ids = [int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()]
            rows = [by_n[i] for i in ids if i in by_n]
            if len(rows) < 2:
                continue
            hits = [i for i, l in enumerate(rows) if _EMB_HEAD_RE.match(str(l.get("t") or "").strip())]
            hits = [i for i in hits if i > 0]
            if not hits:
                continue
            # 只拆“标题行”；其它行保持原顺序
            head_rows = [rows[i] for i in hits]
            rest_rows = [l for i, l in enumerate(rows) if i not in set(hits)]
            if not rest_rows:
                continue
            rest_txt = "\n".join(str(l.get("t") or "").strip() for l in rest_rows)
            b["text"] = rest_txt
            b["line_ids"] = [int(l.get("n")) for l in rest_rows if l.get("n") is not None]
            b["rect"] = {"x0": min(float(l.get("x0") or 0) for l in rest_rows),
                         "y0": min(float(l.get("y0") or 0) for l in rest_rows),
                         "x1": max(float(l.get("x1") or 0) for l in rest_rows),
                         "y1": max(float(l.get("y1") or 0) for l in rest_rows)}
            b["sentences"] = []
            pos = blocks.index(b) + 1
            for k, l in enumerate(head_rows):
                hb = {"role": "heading", "text": str(l.get("t") or "").strip(),
                      "line_ids": [int(l.get("n"))] if l.get("n") is not None else [],
                      "sentences": [], "block_id": f"{b.get('block_id') or 'b'}-hd{k}",
                      "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
                      "rect": {"x0": float(l.get("x0") or 0), "y0": float(l.get("y0") or 0),
                               "x1": float(l.get("x1") or 1), "y1": float(l.get("y1") or 1)},
                      "_heading_from_split": True}
                # 按 y 插回正确位置（q40 A.2.2 在导语之前，不能排到 affiliation 后面）
                _hy = float((l.get("y0") or 0))
                _at = len(blocks)
                for _j in range(0, len(blocks)):
                    _r = blocks[_j].get("rect") or {}
                    try:
                        if float(_r.get("y0") or 0) > _hy:
                            _at = _j; break
                    except Exception:
                        pass
                blocks.insert(_at, hb)
                made += 1
        return made
    except Exception:
        return 0


_MATH_UNI_RE = re.compile(r"[\U0001D400-\U0001D7FF]")
_MATH_OPS_RE = re.compile(r"[=≤≥<>≈≠∑∫∏√∞∂∇×·±→←↔∈∉⊂⊃∪∩α-ωΑ-Ω]|\^|_\{|\\[A-Za-z]+")
_HEAD_NUM_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)+\.?|[A-Z]\.\d+(?:\.\d+)*\.?|Appendix\s+[A-Z0-9]+\.?)\s+\S")


def _formula_mathish(t: str) -> bool:
    """短公式/符号片段（含数学运算符/求和/希腊/数学斜体；排除句子/表格数据）。"""
    t = str(t or "").strip()
    if not t or len(t) > 800 or re.search(r"[\u3400-\u9fff]", t):
        return False
    # 公式编号后的 `where …` 说明句（以句号结束）仍属于公式块，保留在整块里（P0-05）
    if re.match(r"^\(\d{1,2}\)\s*where\b", t, re.I):
        return True
    if re.search(r"[.!?。！？]\s*$", t) and len(t.split()) >= 6:
        return False
    if re.fullmatch(r"\(\d{1,2}\)", t):
        return True
    if re.fullmatch(r"[\d\s.,%()\-+/:;•·]+", t):
        return False
    return bool(_MATH_OPS_RE.search(t) or _MATH_UNI_RE.search(t))


def group_formula_fragments(blocks: list[dict], lines: list[dict] | None = None) -> int:
    """v1.53.4（P0-05）：公式区域**整块**——把连续公式碎片（含 junk/body 数学片段）聚成 formula 卡。

    现场：DeepSeek p30 的 (26)–(28) 全部被 `_is_formulaish`（letters<=12）挡在 junk 里，
    `where…` 与编号一起散落；Att p4 的 `QKT`/`Attention(...)=...` 是两片 body；DS p7/p8 的
    数学符号被翻译成 `[无法翻译]`。这里按**行/块 y 连续 + 数学形态**聚合（不写页号）：
      · 含运算符/数学斜体/希腊字母的连续块（y 间隙 ≤0.045）→ 一张 formula 卡（原文按 y/x 拼）；
      · 公式块保留 `(26)`/`where`/`(27)`/`(28)` 原顺序；不翻译、不参与对照；
      · 单个无运算符的数学片段（p7/p8）不改 role，标 `_formula_skip=True`（翻译跳过，原文展示）；
      · 被并进 `affiliation` 的小节标题（`5.2.2 …`）按行拆出 heading，其余数学行进公式组。
    """
    if not blocks:
        return 0
    try:
        by_n = {}
        for i, l in enumerate(lines or []):
            try:
                by_n[int(l.get("n", i))] = l
            except Exception:
                by_n[i] = l
        # ① 拆 affiliation/body 里“标题 + 公式碎片”混块
        for b in list(blocks):
            if str(b.get("role") or "") not in ("affiliation", "body") or b.get("fig") or b.get("junk"):
                continue
            ids = [int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()]
            rows = [by_n[i] for i in ids if i in by_n]
            if len(rows) < 2:
                continue
            first = str(rows[0].get("t") or "").strip()
            rest = rows[1:]
            if not _HEAD_NUM_RE.match(first):
                continue
            _rt = " ".join(str(l.get("t") or "") for l in rest)
            if re.search(r"[\u3400-\u9fff]", _rt):
                continue
            if not (_formula_mathish(_rt) or re.search(r"[()=]|∑|∫|√", _rt)):
                continue
            if len(_rt.split()) > 14 or re.match(r"^[A-Z][a-z]+\s+[a-z]+", _rt):
                continue
            b["text"] = first
            b["line_ids"] = [int(rows[0].get("n")) for _ in [0] if rows[0].get("n") is not None]
            b["rect"] = {"x0": rows[0].get("x0", 0), "y0": rows[0].get("y0", 0),
                         "x1": rows[0].get("x1", 1), "y1": rows[0].get("y1", 1)}
            b["sentences"] = []
            b["role"] = "heading" if "heading" not in str(b.get("role")) else b.get("role")
            txt = "\n".join(str(l.get("t") or "").strip() for l in rest)
            blocks.insert(blocks.index(b) + 1, {
                "role": "formula", "text": txt, "raw": txt, "junk": False, "sentences": [],
                "line_ids": [int(l.get("n")) for l in rest if l.get("n") is not None],
                "block_id": f"{b.get('block_id') or 'b'}-fm",
                "size": b.get("size"), "page": b.get("page"), "p": b.get("p"),
                "rect": {"x0": min(float(l.get("x0") or 0) for l in rest),
                         "y0": min(float(l.get("y0") or 0) for l in rest),
                         "x1": max(float(l.get("x1") or 0) for l in rest),
                         "y1": max(float(l.get("y1") or 0) for l in rest)},
                "_formula_from_split": True})
        # ② 收集数学候选块（junk/body/formula；不含标题/表格/图内文字/纯数据）
        cand = []
        for b in list(blocks):
            role = str(b.get("role") or "")
            if role not in ("junk", "body", "formula") or b.get("fig") or b.get("_hidden_inside_figure") or b.get("tbl"):
                continue
            t = str(b.get("text") or "").strip()
            _toks = len(t.split())
            if role == "body":
                # 正文长句（含内联数学符号）不是公式；公式行可较长（p7/p8 (2)-(11)），
                # 但必须无句末标点且带 `=`/数学斜体/运算符；纯正文不并。
                _clean = t.replace("...", " ").replace("…", " ")
                if _toks > 100 or re.search(r"[。！？]", t):
                    continue
                if _toks >= 8 and re.search(r"[.!?]", _clean) and "=" not in t:
                    continue
                if _toks >= 8 and re.search(r"[:;]", t) and "=" not in t:
                    continue
                _has_eq = "=" in t or bool(_formula_mathish(t))
                if not (re.fullmatch(r"[A-Z]{2,6}", t) or _has_eq):
                    continue
            elif not _formula_mathish(t):
                continue
            r = b.get("rect") or {}
            try:
                y0, y1, x0, x1 = float(r["y0"]), float(r["y1"]), float(r["x0"]), float(r["x1"])
            except Exception:
                continue
            cand.append((b, y0, y1, x0, x1))
        if not cand:
            return 0
        cand.sort(key=lambda z: (z[1], z[3]))
        groups = []
        for it in cand:
            b, y0, y1, x0, x1 = it
            if groups:
                g = groups[-1]
                if y0 - g["y1"] <= 0.045 and not (x1 < g["x0"] - 0.08 or x0 > g["x1"] + 0.08):
                    g["items"].append(it)
                    g["y1"] = max(g["y1"], y1); g["y0"] = min(g["y0"], y0)
                    g["x0"] = min(g["x0"], x0); g["x1"] = max(g["x1"], x1)
                    continue
            groups.append({"items": [it], "y0": y0, "y1": y1, "x0": x0, "x1": x1})
        made = 0
        for gi, g in enumerate(groups):
            its = g["items"]
            if len(its) == 1:
                b = its[0][0]
                txt = str(b.get("text") or "")
                if _MATH_OPS_RE.search(txt):
                    b["role"] = "formula"; b["junk"] = False; b["sentences"] = []
                    b["_formula_from_group"] = True; made += 1
                else:
                    b["_formula_skip"] = True
                continue
            # 只把含运算符/数学斜体的连续块并成一张公式卡；每块原文按 y/x 拼，去重
            texts = []
            for b, _y0, _y1, _x0, _x1 in its:
                t = str(b.get("text") or "").strip()
                if t and t not in texts:
                    texts.append(t)
            txt = "\n".join(texts)
            if not _MATH_OPS_RE.search(txt):
                for b, *_ in its:
                    b["_formula_skip"] = True
                continue
            first = its[0][0]
            newb = {"role": "formula", "text": txt, "raw": txt, "junk": False, "sentences": [],
                    "line_ids": [int(x) for b, *_ in its for x in (b.get("line_ids") or []) if str(x).isdigit()],
                    "block_id": f"{first.get('block_id') or 'b'}-fg{gi}",
                    "size": first.get("size"), "page": first.get("page"), "p": first.get("p"),
                    "rect": {"x0": round(g["x0"], 4), "y0": round(g["y0"], 4),
                             "x1": round(g["x1"], 4), "y1": round(g["y1"], 4)},
                    "_formula_from_group": True}
            pos = min(blocks.index(b) for b, *_ in its)
            for b, *_ in its:
                if b in blocks:
                    blocks.remove(b)
            blocks.insert(pos, newb)
            made += 1
        # ②-b 短数学 token（att p4 的 QKT）紧邻公式块：标 _formula_skip，不送翻译（避免 [无法翻译]）
        _fblocks = [b for b in blocks if str(b.get("role") or "") == "formula"]
        for b in blocks:
            if str(b.get("role") or "") != "body" or b.get("_formula_skip"):
                continue
            _t = str(b.get("text") or "").strip()
            if not re.fullmatch(r"[A-Za-z]{1,8}", _t):
                continue
            _r = b.get("rect") or {}
            try:
                _y0, _y1 = float(_r["y0"]), float(_r["y1"])
                _x0, _x1 = float(_r["x0"]), float(_r["x1"])
            except Exception:
                continue
            if any(not (_y1 < (fb.get("rect") or {}).get("y0", 0) - 0.03
                        or _y0 > (fb.get("rect") or {}).get("y1", 1) + 0.03)
                   and not (_x1 < (fb.get("rect") or {}).get("x0", 0) - 0.08
                            or _x0 > (fb.get("rect") or {}).get("x1", 1) + 0.08)
                   for fb in _fblocks):
                b["_formula_skip"] = True
        return made
    except Exception:
        return 0


def mark_formula_blocks(blocks: list[dict], *, max_words: int = 40) -> int:
    """**给排版公式一个自己的角色**（第四十五轮 · A-4，开关默认关）。

    用户报"公式被当图片（无 fig.X/figure.X 标识）"。实测有两种结局：
      · 文本型公式被 `_is_formulaish()` 打成 `junk`（不进翻译、也不显示）；
      · 矢量型公式（有墨迹无题注）被当图区，于是成了**没有编号的图卡**。
    这里处理第一种：`junk`/`table` 且公式形态、且**上下紧邻 body** ⇒ `role="formula"`
    （`translate.py` 与前端都把它当"公式（不译）"，不再显示成表格/图卡）。
    开关：`ZJNOTE_FORMULA_ROLE=1`。
    """
    if not _env_on("ZJNOTE_FORMULA_ROLE", "1"):
        return 0
    n = 0
    for i, b in enumerate(blocks or []):
        if str(b.get("role") or "") not in ("junk", "table"):
            continue
        txt = str(b.get("text") or "").strip()
        if not txt or len(txt.split()) > max_words:
            continue
        if not _is_formulaish(txt):
            continue
        # v1.53.0：**纯数值/表格数据不是公式**（D70：刻度纯数字不进热区；表格单元格/数值墙
        # 是 v1.53 的头号噪声）。旧实现把 "68.3"、"90.4"、"1.5/2"、TOC 行号 "3.2.1"、Device 0 1 2…
        # 全部标成 formula，读者看到成片“公式（不译）”数字墙。
        # 机制判据：公式必须有数学关系（运算符/上下标/希腊字母/LaTeX）；纯数字、数字+标点、
        # 多数字无运算符的数据行一律不是公式（交回原角色；表格由表卡承载）。
        _has_op = bool(re.search(r"[=≤≥<>≈≠∑∫∏√∞∂∇×·±→←↔∈∉⊂⊃∪∩α-ωΑ-Ω]|\^|_\{|\\[a-zA-Z]+", txt))
        _nums = len(re.findall(r"\d+(?:\.\d+)?", txt))
        _alpha = sum(1 for c in txt if c.isalpha())
        _only_num_punct = bool(re.fullmatch(r"[\d\s.,%()\-+/:;•·]+", txt))
        if _only_num_punct:
            continue
        # v1.53.0（视觉 P0/P1）：**没有数学关系的块不得标公式**。
        # 现场：Qwen 表格页把 "1.8B / GPT-3.5 / 123B / QWEN 7B 62.2 45.8" 标成“公式（不译）”，
        # 视觉复核 p18/p19/p37–p40 大量误标；DeepSeek p1 的 "(EM) / (Pass@1)" 也是表头指标名。
        # 公式必须有运算符/上下标/希腊字母/LaTeX（_has_op）；只有字母数字、连字符、点号的
        # 模型名/参数量/指标名一律不是公式（交回原角色，由表格/正文承载）。
        if not _has_op:
            continue
        if _nums >= 4 and not _has_op:
            continue
        if _nums >= 2 and _alpha <= 2 and not _has_op:
            continue
        near = False
        for j in (i - 1, i + 1):
            if 0 <= j < len(blocks):
                nb2 = blocks[j]
                r = str(nb2.get("role") or "")
                if r in ("body", "formula", "figure_text"):
                    near = True
                    break
                # 公式常被拆成连续几片（`(15)` / `, i =` / `I 2 − i2`）：
                # 只要**邻块也是公式形态的 junk**，就把整串一起判成 formula
                if r == "junk" and _is_formulaish(str(nb2.get("text") or "")):
                    near = True
                    break
        if not near:
            continue
        b["role"] = "formula"
        b["junk"] = False
        b["sentences"] = []
        b["_marked_formula"] = True
        n += 1
    return n


_SENT_END = (".", "?", "!", "。", "？", "！")


def rescue_prose_continuation(blocks: list[dict], *, gap_lines: float = 1.5,
                              max_words: int = 20) -> int:
    """**把被误判成表格/junk 的正文半句救回 body**（第四十五轮 · A-2，开关默认关）。

    实测事故（`ml.training/operator-level-analytical-modeling-…`）：
      · p1 `[6] role=table` 文本是「analytical model operator by operator:」（引导句的尾巴）；
      · p4 `[3] role=table` 文本是「global step adds the 𝑁𝐷𝑃-way gradient synchronization 𝑇𝑠𝑦𝑛𝑐」
        —— 含行内数学的正文半句；
      · p1 `[10] role=junk` 是「All parameters come from public specifications, … assumpt」，
        `[11] role=body` 是它的后半句「no proprietary cluster is involved.」。
    三者都被 UI 标成"表格·不译"，用户看到的就是"正文混入奇怪表格/孤儿语句"（阅读器 ⑤）。

    为什么 `_demote_phantom_tables` 没拦住：它的散文判据是「≥25 词 且（句末≥2 或 逗号≥3）」，
    这几块都是**短片段/半句**，一条都不满足。

    判据（只升不降，单向安全；`tbl` 结构块与真表行一律不动）：
      ① 相邻（同栏、间隙 ≤`gap_lines` 行高）的**前一块是 body**、且前一块**不以句末标点收尾**，
         本块也不以句末标点收尾、≤`max_words` 词 ⇒ 本块是正文的续写；
      ② 本块以 `:`/`：` 收尾且前一块是 body ⇒ 引导句的尾巴；
      ③ 前一块是 `junk`、本块是 body、本块首字母大写且 ≤12 词、前一块不以句末标点收尾 ⇒ 两块合并
         （治"孤儿语句"）。
    开关：`ZJNOTE_PROSE_RESCUE=1`。
    """
    if not _env_on("ZJNOTE_PROSE_RESCUE", "1"):
        return 0

    def _rect(b):
        r = b.get("rect") or {}
        try:
            return (float(r.get("x0") or 0), float(r.get("y0") or 0),
                    float(r.get("x1") or 1), float(r.get("y1") or 1))
        except Exception:
            return None

    def _adjacent(a, b) -> bool:
        ra, rb = _rect(a), _rect(b)
        if not ra or not rb:
            return False
        _xov = max(0.0, min(ra[2], rb[2]) - max(ra[0], rb[0]))
        if _xov < 0.5 * max(1e-9, min(ra[2] - ra[0], rb[2] - rb[0])):
            return False
        try:
            size = float(a.get("size") or b.get("size") or 10.0)
        except Exception:
            size = 10.0
        return min(abs(ra[1] - rb[3]), abs(rb[1] - ra[3])) <= gap_lines * size / 700.0

    n = 0
    for i, b in enumerate(blocks or []):
        role = str(b.get("role") or "")
        if role not in ("table", "junk"):
            continue
        # ⚠ 不能"有 `tbl` 就跳过"：实测这些伪表的 `tbl` 是**把正文碎成 9 列**的垃圾结构
        # （`global step adds the 𝑁𝐷𝑃-way gradient synchronization 𝑇𝑠𝑦𝑛𝑐` = 11 词 / 9 列）。
        # 复用 `_demote_phantom_tables` 同一个结构判据，只放行**真表**。
        if b.get("tbl"):
            # 真表 vs 切碎物：`table_struct_ok` 对"把整段正文按词切成 N 列"也会返回 True
            # （实测 p1`[6]` 的 tbl 里装着**整页**文字，而块自身只有 5 个词），
            # 所以再要求列数 ≤4 且本块自身词数 >20 才算真表。否则按散文候选处理。
            try:
                from labs_reading import tables as _tb
                _t = b["tbl"]
                _cols = int(_t.get("cols") or 0)
                _own = len(str(b.get("text") or "").split())
                if _tb.table_struct_ok(_t) and _cols <= 4 and _own > 20:
                    continue
            except Exception:
                continue
        txt = str(b.get("text") or "").strip()
        if not txt or len(txt.split()) > max_words:
            continue
        prev = blocks[i - 1] if i > 0 else None
        if prev is None or str(prev.get("role") or "") != "body":
            continue
        ptxt = str(prev.get("text") or "").strip()
        if not ptxt:
            continue
        # `:` 收尾的引导句尾巴（≤8 词）不要求几何相邻：它常常是**换栏**后的第一块
        # （实测 OP p1`[6]`「analytical model operator by operator:」在右栏顶部，
        #  而它的上文在左栏底部，两者 x 完全不重叠）。这类"以冒号收尾的短尾巴"
        # 只要前一块是 body 就足以判定是正文。
        _lead_in = txt.endswith((":", "：")) and len(txt.split()) <= 8
        if not _lead_in:
            if not _adjacent(prev, b):
                continue
            _continues = (not ptxt.endswith(_SENT_END)) or txt[:1].islower()
            if not _continues:
                continue
        if txt.endswith((":", "：")):
            b["role"] = "body"
            b["junk"] = False
            b["sentences"] = []
            b["_rescued_from"] = "table-lead-in" if role == "table" else "junk-lead-in"
            n += 1
            continue
        if not txt.endswith(_SENT_END):
            b["role"] = "body"
            b["junk"] = False
            b["sentences"] = []
            b["_rescued_from"] = role
            n += 1

    # ③ 孤儿语句：junk 半句 + body 半句 ⇒ 合并（保留前一块的位置与 id）    # ③ 孤儿语句：junk 半句 + body 半句 ⇒ 合并（保留前一块的位置与 id）
    try:
        i = 0
        while i < len(blocks) - 1:
            a, b2 = blocks[i], blocks[i + 1]
            if (str(a.get("role") or "") == "junk" and not a.get("tbl")
                    and str(b2.get("role") or "") == "body"):
                ta = str(a.get("text") or "").strip()
                tb = str(b2.get("text") or "").strip()
                if (ta and tb and not ta.endswith(_SENT_END) and len(tb.split()) <= 12
                        and tb.endswith(_SENT_END) and _adjacent(a, b2)):
                    a["text"] = f"{ta} {tb}"
                    a["role"] = "body"
                    a["junk"] = False
                    a["sentences"] = []
                    a["_merged_orphan"] = True
                    blocks.pop(i + 1)
                    n += 1
                    continue
            i += 1
    except Exception:
        pass
    return n


def gate_caption_by_geometry(blocks: list[dict], *, max_words: int = 18,
                             gap_lines: float = 1.5) -> int:
    """**题注必须有几何证据**：不贴图/表的"题注"降回正文（第四十五轮 · A-1，开关默认关）。

    为什么要这一道（实测事故，第四十四轮遗留）：
      `ml.efficiency/fea-based-…` p4 的第 `[7]` 块文本是
      「Fig. 5 (a) and fig.5 (b) show the dynamic responses difference in …」——
      这是**正文句**，只因为它以 `Fig.` 开头就被判成 `caption`。后果是
      `_join_flow_run` 拒绝把它和下一块（「IPMSM model using constant motor parameters…」）
      合并 ⇒ 用户看到"段落分隔落在段落中间"（阅读器 ③）；同时真正的 Fig.6 图注
      （右栏顶部）被拼进上一段，成了"跨栏揉合"（阅读器 ④c）。

    判据（只降不升，单向安全）：
      · 词数 ≤ `max_words`（短题注几乎都是真题注）⇒ 不动；
      · 或它自己挂着 `fig`/`tbl`，或与某个图/表块**几何相邻**（垂直间隙 ≤1.5 行高
        且水平重叠 ≥30%）⇒ 不动；
      · 其余一律判 `body`，并清掉 `sentences`（让下游按正文重新断句）。
    开关：`ZJNOTE_CAPTION_GEOM=1`（默认关）。幂等：降过的块角色已是 body，再跑不动。
    """
    if not _env_on("ZJNOTE_CAPTION_GEOM", "1"):
        return 0
    n = 0

    def _rect(b):
        r = b.get("rect") or {}
        try:
            return (float(r.get("x0") or 0), float(r.get("y0") or 0),
                    float(r.get("x1") or 1), float(r.get("y1") or 1))
        except Exception:
            return None

    for b in blocks or []:
        if str(b.get("role") or "") != "caption":
            continue
        txt = str(b.get("text") or "").strip()
        if len(txt.split()) <= max_words:
            continue                      # 短题注：不冒险（`Fig. 3. Per-GPU …` 这类）
        if looks_like_caption_head(txt):
            continue                      # 标签后有分隔符 ⇒ 真题注
        # **以句末标点收尾 ⇒ 真题注**（第四十五轮 A/B 抓到的一次退化）：
        # 实测 `ml.efficiency/2502.19811 p8` 的「Figure 8 Duration of the MoE layer1 kernel …
        # (n c).」与「Table 2 Configuration of … Table」都是真题注（IEEE 风格**标签后不带分隔符**），
        # 旧判据把它们降成了 body ⇒ A/B 出现 `caption_in_body 0→2` 的退化。
        # 而假题注（FEA p4「Fig. 5 (a) and fig.5 (b) show … the conventional」）**不收尾**——
        # 它的后半句在下一块里。所以"是否以句末标点收尾"才是这里真正的分水岭。
        if txt.endswith((".", "?", "!", "。", "？", "！")):
            continue
        b["role"] = "body"
        b["sentences"] = []
        b["_demoted_from_caption"] = "no_caption_head"
        n += 1

    # 降级之后要**顺手把被切断的句子接回去**（用户报的"段落分隔落在段落中间"）。
    # 判据（三条同时成立，误合风险最低）：
    #   ① 前半句不以句末标点收尾（`. ? !`）；
    #   ② 两块同栏（水平重叠 ≥60%）且垂直间隙 ≤2.5 行高；
    #   ③ 后半块不是图卡/表格/junk（那些不能并进正文）。
    try:
        i = 0
        while i < len(blocks) - 1:
            a, b2 = blocks[i], blocks[i + 1]
            if a.get("_demoted_from_caption"):
                ta = str(a.get("text") or "").strip()
                tb = str(b2.get("text") or "").strip()
                ra, rb = _rect(a), _rect(b2)
                if (ta and tb and not ta.endswith((".", "?", "!", "。", "？", "！"))
                        and not b2.get("fig") and not b2.get("tbl")
                        and str(b2.get("role") or "") in ("body", "caption")
                        and ra and rb):
                    _xov = max(0.0, min(ra[2], rb[2]) - max(ra[0], rb[0]))
                    if _xov >= 0.6 * max(1e-9, min(ra[2] - ra[0], rb[2] - rb[0])):
                        _size = float(a.get("size") or 10.0)
                        if min(abs(ra[1] - rb[3]), abs(rb[1] - ra[3])) <= 2.5 * _size / 700.0:
                            a["text"] = f"{ta} {tb}"
                            a["sentences"] = []
                            a["_joined_from_caption_split"] = True
                            blocks.pop(i + 1)
                            continue
            i += 1
    except Exception:
        pass
    return n


_BLOCKS_CACHE_VERSION = 395        # v1.54.0：A2 污染页干净重抽（fitz 局部）+ 碎片区域原图卡兜底；A3 表带保守兜底（见 tablepipe）
# v1.53.0 旧值：313        # v1.45.x：并块必须并行号/几何（author-band 头部并块会让 rect 被缩成单行）
# 287（第四十四轮）：作者带不拆 + 章节标签前不切 + 表结构降级（**改完必须再升版**：
#     本轮我就是改完没升版，门禁读到旧块，W2b 误红了一轮）。
# 286（第四十四轮）：幻影表降级。
# 285（第四十四轮）：跨栏禁并出口约束 + 「短横幅→长正文」断点 + 松弛栏缝（只用于分组）。
#     块数会变，必须整体重算一次。
# 284（第九十四轮）：R1 的切分片必须**重算 char/line 区间**（原来继承父块 ⇒ V4 把 17 行数成 51 行）。
# 283（第九十二轮）：R1 补"带卡片的块不切"（否则 45 个 body-卡块的卡会被静默删掉）。
# 282（第九十一轮）：R1 段落切分补"参考文献不切"闸（视觉抽查发现整页文献被切成每条一块，
#      块数从 3 涨到 18）。281 的产物不干净，故再升一版强制重算。
# 281（第八十九轮）：**R1 段落切分**落地 —— 只切长 body 块"句间大间隙"处（五道闸见
#      `split_paragraphs`）。块数变了（20 篇样本 2,056→2,514），必须整体重算一次；
#      实测 `qa reader` 的 V1/V3 两项门禁指标零变动（33→33 / 53→53）。
# 第八十轮（v1.38.0）**没有**升版（只做读路径归一 + 定向失效）：这轮的图卡修法分两层，只有第二层与几何有关——
#   · 卡身份归一（`settle_card_identity`）是**读路径**幂等后置（与 `caption_guard` 同款），
#     冷缓存与热缓存都生效，不需要重算；
#   · `clamp_cards_to_own_column` 改按题注所在栏定侧 —— 只影响"卡跨栏"的页（实测全库 75 张卡），
#     已用 `scripts/blocks_prewarm.py --only-bad` 定向失效重算，其余 3,3xx 页缓存**保持有效**。
# 这样既拿到正确性，又不会让"用户已读过的页"整体掉回冷启动（5–8 s/图页）。
# 103：`snap_cards_to_ink` 的目标框改为「墨迹 ∪ 卡内已有整行文字」，并新增
#      `clip_cards_off_captions`（任何题注像素不许进卡）——几何口径变了，必须整体重算。
# 104：新增 `enforce_card_edges_off_rows`（卡边不许横穿整行：标签行纳入、正文行排除）。
# 108：修正该规则里「哪条边被切」的判定（顶边/底边分支曾互相覆盖 → 规则静默不生效）。
# 107：`enforce_card_edges_off_rows` 改为**只排除正文行**（带墨迹否决/位移上限）。
# 106：回退 105（分类器在图内标注上有假阳性，实测把 DDR5 p3 真值切小），
#      正文行控制改由卡片层的 `enforce_card_edges_off_rows` 负责。
# v2：R20 去掉了 fig.texts_n/precise_n/translated_n（图内文字计数改由前端单一来源算），
# 旧缓存块里还带着这些字段 → 必须整体失效一次。


def _switch_sig() -> str:
    """规则开关的状态（进缓存签名）。

    v1.28.0（第六十九轮）：**缓存签名必须含开关状态**。
    现场：同一批页先后被 `qa ui/browser` 的 A/B 变体、`figures refresh`、度量脚本处理，
    若某个进程把 `ZJNOTE_FIG_GEOM=0`（等价旧算法）时算出的块写进缓存，**默认态**下一次读
    就会拿到"没有图卡"的块 —— 表现为"图卡凭空消失"，而且重跑一次又好了（写入者不同）。
    签名带上开关后，A/B 结果各自独立，永不互相污染。
    """
    import os as _os
    # 第四十四轮：**新规则开关一律进签名**，否则"旧逻辑算出的块"会和"新逻辑"互相污染——
    # 本轮 A/B 第一次跑就踩到了：'old' 跑完把块缓存写进去，'new' 直接读到旧块 ⇒ 显示 0 变化。
    keys = ("ZJNOTE_FIG_GEOM", "ZJNOTE_FIG_TRUTH", "ZJNOTE_FIG_INK",
            "ZJNOTE_TABLE_SELF", "ZJNOTE_FIG_EXPAND", "ZJNOTE_FIG_ASSIGN",
            "ZJ_CROSSCOL_GUARD", "ZJNOTE_COLUMNS_V3", "ZJNOTE_TABLE_STRICT",
            "ZJNOTE_FIG_ADMIT_V2", "ZJNOTE_BAND_ORDER", "ZJ_XGUT_CONT",
            "ZJNOTE_TABLE_ROWS",
            # 第四十五轮（P1）：新增开关同样必须进签名，否则 A/B 会互相污染
            "ZJNOTE_CAPTION_GEOM", "ZJNOTE_PROSE_RESCUE", "ZJNOTE_CARD_DECOUPLE",
            "ZJNOTE_FORMULA_ROLE", "ZJNOTE_GUTTER_CANDIDATES", "ZJNOTE_BAND_REORDER",
            "ZJNOTE_FIGTEXT_SPLIT", "ZJNOTE_TABLEPIPE", "ZJNOTE_TABLE_PDF_FALLBACK")
    return ",".join(f"{k}={_os.environ.get(k, '')}" for k in keys)


def _env_on(name: str, default: str = "1") -> bool:
    import os as _os
    return _os.environ.get(name, default).strip() not in {"0", "false", "False", "no"}


def _blocks_cache_enabled() -> bool:
    """块缓存**读**开关（`ZJNOTE_BLOCKS_CACHE=0` 关）。

    度量脚本（`scripts/fig_recall.py` / `scripts/fig_trans_quality.py`）跑在**只读**态
    （见 `_blocks_cache_write_enabled`）：可以复用"同一套代码 + 同一组开关"产出的缓存，
    但**不许写**——第六十九轮实测：度量进程与服务进程并发写同一个 key，
    让「PipeDRAM p11 两张卡」在读数里凭空消失，重跑又出现。
    """
    return _env_on("ZJNOTE_BLOCKS_CACHE")


def _blocks_cache_write_enabled() -> bool:
    """块缓存**写**开关（`ZJNOTE_BLOCKS_CACHE_WRITE=0` 关；度量脚本默认关）。"""
    return _blocks_cache_enabled() and _env_on("ZJNOTE_BLOCKS_CACHE_WRITE")


def _blocks_sig(row, lines: list[dict], cols: dict | None) -> str:
    """块缓存签名：行数据 + 栏结构 + 行抽取版本 + 读路径版本 + 规则开关（**不含 sidecar**）。"""
    h = hashlib.sha1()
    h.update(json.dumps(lines, sort_keys=True, ensure_ascii=False)[:4_000_000].encode())
    h.update(json.dumps(cols or {}, sort_keys=True, ensure_ascii=False).encode())
    _cf = 0
    try:                                   # v1.23.0（R22-④）：裁图拟合规则版本进签名
        from labs_reading import cropfit as _cropfit
        _cf = int(getattr(_cropfit, "RULE_VERSION", 0))
    except Exception:
        _cf = 0
    h.update(f"|lv{int(row['lv'] or 0)}|lay{_layout_version()}|bc{_BLOCKS_CACHE_VERSION}"
             f"|cf{_cf}|sw[{_switch_sig()}]".encode())
    return h.hexdigest()[:20]


def _store_blocks(conn, doc_id: str, page: int, sig: str, total, cont_in, blocks) -> None:
    """把算好的块写回 `page_layout.blocks_json`（失败不影响读）。"""
    if not _blocks_cache_write_enabled():    # 度量态：只读，不污染服务缓存（第六十九轮）
        return
    if _writes.readonly_active():            # P1-1 隔离：只读区间不落盘块缓存
        return
    try:
        conn.execute(
            "UPDATE page_layout SET blocks_json=? WHERE doc_id=? AND page=?",
            (json.dumps({"_sig": sig, "pages": int(total or 0), "cont_in": cont_in,
                         "blocks": blocks}, ensure_ascii=False), doc_id, page))
        conn.commit()
    except Exception as exc:                 # noqa: BLE001
        # P6 复核：写块缓存失败以前是 `except: pass`（静默）。缓存写失败本身不影响本次读，
        # 但"每次命中都重做"这类症状会被完全藏住（全量 pytest 里就出现过单跑绿/全量红）。
        # 现在显式上报到 figtruth 失败记录（不抛，读路径不因缓存失败而挂）。  # r48-silent-ok: 缓存写失败不影响本次读，已 report_failure 上报
        try:
            from labs_reading import figtruth as _ft
            _ft.report_failure("layout/_store_blocks", exc)
        except Exception:                    # noqa: BLE001 - 上报自身失败不能再抛（读路径）  # r48-silent-ok: 上报失败兜底，绝不让缓存写错误拖垮读路径
            pass


def _dbg_cards(blocks: list[dict], stage: str, doc_id: str = "", page: int = 0) -> None:
    """卡片几何的分阶段追踪（`ZJ_DEBUG_FIGBIND=1` 时打印）。

    为什么需要：卡矩形会被 10 条规则依次修改，出问题时"到底谁改的"只能靠猜。
    这个 trace 让每条规则前后都有可核对的数字（v1.28.0，第四十七轮）。
    """
    import os as _os
    if str(_os.environ.get("ZJ_DEBUG_FIGBIND", "0")).strip() in ("0", "", "false", "False"):
        return
    rows = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rows.append((int(f["idx"]), round(float(f["x0"]), 3), round(float(f["y0"]), 3),
                         round(float(f["x1"]), 3), round(float(f["y1"]), 3),
                         str(f.get("snap") or ""), str(f.get("kind") or "")))
        except Exception:
            continue
    if rows:
        print(f"[cards] {doc_id.split('/')[-1]} p{page} {stage}: {rows}", flush=True)


_BARE_NUM = re.compile(r"^[\d\s.,%±+\-−–—:/×xX()\[\]{}]*$")


_PARA_END = ".。!?！？…:：\"”’"


def _p75(vals: list[float]) -> float:
    if not vals:
        return 0.0
    v = sorted(vals)
    return v[min(len(v) - 1, int(len(v) * 0.75))]


def _para_split_enabled() -> bool:
    """R1 段落切分开关（`ZJNOTE_PARA_SPLIT=0` 可一键关掉，用于回滚验证）。"""
    return _env_on("ZJNOTE_PARA_SPLIT")


# ===== 撤卡后"把正文放回来"（⑨，2026-11-20）=====
# 为什么必须有这一步：`absorb_figure_text()` 会把落在**任何**卡矩形里 ≥60% 的短块标成 junk
# （它并不知道那张卡本身是不是图）。而 `settle_card_identity()` 的 ⑧ `card_over_text` 会在
# "卡里压着成段正文"时**把卡撤掉** —— 卡撤了，被它吸进去的正文却还带着 junk ⇒ 前端
# `visibleBlocks()` 过滤 `!b.junk`（`web/js/reader/model.js:151`）⇒ **那几段正文整段消失**。
# 实测 `math.optimization/2609.30914` p9：撤卡前这 4 段靠侧车"图内文字"以译文形式浮在裁图上
# （`visible_zh` 36），撤卡后侧车少了那个图区、块又是 junk ⇒ 用户那 4 段既无英文也无中文
# （`visible_zh` 16，`baseline --diff` 把它记成 20 项退化）。根因不在"撤卡"（撤得对：那是把
# 正文裁成图），在于**撤卡没有把被吸走的文字还回去**。
#
# 判据必须是排版事实，不能靠"块是 junk 就是图内文字"（撤掉的卡本来就不是图）：
#   · 块宽 ≥ 正文块宽中位数的 60%（图内标注/表格单元都是窄块）；
#   · 块字号与正文块字号中位数相差 ≤0.5pt（轴刻度 1.8–8.2pt，正文 10pt）；
#   · 字母占比 ≥0.70 且数字占比 ≤0.10（`124.7 µm` / `0 5000 10000 …` 这类被挡掉）；
#   · 长度 ≥40 且含 ≥5 个 ≥2 字母的单词。
# 全库实测（130 个有撤卡记录的页、80 个落在 `card_over_text` 卡内的 junk 块）：命中 **4 块 / 1 页**，
# 全部是 `2609.30914` p9 的连续正文段落；`w1f.5` p1（光纤参数表单元）、`dsv2-findings` p7
# （学习率曲线轴刻度）、`2610.15730` p5（竖排轴标签）等**全部被上述四道闸挡掉**，零误放。
_CARD_RELEASE_WORD = re.compile(r"[A-Za-z]{2,}")


def _card_release_enabled() -> bool:
    """⑨ 撤卡释放正文开关（`ZJNOTE_CARD_RELEASE=0` 可一键关掉，用于回滚验证）。"""
    return _env_on("ZJNOTE_CARD_RELEASE")


def _median_num(vals: list[float]) -> float:
    if not vals:
        return 0.0
    v = sorted(vals)
    return v[len(v) // 2]


def _looks_running_text(b: dict, *, wmed: float, smed: float) -> bool:
    """`absorb_figure_text()` 吸进卡里的这一块，是不是**该还给读者的正文**（判据见上）。"""
    t = str(b.get("text") or "").strip()
    if len(t) < 40:
        return False
    r = b.get("rect") or {}
    try:
        w = float(r["x1"]) - float(r["x0"])
        sz = float(b.get("size") or 0)
    except Exception:
        return False
    if wmed > 0 and w < 0.60 * wmed:
        return False
    if smed > 0 and abs(sz - smed) > 0.5:
        return False
    na = sum(1 for ch in t if ch.isalpha())
    nd = sum(1 for ch in t if ch.isdigit())
    if na / len(t) < 0.70 or nd / len(t) > 0.10:
        return False
    return len(_CARD_RELEASE_WORD.findall(t)) >= 5


def _overlap_frac(rect: dict, box: dict) -> float:
    """`rect` 被 `box` 覆盖的面积比例（同 `absorb_figure_text()` 用的那把尺子）。"""
    try:
        ix = max(0.0, min(float(rect["x1"]), float(box["x1"]))
                 - max(float(rect["x0"]), float(box["x0"])))
        iy = max(0.0, min(float(rect["y1"]), float(box["y1"]))
                 - max(float(rect["y0"]), float(box["y0"])))
        a = max(1e-9, (float(rect["x1"]) - float(rect["x0"]))
                * (float(rect["y1"]) - float(rect["y0"])))
        return ix * iy / a
    except Exception:
        return 0.0


def _release_absorbed_text(blocks: list[dict], card: dict, f: dict) -> int:
    """把被这张卡吸成 junk 的**正文段落**还回去（返回放回的块数；幂等）。

    只处理 junk 块（`role=table` 的表格路径另有渲染/翻译口径，不动）；已经被**另一张活卡**
    覆盖的块不动（那张卡才是它的主人）。判据全部是"与同页正文比"，见 `_looks_running_text()`。

    放回之后还要**把同一句话的两片并回一块**：这些块当初是 junk，`merge_fragments()` 不会把
    junk 当续句处理。实测 `2609.30914` p9 放回 4 块后 `qa reader` 的 V3（半句块）`3/14 > 2`
    直接红。**不能靠打 `cont_in` 糊过去** —— 前端 `rail.js:1101` 会把任何 `cont_in` 显示成
    「续上页」徽标（语义是"与上一页末段同一段"），那是给用户看假话。见
    `_merge_released_fragments()`。
    """
    _body = [x for x in blocks
             if str(x.get("role") or "") in ("body", "heading")
             and not x.get("junk") and (x.get("rect") or {})]
    # 没有正文基准就不判（宁可少放，也不把图内标注/表格单元放成正文）
    _wmed = _median_num([float(x["rect"]["x1"]) - float(x["rect"]["x0"]) for x in _body])
    _smed = _median_num([float(x.get("size") or 0) for x in _body
                         if float(x.get("size") or 0) > 0])
    if _wmed <= 0 or _smed <= 0:
        return 0
    _live = [x for x in blocks
             if x is not card and (x.get("fig") or {})
             and str(x.get("role") or "") != "junk" and x.get("junk") is not True]
    n = 0
    for x in blocks:
        if x is card:
            continue
        if not (str(x.get("role") or "") == "junk" or x.get("junk") is True):
            continue
        r = x.get("rect") or {}
        if not r or _overlap_frac(r, f) < 0.60:
            continue
        if any(_overlap_frac(r, y["fig"]) >= 0.60 for y in _live):
            continue
        if not _looks_running_text(x, wmed=_wmed, smed=_smed):
            continue
        x["role"] = "body"
        x["junk"] = False
        x["released_from_card"] = str(card.get("block_id") or "")
        n += 1
    return n


def _merge_released_fragments(blocks: list[dict], f: dict) -> int:
    """把同一张卡里**同一句话被行切开的**两片并回一块（⑨ 收尾，2026-11-20）。

    为什么必须并：`qa reader` 的 V3（半句块）判"没收句且 <120 字"的 body 块。
    实测 `2609.30914` p9 放回 4 块后 V3 `3/14 > 2` 直接红 —— 其中一片是
    `Optim.ParticleSwarm [14] is the population method`（49 字，句子在下一片继续）。
    用 `cont_in` 糊过去不行：前端 `rail.js:1101` 会把任何 `cont_in` 显示成**「续上页」**徽标
    （它的语义是"与上一页末段同一段"），那是给用户看假话；而且本页内续句的徽标也没有意义。
    按本仓既有做法（`merge_fragments()` 对同栏续句就是**合并**），这里把"上一片没收句 +
    下一片小写开头 + 同栏相邻"的两片并成一块：文本、行号、`_spans`、矩形并集都由
    `merge._combine()` 处理，`sentences` 用 `sentences.block_sentences()` 重算。
    并出来的块是**完整句子**，V3 归零，译文也不再是半句（碎片逐片翻会出"与同一包裹一同发货"
    这种误译）。
    """
    _rel = [x for x in blocks
            if str(x.get("released_from_card") or "") and not x.get("junk")
            and str(x.get("role") or "") == "body" and (x.get("rect") or {})]
    _rel.sort(key=lambda x: float(x["rect"]["y0"]))
    n = 0
    i = 0
    while i < len(_rel) - 1:
        a, b2 = _rel[i], _rel[i + 1]
        ta, tb = str(a.get("text") or "").strip(), str(b2.get("text") or "").strip()
        ra, rb = a["rect"], b2["rect"]
        same_col = (not isinstance(ra.get("col"), int) or not isinstance(rb.get("col"), int)
                    or ra.get("col") == rb.get("col"))
        try:
            gap = float(rb["y0"]) - float(ra["y1"])
        except Exception:
            gap = 1.0
        if (ta and tb and ta[-1] not in _PARA_END and tb[:1].islower()
                and same_col and -0.004 <= gap <= 0.012
                and _overlap_frac(rb, f) >= 0.60):
            m = _merge._combine(a, b2)
            m["released_merged"] = str(m.get("block_id") or "") + "+" + str(b2.get("block_id") or "")
            try:
                m["sentences"] = sentences.block_sentences(m)
            except Exception:
                pass
            _idx = blocks.index(a)
            blocks[_idx] = m
            blocks.remove(b2)
            _rel[i] = m
            _rel.pop(i + 1)
            n += 1
            continue
        i += 1
    return n


_REF_BRACKET = re.compile(r"\[\d{1,3}\]")
_REF_AUTHKEY = re.compile(r"\[[A-ZÄÖÜ][A-Za-zÄÖÜäöüß+\-]{0,14}\d{0,2}[a-z]?\]")


def _looks_bibliography(text: str) -> bool:
    """**参考文献列表**的形态判据（第 91 轮视觉抽查发现的副作用）。

    现场（`2306.14048` p13 / `2301.10343` p23）：整页参考文献被聚成 3 个大块、`role=body`，
    段落切分把每一条文献都切成独立块 —— 块数从 3 涨到 18，而参考文献**不需要翻译**，
    语义上也不该按"段落"切。判据：块内出现 **≥2 个方括号键** —— `[12]`（数字型）或
    `[Höh+20]` / `[HT13]` / `[Hen+20b]`（作者-键型）。
    """
    t = str(text or "")
    if len(_REF_BRACKET.findall(t)) >= 2:
        return True
    # **作者-年份型书目**（`Surname, Firstname` × N + 年份 × N）：survery 类论文的参考文献
    # 没有 `[NN]` 也没有 `et al.`（把作者全列出来），实测 `2611.17320` p11 被切成
    # **每条文献一块**（8 个切点，切出来的全是人名串）。两条都满足才算 —— 正文里顺带提到
    # 年份（"in 2024 … by 2025"）不会命中（实测反例：年 2 / 名字对 0 ⇒ False）。
    _years = len(re.findall(r"\b(?:19[89]\d|20[0-2]\d)\b", t))
    _names = len(re.findall(r"[A-Z][A-Za-z\-']+,\s+[A-Z][A-Za-z\-']+", t))
    if _years >= 2 and _names >= 2:
        return True
    # 作者-键风格（`[Höh+20]` / `[HT13]` / `[Hen+20b]`）。
    # ⚠️ **不能**用"`et al.` ≥3"当判据：正文里引用也常出现 `(Wang et al., 2025)`，
    # 实测把 `2611.17320` p1 的 3 个真段首一起枪毙了。
    return len(_REF_AUTHKEY.findall(t)) >= 2


def split_paragraphs(blocks: list[dict], *, ratio: float = 1.3, min_side: int = 80,
                     min_piece: int = 120) -> int:
    """**R1：按"句间纵向间隙突增"切段落**（第三十八轮 ⑤，三重验证后落地）。

    用户口径原话：「R1 段落切分加『行距突增 1.3× 正文行距中位数』信号」。
    前几轮失败过两次，根因都查清了：就地切会被 `page_blocks` 的标题重编号与跨栏拆分覆盖；
    终态后置又让 V1/V3 门禁倒退。本轮改成**六道闸**（全部满足才切，实测 20 篇 458 个切点、
    V1 34→34、V3 56→56 零变动，视觉专员 3/3 判为真段落起点）：

      ① **句间间隙 ≥ ratio × 行距**，行距取**句内相邻行**间隙的 p75
         （用整块行距会把句间大间隙算进中位数，把信号稀释 —— 这是第二轮的坑）；
      ② **只切在句间**（`sentences` 本身按句切，天然不产生半句块）；
      ③ 两侧都 ≥ `min_side` 字符（不把最后一句孤零零切出来）；
      ④ **每一片要么 ≥ `min_piece` 字符、要么以句末标点收尾**
         （否则切出来的短片就是 V3 的"半句块"—— 实测 20 篇样本因此 +6 → +4，补齐后归零）；
      ⑤ **参考文献不切**（`_looks_bibliography`：≥2 个 `[NN]` 或 ≥2 个 `[AuthorKey]`）——
         视觉抽查发现整页参考文献会被切成"每条一块"，块数暴涨且没有语义收益；
      ⑥ **同栏闸**：前句末行与本句首行必须**横向重叠 ≥50%**（同一栏）——
         通栏块/两栏合并块里"纵向间隙"没有版面含义；旧写法（句首 x 整块漂移 >0.35 就不切）
         会把两栏合并块里的真段首一起枪毙（实测 `2611.17320` p1 的 b4 漂移 0.65 但确有 2 个真段首）。

    **块 id 稳定性**：原块保留自己的 `block_id`（第一片），后续片用 `b{max+1}` 顺序补，
    这样**其余块的译文映射不受影响**；只有被切的那个块需要重新翻译。
    """
    if not _para_split_enabled():
        return 0
    try:
        ids = []
        for b in blocks:
            m = re.fullmatch(r"b(\d+)", str(b.get("block_id") or ""))
            if m:
                ids.append(int(m.group(1)))
        nxt = (max(ids) + 1) if ids else 0
    except Exception:
        nxt = 0
    n_split = 0
    out: list[dict] = []
    for b in blocks:
        sents = [sn for sn in (b.get("sentences") or []) if sn.get("rects")]
        # **带卡片的块不切**（第 92 轮自查发现）：切分代码会给每一片 `pop("fig")`，
        # 若原块本身挂着一张卡（实测 **45 个** `role=body` 的块带 `idx=300` 像素卡、≥200 字符），
        # 切开就等于把那张卡**静默删掉**。卡属于整块，不该跟着段落一起切。
        if b.get("fig"):
            out.append(b)
            continue
        if str(b.get("role")) != "body" or len(str(b.get("text") or "")) < 200 \
                or len(sents) < 3 or _looks_bibliography(b.get("text")):
            out.append(b)
            continue
        intra = []
        for sn in sents:
            rs = sn["rects"]
            for a, c in zip(rs, rs[1:]):
                try:
                    intra.append(float(c["y0"]) - float(a["y1"]))
                except Exception:
                    pass
        pitch = _p75(intra)
        if pitch <= 0:
            out.append(b)
            continue
        cuts = []
        for k in range(1, len(sents)):
            try:
                gap = float(sents[k]["rects"][0]["y0"]) - float(sents[k - 1]["rects"][-1]["y1"])
            except Exception:
                continue
            if gap < ratio * pitch:                      # ①
                continue
            # ⑤ **同栏闸（改版）**：只有"相邻两句在同一栏"时，纵向间隙才有段落含义。
            # 旧写法用"句首 x 的整块漂移 >0.35 页就不切"，把**两栏合并块**里的正常段落
            # 一起枪毙了（实测 `2611.17320` p1 的 b4 漂移 0.65，可视觉专员确认那里有 2 个真段首）。
            # 现在改成逐对判断：前一句末行与本句首行必须**横向重叠 ≥50%**（同栏）。
            try:
                _a = sents[k - 1]["rects"][-1]
                _c = sents[k]["rects"][0]
                _ox = min(float(_a["x1"]), float(_c["x1"])) - max(float(_a["x0"]), float(_c["x0"]))
                _wmin = max(1e-9, min(float(_a["x1"]) - float(_a["x0"]),
                                      float(_c["x1"]) - float(_c["x0"])))
                if _ox / _wmin < 0.5:
                    continue
            except Exception:
                continue
            if not str(sents[k - 1].get("text") or "").rstrip().endswith(tuple(_PARA_END)):
                continue                                  # ②
            prev_len = sum(len(str(sn.get("text") or "")) for sn in sents[:k])
            rest_len = sum(len(str(sn.get("text") or "")) for sn in sents[k:])
            if prev_len < min_side or rest_len < min_side:   # ③
                continue
            cuts.append(k)
        if not cuts:
            out.append(b)
            continue
        pieces, start = [], 0
        for k in cuts + [len(sents)]:
            pieces.append(sents[start:k])
            start = k

        def _ok_piece(piece):                            # ④
            t = " ".join(str(sn.get("text") or "") for sn in piece).strip()
            return len(t) >= min_piece or t.endswith(tuple(_PARA_END))

        if not all(_ok_piece(pc) for pc in pieces):
            out.append(b)
            continue
        for pi, piece in enumerate(pieces):
            nb = dict(b)
            nb.pop("fig", None)
            nb.pop("unit", None)
            nb.pop("fig_dropped", None)
            rects = [r for sn in piece for r in sn["rects"]]
            try:
                nb["rect"] = {"x0": round(min(float(r["x0"]) for r in rects), 4),
                              "y0": round(min(float(r["y0"]) for r in rects), 4),
                              "x1": round(max(float(r["x1"]) for r in rects), 4),
                              "y1": round(max(float(r["y1"]) for r in rects), 4)}
            except Exception:
                pass
            nb["text"] = " ".join(str(sn.get("text") or "") for sn in piece).strip()
            nb["sentences"] = piece
            # **char / line 区间必须按片重算**（第 94 轮自查）：原来直接继承父块的
            # `char_start/char_end/line_from/line_to`，于是三片共享同一段区间 ——
            # `qa reader_gate` 的 V4 会按 `line_to-line_from+1` 逐块统计，一个 17 行的块切三片
            # 就被数成 51 行；`qa para` 也是按 `line_from` 取几何。这里用
            # `_spans`（[块内起点, 块内终点, 行号]）把片的起止字符映射回**它自己的行号**。
            try:
                _f0 = int(piece[0].get("from") or 0)
                _f1 = int(piece[-1].get("to") or 0)
                _sp = b.get("_spans") or []

                def _line_of(_off: int):
                    for _s0, _e0, _lid in _sp:
                        if int(_s0) <= _off <= int(_e0):
                            return int(_lid)
                    return None

                _lf, _lt = _line_of(_f0), _line_of(_f1)
                if _lf is not None:
                    nb["line_from"] = _lf
                if _lt is not None:
                    nb["line_to"] = _lt
                if _lf is not None and _lt is not None:
                    nb["line_ids"] = [int(_lid) for _s0, _e0, _lid in _sp
                                      if _lf <= int(_lid) <= _lt]
                _cs = int(b.get("char_start") or 0)
                nb["char_start"] = _cs + _f0
                nb["char_end"] = _cs + _f1
            except Exception:
                pass
            nb["para_split_of"] = str(b.get("block_id") or "")
            # `order` 也要给每片一个**递增**值：多片共享父块的 order 会让"按 order 排序"
            # 的消费方（导出/大纲/工具栏）读到不稳定的相对次序。用小数偏移保持整体次序不变。
            try:
                nb["order"] = float(b.get("order") or 0) + pi * 1e-3
            except Exception:
                pass
            if pi:
                nb["block_id"] = f"b{nxt}"
                nxt += 1
                n_split += 1
            out.append(nb)
    if n_split:
        blocks[:] = out
    return n_split





# 数值行（表格数据行）的判据：`5389.79  22.46  0.8720  1 × (ref.)` 这类**不是句子**。
_NUM_TOK = re.compile(r"^(?:[\(\[]?[-+]?\d[\d.,:]*[\)\]]?|\d+(?:\.\d+)?\s*[×xX%]|\d+/\d+)$")


def looks_like_table_row(text: str) -> bool:
    """这一块像**表格数据行**而不是句子（第四十四轮 A4c）。

    现场（`math.optimization/2609.30914` p4/p7）：无框表 pdfplumber 一个都不认
    （`page_tables` 返回 0 个单元），于是整行数据被当成 `body`：
      · 送去翻译 → 译出来是断词碎句（"6 × Ray Tune 5389.79 22.46 0.8720 1 × (ref.)"）；
      · reader 门的 V2/V3 把它当"半句块/句尾不合规"统计（4/16、1/186 的真因）。
    判据（保守）：4–30 个词、**不以句末标点收尾**、数值词 ≥3 且占比 ≥15%。
    """
    t = (text or "").strip()
    if not t:
        return False
    toks = [x for x in re.split(r"\s+", t) if x]
    if not (4 <= len(toks) <= 200):
        return False
    num = sum(1 for x in toks if _NUM_TOK.match(x))
    if num < 3:
        return False
    if t.endswith((".", "。", "!", "?", "！", "？")):
        # 以句号收尾仍可能是"整张表 + 粘在后面的半句"（实测 `2609.30914 p7`：
        # 25 行数据行最后粘着 `…100 evaluations.`）。只有数值**极密**时才认，避免误伤正文。
        return num >= 8 and num / len(toks) >= 0.35
    if len(toks) <= 30:
        return num / len(toks) >= 0.15
    # 长块（整张表的数据行都在一块里）：要求**数值更密**才判表，
    # 避免把"带数字的正文段"误判（实测 `2609.30914 p7` 的 TABLE II 整表 237 字，
    # 数值占比 0.3+；正常正文段的数值占比普遍 <0.1）。
    return num >= 8 and num / len(toks) >= 0.18


def looks_like_non_prose_fragment(text: str) -> bool:
    """这一块像**表格单元/图内标签**而不是句子（第四十四轮 A4c，门禁口径用）。

    为什么需要它：无框表与图内框图文字在 `page_tables` 里**一个单元都没有**
    （实测 `2609.30914` p4/p7：`_extract_bounded` 0.6 s 返回 0 张表），这类文本只能靠形态认。
    现场三例（reader 门 V3 的 3 个"半句块"全部来自它们）：
      · `Debugging, correctness validation, Default (no flag) small problems`（表单元，8pt）
      · `Execute the optimization with a selected backend tial CPU baseline for …`（两格粘连）
      · `Step C++ Core Python Initialize opt.initialize(params) Set model opt.setModel(fn)`（框图标签）
    判据（任一成立即算"非散文"，且**必须**不以句末标点收尾、≤25 词）：
      ① 数值数据行（`looks_like_table_row`）；
      ② 词组链：≥2 个逗号且**没有限定动词**（is/are/was/were/can/will/should/may/must/…）；
      ③ 代码/标识符形态：≥50% 的词含 `(`/`)`/`=`/`.`+小写标识符/下划线。
    """
    t = (text or "").strip()
    if not t or t.endswith((".", "。", "!", "?", "！", "？")):
        return False
    toks = [x for x in re.split(r"\s+", t) if x]
    if not (2 <= len(toks) <= 25):
        return False
    if looks_like_table_row(t):
        return True
    if t.count(", ") >= 2 and not re.search(
            r"\b(is|are|was|were|be|been|can|could|will|would|should|may|might|must|"
            r"has|have|had|does|do|did|provides?|achieves?|shows?|allows?|enables?)\b", t, re.I):
        return True
    codeish = sum(1 for x in toks if re.search(r"[\(\)=]|\.[a-z_]|[a-z_][A-Z]", x))
    return codeish >= 0.5 * len(toks)



def normalize_card_idx(blocks: list[dict]) -> int:
    """把本页图卡 `fig.idx` 归一到 **0..N-1**（第四十四轮 A5b）。

    现场（`ml.efficiency/2609.30998 p13`）：该页两张卡的 `idx` 是 **1 和 2**（因为同页
    r0 那张卡在准入阶段被撤掉，区域 id 保留原编号），而前端是按 **`regions[idx]` 位置**
    取图区的 ⇒ `idx=1` 拿到 r2（本页 renderable=0 的那张）、`idx=2` 越界 ⇒
    `window.__figStatus.total = 0`，图内文字一条也铺不出来（W66 红、W65 的"自动题注"也跟着丢）。
    归一的判据很硬：只有当 idx 集合 **不等于** {0..N-1} 时才重排，且保持原有先后顺序；
    原值写进 `idx_orig` 便于追溯。
    """
    cards = []
    for b in blocks or []:
        f = b.get("fig") or {}
        if f.get("idx") is None or b.get("junk") or str(b.get("role")) == "junk":
            continue
        try:
            cards.append((int(f["idx"]), b))
        except Exception:
            continue
    if not cards:
        return 0
    # ⓪ **同一张卡被登记了两次**（第四十四轮 A5h）。
    # 现场（`ml.training/2605.05049 p5`）：b0 与 b1 都是 `role=caption`、`fig.idx=1`、
    # 矩形完全相同 ⇒ W34 判"两卡绑同一个图区 r1"，且侧车的 r1/r2 退化成同一个矩形
    # （前端按 idx 取图区时拿到错的那张）。判据只认"矩形完全一致"（容差 1e-4），
    # 保留**行数更多/有题注文本**的那个，其余摘掉卡身份（`fig_dropped` 留痕）。
    _seen: dict[tuple, dict] = {}
    for _i, _b in cards:
        _f = _b.get("fig") or {}
        try:
            _k = tuple(round(float(_f.get(_kk) or 0), 4) for _kk in ("x0", "y0", "x1", "y1"))
        except Exception:
            continue
        _prev = _seen.get(_k)
        if _prev is None:
            _seen[_k] = _b
            continue
        # 谁更"像卡"：题注文本 > 行数
        _keep_new = (bool((_b.get("fig") or {}).get("caption_text"))
                     and not (_prev.get("fig") or {}).get("caption_text")) or (
            len(_b.get("line_ids") or []) > len(_prev.get("line_ids") or []))
        _drop = _prev if _keep_new else _b
        _keep = _b if _keep_new else _prev
        _seen[_k] = _keep
        try:
            _drop["fig_dropped"] = {**(_drop.get("fig") or {}),
                                    "drop_reason": "duplicate_card_same_rect"}
            _drop.pop("fig", None)
            if str(_drop.get("role") or "") == "caption":
                # 重复的题注不是正文：标 junk（阅读器隐藏），否则用户会看到两遍同一段题注
                _drop["role"] = "junk"
                _drop["junk"] = True
        except Exception:
            pass
    cards = [(i, b) for i, b in cards if b.get("fig")]
    cards.sort(key=lambda x: x[0])
    want = set(range(len(cards)))
    have = {i for i, _ in cards}
    if have == want:
        return 0
    n = 0
    for new_i, (old_i, b) in enumerate(cards):
        f = b["fig"]
        if old_i != new_i:
            f.setdefault("idx_orig", old_i)
            f["idx"] = new_i
            n += 1
    return n


# ---------------------------------------------------------------------------
# P1-10c（第四十八轮）：卡图文件名不变量 `fig["img"] == p<page>_<idx>.png`
# ---------------------------------------------------------------------------
_CARD_IMG_RE = re.compile(r"^p(\d+)_(\d+)\.png$")
_RECT_KEYS = ("x0", "y0", "x1", "y1")


def card_img_name(page: int, idx: int) -> str:
    """卡图的标准文件名——管线不变量 `fig["img"] == p<page>_<idx>.png` 的唯一拼法。

    为什么要有这个函数：文件名被三处各自拼（`figures.crop_region` 落盘、`refresh_changed_card_crops`
    重渲、`qa/tasks.py` 的 W34 取 `.rect` 戳），任何一处手拼都有可能漂移。集中一处后
    "谁在维护不变量"一眼可见。
    """
    return f"p{int(page)}_{int(idx)}.png"


def _card_rect_of(f: dict) -> dict | None:
    """把 `fig` 的矩形收成 `{x0,y0,x1,y1}`；缺字段/非数值 → `None`（不抛、不猜）。

    不用 `try/except float()`：本仓库有 G-NOSILENT 硬门（`except → return None` 算"静默失败"），
    而且"矩形读不出来就不要动卡图"本来也是显式判断，不是异常路径。
    """
    out: dict[str, float] = {}
    for k in _RECT_KEYS:
        v = f.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        out[k] = float(v)
    return out


def _stamp_matches_rect(stamp, rect: dict, *, tol: float = 0.002) -> bool:
    """`.rect` 戳里的矩形是否就是 `rect`（与 `figbind.refresh_changed_card_crops` 同容差 0.002）。"""
    try:
        old = json.loads(stamp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(old, dict):
        return False
    try:
        return all(abs(float(old.get(k, -9)) - float(rect[k])) <= tol for k in _RECT_KEYS)
    except (TypeError, ValueError):
        return False


def cardimg_repair_enabled() -> bool:
    """读路径的卡图不变量修复是否开启（`ZJNOTE_CARDIMG_REPAIR`，默认开）。

    为什么必须要有这个开关：这条修复会在**读路径**真实搬 `data/figures` 里的文件。
    "只读度量/审计窗口"与 G-ISOLATE 需要能整体关掉它；关掉时**一个文件都不搬**，
    违规仍由 `census_card_img_names()`（W34b 门）如实报告 —— 即"只报告、不修"。
    """
    return _env_on("ZJNOTE_CARDIMG_REPAIR", "1")


def _collect_card_imgs(settings: Settings, doc_id: str, page: int,
                       blocks: list[dict]):
    """收集本页"有整数 `idx` 的卡"及其不变量目标名（只读，不 stat、不读戳）。"""
    from pathlib import Path as _P
    figdir = _P(settings.data_dir) / "figures" / str(doc_id).replace("/", "__")
    page = int(page)
    cards: list[dict] = []
    for b in blocks or []:
        f = b.get("fig")
        if not isinstance(f, dict) or f.get("idx") is None:
            continue
        rect = _card_rect_of(f)
        if rect is None:
            continue
        raw_idx = f.get("idx")
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, str)):
            continue
        if isinstance(raw_idx, str) and not raw_idx.strip().isdigit():
            continue
        idx = int(raw_idx)
        cards.append({"f": f, "idx": idx, "rect": rect, "block": b.get("block_id"),
                      "want": card_img_name(page, idx), "img": str(f.get("img") or "")})
    return cards, figdir


def _build_card_img_plan(cards: list[dict], figdir, page: int):
    """把"违规卡"分成 rename / render / 不动（idx 重复）三类并给出计划（只读）。

    需要动手的判定：
      ① 名字不是 `p<page>_<idx>.png`（全库 1,722 张卡的普查形态）；
      ② 名字对但文件缺失（前端 404）；
      ③ 名字对但 `.rect` 戳与卡矩形不符（内容是**别的矩形**的裁图 —— 几何规则在渲染之后
         又改过、而这一页只走缓存没经过 `refresh_changed_card_crops`）。③ 是本轮补的口径：
         不变量包含"内容就是这张卡矩形的裁图"，只比文件名不够。

    返回 `(plan, errors, ok)`：`ok` = 不需要动手的卡数。
    """
    todo: list[dict] = []
    for c in cards:
        if c["img"] != c["want"]:
            todo.append(c)
            continue
        _png = figdir / c["img"]
        if not _png.is_file() or not _stamp_matches_rect(_png.with_suffix(".rect"), c["rect"]):
            c["stamp_only"] = True
            todo.append(c)
    ok = len(cards) - len(todo)
    if not todo:
        return [], [], ok
    # 同一个旧文件名被多张卡共用（历史脏数据）→ 不能改名（会搬错内容），一律走重渲。
    _src_use: dict[str, int] = {}
    for c in cards:
        if c["img"]:
            _src_use[c["img"]] = _src_use.get(c["img"], 0) + 1
    # 目标名被多张卡共用（idx 重复——`normalize_card_idx` 之后理论上不该有）→ 不动数据。
    _want_use: dict[str, int] = {}
    for c in cards:
        _want_use[c["want"]] = _want_use.get(c["want"], 0) + 1
    plan: list[dict] = []
    errors: list[str] = []
    for c in todo:
        if _want_use.get(c["want"], 0) > 1:
            # 目标文件名被**两张卡共用**（idx 重复）：改名或重渲都会让其中一张卡指向别人的图
            # ⇒ **不动数据**，显式上报，让 W34 的「同一页两张卡绑了同一个图区」继续红着
            #（不在数据面把问题掩盖成"看起来正常"）。
            errors.append(f"{c['block']} idx 重复 r{c['idx']}（目标 {c['want']} 被多卡共用）")
            continue
        if c.get("stamp_only"):
            plan.append({**c, "mode": "render"})     # 名字已对，内容/戳要按当前矩形重渲
            continue
        m = _CARD_IMG_RE.match(c["img"])
        src = (figdir / c["img"]) if c["img"] else None
        renameable = bool(
            src is not None and m and int(m.group(1)) == page
            and _src_use.get(c["img"], 0) == 1
            and src.is_file()
            and _stamp_matches_rect(src.with_suffix(".rect"), c["rect"])
        )
        plan.append({**c, "mode": "rename" if renameable else "render"})
    return plan, errors, ok


def card_img_fix_plan(settings: Settings, doc_id: str, page: int, blocks: list[dict]) -> dict:
    """**只读预演**：与 `repair_card_img_names` **同一套判据**的修复计划（脚本 dry-run 用）。

    `scripts/repair_card_imgname.py` 绝不自己重新推导判据（否则 dry-run 说的与 apply 做的会漂移）。
    返回 `{"cards","ok","plan","errors","renamed","rendered"}`；不写任何文件。
    """
    cards, figdir = _collect_card_imgs(settings, doc_id, page, blocks)
    plan, errors, ok = _build_card_img_plan(cards, figdir, int(page))
    # 对外只给"可读的计划"：`f` 是块上 `fig` 的引用（执行体内部要用），不进 JSON/审计输出
    shown = [{k: v for k, v in c.items() if k != "f"} for c in plan]
    return {"cards": len(cards), "ok": ok, "plan": shown, "errors": errors,
            "renamed": sum(1 for c in plan if c["mode"] == "rename"),
            "rendered": sum(1 for c in plan if c["mode"] == "render")}


def repair_card_img_names(settings: Settings, doc_id: str, page: int,
                          blocks: list[dict], *, write: bool = True) -> dict:
    """**根因修复（P1-10c）**：卡 `idx` 变过之后，把卡图文件名/内容同步回不变量。

    病灶：`normalize_card_idx()` 在**卡图已经渲染之后**把 `fig.idx` 从区域编号（100/300/1…）
    归一到 `0..N-1`，但既不重渲卡图也不改 `fig["img"]` ⇒ 磁盘上仍是 `p6_100.png`。
    后果有两个，都是用户/门禁能看到的：

    * **W34 语义错**：门禁按"当前 idx"取 `p<page>_<idx>.rect` 戳，拿到的是**另一张卡**的矩形
      ⇒ 判"裁图 rect 与绑定不符"（实测 `networks/2605.20982 p6`）；
    * 前端按 `idx` 取 `p<page>_<idx>.png` 直接 404（历史 `2609.30998 p13` 的"图未生成"）；
      `figure_img` 目前只能靠 `v=<sha8>` 反查同页兜底，属于补丁而非不变量。

    全库普查：**1,722 张卡 / 394 篇**的 `img` 名字不带当前 `idx`（P1-10b 证据）。

    修法（**方案 A 为主、方案 B 兜底**，正确性 > 性能）：
      ① **纯改名**（绝大多数）：旧文件 `p<page>_<old>.png` 存在、名字属于本页、且它的
         `.rect` 戳**就是这张卡当前的矩形**（内容可信，就是这张卡的裁图）→ `os.replace` 到
         `p<page>_<new>.png`，戳一起搬过去。**不重渲**（同 rect 的渲染是确定性的，P1-10b
         实测字节相同），因此零 PDF I/O；
      ② **重渲兜底**：旧文件不存在 / 戳与当前矩形不符（几何规则在渲染之后又改过）/ 名字被
         另一张卡共用 → 调 `figures.crop_region()` 按**当前矩形**渲到新名字（写 PNG + 戳）。
         其中"名字已对、只是 `.rect` 戳不符"的卡也走这条（原地重渲，不搬家）。
      ③ **同页互换/冲突**：两个目标名可能正是对方当前的旧名 ⇒ 先把所有改名来源 `os.replace`
         到本页唯一的临时名，再统一落到目标名（**两步改名**），绝不互相覆盖。

    只对**违反不变量的卡**动手：正常页只做"名字字符串比较 + 一次 stat + 一次 `.rect` 小文件读"
    （实测单页 <0.1 ms），**零写入**；违反的页才动文件。幂等：修完后名字/戳都对上，
    再次调用直接返回（`renamed=rendered=0`）。

    `write=False` / 只读区间（`_writes.readonly_active()`）：**一律不写**（P1-1 隔离口径），
    返回 `skipped>0` 的空操作字典，让调用方知道"不变量这次没被维护"。

    返回统计：`{"checked", "ok", "renamed", "rendered", "errors"}`。
    """
    stats = {"checked": 0, "ok": 0, "renamed": 0, "rendered": 0, "aligned": 0,
             "errors": []}
    if not blocks:
        return stats
    if not write or _writes.readonly_active():
        # P1-1 只读区间：**不搬文件、不重渲、不写侧车**（隔离契约），但**必须在内存里等价地
        # 完成同一套修复的"计算结果"**：`write=False` 与 `write=True` 的块内容要逐字节相等
        # （`tests/test_round48_write_equivalence.py`）。做法是走同一套计划（`_build_card_img_plan`），
        # 但不改磁盘：
        #   · mode=rename → 内容 = 旧卡图字节（写路径就是把它 rename 到目标名，内容不变）；
        #   · mode=render → `crop_region(..., write=False)` 渲到 /tmp 取字节（写路径会落盘，字节相同）；
        #   · 无违规的卡不动。
        # 只读态下目标文件可能尚未生成（下一次写路径会补），前端取图走 `idx` 而非 `img`，不受影响。
        from labs_reading import figures as _figs_ro
        _cards_ro, _figdir_ro = _collect_card_imgs(settings, doc_id, page, blocks)
        _plan_ro, _errs_ro, _ok_ro = _build_card_img_plan(_cards_ro, _figdir_ro, int(page))
        stats["checked"] = len(_cards_ro)
        stats["ok"] = _ok_ro
        stats["errors"].extend(_errs_ro)
        for _c in _plan_ro:
            _raw = None
            if _c["mode"] == "rename":
                _p = _figdir_ro / _c["img"]
                if _p.is_file():
                    _raw = _p.read_bytes()
            if _raw is None:
                try:
                    _raw = _figs_ro.crop_region(settings, doc_id, page, _c["idx"],
                                                _c["rect"], write=False).read_bytes()
                except Exception as exc:     # noqa: BLE001 - 显式上报（G-NOSILENT）
                    from labs_reading import figtruth as _ftro
                    _ftro.report_failure("layout/repair_card_img_names(readonly)", exc)
                    stats["errors"].append(f"{type(exc).__name__}: {exc}")
                    continue
            _c["f"]["img"] = _c["want"]
            _c["f"]["img_bytes"] = len(_raw)
            _c["f"]["img_sha"] = hashlib.sha1(_raw).hexdigest()[:8]
            stats["aligned"] += 1
        return stats
    if not cardimg_repair_enabled():
        # 开关关 = **读路径完全不介入**（只报告不修）：违规交给 `census_card_img_names()`/W34b。
        return stats
    cards, figdir = _collect_card_imgs(settings, doc_id, page, blocks)
    stats["checked"] = len(cards)
    if not cards:
        return stats
    page = int(page)
    plan, errors, ok = _build_card_img_plan(cards, figdir, page)
    stats["ok"] = ok
    stats["errors"].extend(errors)
    if not plan:
        return stats                     # **正常页零 IO / 零写**（热路径必须便宜）
    try:
        _repair_apply(settings, doc_id, page, figdir, plan, stats)
    except Exception as exc:     # noqa: BLE001 - 单项失败要显式上报，不再静默吞
        from labs_reading import figtruth as _ft
        _ft.report_failure("layout/repair_card_img_names", exc)
        stats["errors"].append(f"{type(exc).__name__}: {exc}")
    # 审计（P1-10c）：真实库的卡图改名/重渲属于**数据面写**，必须可追溯（谁/哪页/旧名→新名）。
    # 写到 `data/logs/`（诊断目录，不经内容写门禁）；失败显式上报，不静默。
    if stats["renamed"] or stats["rendered"] or stats["errors"]:
        try:
            import time as _t
            from pathlib import Path as _Pl
            logd = _Pl(settings.data_dir) / "logs"
            logd.mkdir(parents=True, exist_ok=True)
            rec = {"ts": _t.strftime("%Y-%m-%dT%H:%M:%S"), "doc_id": doc_id,
                   "page": page, "renamed": stats["renamed"],
                   "rendered": stats["rendered"], "errors": stats["errors"][:5],
                   "cards": [{"block": c["block"], "idx": c["idx"], "old": c["img"],
                              "new": c["want"], "mode": c["mode"]} for c in plan]}
            with (logd / "cardimg_repair.jsonl").open("a", encoding="utf-8") as _fh:
                _fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:   # noqa: BLE001 - 显式上报（G-NOSILENT）
            from labs_reading import figtruth as _ftlog
            _ftlog.report_failure("layout/repair_card_img_names/audit", exc)
    return stats


def _repair_apply(settings: Settings, doc_id: str, page: int, figdir,
                  plan: list[dict], stats: dict) -> None:
    """`repair_card_img_names` 的执行体（拆出来只为让主函数读完一处就懂策略）。

    执行顺序（**正确性关键**）：先"改名来源 → 临时名"，再"重渲"，最后"临时名 → 目标名"。
    如果不分步，`A: p_1→p_0` / `B: p_0→p_1` 这种同页互换会互相覆盖。
    """
    import os as _os
    tmp_png = lambda i: figdir / f".repair-{page}-{i}.png"          # noqa: E731
    tmp_stamp = lambda i: figdir / f".repair-{page}-{i}.rect"       # noqa: E731
    renamed: list[tuple[dict, int]] = []
    placed: set[int] = set()
    try:
        # ① 改名来源先挪到临时名（PNG + `.rect` 戳一起）
        for i, c in enumerate(plan):
            if c["mode"] != "rename":
                continue
            src = figdir / c["img"]
            _os.replace(src, tmp_png(i))
            src_stamp = src.with_suffix(".rect")
            if src_stamp.is_file():
                _os.replace(src_stamp, tmp_stamp(i))
            renamed.append((c, i))
        # ② 需要重渲的卡：按**当前矩形**渲到新名字（写 PNG + 戳，crop_region 自己原子写）
        from labs_reading import figures as _figs
        for c in plan:
            if c["mode"] != "render":
                continue
            out = _figs.crop_region(settings, doc_id, page, c["idx"], c["rect"])
            _set_card_img(c["f"], out)
            stats["rendered"] += 1
        # ③ 临时名落到目标名（目标处即使有旧文件也已被第①步腾空或本就无关——
        #    `os.replace` 会原子覆盖，任何残留的旧同名文件都是本页这一 idx 的陈旧产物）
        for c, i in renamed:
            _os.replace(tmp_png(i), figdir / c["want"])
            placed.add(i)
            if tmp_stamp(i).is_file():
                _os.replace(tmp_stamp(i), (figdir / c["want"]).with_suffix(".rect"))
            _set_card_img(c["f"], figdir / c["want"])
            stats["renamed"] += 1
    finally:
        # 异常中断时清掉临时文件（不留 `.repair-*` 垃圾；原图已在临时名里，尽量搬回去）
        for _c, _i in renamed:
            if _i in placed:                 # 已落到目标名并且 img 已同步的项不要回搬
                continue
            try:
                if tmp_png(_i).is_file():
                    _os.replace(tmp_png(_i), figdir / _c["img"])
                if tmp_stamp(_i).is_file():
                    _os.replace(tmp_stamp(_i), (figdir / _c["img"]).with_suffix(".rect"))
            except OSError as _exc:
                stats["errors"].append(f"rollback {_c['img']}: {_exc}")


def _set_card_img(f: dict, path) -> None:
    """把 `img` / `img_bytes` / `img_sha` 三件套同步到 `path` 指向的卡图。

    `img_sha` 是前端 `<img src=...&v=sha>` 的缓存版本号（W38 逐张比对）——改名不会改变内容，
    但**重渲会**，所以这里统一按磁盘字节重算（只读这一次文件；改名路径也读，保证不变量真成立）。
    """
    try:
        raw = path.read_bytes()
    except OSError as exc:                   # noqa: BLE001 - 显式上报，不许静默吞
        from labs_reading import figtruth as _ft2
        _ft2.report_failure("layout/repair_card_img_names", exc)
        f["img"] = path.name
        return
    f["img"] = path.name
    f["img_bytes"] = len(raw)
    f["img_sha"] = hashlib.sha1(raw).hexdigest()[:8]


def census_card_img_names(settings: Settings, *, full: bool = False,
                          sample_stride: int = 8, docs: set[str] | None = None,
                          max_violations: int = 200) -> dict:
    """全库普查卡图文件名不变量（P1-10c 的**永久门禁量测体**，W34b 用它）。

    查三类违规（任一即违规，阈值 0）：
      ① `fig["img"]` 名 != `p<page>_<idx>.png`（P1-10b 普查的 1,722 张卡就是这一类）；
      ② 目标名文件或旧名文件不存在（前端会 404，图内文字铺不出来）；
      ③ `.rect` 戳与卡矩形不符（W34 的"裁图 rect 与绑定不符"，会拿到**另一张卡**的戳）。

    另查**绑定一致性**两类（P3 在 `optics.coherent/th3j.5 p2` 报的 `binding_missing` 家族）：
      ④ `no_region`：卡存在但侧车没有对应 region（含侧车 `binding_why=cards_without_region`）；
      ⑤ `region_mismatch`：卡 rect 与侧车 region rect 的最大 IoU < 0.95（前端会拒绝渲染热区）。
      判"陈旧侧车"与"真不符"的口径：侧车自己的 `manifest[].rect` 若 ≠ 当前卡矩形 ⇒ 该侧车是
      旧版布局的产物（下次分析自愈），只计 `binding.stale`、**不算违规**（否则每次改版面门禁都会红）。

    档位：
      * **轻量档**（默认）：按 rowid 步进抽样（确定性，不受集合顺序影响）+ 强制包含
        `_CARDIMG_ANCHORS` 里的历史现场页 → `qa tasks` 里秒级可跑；
      * **全量档**（`full=True`，或门禁环境变量 `ZJNOTE_CARDIMG_FULL=1`）：逐页扫全部块缓存。
        实测 3,371 页 / 90 MB `blocks_json` 读盘 ~8.5 s（P1-10c 真库实测），可接受。

    `docs`：可选文档白名单（副本库演练/按篇复核用），None = 全库。
    """
    from pathlib import Path as _P
    out: dict = {"mode": "full" if full else "sample", "pages_scanned": 0, "cards": 0,
                 "docs": 0, "n_violations": 0, "violations": [],
                 "by_kind": {"name": 0, "missing": 0, "stamp": 0,
                             "no_region": 0, "region_mismatch": 0}}
    import sqlite3 as _sq
    try:
        conn_ = _sq.connect(f"file:{settings.data_dir / 'index.sqlite'}?mode=ro", uri=True,
                            timeout=20)
        conn_.row_factory = _sq.Row
        sql = "SELECT doc_id, page, blocks_json FROM page_layout WHERE blocks_json IS NOT NULL"
        args: tuple = ()
        if not full:
            sql += " AND (rowid % ?) = 0"
            args = (max(1, int(sample_stride)),)
        rows = conn_.execute(sql, args).fetchall()
        if not full:                     # 抽样档强制带上历史现场页（W34 命中页 + 归一化现场页）
            for _d, _p in _CARDIMG_ANCHORS:
                try:
                    _r = conn_.execute(
                        "SELECT doc_id, page, blocks_json FROM page_layout"
                        " WHERE doc_id=? AND page=?", (_d, _p)).fetchone()
                except _sq.Error:
                    _r = None
                if _r is not None and not any(r["doc_id"] == _r["doc_id"]
                                              and r["page"] == _r["page"] for r in rows):
                    rows.append(_r)
    except _sq.Error as exc:             # noqa: BLE001 - 门禁量测失败必须显式报，不许静默空
        from labs_reading import figtruth as _ftc
        _ftc.report_failure("layout/census_card_img_names/open", exc)
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    finally:
        if conn_ is not None:
            conn_.close()
    _docs: set[str] = set()
    _cards_by_page: dict[tuple[str, int], list[dict]] = {}
    _scanned_pages: list[tuple[str, int]] = []
    figroot = _P(settings.data_dir) / "figures"
    for r in rows:
        doc_id = str(r["doc_id"])
        if docs is not None and doc_id not in docs:
            continue
        out["pages_scanned"] += 1
        try:
            payload = json.loads(r["blocks_json"] or "{}")
        except ValueError as exc:        # noqa: BLE001 - 坏缓存必须计数上报（显式违规）
            out["by_kind"]["missing"] += 1
            out["violations"].append({"doc_id": doc_id, "page": int(r["page"]),
                                      "kind": "bad_blocks_json",
                                      "detail": f"{type(exc).__name__}: {exc}"[:200]})
            out["n_violations"] = len(out["violations"])
            continue
        if not isinstance(payload, dict):
            continue
        page = int(r["page"])
        _scanned_pages.append((doc_id, page))
        figdir = figroot / doc_id.replace("/", "__")
        _cards: list[dict] = []
        for b in payload.get("blocks") or []:
            f = b.get("fig") if isinstance(b, dict) else None
            if not isinstance(f, dict) or f.get("idx") is None:
                continue
            out["cards"] += 1
            _docs.add(doc_id)
            raw_idx = f.get("idx")
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, str)):
                continue
            if isinstance(raw_idx, str) and not raw_idx.strip().isdigit():
                continue
            idx = int(raw_idx)
            rect = _card_rect_of(f)
            if rect is not None:
                _cards.append({"idx": idx, "rect": rect, "block": b.get("block_id")})
            want = card_img_name(page, idx)
            img = str(f.get("img") or "")
            bad_kind = ""
            detail = ""
            if img != want:
                bad_kind, detail = "name", f"img={img} want={want}"
            elif not (figdir / img).is_file():
                bad_kind, detail = "missing", f"{img} 不存在"
            elif rect is not None and not _stamp_matches_rect(
                    (figdir / img).with_suffix(".rect"), rect):
                bad_kind, detail = "stamp", f"{img}.rect 与卡矩形不符"
            if not bad_kind:
                continue
            out["by_kind"][bad_kind if bad_kind in out["by_kind"] else "missing"] += 1
            if len(out["violations"]) < max_violations:
                out["violations"].append({"doc_id": doc_id, "page": page,
                                          "block": b.get("block_id"), "idx": idx,
                                          "kind": bad_kind, "detail": detail})
            out["n_violations"] = len(out["violations"])
        if _cards:
            _cards_by_page[(doc_id, page)] = _cards
    # ===== 绑定一致性（卡 ↔ 侧车 region；P3 报的 binding_missing 家族） =====
    out["binding"] = {"sidecars": 0, "stale": 0, "unverifiable": 0,
                      "no_region": 0, "region_mismatch": 0, "no_text_region": 0}
    _side_paths = (sorted(figroot.glob("*/*.zh.json")) if full else
                   [figroot / d.replace("/", "__") / f"p{p}.zh.json"
                    for d, p in _scanned_pages])
    for _sp in _side_paths:
        if not _sp.is_file():
            continue
        _doc = _sp.parent.name.replace("__", "/")
        try:
            _pg = int(_sp.name[1:].split(".")[0])
        except (ValueError, IndexError):  # r48-silent-ok: 普查里单页解析失败计入 unverifiable（信息项），不当作违规
            continue
        try:
            _side = json.loads(_sp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:     # noqa: BLE001 - 坏侧车显式计数，不静默
            out["binding"]["unverifiable"] += 1
            if len(out["violations"]) < max_violations:
                out["violations"].append({"doc_id": _doc, "page": _pg, "kind": "bad_sidecar",
                                          "detail": f"{type(exc).__name__}: {exc}"[:200]})
            out["n_violations"] = len(out["violations"])
            continue
        if not isinstance(_side, dict):
            out["binding"]["unverifiable"] += 1
            continue
        out["binding"]["sidecars"] += 1
        if _side.get("binding_missing") and \
                str(_side.get("binding_why") or "") == "cards_without_region":
            out["binding"]["no_region"] += 1
            out["by_kind"]["no_region"] += 1
            if len(out["violations"]) < max_violations:
                out["violations"].append({"doc_id": _doc, "page": _pg, "kind": "no_region",
                                          "detail": "侧车 binding_why=cards_without_region"
                                                    "（该页有卡但无任何 region 绑定）"})
            out["n_violations"] = len(out["violations"])
            continue
        _cards = _cards_by_page.get((_doc, _pg))
        if not _cards:
            out["binding"]["unverifiable"] += 1
            continue
        _by_rid: dict[str, dict] = {}
        for _r in _side.get("regions") or []:
            if isinstance(_r, dict) and _r.get("region_id") is not None \
                    and isinstance(_r.get("rect"), dict):
                _by_rid[str(_r["region_id"])] = _r["rect"]
        _man: dict[int, dict] = {}
        for _e in _side.get("manifest") or []:
            if not isinstance(_e, dict) or _e.get("fig_idx") is None:
                continue
            _man[int(_e["fig_idx"])] = _e
        for _c in _cards:
            _entry = _man.get(int(_c["idx"]))
            if not isinstance(_entry, dict):
                # 侧车没有这张卡的 manifest 记录（老格式/卡是后加的）→ 无法判定，按"不可核实"计
                out["binding"]["unverifiable"] += 1
                continue
            _mrect = _entry.get("rect") or {}
            _fresh = isinstance(_mrect, dict) and bool(_mrect) and all(
                abs(float(_mrect.get(_k, -9)) - _c["rect"][_k]) <= 0.004 for _k in _RECT_KEYS)
            if not _fresh:
                # 侧车是**旧版布局**的产物（它自己的 manifest 都对不上当前卡矩形）：下次分析自愈
                out["binding"]["stale"] += 1
                continue
            _rid = _entry.get("region_id")
            if _rid is None:
                # 归属管线**明确判定"这张卡没有 region"**（典型：图内无文字/无热区，
                # 如 `2605.15284 p54` 的整条 raster 底带、`2609.11133 p14` 的 text_free_band）。
                # 这是"没有热区"而不是"绑定错了"——信息项，不算违规（不改阈值、不硬造 region）。
                out["binding"]["no_text_region"] = out["binding"].get("no_text_region", 0) + 1
                continue
            _rr = _by_rid.get(str(_rid))
            if _rr is None:
                # manifest 说有 region，但侧车里那块 region 不见了 ⇒ 真 desync
                out["binding"]["no_region"] += 1
                out["by_kind"]["no_region"] += 1
                if len(out["violations"]) < max_violations:
                    out["violations"].append({
                        "doc_id": _doc, "page": _pg, "block": _c.get("block"),
                        "idx": _c["idx"], "kind": "no_region",
                        "detail": f"manifest 指向 {_rid}，侧车里不存在该 region"})
                out["n_violations"] = len(out["violations"])
                continue
            try:
                _best = float(_geom.iou(_c["rect"], _rr))
            except (KeyError, TypeError, ValueError):
                out["binding"]["unverifiable"] += 1
                continue
            if _best >= 0.95:
                continue
            out["binding"]["region_mismatch"] += 1
            out["by_kind"]["region_mismatch"] += 1
            if len(out["violations"]) < max_violations:
                out["violations"].append({"doc_id": _doc, "page": _pg,
                                          "block": _c.get("block"), "idx": _c["idx"],
                                          "kind": "region_mismatch",
                                          "detail": f"manifest region {_rid} 与卡矩形 IoU={_best:.3f}"})
            out["n_violations"] = len(out["violations"])
    out["docs"] = len(_docs)
    out["truncated"] = out["n_violations"] >= max_violations
    return out


#: 抽样档**强制包含**的历史现场页：W34 首红页（P1-10b 修过）、归一化现场页、两卡同 rect 现场页。
#: 这些页一旦回归，抽样档就必须能红（不能因为"抽样没抽到"而绿灯）。
_CARDIMG_ANCHORS: tuple[tuple[str, int], ...] = (
    ("networks/2605.20982", 6),
    ("ml.efficiency/2609.30998", 13),
    ("model-perf/2605.05049", 5),
    ("dc-network/2609.36111", 3),
)


def mark_table_row_fragments(blocks: list[dict], units: list[dict] | None,
                             *, min_cover: float = 0.55) -> int:
    """把"落在表格单元内、却被切成 `body` 的表行"标回 `table`（第四十四轮 A4b）。

    现场（`math.optimization/2609.30914` p4/p7）：TABLE I 跨栏后，个别表行被拆成独立块，
    角色留在 `body`。后果有两个，都是用户能看到的：
      ① **这类行被当成正文送去翻译**（与"表格不译"的约定相反，且译出来是断词碎句）；
      ② reader 门把它们的"句"当成半句块统计（V3 4/16、V2 1/189 的真因）——
         它们根本不是句子，是 `0.8720 1 × (ref.)` 这样的单元格。
    判据（全部满足才改，宁可不改）：
      ① 块落在**某个表格单元矩形**内的面积 ≥ `min_cover`；
      ② 不是散句：词数 < 25，或（句末标点 < 2 且 逗号 < 3）；
      ③ 角色不在"受保护"集合里（题注/标题/机构/图/代码/参考文献不动）。
    """
    if not blocks:
        return 0
    if not _env_on("ZJNOTE_TABLE_ROWS", "0"):
        return 0        # ⚠ 默认**关**：见 page_blocks 里的长注释（会造成 table_no_struct 退化）
    _PROTECT = {"table", "caption", "title", "heading", "affiliation", "contact",
                "reference", "code", "figure"}
    n = 0
    # ⓪ **数值行**：与表格单元无关（无框表连单元都没有），只按文本形态判断
    for b in blocks:
        if str(b.get("role") or "") in _PROTECT or b.get("fig") or b.get("junk"):
            continue
        if looks_like_table_row(b.get("text") or ""):
            b["role"] = "table"
            b["_row_fragment"] = True
            b["sentences"] = []
            n += 1
    if not units:
        return n
    _urects = []
    for u in units:
        r = u.get("rect") or u
        try:
            _urects.append((float(r.get("x0") or 0), float(r.get("y0") or 0),
                            float(r.get("x1") or 1), float(r.get("y1") or 1)))
        except Exception:
            continue
    if not _urects:
        return 0
    # ① 与"表格邻接"的单元格碎片：同一栏里紧贴表行（间隙 ≤2 倍行高）的短块，
    #    字号不大于表格行、不以句末标点收尾、≤14 词 ⇒ 视为同一张表的单元格。
    #    实测 `2609.30914 p4`：TABLE I 跨栏后 `Debugging, correctness validation,
    #    Default (no flag) small problems` 独占一块（8pt/2 行/无动词），夹在两条表行之间。
    _rows = [b for b in blocks
             if b.get("_row_fragment") or (b.get("role") == "table" and b.get("tbl"))]
    for b in list(blocks):
        if str(b.get("role") or "") in _PROTECT or b.get("fig") or b.get("junk"):
            continue
        txt = (b.get("text") or "").strip()
        if not txt or txt.endswith((".", "。", "!", "?", "！", "？")) or len(txt.split()) > 14:
            continue
        r = b.get("rect") or {}
        try:
            bx0, by0 = float(r.get("x0") or 0), float(r.get("y0") or 0)
            bx1, by1 = float(r.get("x1") or 1), float(r.get("y1") or 1)
        except Exception:
            continue
        _bsz = float(b.get("size") or 0)
        for row in _rows:
            if row is b:
                continue
            rr = row.get("rect") or {}
            try:
                rx0, ry0 = float(rr.get("x0") or 0), float(rr.get("y0") or 0)
                rx1, ry1 = float(rr.get("x1") or 1), float(rr.get("y1") or 1)
            except Exception:
                continue
            if float(row.get("size") or 0) and _bsz > float(row.get("size") or 0) + 0.6:
                continue                      # 字号明显更大 ⇒ 是正文，不是单元格
            _xov = max(0.0, min(bx1, rx1) - max(bx0, rx0))
            if _xov < 0.5 * max(1e-9, bx1 - bx0):
                continue                      # 不在同一栏
            _gap = min(abs(by0 - ry1), abs(ry0 - by1))
            _pitch = max(1e-9, float(b.get("size") or 10) / 700.0)
            if _gap <= 2.5 * _pitch:
                b["role"] = "table"
                b["_row_fragment"] = True
                b["sentences"] = []
                n += 1
                break
    for b in blocks:
        if str(b.get("role") or "") in _PROTECT or b.get("fig") or b.get("junk"):
            continue
        r = b.get("rect") or {}
        try:
            bx0, by0 = float(r.get("x0") or 0), float(r.get("y0") or 0)
            bx1, by1 = float(r.get("x1") or 1), float(r.get("y1") or 1)
        except Exception:
            continue
        area = max(1e-9, (bx1 - bx0) * (by1 - by0))
        txt = (b.get("text") or "").strip()
        _w = len(txt.split())
        _e = sum(txt.count(ch) for ch in (". ", "。", "? ", "! "))
        _c = txt.count(", ") + txt.count("，") + txt.count("; ") + txt.count("；")
        if _w >= 25 and (_e >= 2 or _c >= 3):
            continue                          # 真散文，别动
        for ux0, uy0, ux1, uy1 in _urects:
            ix = max(0.0, min(bx1, ux1) - max(bx0, ux0))
            iy = max(0.0, min(by1, uy1) - max(by0, uy0))
            if (ix * iy) / area >= min_cover:
                b["role"] = "table"
                b["_row_fragment"] = True
                b["sentences"] = []
                n += 1
                break
    return n


def _demote_phantom_tables(blocks: list[dict]) -> int:
    """把"没有真表结构 / 其实是正文或作者行"的 `role=table` 块降回 `body`（第四十四轮 A4）。

    为什么要单独一道：`role=table` 一旦成立，翻译就**跳过**（A 档"表格不译"），
    用户看到的是"一段正文被标成表格·不译"。而冤假错案有三个来源：
      ① `is_table_like()` 在作者名单/引用行上误判（姓名间的空隙被当成列缝）；
      ② pdfplumber 的 `text` 策略把多行等宽文本切成"无框表"；
      ③ 旧的 `attach_tables()` 只看 IoU，不看结构。
    判据（任一成立即降级）：①无 `tbl` 结构且正文词数 ≥25 且 ≥2 个句末标点；②作者行/机构行形态。
    """
    import os as _os
    if str(_os.environ.get("ZJNOTE_TABLE_STRICT", "1")) == "0":
        return 0
    n = 0
    for b in blocks:
        if b.get("role") != "table":
            continue
        # ⓪ 先看**块文本本身**是不是整段正文：是 ⇒ 无论 `tbl` 看起来多"整齐"都降级。
        # 实测 Operator-Level p4：1,093 字的正文被 `rebuild_best` 切成 4 列，单元格里全是
        # 句子的碎片（"Model inputs are organized|into|a calibration tier and a|…"），
        # 结构判据（非空占比/中位长度）居然都过得去 —— 所以必须先按**文本语义**否掉。
        _txt0 = (b.get("text") or "").strip()
        _w0 = len(_txt0.split())
        _e0 = sum(_txt0.count(ch) for ch in (". ", "。", "? ", "! "))
        # 注意：**不能只数句末标点**——实测 Operator-Level p5 那段正文被切在半句上
        # （"…per-direction NVLink 5.0 rate (1.8"），一个 ". " 都没有，但逗号/分号成串。
        # 所以判据是"词数够多 且（句末≥2 或 逗号≥3）"。
        _c0 = _txt0.count(", ") + _txt0.count("，") + _txt0.count("; ") + _txt0.count("；")
        if _w0 >= 25 and (_e0 >= 2 or _c0 >= 3):
            b["role"] = "body"
            b["_demoted_from_table"] = "prose"
            b.pop("tbl", None)
            n += 1
            continue
        # ① 有 `tbl` 结构但**结构本身是垃圾**（正文被切成 3–9 个"列"）⇒ 一并降级。
        # 为什么必须查这里：`tbl` 的挂载有三条路径（layout 的整表重建 / 词级重建 /
        # tables.attach_tables），只在一处加闸会漏（实测 Operator-Level p4 的 1,395 字正文
        # 被 rebuild_best 建成 3 列"表"，attach_tables 的闸根本没被走到）。
        if b.get("tbl"):
            try:
                from labs_reading import tables as _tb
                # ⚠ **单行块不按"坏结构"降级**：一行文本无从判断它是不是表头/表行片段
                # （实测 `2609.30914 p4` 的 `CPU Single-core CPU Sequential (scalar)` 是
                #  TABLE I 跨栏后被拆出的表头行；降成 body 会让"表格不译"的约定失效，
                #  并在 reader 门 V3 里被记成"半句块"）。prose 判据（上面 ⓪）仍然生效。
                if len(b.get("line_ids") or []) >= 2 and not _tb.table_struct_ok(b["tbl"]):
                    b["role"] = "body"
                    b["_demoted_from_table"] = "bad_struct"
                    b.pop("tbl", None)
                    n += 1
            except Exception:
                pass
            continue
        txt = (b.get("text") or "").strip()
        words = len(txt.split())
        ends = sum(txt.count(ch) for ch in (". ", "。", "? ", "! "))
        if words >= 25 and ends >= 2:
            b["role"] = "body"
            b["_demoted_from_table"] = "prose"
            n += 1
            continue
        try:
            if _looks_author_row(b, txt) or _AFFIL_RE.search(txt):
                b["role"] = "body"
                b["_demoted_from_table"] = "author"
                n += 1
        except Exception:
            pass
    return n


def settle_card_identity(blocks: list[dict]) -> int:
    """**卡身份归一**（第八十轮，终态不变量；幂等，冷/热两条读路径都跑）。

    为什么需要这一层：图卡在管线里被十几条规则轮流改几何，其中好几种情况会**撤掉卡身份**
    却不撤掉 `fig` 矩形 —— `enforce_card_invariants._drop()`、`no_crop`（"没有卡图就不是卡"）、
    `tabular`（"表格题注不许有图卡"）、以及"junk 不是卡"的 idx 清理。结果是块上留下
    **有 `fig` 却没有整数 `idx`** 的"幽灵卡"。下游各自 `int(idx or 0)` 处理它，于是：

      · 前端（`rail.js`）把幽灵卡当成 **r0** 渲染 ⇒ 与真卡 r0 抢同一个热区（用户报的"同一张图出现两次"）；
      · `tasks` 门 W34 判「两张卡绑了同一个图区 r0」+「裁图 rect 与绑定不符」；
      · `tasks` 门 W59 判「manifest 里 fig_idx 重复 [0, 0]」（侧车按 `fig_idx` 建区域）；
      · 所有几何 pass（`ensure_unique_card_idx` / `dedupe_duplicate_cards` /
        `clamp_cards_to_own_column` / `refresh_changed_card_crops` …）都以 `idx is None` 为
        "不是卡"而 `continue` ⇒ 幽灵卡谁也管不了。

    实测（修复前全库 3,396 页 / 2,692 张卡）：幽灵卡 **206 张**（其中 `role=caption` 且非 junk 的
    160 张）。所以把口径写成可依赖的单一真相：**有 `fig` ⇔ 是活卡 ⇔ `idx` 是整数**。
    撤卡时把整块 `fig` 挪到 `fig_dropped`（保留 `drop_reason`，审计不丢），块的文字身份不动。
    修复后实测（3,411 页）：活卡 2,477 张，`no_idx`/`dup_idx`/跨栏违例**全部为 0**。

    幂等性：第二次跑时已经没有"有 fig 没 idx"的块，函数直接返回 0（所以热缓存路径每次读都跑也没成本）。
    """
    n = 0
    # ⓪ **块身份也归这里管**（第 83 轮）：极少数块（实测 2 处，`2301.10343` p18 /
    # `2610.15730` p11）在管线里被追加进来却没拿到 `block_id`。后果不是崩溃而是**静默错位**：
    # 前端热区/审计/视觉接触表都按 `block_id` 定位那一块，没有 id 就只能 `null`，
    # 排查时"这一块到底是谁"无从对齐。这里补一个同页唯一的 id（只用已有字段，幂等）。
    _ids = {str(b.get("block_id")) for b in blocks if b.get("block_id")}
    for _b in blocks:
        if _b.get("block_id"):
            continue
        _i = len(_ids)
        while f"b{_i}" in _ids:
            _i += 1
        _b["block_id"] = f"b{_i}"
        _b["block_id_filled"] = True
        _ids.add(_b["block_id"])
        n += 1
    for b in blocks:
        # ① `unit != "figure"` 的块一律不是卡（旧快照可能残留 fig）
        if str(b.get("unit") or "") != "figure" and b.get("fig"):
            b.pop("fig", None)
            n += 1
    # ② 先算"已有身份"，给④补发 idx 用。
    #   补发规则：**取最小的空闲整数**（从 0 开始），不是 max+1。为什么必须是"最小空闲"：
    #   幽灵卡在侧车里一直按 `int(idx or 0)` 落成 **r0**，补发 0 号正好对上，侧车不用重建
    #   （补成 max+1 会让区域编号整体错位，W60 的 `desync` 立刻红）。
    used: set[int] = set()
    for b in blocks:
        f = b.get("fig") or {}
        if f and isinstance(f.get("idx"), int) and \
                str(b.get("role") or "") != "junk" and b.get("junk") is not True:
            used.add(int(f["idx"]))

    def _next_free() -> int:
        i = 0
        while i in used:
            i += 1
        return i

    # IoU 走 `zjnote.reading.geom.iou`（第四十八轮 P1-4：迁移前本函数是 11 份独立实现之一，
    # union 用 `max(1e-12, ...)` 兜底；对宽高为正的矩形与唯一实现**逐位相等**，6446 对真实数据 max|Δ|=0）。

    for b in blocks:
        f = b.get("fig") or {}
        if not f:
            continue
        # ③ junk 不是卡：整块挪到 `fig_dropped`（保留矩形与原因，审计不丢）
        if str(b.get("role") or "") == "junk" or b.get("junk") is True:
            b["fig_dropped"] = dict(f, drop_reason=str(f.get("drop_reason") or "junk"))
            b.pop("fig", None)
            n += 1
            continue
        # ④ **有 fig ⇒ 必须有整数 idx**。缺身份有两种来历，处理必须分开：
        #   (a) 上游 `ensure_unique_card_idx()` 把"重号的 junk 卡"的 idx 摘掉了，而**之后**
        #       `caption_guard()` 又按文本形态把同一个块提回 `role=caption` ⇒ 卡片图（`img`）
        #       和矩形都在，只有身份没了。这类是**真卡**，补发一个 idx 即可（实测
        #       `math.optimization/2609.30914` p9/p16：不补就丢掉 51 条图内文字，连"该图有没有
        #       可识别图区"都会判错）。
        #   (b) 同页另一张活卡与它几乎同矩形（IoU ≥0.90）⇒ 这是**同一张图的重复卡**，
        #       撤掉重复的那张（实测 `net.dc-network/2609.37828` p17：`Figure 4-2` 的两条题注
        #       绑同一块，撤掉重复后 W59 的 `fig_idx 重复 [0,0]` 才消失）。
        if not isinstance(f.get("idx"), int):
            dup = None
            for b2 in blocks:
                f2 = b2.get("fig") or {}
                if b2 is b or not isinstance(f2.get("idx"), int):
                    continue
                if str(b2.get("role") or "") == "junk" or b2.get("junk") is True:
                    continue
                try:
                    if _geom.iou(f, f2) >= 0.90:
                        dup = (b2, f2)
                        break
                except Exception:
                    continue
            if dup is not None:
                b["fig_dropped"] = dict(f, drop_reason="dup_card",
                                        dup_of=str(dup[0].get("block_id") or ""))
                b.pop("fig", None)
                n += 1
                continue
            # (c) **卡里压着正文 ⇒ 这不是图**（⑧ 补，2026-11-20）。为什么必须单独判：
            #     身份缺失本身就说明上游曾经**撤过这张卡**（`ensure_unique_card_idx` 只对
            #     "重号的 junk 卡"清 idx），而 `caption_guard()` 只按文本形态把块提回 caption，
            #     并不知道那块几何是不是图。实测 `math.optimization/2609.30914` p9：
            #     补发 idx 后这张卡（0.080,0.523)-(0.920,0.787) 把 `BlackBoxOptim.DE [15] …` /
            #     `BQPhy is invoked only through its Julia API …` 三段正文盖进图区，
            #     图内文字里多出 37 条正文句（`prose` +2、`renderable` −11，全是污染）。
            #     判据（排版事实）：**图区里不会有整段正文** —— 卡矩形内落着 body/heading 块
            #     （中心在内 或 覆盖 ≥40%）⇒ 这张卡不该存在，撤掉并把原因写进审计。
            _over_text = None
            _bx0 = _bx1 = None
            for b2 in blocks:
                if b2 is b or str(b2.get("role") or "") not in ("body", "heading"):
                    continue
                r2 = b2.get("rect") or {}
                try:
                    cx = (float(r2["x0"]) + float(r2["x1"])) / 2
                    cy = (float(r2["y0"]) + float(r2["y1"])) / 2
                    inside = (float(f["x0"]) <= cx <= float(f["x1"])
                              and float(f["y0"]) <= cy <= float(f["y1"]))
                    ix = max(0.0, min(float(r2["x1"]), float(f["x1"]))
                             - max(float(r2["x0"]), float(f["x0"])))
                    iy = max(0.0, min(float(r2["y1"]), float(f["y1"]))
                             - max(float(r2["y0"]), float(f["y0"])))
                    a2 = max(1e-9, (float(r2["x1"]) - float(r2["x0"]))
                             * (float(r2["y1"]) - float(r2["y0"])))
                    if inside or (ix * iy) / a2 >= 0.40:
                        _over_text = str(b2.get("block_id") or "")
                        # 记下"压在卡里的正文"横向范围（审计用：判断该夹还是该重建）
                        _bx0 = float(r2["x0"]) if _bx0 is None else min(_bx0, float(r2["x0"]))
                        _bx1 = float(r2["x1"]) if _bx1 is None else max(_bx1, float(r2["x1"]))
                        if inside:
                            break
                except Exception:
                    continue
            # (d) **没有卡图就不补身份**（第 82 轮，视觉体检补）：这张卡的 `img` 为空
            #     说明它的裁图从来没渲出来（上游 `no_crop` 撤身份的原因就是这个）。
            #     补了 idx 却不 img ⇒ 前端按 `p{page}_{idx}.png` 取图会拿到 404，
            #     用户看到一张"有框没图"的空卡（实测 3 张：`2511.15684` p41、
            #     `2605.15284` p23、`2610.09372` p3，全部 `img=None`）。
            #     判据只用已有字段，不做文件 stat（读路径要便宜）。
            if not str(f.get("img") or "").strip():
                b["fig_dropped"] = dict(f, drop_reason="no_crop_img")
                b.pop("fig", None)
                n += 1
                continue
            if _over_text:
                # **卡里压着成段正文 ⇒ 撤卡**（⑧，2026-11-20）。
                # 试过"夹到不含正文的那一侧"，视觉专员复验仍判**不合格**：这张整幅宽的卡
                # 夹到右栏后只盖住 Fig.8 一幅箱线图、缺 Fig.7，且顶部还混着一句正文、
                # 底部把题注一起框了进来。为什么会这样：`page_truth` 在本页给出的是
                # **整幅宽的 raster 白底板**（x 0.080–0.920 三条带），真正的图只在右栏，
                # 左栏是压在白底板上的正文 —— 这类"白底板 + 单栏图"要靠**按栏重建卡**
                # 才能做对（⑥ 下半场：图区兜底取版面 rect + 逐图视觉校验），不适合在这里
                # 用"横切一刀"糊过去。所以这里保持"宁可不出，也不给一张歪图"的既有口径：
                # 撤卡、把原因和压住的正文块写进 `fig_dropped`（审计可查、可复盘）。
                b["fig_dropped"] = dict(f, drop_reason="card_over_text",
                                        over_block=_over_text,
                                        prose_x=[round(_bx0, 4), round(_bx1, 4)]
                                        if (_bx0 is not None and _bx1 is not None) else None)
                b.pop("fig", None)
                n += 1
                continue
            _nf = _next_free()
            f["idx"] = _nf
            f["idx_recovered"] = True
            used.add(_nf)
            n += 1
        # ⑥ **表格切片不是图卡 / 极薄条带不是图卡**（第 83 轮，视觉体检驱动）。
        # 视觉专员逐格读图（`scripts/fig_cardsheet.py` 的 20 张接触表）给出的两类明确误判：
        #   (a) **表格切片**：`2605.15284` p22/p23 的四张卡，裁图里是 `Rollout steps` 表格的
        #       两半 + 数值列（判定 `TABLE+TRUNC`）。它们的块文本是纯数据列
        #       （`AViT\n1.21\n1.96\n…`），角色却被判成 `affiliation`/`figure`/`heading` ——
        #       所以判据必须**看文本形态，不看角色**。
        #   (b) **极薄条带**：卡高 < 5% 页的 19 张卡里，视觉判定 5 张是"只有一行正文/代码"
        #       （`2609.35569` p34 的卡只裁到 "sures from Amazon Web Services…" 那一行）。
        #       图不可能只有 5% 页高的一整条 —— 那是行间带、表格线或一行正文。
        #       只对 **caption 角色** 的极薄卡生效（19 张里 14 张是 caption）：图卡若是别的角色
        #       （figure/heading/body），它至少可能是一行图内标注，先不动，留给下一批视觉复核。
        # 两条都按"宁可不出，也不给一张歪图"处理：撤卡、原因写进 `fig_dropped`。
        try:
            _txt = str(b.get("text") or "")
            _lines = [x.strip() for x in _txt.split("\n") if x.strip()]
            _tab = False
            if len(_lines) >= 6:
                _num = 0
                for _ln in _lines:
                    if _BARE_NUM.match(_ln) or (len(_ln) <= 4 and not _ln.islower()):
                        _num += 1
                _tab = (_num / len(_lines)) >= 0.6
            if _tab:
                b["fig_dropped"] = dict(f, drop_reason="tabular_card", n_lines=len(_lines))
                b.pop("fig", None)
                n += 1
                continue
            if str(b.get("role") or "") == "caption" \
                    and (float(f["y1"]) - float(f["y0"])) < 0.05:
                b["fig_dropped"] = dict(f, drop_reason="thin_card",
                                        h=round(float(f["y1"]) - float(f["y0"]), 4))
                b.pop("fig", None)
                n += 1
                continue
        except Exception:
            pass
        # ⑤ **卡必须和它的题注/宿主块同栏**：横向重叠 < 25% ⇒ 这张卡画的是**别人那一栏**的图。
        # 分母取"较窄的一侧"（与 `tasks` 门 W34、管线 `cards_from_regions` 用同一把尺子）。
        # 为什么在这里兜底：`clamp_cards_to_own_column` 只处理"卡跨过栏间线"的情形；
        # 若卡整个落在**另一栏**（题注在左、图区在右，如 `ml.attention/2609.14507` p3、
        # `ml.efficiency/2605.16255` p6），管线后面没有任何规则能纠正它 —— 用户看到的是一张
        # 与题注无关的图。口径沿用本仓既有原则："宁可不出，也不给一张歪图"。
        # 实测全库 2,488 张卡里只有 **11 张**命中（其中 8 张完全不相交），代价明确。
        cr = b.get("rect") or {}
        try:
            _ox = min(float(cr["x1"]), float(f["x1"])) - max(float(cr["x0"]), float(f["x0"]))
            _wm = max(1e-9, min(float(cr["x1"]) - float(cr["x0"]),
                                float(f["x1"]) - float(f["x0"])))
        except Exception:
            continue
        if _ox / _wm < 0.25:
            b["fig_dropped"] = dict(f, drop_reason="caption_other_column",
                                    overlap=round(_ox / _wm, 3))
            b.pop("fig", None)
            n += 1
    # ⑨ **撤卡后的"正文归还"**（2026-11-20，见 `_release_absorbed_text()` 的注释）。
    # 为什么按 `fig_dropped` 记录跑、而不是挂在撤卡那一刻：撤卡一旦写进缓存载荷，`fig` 就不在了，
    # 热读路径再也不会走撤卡分支 —— 挂在撤卡处的话，存量页（含刚上线的这一页）永远修不回来。
    # 按 `fig_dropped` 跑则天然幂等：放回后块不再是 junk，下一次调用没有任何命中。
    if _card_release_enabled():
        # 先取快照：`_merge_released_fragments()` 会替换/删除列表元素
        _drops = [b for b in blocks
                  if isinstance(b.get("fig_dropped"), dict)
                  and str(b["fig_dropped"].get("drop_reason") or "") == "card_over_text"]
        for b in _drops:
            _f = b["fig_dropped"]
            _rel = _release_absorbed_text(blocks, b, _f)
            if _rel:
                _f["released"] = int(_f.get("released") or 0) + _rel
                n += _rel
                n += _merge_released_fragments(blocks, _f)
    return n




_TOC_LINE_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+[A-Za-z\u4e00-\u9fff]|[A-Z]\.\s*\d|"
                          r"(?:Contents|CONTENTS|目录)\b)")
# v1.53.11：**点线引导 + 行尾页码**才是强目录证据。旧 `_TOC_DOTS_RE` 把
#   `...`（数学区间/正文省略号）与 `\s{4,}\d{1,4}$`（任何"空白+数字"行尾）都当目录证据，
#   全库 49 页表格/图注/正文因此被 `_toc_group` 误并（73 卡）；且普通页的 `_is_toc` 还把
#   编号正文（"2. As shown..."）、短英文词与纯数字行当目录项，导致数值行成组。
#   实测 49 个误标页 + 57 个 TOC 页：真目录 15 页全部由「Contents/目录 标题」触发，
#   普通页分支对真目录贡献 0 组 → 普通页分支收紧为强证据（点线+页码 ≥2 且每组至少 1 条），
#   `_tocpage` 的无标题分支也要求 ≥5 条「点线+页码」。
_TOC_LEADER_PN_RE = re.compile(r"(?:\.{3,}|…{2,}|·{3,})\s*\d{1,4}\s*$")
_TOC_PN_ONLY_RE = re.compile(r"^\s*\d{1,4}\s*$")
_TOC_SHORT_TITLE_RE = re.compile(r"^[A-Z][A-Za-z0-9 ,&/\-]+$")


def merge_toc_groups(blocks: list[dict]) -> int:
    """v1.53.0：**目录行成组**（机制，非页号特例）；v1.53.11 收紧误标。

    现场：DeepSeek p2 / Qwen p2 的目录被切成 25–37 张卡，章节号落成“公式（不译）”数字卡。
    规则（v1.53.11）：
      · 目录页判据：有 `Contents/目录` 标题，或 **≥5 条「点线引导+行尾页码」**（不再把
        正文/图内的省略号、空白+数字行尾当目录证据）；
      · 目录页：把除标题/题注/表卡/图卡/代码外的所有块按列合并成目录组（保留全部文字与顺序）；
      · 普通页：只合并连续 ≥3 个目录形态块且**每组至少 1 条「点线+行尾页码」**（编号正文、
        纯数字数值行、短英文词/图内标签不再成组）；含表/公式页不做普通页合并。
    """
    if not blocks:
        return 0

    def _is_leader_pn(t: str) -> bool:
        return bool(_TOC_LEADER_PN_RE.search(t or ""))

    def _is_toc_candidate(b: dict) -> bool:
        if b.get("fig") or b.get("tbl") or str(b.get("role") or "") in (
                "table", "code", "caption", "figure", "figure_text", "formula"):
            return False
        t = str(b.get("text") or "").strip()
        if not t or len(t) > 220:
            return False
        if _is_leader_pn(t) or _TOC_PN_ONLY_RE.match(t):
            return True
        # 目录条目与页码被拆成两块时：只认短标题/章节号标题（不含编号正文句）
        return bool(len(t) <= 60 and _TOC_LINE_RE.match(t) and not t.endswith(".")
                    and not re.search(r"[a-z]{4,}\s+[a-z]{3,}", t))

    def _mk(grp):
        rs = [b.get("rect") or {} for b in grp]
        try:
            rect = {"x0": round(min(float(r.get("x0") or 0) for r in rs), 4),
                    "y0": round(min(float(r.get("y0") or 0) for r in rs), 4),
                    "x1": round(max(float(r.get("x1") or 1) for r in rs), 4),
                    "y1": round(max(float(r.get("y1") or 1) for r in rs), 4)}
        except Exception:
            rect = grp[0].get("rect") or {}
        base = dict(grp[0])
        base.update({"text": " ".join(str(b.get("text") or "").strip() for b in grp),
                     "rect": rect, "role": "body", "junk": False,
                     "line_ids": [x for b in grp for x in (b.get("line_ids") or [])],
                     "sentences": [], "_toc_group": len(grp)})
        base.pop("fig", None); base.pop("tbl", None); base.pop("unit", None)
        return base

    # 目录页判定（标题，或 ≥5 条点线+页码；不再用裸省略号/空白+数字）
    _title_toc = any(str(b.get("role") or "") in ("title", "heading")
                     and str(b.get("text") or "").strip().lower() in ("contents", "目录", "table of contents")
                     for b in blocks)
    _leader_n = sum(1 for b in blocks if _is_leader_pn(str(b.get("text") or "")))
    _tocpage = _title_toc or _leader_n >= 5
    if _tocpage:
        keep = []
        bycol: dict = {}
        order: list = []
        for b in blocks:
            txt = str(b.get("text") or "").strip()
            role = str(b.get("role") or "")
            if b.get("fig") or b.get("tbl") or role in ("table", "code", "caption", "figure", "figure_text"):
                keep.append(b); continue
            if role in ("title", "heading") and txt.lower() in ("contents", "目录", "table of contents"):
                keep.append(b); continue
            ck = (b.get("col", -1), 0 if float((b.get("rect") or {}).get("x0") or 0) < 0.5 else 1)
            if ck not in bycol:
                bycol[ck] = []; order.append(ck)
            bycol[ck].append(b)
        n = 0
        merged = []
        for ck in order:
            grp = bycol[ck]
            if len(grp) >= 2:
                merged.append(_mk(grp)); n += len(grp) - 1
            elif grp:
                merged.extend(grp)
        if n:
            # 保持标题在前、目录组按 y 排（跨列时保持阅读顺序：先左栏后右栏）
            titles = [b for b in keep if str(b.get("role") or "") in ("title", "heading")]
            rest = [b for b in keep if b not in titles]
            blocks[:] = titles + sorted(merged, key=lambda b: (float((b.get("rect") or {}).get("x0") or 0),
                                                              float((b.get("rect") or {}).get("y0") or 0))) + rest
        return n
    # 普通页：**只认「点线引导+行尾页码」的强目录证据（≥2）**；编号正文/省略号/数值行不算。
    _toc_ev = sum(1 for b in blocks if _is_leader_pn(str(b.get("text") or "")))
    if _toc_ev < 2:
        return 0
    # 含表/公式页不做普通页连续合并（表格由 tablepipe 统一重建；TOC 续页无表）。
    if any(str(b.get("role") or "") in ("table", "formula")
           or (str(b.get("role") or "") == "caption" and re.match(r"^\s*(?:table|TABLE|表)\s*[0-9IVX]+", str(b.get("text") or "")))
           for b in blocks):
        return 0
    out = []; i = 0; n = 0
    while i < len(blocks):
        if not _is_toc_candidate(blocks[i]):
            out.append(blocks[i]); i += 1; continue
        grp = [blocks[i]]; j = i + 1
        while j < len(blocks) and _is_toc_candidate(blocks[j]) and len(grp) < 40:
            grp.append(blocks[j]); j += 1
        has_ev = any(_is_leader_pn(str(b.get("text") or "")) for b in grp)
        if len(grp) >= 3 and has_ev:
            out.append(_mk(grp)); n += len(grp) - 1; i = j
        else:
            out.extend(grp); i = j
    if n:
        blocks[:] = out
    return n

def split_embedded_captions(blocks: list[dict], lines: list[dict] | None) -> int:
    """v1.53.0：把"嵌在正文块末尾的题注行"拆成独立 caption 块（按行，不改字）。

    现场（DeepSeek）：Figure 4/5/7、Table 2 的题注与图内标签/正文同处一个 body 块，
    行文本确实以 `Figure N | …` 开头（如 `Figure 7 | (a) We propose…`），但块角色是 body；
    题注因此不参与绑定，图卡/图内文字丢失。与历史 P10 的"按页切题注"不同，这里只切
    **行级严格题注头**（`_is_caption_head`）+ 文本逐字守恒校验，不猜页、不改字。
    返回拆分出的题注块数。
    """
    if not blocks or not lines:
        return 0
    by_n: dict[int, dict] = {}
    for i, l in enumerate(lines):
        try:
            by_n[int(l.get("n", i))] = l
        except Exception:
            by_n[i] = l
    try:
        ids = [int(m.group(1)) for b in blocks
               for m in [re.fullmatch(r"b(\d+)", str(b.get("block_id") or ""))] if m]
        nxt = (max(ids) + 1) if ids else 0
    except Exception:
        nxt = 0
    out: list[dict] = []
    n = 0
    for b in blocks:
        if str(b.get("role") or "") not in ("body", "heading", "junk", "figure"):
            out.append(b); continue
        if b.get("tbl") or b.get("fig"):
            out.append(b); continue
        lids = [int(x) for x in (b.get("line_ids") or [])]
        rows = [by_n[i] for i in lids if i in by_n]
        if len(rows) < 2:
            out.append(b); continue
        cut = -1
        for i, row in enumerate(rows):
            if _is_caption_head(str(row.get("t") or "")):
                cut = i; break
        if cut <= 0:
            out.append(b); continue
        pre, cap = rows[:cut], rows[cut:]
        ptxt = " ".join((l.get("t") or "").strip() for l in pre).strip()
        ctxt = " ".join((l.get("t") or "").strip() for l in cap).strip()
        _norm = lambda x: re.sub(r"\s+", "", str(x or ""))       # noqa: E731
        if not ctxt or _norm(str(b.get("text") or "")) != _norm(ptxt + ctxt):
            out.append(b); continue

        def _bbox(rs):
            return {"x0": round(min(float(l.get("x0") or 0) for l in rs), 4),
                    "y0": round(min(float(l.get("y0") or 0) for l in rs), 4),
                    "x1": round(max(float(l.get("x1") or 1) for l in rs), 4),
                    "y1": round(max(float(l.get("y1") or 1) for l in rs), 4)}
        bpre = {**b, "text": ptxt, "rect": _bbox(pre),
                "line_ids": [int(l.get("n", 0)) for l in pre],
                "sentences": [], "role": "body"}
        bpre.pop("fig", None); bpre.pop("unit", None)
        bcap = {k: v for k, v in b.items() if k not in ("fig", "tbl", "unit", "sentences")}
        bcap.update({"block_id": f"b{nxt}", "role": "caption", "junk": False,
                     "text": ctxt, "rect": _bbox(cap),
                     "line_ids": [int(l.get("n", 0)) for l in cap],
                     "sentences": [], "_from_caption_split": True})
        nxt += 1
        bpre["_split_tail"] = True
        out.extend([bpre, bcap]); n += 1
    if n:
        blocks[:] = out
    return n

def page_blocks(settings: Settings, doc_id: str, page: int,
                conn: sqlite3.Connection | None = None, *, with_cont: bool = True,
                write: bool = True) -> dict:
    """版面块读取。

    `write=False`（P1-1 隔离）：**只算不落盘** —— 块缓存 / page_layout 自愈重抽 / 图卡重渲
    一律不写；返回结构与默认一致。
    """
    if not write:
        with _writes.readonly():
            return _page_blocks(settings, doc_id, page, conn, with_cont=with_cont)
    return _page_blocks(settings, doc_id, page, conn, with_cont=with_cont)


def _page_blocks(settings: Settings, doc_id: str, page: int,
                 conn: sqlite3.Connection | None = None, *, with_cont: bool = True) -> dict:
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        row = conn.execute(
            "SELECT width, height, lines_json, cols_json, lv, blocks_json FROM page_layout"
            " WHERE doc_id=? AND page=? ORDER BY lv DESC LIMIT 1",
            (doc_id, page)).fetchone()
        if not row or not row["lines_json"]:
            return {"doc_id": doc_id, "page": page, "width": 0, "height": 0,
                    "columns": None, "lv": 0, "blocks": []}
        # ===== v1.14.0（P0）：**读路径自愈** =====
        # 版面口径（行聚类/栏判定）已经改过很多次，但只有被显式重抽过的页才是新口径。
        # 用户读到的绝大多数页仍是旧数据（实测 lv>=18 仅占 1.8%）→ 双栏被当单栏、翻译错乱。
        # 这里遇到 lv 落后就**同步重抽这一页**（约 0.13s），让他看到的永远是当前口径。
        try:
            _lv = int(row["lv"] or 0)
        except Exception:
            _lv = 0
        if _lv < _layout_version() and _heal_page(settings, doc_id, page, conn):
            row = conn.execute(
                "SELECT width, height, lines_json, cols_json, lv, blocks_json FROM page_layout"
                " WHERE doc_id=? AND page=? ORDER BY lv DESC LIMIT 1",
                (doc_id, page)).fetchone()
            if not row or not row["lines_json"]:
                return {"doc_id": doc_id, "page": page, "width": 0, "height": 0,
                        "columns": None, "lv": 0, "blocks": []}
        lines = json.loads(row["lines_json"])
        cols = None
        try:
            cols = json.loads(row["cols_json"]) if row["cols_json"] else None
        except Exception:
            cols = None
        # ===== v1.21.0（R20-①）：**块级持久缓存** =====
        # 为什么必须有：读路径的十几个 pass（聚类→角色→题注咬合→表合并→图绑定→题注锚定）
        # 每次都要重跑，实测单页 8–38 秒；而用户每点一次「图内文字」就要走一遍 →
        # 前端只能干等，超时就表现为"失败/重试还失败"。块算完之后写回 `page_layout.blocks_json`，
        # 命中条件 = (行数据 + 栏结构 + 行抽取版本 + 读路径版本) 全等。
        _sig = _blocks_sig(row, lines, cols)
        if not with_cont and False:          # 保留参数语义（cont_in 属块的一部分，缓存里已含）
            pass
        try:
            _cached = json.loads(row["blocks_json"]) if row["blocks_json"] else None
        except Exception:
            _cached = None
        if isinstance(_cached, dict) and _cached.get("_sig") == _sig \
                and _blocks_cache_enabled():
            caption_guard(_cached.get("blocks") or [])      # R3f：幂等，见函数注释
            # 第八十轮：**卡身份归一也要在热缓存路径跑**（幂等，O(块数)，无 PDF I/O）。
            # 为什么不能只在算的时候跑：幽灵卡（有 fig 没 idx）是**旧快照**里的存量问题，
            # 不升缓存版本就不会重算，而升版会让全库 3,3xx 页掉回冷启动（5–8 s/图页）。
            settle_card_identity(_cached.get("blocks") or [])
            # 第四十五轮 A-2/A-1（幂等；开关默认关）：先救回正文半句，再过题注几何闸
            decouple_card_from_body(_cached.get("blocks") or [])
            split_figure_text_blocks(_cached.get("blocks") or [], lines)
            mark_formula_blocks(_cached.get("blocks") or [])
            rescue_prose_continuation(_cached.get("blocks") or [])
            gate_caption_by_geometry(_cached.get("blocks") or [])
            # P1-10c：**热缓存路径同样维护卡图文件名不变量**。存量页（1,722 张卡的普查）
            # 的 `img` 挂着归一化之前的旧 idx 名；只在"算的时候"修会让这些页永远旧着
            # （不升缓存版本就不会重算，升版又会让全库 3,3xx 页掉回冷启动）。
            # 违反不变量的页才动手（正常页只比字符串、零 IO）；修完立即回写 `blocks_json`，
            # 否则每次命中都要重做一遍。`_store_blocks` 自带只读/度量态守卫。
            _cblk = _cached.get("blocks") or []
            try:
                _rep_c = repair_card_img_names(settings, doc_id, page, _cblk)
                if _rep_c.get("renamed") or _rep_c.get("rendered"):
                    _store_blocks(conn, doc_id, page, _sig, _cached.get("pages"),
                                  _cached.get("cont_in"), _cblk)
                if _rep_c.get("errors"):
                    from labs_reading import figtruth as _ftc
                    _ftc.report_failure("layout/repair_card_img_names(cache)", RuntimeError(
                        "; ".join(str(_e) for _e in _rep_c["errors"])))
            except Exception as exc:     # noqa: BLE001 - 显式上报（G-NOSILENT）
                from labs_reading import figtruth as _ftc2
                _ftc2.report_failure("layout/repair_card_img_names(cache)", exc)
            return {"doc_id": doc_id, "page": page, "pages": int(_cached.get("pages") or 0),
                    "width": row["width"] or 0, "height": row["height"] or 0,
                    "columns": cols, "lv": row["lv"] or 0,
                    "cont_in": _cached.get("cont_in"), "blocks": _cached.get("blocks") or [],
                    "cached_blocks": True}
        _tb_final: list[dict] = []    # 表格单元（供收尾的表行碎片判定使用）
        # v1.54.0（A2 · P0）：**污染页局部干净重抽**（只在强污染证据时触发；干净页零影响）。
        # 被 PDF 图内幽灵文字污染的 lines 会让后续所有分组/角色/公式 pass 产出乱序数字墙；
        # 这里用 fitz 单页词框重走同一套 `_page_layout`。失败则保留原 lines，收尾仍有
        # `fragment_region_fallback` 的原页区域裁图兜底（绝不把乱序词块当正文输出）。
        _line_sanitized = False
        try:
            if _env_on("ZJNOTE_LINE_SANITIZE", "1"):
                _why_clean = lines_contamination_reason(lines)
                if _why_clean:
                    _clean_got = _clean_page_lines_from_pdf(settings, doc_id, page)
                    if _clean_got is not None:
                        lines, _cols_clean = _clean_got
                        if isinstance(_cols_clean, dict):
                            cols = _cols_clean
                        _line_sanitized = True
        except Exception as _exc_clean:                       # noqa: BLE001 - 显式上报
            try:
                from labs_reading import figtruth as _ft_clean
                _ft_clean.report_failure("layout/clean_lines_from_pdf", _exc_clean)
            except Exception:
                pass
        if cols is None:              # 旧版行（lv<3）没有栏结构：按行几何现算
            cols = infer_columns(lines)
        # v1.15.0（R13-1）：**通栏续接合并**。双栏页里"摘要/作者行"这类整幅通栏的段落，
        # 每个词都完整落在某一侧（没有单词跨缝），于是被按栏切成了左右两半（DDR5 那篇的摘要就是这样）。
        # 判据（只用已存的行数据，**不需要重抽**）：同一基线 + 跨缝间隙小于 1% 页宽（≈字间距级）
        # + 字号相同 ⇒ 这是同一行被切开的两截，合回一条通栏行。
        # 实测：通栏续接行的间隙 0.0045–0.0058，真实双栏行间隙 ≥0.0168（p05=0.0195，518 样本）。
        # v1.15.0（R13-1）：通栏段落（摘要/作者区）被栏缝切开的行先合回整行，再分组。
        try:
            if (cols or {}).get("kind") == "two":
                lines = merge_gutter_flow_lines(lines, float((cols or {}).get("gutter") or 0.5))
        except Exception:
            pass
        try:
            lines = reorder_body_columns(lines, cols)
        except Exception:
            pass
        # 第四十五轮 B-3：**band 内双栏重排**（开关默认关）。
        # 只处理"整页判单栏、但正文区某个纵向窗口里验明了栏缝"的混排页（FF p1、IC p1 这类）。
        try:
            if _env_on("ZJNOTE_BAND_REORDER", "0") and (cols or {}).get("kind") != "two":
                _bg = float((cols or {}).get("body_gutter") or 0.0)
                _bd = (cols or {}).get("body_gutter_band")
                _w = float(row["width"] or 0)
                if _bg and _bd and _w > 0:
                    lines = reorder_lines_in_band(lines, _bg / _w, tuple(_bd))
        except Exception:
            pass
        title_block, rest_lines = assemble_title(lines)
        _gx = None
        try:
            if (cols or {}).get("kind") == "two":
                _gx = float((cols or {}).get("gutter") or 0.0) or None
            else:
                _gx = (cols or {}).get("split_gutter")
                if not _gx:
                    _gx = detect_body_gutter(lines)
        except Exception:
            _gx = None
        blocks = merge_title_blocks(group_lines(rest_lines, gutter=_gx))
        if title_block:
            # v1.13.0（T6 修复）：旧实现把**整页所有 heading 块删掉**，只因为它们"可能是标题的
            # 一部分"。后果很实在：论文第 1 页上的 `Abstract` / `1. Introduction` /
            # `II. RELATED WORK` 等章节标题**整块消失**（实测 w1e.1 p1 的 `1. Introduction`
            # 就是这样没的，用户看到的"断在不合理位置"）。
            # 正确做法：只删**行集合被标题完全覆盖**的 heading 块（那是标题自身的重复片）。
            _title_ids = set(title_block.get("line_ids") or [])
            def _is_title_dup(b) -> bool:
                if b.get("role") != "heading":
                    return False
                ids = set(b.get("line_ids") or [])
                if not ids or not _title_ids:
                    # 没有行集合可比时退回几何判据：明显在标题带内且更短
                    br = b.get("rect") or {}
                    tr = title_block.get("rect") or {}
                    return (float(br.get("y1", 1)) <= float(tr.get("y1", 0)) + 0.01
                            and len(b.get("text") or "") < len(title_block.get("text") or ""))
                return ids.issubset(_title_ids)
            blocks = [title_block] + [b for b in blocks if not _is_title_dup(b)]
            for i, b in enumerate(blocks):          # 重编号：避免 title 与 b0 撞号
                b["block_id"] = f"b{i}"
                b["order"] = i
        # v1.37.0（R2）：**跨栏块拆分**（左右栏被并成一段的直接病灶）+ mixed 页按带/列重排。
        # 位置很关键：必须在 `_lines` 还在、且 `sentences` 生成之前；拆完的新块会重新生成句子。
        try:
            # v1.37.0（R2）：**用字符区间补回 `_lines`**。
            # 实测：`stitch_caption_siblings` / `fix_span_bbox` / `merge_*` 之后，部分块的
            # `_lines` 被丢弃（只留 text/rect/char_start/char_end），于是跨栏拆分与 R3a 的
            # 行级切分都无从下手（`optics.coherent/w4f.7 p2` 的 4 个通栏块就是这样漏掉的）。
            # 块与行共享页面级字符偏移，用 [char_start, char_end) 与行的 [cs, ce) 求交即可还原。
            _rec_on = str((__import__("os").environ or {}).get("ZJ_LINE_RECOVER", "0")) == "1"
            if _rec_on and ((cols or {}).get("kind") in ("two", "mixed")
                            or float((cols or {}).get("split_gutter") or 0)):
                _by_cs = sorted([l for l in lines if l.get("cs") is not None],
                                key=lambda l: int(l.get("cs") or 0))
                for _b in blocks:
                    if _b.get("_lines"):
                        continue
                    _cs = int(_b.get("char_start") or 0)
                    _ce = int(_b.get("char_end") or 0)
                    if _ce <= _cs:
                        continue
                    _sub = [l for l in _by_cs
                            if int(l.get("cs") or 0) >= _cs and int(l.get("ce") or 0) <= _ce]
                    # ⚠ 严格守卫（实测性能回归）：头区块 / 跨栏合并块的 char 区间可能覆盖
                    # 整页文本，若把这几十行塞回 `_lines`，后续 repair/stitch/absorb 等
                    # pass 会按"块×行"做重叠判断 → 单页从 2 s 涨到 40 s+（门禁 30 分钟跑不完）。
                    # 只在"行数合理且重建文本与原文本一致（忽略空白）"时才采用。
                    if 2 <= len(_sub) <= 30:
                        _joined = "".join((l.get("t") or "").replace(" ", "")
                                          for l in _sub)
                        _cur = (str(_b.get("text") or "")).replace(" ", "").replace("\n", "")
                        if _joined and (_joined[:120] == _cur[:120]
                                        or _cur.startswith(_joined[:60])):
                            _b["_lines"] = _sub
        except Exception:
            pass
        try:
            _sg = float((cols or {}).get("split_gutter") or 0.0)
            _split_on = str(__import__("os").environ.get("ZJ_SPLIT_GUTTER", "1")) != "0"
            if _split_on and (cols or {}).get("kind") in ("two", "mixed"):
                blocks = split_cross_gutter_blocks(blocks, cols)
                blocks = order_blocks_by_columns(blocks, cols)
            elif _sg and _split_on:
                # v1.37.0（R2）：**全局判单栏、但正文区验明有栏缝**的页（`split_gutter`）。
                # 行已经在抽取阶段按栏缝切开了，但 `group_lines` 仍会把左右两列的相邻行
                # 并进同一个块（`col` 全 -1 → 不触发换栏），于是译文还是左右串行。
                # 这里用一条"覆盖全页"的双栏带做块级拆分；**真通栏的行**（跨缝）由
                # `split_cross_gutter_blocks` 的守卫②挡住，不会被切开。
                _pseudo = {"kind": "mixed", "gutter": _sg,
                           "bands": [{"i": 0, "x0": 0.0, "x1": 1.0, "y0": 0.0, "y1": 1.0,
                                      "kind": "two"}]}
                blocks = split_cross_gutter_blocks(blocks, _pseudo)
        except Exception:
            pass
        # v1.37.0（R3）：三条角色纠偏必须放在**所有 merge 之后**（refine_roles 内部那次会被
        # `merge_head_rows` 等后续合并覆盖掉：实测作者行与 "Abstract" 又被并回一块）。
        try:
            if str(__import__("os").environ.get("ZJ_V137", "1")) != "0":
                blocks = fix_roles_v137(blocks)
        except Exception:
            pass
        for b in blocks:
            b["sentences"] = sentences.block_sentences(b)
            # 表格/代码：把原始行文本留下来（块文本是空格拼的，压成一行表格结构就没了）
            if b.get("role") in ("code", "table"):
                raw = "\n".join((l.get("t") or "").strip() for l in (b.get("_lines") or [])
                                 if (l.get("t") or "").strip())
                if raw:
                    b["raw"] = raw[:6000]
            b.pop("_lines", None)
            b.pop("_sep", None)
            b.pop("head", None)
        # 表格单元：抽取结构 + 合并碎片（v1.10.0，W12）。失败不影响主流程。
        try:
            if any(b.get("role") == "table" for b in blocks):
                from labs_reading import tables as _tables
                _lv = int(row["lv"] or 0)
                _tb = _tables.page_tables(settings, doc_id, page, _lv, conn=conn)
                _tb_final = _tb or []
                if _tb:
                    blocks = _tables.merge_units(blocks, _tb, settings=settings,
                                                 doc_id=doc_id, page=page)
                    # 剩下没配到线框表的 table 块（无框表）退化为"每行一行"，仍然给结构
                    blocks = _tables.attach_tables(blocks, _tb, settings=settings,
                                                   doc_id=doc_id, page=page)
                    # 第四十四轮 A4b：落在表格单元里的"表行碎片"标回 table（见函数注释）
                    try:
                        mark_table_row_fragments(blocks, _tb)
                    except Exception:
                        pass
                    for _b in blocks:
                        if _b.get("role") == "table" and not _b.get("sentences"):
                            _b["sentences"] = sentences.block_sentences(_b)
        except Exception:
            pass
        # 第四十四轮 A4c **不落在这里**：实测把数值行/表行碎片改判成 `role=table`
        # 会让"无结构表块"（`table_no_struct`）在 G 金标 200 页里从 0 涨到 1–7 个/页 ——
        # 那正是本轮 A4 要消灭的病灶（表格角色⇒不翻译）。所以角色**保持 body**，
        # 只在门禁口径里把"数值数据行"排除出"句子"统计（见 `qa/reader_gate.py`）。
        pass
        # T9（v1.11.0）：**不看角色**的区域级表格判定（无框表碎片常被判成 body）
        try:
            from labs_reading import tables as _t9
            blocks = _t9.region_units(settings, doc_id, page, blocks)
        except Exception:
            pass
        # T8（v1.11.0）：区域级表格判定——把被误分类成 body 的表格碎片一并纳入单元
        try:
            if any(b.get("role") == "table" for b in blocks):
                from labs_reading import tables as _t8
                blocks = _t8.table_regions(settings, doc_id, page, blocks)
        except Exception:
            pass
        # T7 v2（v1.11.0）：**先按整表 unit bbox 重建，再把结构回填给单元**。
        # 为什么不在碎片上重建：碎片 bbox 只覆盖半张表，词稀疏 → 聚类必然切错列（§3.14 实测 2→5 列）。
        try:
            _tabs = [b for b in blocks if b.get("role") == "table"]
            if len(_tabs) >= 2 and not any(b.get("tbl") for b in _tabs):
                _rs = [_b.get("rect") or {} for _b in _tabs]
                _y0 = min(float(r.get("y0", 0)) for r in _rs)
                _y1 = max(float(r.get("y1", 1)) for r in _rs)
                _x0 = min(float(r.get("x0", 0)) for r in _rs)
                _x1 = max(float(r.get("x1", 1)) for r in _rs)
                if (_y1 - _y0) <= 0.6 and (_x1 - _x0) <= 0.95:
                    from labs_reading import tables as _t5
                    _union = {"x0": _x0, "x1": _x1, "y0": _y0, "y1": _y1}
                    _re = _t5.rebuild_best(settings, doc_id, page, _union)
                    if _re and _re.get("cols", 0) >= 2:
                        _tabs[0]["tbl"] = _re
                        _tabs[0]["rect"] = _union
                        for _other in _tabs[1:]:      # 片段已被整表代表 → 隐藏，避免重复卡
                            _other["role"] = "junk"
                            _other["junk"] = True
        except Exception:
            pass
        # T7（v1.11.0）：无框表抽不到结构时，用词级 x 位置**重建单元格**
        try:
            for _b in blocks:
                if _b.get("role") == "table" and not _b.get("tbl"):
                    from labs_reading import tables as _t4
                    _rect = _b.get("rect") or {}
                    # v1.14.0（P0/W12i）：先试**表头驱动**的列模型（列缝最干净），
                    # 再退回词级缝隙重建；两者都试，取列数多的那个。
                    _best = _t4.rebuild_best(settings, doc_id, page, _rect)
                    if _best:
                        _b["tbl"] = _best
        except Exception:
            pass
        try:
            if sum(1 for b in blocks if b.get("role") == "table") >= 2:
                from labs_reading import tables as _tables3
                blocks = _tables3.merge_table_fragments(blocks)
        except Exception:
            pass
        # T9b（v1.28.0，第六十三轮）：**整块即整表**——文本行抽取退化（整表被抽成一行）时，
        # 用**词级结构**判表。QIEO p7 的 TABLE IX 就卡在这里（lines=1 / 数字占比 0.16，
        # 三条文本行判据全不成立，但词级重建能给出 4 列 × 6 行）。
        # ⚠️ 位置很关键：必须放在**表格管线最后**。第一版放在 `region_units` 之后，
        # 提前给块打了 `tbl`/`unit`，改变了后续"是否有表结构"的分支判断 ——
        # 实测 QIEO p4 的 TABLE I 因此**整张消失**（UI 门 W12i 直接红：表卡 cols<5）。
        # 放在最后只做一件事：给**仍未成表**的 body 块一次按词级结构的补判。
        try:
            from labs_reading import tables as _t9b
            _t9b.table_units_selfcontained(settings, doc_id, page, blocks)
        except Exception:
            pass
        # T8c（v1.13.0，视觉验收修复）：**只有 1 列的"表"不是表**。
        # 实测 2401.02669 p7：公式 (4) `(N+1) i M = 1 Y i M Y!` 被判成 1 列表格 →
        # 卡片写着「表格·不译」却只有公式残行（视觉专员判"表格缺位"）。
        try:
            for _b in blocks:
                if _b.get("role") != "table":
                    continue
                _tbl = _b.get("tbl") or {}
                if int(_tbl.get("cols") or 0) < 2 and not _b.get("merged_from"):
                    # 降级时**必须重判角色**，不能一律给 body：实测 `III ACROSS LANGUAGE BINDINGS`
                    # （全大写小节标题）与 `#pragma vectorisation Thrust`（编译指示）都被 is_table_like
                    # 先判成 1 列表，再被这里降成 body —— 前者丢了标题层级，后者成了"半句块"并进了翻译队列。
                    _txt = _b.get("text") or ""
                    if _is_formulaish(_txt):
                        _b["role"] = "junk"
                    elif is_code_like(_txt):
                        _b["role"] = "code"
                    elif (len(_txt) <= 60 and re.match(r"^[IVXLC]{1,6}[.)]?\s+\S", _txt.strip())
                          and sum(1 for ch in _txt if ch.isupper())
                          >= 0.6 * max(1, sum(1 for ch in _txt if ch.isalpha()))):
                        _b["role"] = "heading"
                    else:
                        _b["role"] = "body"
                    _b.pop("tbl", None)
        except Exception:
            pass
        # T8（v1.13.0）：被栏缝切成两半的**宽表**合并成一张（TABLE I 类）
        try:
            if sum(1 for b in blocks if b.get("role") == "table") >= 2:
                from labs_reading import tables as _t8x
                blocks = _t8x.merge_cross_column_tables(settings, doc_id, page, blocks)
        except Exception:
            pass
        # T8b（v1.13.0）：**栏缝碎块**清理。实测 p4 有一条 role=table、
        # 宽仅 8% 页宽、却纵向横跨栏缝的块（内容是被栏缝打散的词），
        # 它既不是表也不是段，留着只会渲染出一张"一行字的假表"。
        try:
            for _b in blocks:
                if _b.get("junk") or _b.get("role") != "table":
                    continue
                _r = _b.get("rect") or {}
                _w = float(_r.get("x1", 0)) - float(_r.get("x0", 0))
                _h = float(_r.get("y1", 0)) - float(_r.get("y0", 0))
                if not _b.get("tbl") and _w < 0.12 and _h > 0.15:
                    _b["junk"] = True
                    _b["role"] = "junk"
        except Exception:
            pass
        # T10（v1.12.0）：把折行伪行拼回上一行（"Thrust / tion algorithms" 这类视觉断词）
        try:
            from labs_reading import tables as _t10
            for _b in blocks:
                if _b.get("tbl"):
                    _b["tbl"] = _t10.stitch_rows(_b["tbl"])
        except Exception:
            pass
        # v1.15.0（R13-3）：**最后一道题注守卫**——在前面的清理（图内标签/去重/残片）之后，
        # 凡是"以 Fig./Table + 编号开头"的块都要恢复成 caption，否则它永远绑不到图。
        # 注意：必须**无条件**跑（不能放在 `if 已有 caption` 里面——整页题注都被清掉的页
        # 恰恰最需要它，实测 2609.11356 p10 的 `Figure 5.`/`Table 2.` 就是这样漏掉的）。
        try:
            for _b in blocks:
                _t2 = (_b.get("text") or "").strip()
                if ((_b.get("role") == "junk" or _b.get("junk"))
                        and _is_caption_head(_t2)):
                    _b["role"] = "caption"
                    _b["junk"] = False
                    _b.pop("dup_of", None)
        except Exception:
            pass
        # F4（v1.18.0，R17-①）：**题注校真**——"Figure 10 shows that …" 这类正文引用句
        # 被前面的守卫（`_is_caption_head` 兼容超大长度）恢复成 caption 后，会被当成题注去绑图，
        # 结果是"题注页零图卡"的假缺失。判据用严格版：编号后面必须紧跟分隔符（: . ： —）
        # 或"空白 + 大写/数字/括号起头"；否则退回 body。
        # 抽样实测（220 页）有 ≥9 页属于这种"正文冒充题注"。
        try:
            for _b in blocks:
                if _b.get("role") != "caption":
                    continue
                _t2 = (_b.get("text") or "").strip()
                if _t2 and not _CAPTION_SEP_RE.match(_t2):
                    _b["role"] = "body"
                    _b["demoted_from_caption"] = True
        except Exception:
            pass
        # T7c（v1.13.0，视觉验收修复）：**图区内文字**归图卡承载。
        # 实测 2401.02669 p7：Figure 7 的坐标轴标签 "throughput Num(Debtor / acts" 单独成卡。
        absorb_figure_text(blocks)
        # T7d（v1.13.0）：**重复题注/重复块去重**（同一段被抽两遍 → 两张一样的卡）
        try:
            seen_txt: dict[str, str] = {}
            for _b in blocks:
                if _b.get("junk"):
                    continue
                key = "".join((_b.get("text") or "").split()).lower()
                if len(key) < 20:
                    continue
                if key in seen_txt:
                    _b["role"] = "junk"
                    _b["junk"] = True
                    _b["dup_of"] = seen_txt[key]
                else:
                    seen_txt[key] = _b.get("block_id")
        except Exception:
            pass
        # T6（v1.13.0）：**缺空格（文本层损坏）**检测。
        # 实测 `optical-interconnect/w1e.1` p1：PDF 里字符 x 位置是负间距（互相重叠），
        # `extract_words` 只能吐出一个 60 字符的"词"（"WereviewrecentAItechniques…"），
        # 这种原文喂给模型，译文质量必然崩。这里给它打标，前端显示徽章、翻译侧加提示，
        # 而不是假装读到了正常英文。
        try:
            for _b in blocks:
                _t = _b.get("text") or ""
                _toks = [x for x in re.split(r"\s+", _t) if x]
                if not _toks:
                    continue
                _long = [x for x in _toks
                         if len(x) > 24 and sum(c.isalpha() for c in x) >= 20]
                if len(_long) >= 3 or (len(_t) > 200 and sum(len(x) for x in _long) / max(1, len(_t)) > 0.15):
                    _b["text_broken"] = True
                    _b["glued_ratio"] = round(sum(len(x) for x in _long) / max(1, len(_t)), 3)
        except Exception:
            pass
        # T9b/T9c（v1.13.0，视觉验收修复）：编号清单并卡 + 行尾标签拆分
        try:
            blocks = merge_list_runs(blocks)
        except Exception:
            pass
        try:
            blocks = split_trailing_labels(blocks)
        except Exception:
            pass
        # T1（v1.13.0）：行归属修复——rect 必须等于"自己拥有的行"的并集，交叠归零
        try:
            blocks = repair_geometry(blocks, lines)
        except Exception:
            pass
        try:
            split_embedded_captions(blocks, lines)
        except Exception:
            pass
        cont_in = False
        prev_tail = None
        if with_cont and page > 1 and blocks:
            try:                      # 跨页续接：只看上一页，不再往上递归
                prev_pb = page_blocks(settings, doc_id, page - 1, conn=conn, with_cont=False)
                prev_blocks = prev_pb.get("blocks") or []
                cont_in = tail_head_continue(prev_blocks, blocks)
                flow = flow_blocks(prev_blocks)
                prev_tail = flow[-1] if flow else None
            except Exception:         # 版面缺失不应让整页读不出来
                cont_in, prev_tail = False, None
        # v1.15.0（R13-3）：**收尾再修一次题注**。前面任何一步（表格区域重判、去重、图内清理）
        # 都可能把题注清掉；这里是最后一次机会，保证"以 Fig./Table+编号开头"的块角色是 caption。
        try:
            for _b in blocks:
                _t3 = (_b.get("text") or "").strip()
                # 有表格结构 / 代码清单的块不动（`Algorithm 1:` 也是题注头，但它是代码块）
                if _b.get("tbl") or _b.get("role") in ("table", "code"):
                    continue
                if _is_caption_head(_t3) and (_b.get("junk")
                                             or _b.get("role") in ("junk", "body", "heading")):
                    _b["role"] = "caption"
                    _b["junk"] = False
                    _b.pop("dup_of", None)
        except Exception:
            pass
        # 图单元：图区 ↔ 题注绑定（v1.10.0；v1.18.0 位置改到**所有**题注判定之后）
        # 为什么必须在这里：上面还有一道"收尾再修一次题注"（v1.15.0 R13-3），
        # 它会把 `role=body/junk` 但以 `Fig./Figure N` 开头的块**最后**提升成 caption。
        # 绑定如果跑在它前面，这些页就一张卡都出不来（实测 2609.13585 p10 / 2503.20313 p9）。
        # **P10「把被 body 块吞掉的题注行切出来」——已试并撤回（v1.29.0，第二十八轮）。**
        # 现场：`machine_learning/2607.06202` p10 右栏的 `Figure 9/10:` 不在块表里（被满宽
        # body 块吞了，y 0.480–0.782 / 0.785–0.879），那两张图因此没卡。
        # 实作（`ZJNOTE_CAPTION_SPLIT=1`，切块后交给原绑定链路）实测：p10 的卡从 **2 → 3**，
        # 但只多出 1 张，且那张的 `kind` 是 `caption_anchor:junk`（挂在被撤的题注块上，
        # 正是本轮一直在防的"图变正文"）。**没达到"应出 3 张（Fig.8/9/10）"的目标**，
        # 而它要动块表结构（唯一动版面的一步），收益不足、风险不小 ⇒ 整段删除。
        # 两条更直觉的替代方案也已实测否掉：按墨迹 x 投影切栏会把满宽两联图切坏；
        # 剔除"卡内成段正文"会把 QIEO p9 的图内说明削掉。结论：P10 需要**栏位归属**模型，
        # 不是几条补丁能收口的，留给独立一轮。
        try:
            if any(b.get("role") == "caption" for b in blocks):
                from labs_reading import tables as _tables2
                # F1/F3（v1.18.0，R17-①）：**先**走"题注锚定同栏紧邻图体块"这条**精确**路径。
                # 图区路径只能拿整条区域（含图区外的正文），实测 2609.30998 p3 会把图下的正文裁进来；
                # 而题注紧邻块的边界就是图的边界。图是纯位图/纯矢量时这里找不到锚，交给图区路径。
                # v1.23.0（R22-④）：把**版面栏带**传给图卡绑定——裁图拟合要用它把越界的图卡矩形
                # 收进本栏（实测 PipeDRAM p7 fig6 的像素簇越过 0.49 一直到 0.59，压到右栏）。
                _bands = (cols or {}).get("bands") if isinstance(cols, dict) else None
                blocks = _tables2.bind_units_by_caption(settings, doc_id, page, blocks,
                                                        bands=_bands)
                # v1.28.0（P2-R2'）：**先撤掉"没有墨迹依据"的卡，再走图区绑定**。
                # 顺序很关键（第一版放在最后，所以没救到用户报的 QIEO p6）：
                #   · `bind_units_by_caption` 会把题注绑到"紧邻的下一个块"——当那个块其实是正文时，
                #     就产生了"图变正文"的假卡；
                #   · `bind_figure_units` 只处理**尚未绑定**的题注（`not b.get("fig")`），
                #     所以假卡一旦存在，题注就再也没机会绑到真正的图区上了。
                # 撤卡只 pop `unit`/`fig`（块与文本保留），随后图区真值路径就能接手这个题注。
                try:
                    from labs_reading import figbind as _figbind0
                    _figbind0.drop_cards_without_ink(settings, doc_id, page, blocks)
                except Exception:
                    pass
                blocks = _tables2.bind_figure_units(settings, doc_id, page, blocks, bands=_bands)
                # v1.28.0（第三十七轮）：**区域优先建卡**——每个"有题注相邻"的真值区直接定卡。
                # 补上"先有卡再吸附"永远治不了的两类：一张跨栏三联图（SCORAS p11）、
                # 卡与真值区分布完全不同。规则见 figbind.cards_from_regions 的文档。
                try:
                    from labs_reading import figbind as _figbindR
                    _figbindR.cards_from_regions(settings, doc_id, page, blocks)
                except Exception:
                    pass
                # v1.25.0（R24-③）：**图卡机制换代**的第三层——准入。
                # 前两遍（题注锚定 / 图区绑定）保持原样先跑，已绑定的卡因此**逐字节不变**；
                # 这一层只补两类缺口：①题注识别到了却没绑上图区（救回）；②一页多图但只识别出
                # 一个题注（无题注收卡，阈值更高 + 三条硬否决）。
                # 开关：settings.raw["figure"]["mech_v2"]（默认 true），出问题一行配置回滚。
                # v1.27.0（S1，第一步/保守版）：**先补"有题注却没卡"的缺口**——
                # 用 `figfind` 的像素候选给它配一张卡（几何来自像素，题注只做绑定）。
                # 已绑定的卡一律不动（避免"改一处坏一处"；本轮 A/B 会证明增量是否为正）。
                try:
                    from labs_reading import figbind as _figbind1
                    blocks = _figbind1.fill_missing_cards_from_proposals(
                        settings, doc_id, page, blocks, bands=_bands)
                except Exception:
                    pass
                try:
                    from labs_reading import figbind as _figbind
                    blocks = _figbind.admit(settings, doc_id, page, blocks, bands=_bands)
                except Exception:
                    pass
                # v1.27.0（S1 定向版）：**把盖在正文上的卡夹出来**（几何由像素给出）。
                # 只在"卡内正文覆盖 >30%"时动手，夹完面积 <45% 就放弃（宁可不改）。
                try:
                    from labs_reading import figbind as _figbind2
                    # ① 先换几何源（题注卡盖在正文上时，用像素候选重绑；这一步能救"锚错侧"）
                    _figbind2.rebind_cards_from_proposals(settings, doc_id, page, blocks,
                                                          bands=_bands)
                    # ② 再对**剩余**的正文覆盖做裁剪（重绑没救到的，尽量夹出正文带）
                    _figbind2.clamp_cards_out_of_prose(settings, doc_id, page, blocks)
                    # ③ 撤掉"根本就是正文块"的假图卡（与某个 body 块 IoU>0.6）
                    _figbind2.drop_cards_that_are_text(blocks)
                    # ④ 卡的纵向范围不许越过自己的题注（防 inkband 把题注+下一行正文圈进来）
                    _figbind2.clip_cards_at_caption(blocks)
                    # ⑤ 同页多图**一对一分配**（治"题注锚到页内另一张图"）
                    _figbind2.assign_captions_one_to_one(settings, doc_id, page, blocks,
                                                        bands=_bands)
                    # ⑥ 最后**往外放一点点**（贴边标签被切掉是真损失；有"正文不上升"硬闸）
                    _figbind2.expand_pixel_cards(blocks)
                    # ⑥a v1.28.0（第三十六轮）：**同一题注对应的多个真值区合成一张卡**。
                    # 依据：`2609.36763 p11` 一张跨栏三联图被聚成 3 个并排区、共用 `Fig. 4` 题注，
                    # 结果是"一张卡只盖住局部"。题注相同 ⇒ 同一张图（排版强约束）。
                    try:
                        _figbind2.merge_regions_by_caption(blocks)
                    except Exception:
                        pass
                    # ⑥b v1.28.0（P2-R4'）：**墨迹边界是最终权威**——放在所有启发式之后。
                    # 第一版放在 ③ 位置，结果被后面的 `expand_pixel_cards` 又撑回去（`snap` 标记
                    # 也被重绑规则清掉），实测 PipeDRAM p3/p6 白改了。规则级道理很简单：
                    # PDF 元数据给出的墨迹边界，优先于任何"经验性外扩"。
                    try:
                        _figbind2.snap_cards_to_ink(settings, doc_id, page, blocks)
                    except Exception:
                        pass
                    # ⑥c v1.28.0（第六十一轮）：**任何题注的像素都不许留在卡里**。
                    # 吸附只看墨迹，会把卡顶/卡底推到邻图题注的内侧 1pt（实测 SCORAS p11 的
                    # Fig.4 顶部露出 Fig.3 题注最后一行的字形下缘）。这一步放在吸附之后、
                    # 重渲之前，是"卡的最终几何"的最后一道不变量。开关同 `ZJNOTE_FIG_GEOM`。
                    try:
                        _figbind2.clip_cards_off_captions(blocks)
                    except Exception:
                        pass
                    # ⑥d v1.28.0（第六十一轮）：**卡边不许横穿整行文字**（最后一道不变量）。
                    # 图内标签行往外纳入（保证图内文字完整），正文行往内排除（0 行正文最优，
                    # 且"切半行"比"多一行"更难看，两个目标同向）。
                    # 实测 QIEO p6：卡底 0.4115 正好切在下一行正文 0.4106–0.4238 的 7% 处。
                    try:
                        _figbind2.enforce_card_edges_off_rows(settings, doc_id, page, blocks)
                    except Exception:
                        pass
                    # ⑥g v1.28.0（第六十七轮）：**图内被误判成表格的文字层并进相邻图卡**。
                    # QIEO p4 Fig.1 最上层（User Applications / Python scripts / …）被判成表格，
                    # 导致卡的顶边正好切在那一行中间（用户："只能显示部分图"）。
                    try:
                        _figbind2.absorb_adjacent_table_text(blocks)
                    except Exception:
                        pass
                    # ⑥f v1.28.0（第六十五轮）：**同一页不许两张卡盖同一块**（终态不变量）。
                    try:
                        _figbind2.dedupe_duplicate_cards(blocks)
                    except Exception:
                        pass
                    # ⑥e v1.28.0（第六十一轮）：**单栏的图不许跨栏**（墨迹跨栏的跨栏图不受影响）。
                    try:
                        _figbind2.clamp_cards_to_own_column(settings, doc_id, page, blocks, cols)
                    except Exception:
                        pass
                    # ⑥i v1.28.0（第六十九轮）：**卡的终态不变量**（题注不许在卡内、
                    # 成段正文 ≥2 行不许在卡内）。放在所有几何规则之后、重渲之前。
                    try:
                        _figbind2.enforce_card_invariants(settings, doc_id, page, blocks)
                        _figbind2.ensure_unique_card_idx(blocks)
                    except Exception:
                        pass
                    # ⑦ 几何改过的卡必须**重渲卡图 + 刷 `.rect` 戳**（否则 W34 红、用户看到旧裁剪）
                    _figbind2.refresh_changed_card_crops(settings, doc_id, page, blocks)
                    # ⑧ 紧贴图卡的短碎片不是正文（压 V3 半句块比）
                    _figbind2.demote_card_adjacent_fragments(blocks)
                    # ⑨ 落在表格区域里的 body 块就是表格单元（压 V3）
                    _figbind2.demote_body_inside_table(blocks)
                    # ⑩ 纯表号/图号标签不是可译标题（压 V12 对齐契约）
                    _figbind2.demote_table_labels(blocks)
                except Exception:
                    pass
                absorb_figure_text(blocks)      # 绑定后立刻把图内文字收进卡里
        except Exception:
            pass
        # ⑥h v1.28.0（第六十八轮）：**没有题注也要出卡**（题注只命名图、不定义图）。
        # ⚠️ 必须放在 `if any(role=="caption")` **之外**：上面整条图卡链路都被那道门控住，
        # 而"题注没被识别出来"的页恰恰就是没卡的那批（实测 PipeDRAM p11 整页零 caption ⇒ 零卡）。
        try:
            from labs_reading import figbind as _figbindNC
            _figbindNC.cards_without_caption(settings, doc_id, page, blocks)
            # 新卡同样要走"卡边不切行 / 题注不进屋 / 去重 / 单栏不跨栏 + 重渲"
            _figbindNC.enforce_card_edges_off_rows(settings, doc_id, page, blocks)
            _figbindNC.clip_cards_off_captions(blocks)
            _figbindNC.dedupe_duplicate_cards(blocks)
            _figbindNC.clamp_cards_to_own_column(settings, doc_id, page, blocks, cols)
            _figbindNC.enforce_card_invariants(settings, doc_id, page, blocks)
            _figbindNC.ensure_unique_card_idx(blocks)
            _figbindNC.refresh_changed_card_crops(settings, doc_id, page, blocks)
        except Exception:
            pass
        # v1.27.0：**role 与布尔标记必须一致**。阅读器/翻译/门禁各按一半字段判断：
        # 前端按 `b.junk` 隐藏、V12 探针按 `b.junk` 过滤、而多处角色判定只写 `role="junk"`。
        # 于是出现"role=junk 但仍被渲染并翻译成'表 I'"这种自相矛盾（实测 5 页 15 个 junk 块里 7 个没置位）。
        try:
            for _b in blocks:
                if str(_b.get("role") or "") == "junk":
                    _b["junk"] = True
        except Exception:
            pass
        # F9 放在**最后**：前面任何 pass（表格区域降级、T8 宽表合并、题注守卫）都可能改文本/角色，
        # 早跑会因"文本还没被拆开"而漏判（实测 dc-network/2609.30914：早期文本超 90 字被跳过）。
        # F9（v1.18.0，R17-⑤）：**全大写短行不是正文**——页首/节首的 all-caps 标题
        # 被 `refine_roles` 判成 body，于是 `qa reader` 的 V3（半句块比）把它算成"半句话"，
        # 综述/阅读器里也会把标题当段落排。判据（保守）：角色是 body、字母里 ≥70% 是大写、
        # 长度 ≤90、不带句末标点、行数 ≤3 → 改判 heading。实测 dc-network/2609.30914 的
        # `ISO -BUDGET RESULTS ON MNIST` / `ISO -BUDGET LOTKA–VOLTERRA C…` 两块。
        try:
            for _b in blocks:
                if _b.get("role") != "body":
                    continue
                _t9 = (_b.get("text") or "").strip()
                _alpha = [c for c in _t9 if c.isalpha()]
                if len(_t9) < 6 or len(_t9) > 90 or not _alpha:
                    continue
                if _t9.endswith((".", "。", "!", "！", "?", "？")):
                    continue
                _up = sum(1 for c in _alpha if c.isupper()) / len(_alpha)
                _lines9 = (_b.get("line_to") or 0) - (_b.get("line_from") or 0) + 1
                if _up >= 0.7 and _lines9 <= 3:
                    _b["role"] = "heading"
                    _b["caps_title"] = True
        except Exception:
            pass
        # v1.30.0：后置解析题注要用到"整页的题注形状行"；取一次（`word_rows` 自带缓存）。
        _caprows: list[dict] = []
        try:
            from labs_reading import figtruth as _ftc
            _caprows = _ftc.word_rows(settings, doc_id, page) or []
        except Exception:
            _caprows = []
        # v1.30.0（P1）→ v1.31.0（第 30 轮）：图/表分离**默认开**。
        # 第 30 轮实测到真实漏网：`machine_learning/2610.22877` p2 的卡题注是
        # `TABLE II COMPARISON OF AUTOREGRESSIVE DE…`，却仍然当图卡出（W72 红）。
        # 关着的开关等于"守卫只在纸面上"——用户第 ① 条要的正是"table 别放进来"。
        # 误杀风险仍有兜底：只判**可信题注**（`caption_src` 非空）+ 白名单（题注是 Figure 永不判表），
        # A/B（44 页 / 37 张带可信题注的卡）当时 0 误杀；本轮再把全库 drops 数量与召回一起量。
        # 判据只用**可信输入**：`fig.caption_text`（第 6 轮的后置解析）+ 与 `role=table` 块的重叠。
        # 没有可信题注（`caption_src` 为空）的卡**不判**——宁可漏，也不误杀（第 4 轮 3/3 误杀的教训）。
        import os as _os_tab
        _tabular_on = _os_tab.environ.get("ZJNOTE_TABULAR", "1").strip().lower() not in {
            "0", "false", "no", "off"}
        _tbrects: list[dict] = []
        if _tabular_on:
            try:
                _tbrects = [(b.get("rect") or {}) for b in blocks
                            if str(b.get("role") or "") == "table"]
            except Exception:
                _tbrects = []
        import re as _re_cap
        _capshape = _re_cap.compile(
            r"^\s*(Figure|Fig\.?|Table|TABLE|Algorithm|ALGORITHM)\s*\d+\s*[:.\-—–]",
            _re_cap.I)
        # **非 figure 单元不许挂 fig**（第五十五轮，终态归一化）。
        # 实测 `2609.20723` p11：一个 heading 块上残留旧 `fig idx=0` —— 前端不渲染它（按 unit 判），
        # 但侧车区域来源、度量脚本、门禁探针各自用不同字段判断，就会数出"幽灵卡"。
        # 这里统一：`unit != "figure"` 的块一律摘掉 `fig`，只保留文字身份。
        try:
            for _b in blocks:
                if str(_b.get("unit") or "") != "figure" and (_b.get("fig") or None):
                    _b.pop("fig", None)
                # **junk 块一律不是卡**：清掉 idx（保留 kind 便于审计"为什么被撤"）。
                if (str(_b.get("role") or "") == "junk" or _b.get("junk") is True) \
                        and (_b.get("fig") or {}).get("idx") is not None:
                    _b["fig"].pop("idx", None)
                # v1.29.0（P14 尾随）：**没有卡图就不是卡**。`refresh_changed_card_crops` 里
                # `crop_region` 偶发失败时，块上会留下"有 idx、没 img/img_sha"的卡——
                # 用户看到的是一张破图，W38 直接红（实测 `2609.02221` p8 出现一次）。
                # 这里撤掉它的卡身份（保留块文字），让它退回普通块，而不是留一张空壳卡。
                _f2 = _b.get("fig") or {}
                # v1.30.0（P1/P2 共同底座）：**后置解析"这张卡自己的题注"**。
                # 为什么要后置：区域/墨迹路径建的卡**根本没有题注**（第 5 轮实测：绑定时
                # `cap_block` 只在 `path=="cap"` 时有值）。这里用**严格形态 + 唯一性**补：
                #   ① 卡块自己就是题注块（题注锚定路径）⇒ 直接用它的文本；
                #   ② 否则在页内找**形态严格**（`Figure N:`/`Table N:`/`Algorithm N:`）+
                #      紧邻 ≤0.06 页 + 横向重叠 ≥50% 的题注行，**恰好一条**才写。
                # 歧义（≥2 条）一律留空 —— 第 4 轮已证明"最近的题注"会把同页别的 Table 题注
                # 认成某张图的（3/3 误杀）。快照字段：`caption_text` / `caption_src`。
                if _f2.get("idx") is not None and not _f2.get("caption_text"):
                    try:
                        _own = (str(_b.get("text") or "")[:200]
                                if str(_b.get("role") or "") == "caption" else "")
                        if _own:
                            _f2["caption_text"] = _own
                            _f2["caption_src"] = "own"
                        else:
                            _cands = []
                            for _rw in _caprows:
                                _ct = str(_rw.get("text") or "")
                                if not _capshape.match(_ct):
                                    continue
                                _w = min(_f2["x1"] - _f2["x0"], _rw["x1"] - _rw["x0"])
                                _ox = max(0.0, min(_f2["x1"], _rw["x1"])
                                          - max(_f2["x0"], _rw["x0"]))
                                if _w <= 0 or _ox / _w < 0.5:
                                    continue
                                _g = ((float(_rw["y0"]) - float(_f2["y1"]))
                                      if float(_rw["y0"]) >= float(_f2["y1"])
                                      else ((float(_f2["y0"]) - float(_rw["y1"]))
                                            if float(_rw["y1"]) <= float(_f2["y0"]) else 0.0))
                                if _g <= 0.06:
                                    _cands.append((_g, _ct[:200]))
                            if len(_cands) == 1:
                                _f2["caption_text"] = _cands[0][1]
                                _f2["caption_src"] = "resolved"
                    except Exception:
                        pass
                    # 图/表分离（开关 `ZJNOTE_TABULAR=1`）
                    if _tabular_on and _f2.get("caption_text") and _f2.get("caption_src"):
                        try:
                            from labs_reading import tabular as _TB
                            _is_t, _ev = _TB.looks_table(_f2, caption=_f2["caption_text"],
                                                         table_rects=_tbrects)
                            if _is_t:
                                _f2["drop_reason"] = "table"
                                _f2["table_evidence"] = _ev
                                _f2.pop("idx", None)
                        except Exception:
                            pass
                if _f2.get("idx") is not None and not _f2.get("img"):
                    _f2["drop_reason"] = "no_crop"
                    _f2.pop("idx", None)
                # **有卡图就必须有内容指纹**（同一类不变量）。卡图可能由绑定期的
                # `crop_region` 写入、而指纹只在 `refresh_changed_card_crops` 里算——
                # 只要有一张卡是在那道工序**之后**才建出来的，就会"有图无 sha"，
                # 前端按指纹校验直接判"旧图配新题注"（W38 实测偶发"缺 1"）。
                # 这里兜底：缺就按磁盘上的 PNG 现算（只在缺的时候读盘）。
                if _f2.get("idx") is not None and _f2.get("img") and not _f2.get("img_sha"):
                    try:
                        import hashlib as _h9
                        from pathlib import Path as _P9
                        _p9 = (_P9(settings.data_dir) / "figures" / doc_id.replace("/", "__")
                               / str(_f2["img"]))
                        if _p9.is_file():
                            _f2["img_sha"] = _h9.sha1(_p9.read_bytes()).hexdigest()[:8]
                    except Exception:
                        pass
        except Exception:
            pass
        # T7b（v1.37.0 / R3e）：**没有任何结构证据**却挂着 `table` 角色的块，若文本是完整句子 → 降回 body。
        #   为什么必须有这一步：`is_table_like` 判"表"只看行内缝隙，双栏页里一行正文也会被数出
        #   ≥2 个缝隙（`hpc.heterogeneous/2610.14280 p2 b8` 贡献列表项、`net.disaggregation/2610.22716
        #   p2 b17` 整句正文）；而 table 角色**不翻译、按等宽块展示**，用户看到的就是一段"没翻译的
        #   代码块"。视觉裁决（v1.37 R6，flash 视觉专员逐页判定）已确认这两块在原页上是正文。
        #   ⚠️ **位置必须是角色终态之后**：早期版本放在表管线（T7）之后，结果被后面的
        #   `figbind.demote_body_inside_table()`（layout.py 图卡段 ⑨，"落在表格矩形里的 body 就是
        #   表格单元"）又改回 table —— 那条规则只看几何覆盖 ≥60%，不看清文本，正好把右栏正文
        #   盖成表。放在 `page_blocks` 收尾处，才是"最后说了算"。
        #   零误伤依据：200 页抽样里 role=table 共 38 块，**无 tbl 结构的只有这 2 块**，都是散文；
        #   真表都能拿到 `tbl`（列模型），压根不进这个分支。
        try:
            for _b in blocks:
                if _b.get("role") == "table" and not _b.get("tbl") \
                        and _prose_not_table(_b.get("text") or ""):
                    _b["role"] = "body"
        except Exception:
            pass
        caption_guard(blocks)               # R3f：题注不落 junk（新算的块）
        # R1 段落切分（第八十九轮落地）：只切长 body 块的"句间大间隙"处，块 id 保持稳定。
        try:
            split_paragraphs(blocks)
        except Exception:
            pass
        # 卡身份归一（第八十轮）：**必须排在 `caption_guard` 之后**。
        # 现场：`ensure_unique_card_idx()` 先按"重号的 junk 卡"摘掉 idx，`caption_guard()`
        # 再按文本形态把同一个块提回 `role=caption` —— 卡片矩形与卡图都还在、身份却没了。
        # 归一放在最后，才能看到"最终角色"，并对真卡补发 idx（而不是误撤）。
        settle_card_identity(blocks)
        # 第四十四轮 A1：**几何后置拆分**（跨栏禁并 + 短横幅→长正文）。
        # 为什么排最后：①它只影响"阅读/翻译怎么分块"，不影响图卡绑定与表格重排；
        # ②排在图卡阶段之前会让下游面对被切开的中间块，实测同一页 4.6 s→9.8 s（负优化）。
        try:
            _demote_phantom_tables(blocks)
        except Exception:
            pass
        try:
            if _env_on("ZJ_CROSSCOL_GUARD"):
                blocks = _split_banner_transitions(blocks, lines)
                _gx2 = None
                _gbands: list[tuple[float, float, float]] = []
                if (cols or {}).get("kind") == "two":
                    _gx2 = float((cols or {}).get("gutter") or 0.0) or None
                else:
                    _gx2 = (cols or {}).get("split_gutter") or detect_body_gutter(lines)
                    # A3（带状版式）**默认关**：本轮实测它对"窄左栏 + 宽右栏"的混合页
                    # （IC p1 / FEA p4）检不出栏缝（左栏太稀疏、通栏摘要行跨缝），
                    # 强行开只会引入不确定性。保留代码 + 开关，等后续按"文档强标志"定向开启。
                    if str(__import__("os").environ.get("ZJNOTE_COLUMNS_V3", "0")) != "0":
                        _gbands = detect_body_gutters(lines)
                if _gbands:
                    # 分带切分：每块按**自己所在带**的栏缝拆（修"上段通栏 + 下段双栏"的混合页）
                    for _b0, _b1, _gb in _gbands:
                        _part = [b for b in blocks
                                 if _b0 - 0.02 <= (float(((b.get("rect") or {}).get("y0")) or 0)
                                                   + float(((b.get("rect") or {}).get("y1")) or 0)) / 2.0 <= _b1 + 0.02]
                        if not _part:
                            continue
                        _rest = [b for b in blocks if b not in _part]
                        _part2 = _split_cross_gutter_blocks(_part, _gb, lines)
                        blocks = sorted(_rest + _part2,
                                        key=lambda b: float((b.get("rect") or {}).get("y0") or 0))
                elif _gx2:
                    blocks = _split_cross_gutter_blocks(blocks, _gx2, lines)
        except Exception:
            pass
        # 第四十四轮 A5b：图卡 `idx` 归一（前端按 `regions[idx]` 位置取图区）
        try:
            normalize_card_idx(blocks)
        except Exception:
            pass
        # P1-10c：**归一化之后立刻把卡图文件名/内容拉回不变量**（根因修复）。
        # 必须紧跟 `normalize_card_idx`：那一步把 `fig.idx` 从区域编号改成 0..N-1，
        # 而卡图还挂在旧 idx 文件名上；不在这里同步，W34 取 `p<page>_<idx>.rect` 会拿到
        # **另一张卡**的戳，前端按 idx 取图也会 404。只对违反不变量的卡动手（正常页零写入）。
        try:
            _rep_cards = repair_card_img_names(settings, doc_id, page, blocks)
            if _rep_cards.get("errors"):
                from labs_reading import figtruth as _ftrep
                _ftrep.report_failure("layout/repair_card_img_names", RuntimeError(
                    "; ".join(str(_e) for _e in _rep_cards["errors"])))
        except Exception as exc:     # noqa: BLE001 - 显式上报（G-NOSILENT）
            from labs_reading import figtruth as _ftrep2
            _ftrep2.report_failure("layout/repair_card_img_names", exc)
        if blocks:
            blocks[0]["cont_in"] = cont_in
            blocks[-1]["cont_out"] = False     # 由下一页回填（前端按页取，不预读整篇）
        total = conn.execute(
            "SELECT COALESCE(MAX(page), 0) FROM page_layout WHERE doc_id=?", (doc_id,)
        ).fetchone()[0]
        # v1.53.0：**终态题注补绑**（在 `split_paragraphs` 之后）。
        # 现场：DeepSeek p1/p23/p28/p53 的 `Figure N | …` 在收尾题注提升之后才由后置管线
        # 切成独立块（role 继承 body），因此前面所有题注/图卡链路都看不到它；
        # 结果题注被当正文，图卡/图内文字全丢。这里在段落切分后做一次严格的题注归一，
        # 只对"Figure/Table/Algorithm + 编号 + 分隔符"的块生效，并只跑轻量补绑（不重跑准入/去重）。
        try:
            _late_caps = []
            for _b in blocks:
                if _b.get("tbl") or _b.get("role") in ("table", "code"):
                    continue
                _t = str(_b.get("text") or "").strip()
                if _is_caption_head(_t) and _b.get("role") in ("body", "heading", "junk", "reference"):
                    _b["role"] = "caption"
                    _b["junk"] = False
                    _b.pop("dup_of", None)
                    _late_caps.append(_b)
            if _late_caps:
                from labs_reading import tables as _tlate
                from labs_reading import figbind as _flate
                # 已有图卡的页（如 p1 的 figure_text 卡）不再给同一张图补第二张卡；
                # 只把题注角色归位，题注文本/自动题注仍由既有卡承载。
                _late_bind = []
                for _c in _late_caps:
                    _cr = _c.get("rect") or {}
                    try:
                        _cx0, _cy0, _cx1, _cy1 = (float(_cr["x0"]), float(_cr["y0"]),
                                                  float(_cr["x1"]), float(_cr["y1"]))
                    except Exception:
                        _late_bind.append(_c)
                        continue
                    _has_card = False
                    for _eb in blocks:
                        _ef = _eb.get("fig") or {}
                        if _ef.get("idx") is None or _eb is _c:
                            continue
                        try:
                            _ex0, _ey0, _ex1, _ey1 = (float(_ef["x0"]), float(_ef["y0"]),
                                                      float(_ef["x1"]), float(_ef["y1"]))
                        except Exception:
                            continue
                        _ox = max(0.0, min(_cx1, _ex1) - max(_cx0, _ex0))
                        _gap = max(0.0, max(_cy0 - _ey1, _ey0 - _cy1))
                        if _ox / max(1e-9, min(_cx1 - _cx0, _ex1 - _ex0)) >= 0.5 and _gap <= 0.12:
                            _has_card = True
                            break
                    if not _has_card:
                        _late_bind.append(_c)
                if _late_bind:
                    _bl_bands = (cols or {}).get("bands") if isinstance(cols, dict) else None
                    blocks = _tlate.bind_figure_units(settings, doc_id, page, blocks, bands=_bl_bands)
                try:
                    _flate.cards_from_regions(settings, doc_id, page, blocks)
                except Exception:
                    pass
                try:
                    _flate.dedupe_duplicate_cards(blocks)
                    _flate.ensure_unique_card_idx(blocks)
                    _flate.refresh_changed_card_crops(settings, doc_id, page, blocks)
                except Exception:
                    pass
        except Exception:
            pass
        # v1.53.0：终态图卡几何补齐（机制，不做页号特例）：
        # ① 多面板题注（`(left)/(right)/(a)/(b)`）把同侧相邻真值区并入同一张卡（Attention p4 / DeepSeek p16）；
        # ② 图卡紧邻的 `figure/figure_text/junk` 标签块并进卡（Qwen p3 的根节点/图例在真值墨迹之外）；
        # ③ 续页子图卡从 affiliation/正文宿主迁到 `(a)/(b)` 子图标签块（DeepSeek p49–52）。
        try:
            from labs_reading import figtruth as _ftu
            from labs_reading import figbind as _fbu
            _truth_u = _ftu.page_truth(settings, doc_id, page, blocks=blocks)
            _moved = False
            for _b in list(blocks):
                _f = _b.get("fig") or {}
                if _f.get("idx") is None:
                    continue
                _moved_this = False
                try:
                    _bx0, _by0, _bx1, _by1 = (float(_f["x0"]), float(_f["y0"]),
                                               float(_f["x1"]), float(_f["y1"]))
                except Exception:
                    continue
                _chg = False
                # ③ 续页子图：宿主是 affiliation/body 且整页无题注时，用紧邻的子图标签块承载
                if _f.get("no_caption") and str(_b.get("role") or "") in ("affiliation", "body", "figure_text"):
                    for _sb in blocks:
                        if _sb is _b:
                            continue
                        _st = str(_sb.get("text") or "").strip()
                        if len(_st) > 140 or not re.search(r"\([a-z]\)", _st, re.I):
                            continue
                        _sr = _sb.get("rect") or {}
                        try:
                            _sy0 = float(_sr["y0"]); _sx0 = float(_sr["x0"]); _sx1 = float(_sr["x1"])
                        except Exception:
                            continue
                        _sox = max(0.0, min(_bx1, _sx1) - max(_bx0, _sx0))
                        if _sox / max(1e-9, min(_bx1 - _bx0, _sx1 - _sx0)) >= 0.4 \
                                and _by1 - 0.12 <= _sy0 <= _by1 + 0.14 \
                                and not (_sb.get("fig") or {}).get("idx"):
                            _f["caption_auto"] = _st[:200]
                            _f["caption_auto_src"] = "subfig"
                            _sb["fig"] = dict(_f)
                            _sb["unit"] = "figure"
                            _sb["junk"] = False
                            if str(_sb.get("role") or "") in ("affiliation", "body", "junk", ""):
                                _sb["role"] = "figure"
                            _b.pop("fig", None)
                            _b.pop("unit", None)
                            _moved = True
                            _moved_this = True
                            break
                    if _moved_this:
                        continue
                # ① 多面板题注并区
                _ct = str(_b.get("text") or "")
                if _b.get("role") == "caption" and re.search(r"\((?:left|right|[a-f])\)", _ct, re.I):
                    _ux0, _uy0, _ux1, _uy1 = _bx0, _by0, _bx1, _by1
                    for _r in _truth_u or []:
                        try:
                            _rx0, _ry0, _rx1, _ry1 = (float(_r["x0"]), float(_r["y0"]),
                                                       float(_r["x1"]), float(_r["y1"]))
                        except Exception:
                            continue
                        _vg = max(0.0, max(_ry0 - _by1, _by0 - _ry1))
                        _hg = max(0.0, max(_rx0 - _bx1, _bx0 - _rx1))
                        _yo = max(0.0, min(_ry1, _by1) - max(_ry0, _by0))
                        _hmin = max(1e-9, min(_ry1 - _ry0, _by1 - _by0))
                        if _vg <= 0.12 and (_yo / _hmin >= 0.3 or _hg <= 0.2):
                            _ux0, _uy0 = min(_ux0, _rx0), min(_uy0, _ry0)
                            _ux1, _uy1 = max(_ux1, _rx1), max(_uy1, _ry1)
                    if (_ux1 - _ux0) > (_bx1 - _bx0) + 0.005 or (_uy1 - _uy0) > (_by1 - _by0) + 0.005:
                        if (_ux1 - _ux0) * (_uy1 - _uy0) <= 0.6:
                            _bx0, _by0, _bx1, _by1 = _ux0, _uy0, _ux1, _uy1
                            _f.update({"x0": round(_bx0, 4), "y0": round(_by0, 4),
                                       "x1": round(_bx1, 4), "y1": round(_by1, 4)})
                            _chg = True
                # ② 紧邻图标签块并卡
                for _ob in blocks:
                    if _ob is _b or (_ob.get("fig") or {}).get("idx") is not None:
                        continue
                    if str(_ob.get("role") or "") not in ("figure", "figure_text", "junk"):
                        continue
                    _ot = str(_ob.get("text") or "").strip()
                    if not _ot or len(_ot) > 300:
                        continue
                    _orr = _ob.get("rect") or {}
                    try:
                        _ox0, _oy0, _ox1, _oy1 = (float(_orr["x0"]), float(_orr["y0"]),
                                                    float(_orr["x1"]), float(_orr["y1"]))
                    except Exception:
                        continue
                    _oyo = max(0.0, min(_oy1, _by1) - max(_oy0, _by0))
                    _oh = max(1e-9, min(_oy1 - _oy0, _by1 - _by0))
                    _hgap = max(0.0, max(_ox0 - _bx1, _bx0 - _ox1))
                    if _oyo / _oh >= 0.5 and _hgap <= 0.15:
                        _nx0, _ny0 = min(_bx0, _ox0), min(_by0, _oy0)
                        _nx1, _ny1 = max(_bx1, _ox1), max(_by1, _oy1)
                        if (_nx1 - _nx0) * (_ny1 - _ny0) <= 0.6:
                            _bx0, _by0, _bx1, _by1 = _nx0, _ny0, _nx1, _ny1
                            _chg = True
                if _chg:
                    _f.update({"x0": round(_bx0, 4), "y0": round(_by0, 4),
                               "x1": round(_bx1, 4), "y1": round(_by1, 4)})
                    _f["geom_union"] = True
            if _moved or any((b.get("fig") or {}).get("geom_union") for b in blocks):
                try:
                    _fbu.refresh_changed_card_crops(settings, doc_id, page, blocks)
                except Exception:
                    pass
        except Exception:
            pass
        try:
            split_embedded_headings(blocks, lines)
            split_numbered_lists(blocks, lines)
        except Exception:
            pass
        # v1.53.5（P1）：图卡 crop 不得包含题注（题注卡另显；p7/p14/p15 曾“图内+卡下”重复）。
        try:
            for _cb in blocks:
                if str(_cb.get("role") or "") != "caption":
                    continue
                _f = _cb.get("fig") or {}
                _cr = _cb.get("rect") or {}
                if _f.get("idx") is None or not _cr:
                    continue
                try:
                    _cy0 = float(_cr.get("y0") or 0)
                    if float(_f.get("y0") or 0) < _cy0 - 0.004 and float(_f.get("y1") or 0) > _cy0:
                        _f["y1"] = round(max(float(_f.get("y0") or 0) + 0.02, _cy0 - 0.004), 4)
                        _f["caption_cut"] = True
                except Exception:
                    pass
        except Exception:
            pass
        # v1.53.3（P0-06/07）：图区 bbox 纳入**关联文本簇/色标/子图签/全部面板**，图内文字只进 hover。
        # 机制：图卡 bbox ∪ 邻近真值区（色标/子图）∪ 紧邻标签块（域/层/图例，短行、无句末标点）；
        # 下沿扩展到题注上沿（≤0.10）；随后把 ≥60% 落在卡内/紧邻的标签块标 figure_text+隐藏
        # （阅读器由 hover 承载；翻译跳过；侧车重生成后 OCR 覆盖完整图内文字）。
        try:
            from labs_reading import figtruth as _ftu3
            from labs_reading import figbind as _fbu3
            _truth3 = _ftu3.page_truth(settings, doc_id, page, blocks=blocks)

            def _labelish(_t: str) -> bool:
                _lines = [x.strip() for x in str(_t or "").splitlines() if x.strip()]
                if not _lines or len(_lines) > 40:
                    return False
                for _ln in _lines:
                    if len(_ln) > 90:
                        return False
                    if _ln.count(". ") >= 2 or _ln.endswith((".", "。", "!", "！", "?", "？")):
                        return False
                return True

            _caps3 = []
            for _cb in blocks:
                if str(_cb.get("role") or "") == "caption" and _cb.get("fig"):
                    try:
                        _cr = _cb.get("rect") or {}
                        _caps3.append((float(_cr["x0"]), float(_cr["y0"]), float(_cr["x1"]), float(_cr["y1"])))
                    except Exception:
                        pass
            for _b in list(blocks):
                _f = _b.get("fig") or {}
                if _f.get("idx") is None:
                    continue
                try:
                    _bx0, _by0, _bx1, _by1 = (float(_f["x0"]), float(_f["y0"]),
                                               float(_f["x1"]), float(_f["y1"]))
                except Exception:
                    continue
                _chg3 = False
                # ⓪ 卡块自身 rect（如 p49 的 figure 行含 "(a) Layers 1-7"；真值墨迹常小于它）
                if str(_b.get("role") or "") == "figure":
                    try:
                        _br = _b.get("rect") or {}
                        _rx0, _ry0, _rx1, _ry1 = (float(_br["x0"]), float(_br["y0"]),
                                                   float(_br["x1"]), float(_br["y1"]))
                        if _rx0 >= _bx0 - 0.08 and _rx1 <= _bx1 + 0.08 and _ry0 >= _by0 - 0.08 and _ry1 <= _by1 + 0.12:
                            _nx0, _ny0 = min(_bx0, _rx0), min(_by0, _ry0)
                            _nx1, _ny1 = max(_bx1, _rx1), max(_by1, _ry1)
                            if (_nx1 - _nx0) * (_ny1 - _ny0) <= 0.65:
                                _bx0, _by0, _bx1, _by1 = _nx0, _ny0, _nx1, _ny1
                                _chg3 = True
                    except Exception:
                        pass
                # ① 邻近真值区（色标/子图面板）：y 重叠 ≥0.3 或上下间隙 ≤0.045，x 重叠 ≥0.3
                for _r in _truth3 or []:
                    try:
                        _rx0, _ry0, _rx1, _ry1 = (float(_r["x0"]), float(_r["y0"]),
                                                   float(_r["x1"]), float(_r["y1"]))
                    except Exception:
                        continue
                    _xo = max(0.0, min(_rx1, _bx1) - max(_rx0, _bx0))
                    _xmin = max(1e-9, min(_rx1 - _rx0, _bx1 - _bx0))
                    _ygap = max(0.0, max(_ry0 - _by1, _by0 - _ry1))
                    _yo = max(0.0, min(_ry1, _by1) - max(_ry0, _by0))
                    if _xo / _xmin >= 0.3 and (_yo > 0 or _ygap <= 0.045):
                        _nx0, _ny0 = min(_bx0, _rx0), min(_by0, _ry0)
                        _nx1, _ny1 = max(_bx1, _rx1), max(_by1, _ry1)
                        if (_nx1 - _nx0) * (_ny1 - _ny0) <= 0.65:
                            _bx0, _by0, _bx1, _by1 = _nx0, _ny0, _nx1, _ny1
                            _chg3 = True
                # ② 紧邻标签块（域名/层标题/图例）：y 重叠 ≥0.45 且 x 间隙 ≤0.09，短行无句末标点
                for _ob in blocks:
                    if _ob is _b or _ob.get("fig") or str(_ob.get("role") or "") in ("caption", "table", "figure", "figure_text", "title", "heading", "reference"):
                        continue
                    _ot = str(_ob.get("text") or "").strip()
                    if not _labelish(_ot):
                        continue
                    _orr = _ob.get("rect") or {}
                    try:
                        _ox0, _oy0, _ox1, _oy1 = (float(_orr["x0"]), float(_orr["y0"]),
                                                    float(_orr["x1"]), float(_orr["y1"]))
                    except Exception:
                        continue
                    _oy = max(0.0, min(_oy1, _by1) - max(_oy0, _by0))
                    _oh = max(1e-9, min(_oy1 - _oy0, _by1 - _by0))
                    _hgap = max(0.0, max(_ox0 - _bx1, _bx0 - _ox1))
                    if _oy / _oh >= 0.45 and _hgap <= 0.09:
                        _nx0, _ny0 = min(_bx0, _ox0), min(_by0, _oy0)
                        _nx1, _ny1 = max(_bx1, _ox1), max(_by1, _oy1)
                        if (_nx1 - _nx0) * (_ny1 - _ny0) <= 0.65:
                            _bx0, _by0, _bx1, _by1 = _nx0, _ny0, _nx1, _ny1
                            _chg3 = True
                # ③ 下沿到题注上沿（≤0.10），覆盖色标/(e) 子图签；上沿同理
                for _cr in _caps3:
                    _cxo = max(0.0, min(_cr[2], _bx1) - max(_cr[0], _bx0))
                    if _cxo <= 0:
                        continue
                    if 0 < _cr[1] - _by1 <= 0.10 and _cr[1] - 0.004 > _by1:
                        _by1 = min(0.97, _cr[1] - 0.004); _chg3 = True
                    if 0 < _by0 - _cr[3] <= 0.08 and _cr[3] + 0.004 < _by0:
                        _by0 = max(0.0, _cr[3] + 0.004); _chg3 = True
                if _chg3:
                    _f.update({"x0": round(_bx0, 4), "y0": round(_by0, 4),
                               "x1": round(_bx1, 4), "y1": round(_by1, 4), "geom_union": True})
            # ④ 吸收：≥60% 在卡内，或（标签块且 y 重叠≥0.45、x 间隙≤0.06）→ figure_text + 隐藏
            _cards3 = []
            for _b in blocks:
                _f = _b.get("fig") or {}
                if _f.get("idx") is None:
                    continue
                try:
                    _cards3.append((float(_f["x0"]), float(_f["y0"]), float(_f["x1"]), float(_f["y1"])))
                except Exception:
                    continue
            for _b in blocks:
                if _b.get("fig") or str(_b.get("role") or "") in ("caption", "table", "figure", "figure_text", "title", "heading", "reference"):
                    continue
                if _b.get("junk"):
                    continue
                _t = str(_b.get("text") or "").strip()
                _r = _b.get("rect") or {}
                try:
                    _x0, _y0, _x1, _y1 = (float(_r["x0"]), float(_r["y0"]),
                                           float(_r["x1"]), float(_r["y1"]))
                except Exception:
                    continue
                _area = max(1e-9, (_x1 - _x0) * (_y1 - _y0))
                _hit = False
                for _c in _cards3:
                    _ix = max(0.0, min(_x1, _c[2]) - max(_x0, _c[0]))
                    _iy = max(0.0, min(_y1, _c[3]) - max(_y0, _c[1]))
                    if (_ix * _iy) / _area >= 0.6:
                        _hit = True; break
                    _oy = max(0.0, min(_y1, _c[3]) - max(_y0, _c[1]))
                    _oh = max(1e-9, min(_y1 - _y0, _c[3] - _c[1]))
                    _hgap = max(0.0, max(_x0 - _c[2], _c[0] - _x1))
                    if _labelish(_t) and _oy / _oh >= 0.45 and _hgap <= 0.06:
                        _hit = True; break
                    # 图内标签被误判 affiliation/contact（DS p12 的 MLP(B)▲…/DISPATCH… 图例）：
                    # 整块落在图卡内即由卡/hover 承载，不再单独成“正文/机构”卡。
                    if str(_b.get("role") or "") in ("affiliation", "contact") and (
                            _ix * _iy / _area >= 0.6 or (_oy / _oh >= 0.25 and _ix >= 0.6 * max(1e-9, _x1 - _x0))):
                        _hit = True; break
                if _hit:
                    _b["_hidden_inside_figure"] = True
                    _b["role"] = "figure_text"
                    _b["junk"] = False
                    _b["_fig_absorbed"] = True
            if any((b.get("fig") or {}).get("geom_union") or b.get("_fig_absorbed") for b in blocks):
                try:
                    _fbu3.refresh_changed_card_crops(settings, doc_id, page, blocks)
                except Exception:
                    pass
        except Exception:
            pass
        # v1.53.3：图卡压住 body 的一部分（标签+正文混块，Att p4 Figure 2）→ 按行拆：
        # 行中心 ≥60% 在图卡内的行 → figure_text（隐藏/hover）；行外正文保留 body（不改字）。
        try:
            _cards4 = []
            for _b in blocks:
                _f = _b.get("fig") or {}
                if _f.get("idx") is None:
                    continue
                try:
                    _cards4.append((float(_f["x0"]), float(_f["y0"]), float(_f["x1"]), float(_f["y1"])))
                except Exception:
                    continue
            if _cards4 and lines:
                _by_n = {}
                for _i, _l in enumerate(lines):
                    try:
                        _by_n[int(_l.get("n", _i))] = _l
                    except Exception:
                        _by_n[_i] = _l

                def _cov(_r, _c):
                    _ix = max(0.0, min(_r[2], _c[2]) - max(_r[0], _c[0]))
                    _iy = max(0.0, min(_r[3], _c[3]) - max(_r[1], _c[1]))
                    _a = max(1e-9, (_r[2] - _r[0]) * (_r[3] - _r[1]))
                    return (_ix * _iy) / _a

                for _b in list(blocks):
                    if str(_b.get("role") or "") != "body" or _b.get("fig") or _b.get("_hidden_inside_figure"):
                        continue
                    _ids = [int(x) for x in (_b.get("line_ids") or []) if str(x).isdigit()]
                    _rows = [_by_n[i] for i in _ids if i in _by_n]
                    if len(_rows) < 3:
                        continue
                    _flags = []
                    for _l in _rows:
                        _lr = (float(_l.get("x0") or 0), float(_l.get("y0") or 0),
                               float(_l.get("x1") or 0), float(_l.get("y1") or 0))
                        _flags.append(any(_cov(_lr, _c) >= 0.6 for _c in _cards4))
                    if not any(_flags) or all(_flags):
                        continue
                    _inside = [_l for _l, _fl in zip(_rows, _flags) if _fl]
                    _outside = [_l for _l, _fl in zip(_rows, _flags) if not _fl]
                    _itxt = " ".join(str(_l.get("t") or "").strip() for _l in _inside).strip()
                    _otxt = " ".join(str(_l.get("t") or "").strip() for _l in _outside).strip()
                    if not _itxt or not _otxt:
                        continue
                    _norm = lambda x: re.sub(r"\s+", "", str(x or ""))  # noqa: E731
                    if _norm(str(_b.get("text") or "")) != _norm(_itxt + _otxt):
                        continue
                    _b["text"] = _otxt
                    _b["line_ids"] = [int(_l.get("n")) for _l in _outside if _l.get("n") is not None]
                    _b["rect"] = {"x0": min(float(_l.get("x0") or 0) for _l in _outside),
                                  "y0": min(float(_l.get("y0") or 0) for _l in _outside),
                                  "x1": max(float(_l.get("x1") or 0) for _l in _outside),
                                  "y1": max(float(_l.get("y1") or 0) for _l in _outside)}
                    _b["sentences"] = []
                    _ft = {"role": "figure_text", "text": _itxt,
                           "line_ids": [int(_l.get("n")) for _l in _inside if _l.get("n") is not None],
                           "sentences": [], "block_id": f"{_b.get('block_id') or 'b'}-ft",
                           "size": _b.get("size"), "page": _b.get("page"), "p": _b.get("p"),
                           "rect": {"x0": min(float(_l.get("x0") or 0) for _l in _inside),
                                    "y0": min(float(_l.get("y0") or 0) for _l in _inside),
                                    "x1": max(float(_l.get("x1") or 0) for _l in _inside),
                                    "y1": max(float(_l.get("y1") or 0) for _l in _inside)},
                           "junk": False, "_hidden_inside_figure": True, "_from_figure_split": True}
                    blocks.insert(blocks.index(_b) + 1, _ft)
        except Exception:
            pass
        # 第四十五轮 A-2/A-1：正文续写救援 + 题注几何闸（放在所有角色/绑定 pass 之后、缓存前）
        try:
            # v1.53.0：**图卡内部的短 PDF 文本层（标题/标签）不再单独成卡**。
            # 现场：Attention p13–15 的 `Input-Input Layer5` 是图内标题（PDF 文本层），
            # 图卡已经有了图与热区，再出一张“标题卡”既重复又像隐藏文本泄漏（视觉 P1）。
            # 判据：非题注、非卡、短文本（≤80 字）、矩形 ≥60% 落在某张图卡内 ⇒ 隐藏（由卡承载）。
            _cards = []
            for _b in blocks:
                _f = _b.get("fig") or {}
                if _f.get("idx") is None:
                    continue
                try:
                    _cards.append((float(_f["x0"]), float(_f["y0"]), float(_f["x1"]), float(_f["y1"])))
                except Exception:
                    continue
            if _cards:
                for _b in blocks:
                    if _b.get("fig") or str(_b.get("role") or "") in ("caption", "table", "figure", "figure_text"):
                        continue
                    _t = str(_b.get("text") or "").strip()
                    if not _t or len(_t) > 80:
                        continue
                    _r = _b.get("rect") or {}
                    try:
                        _x0, _y0, _x1, _y1 = (float(_r["x0"]), float(_r["y0"]),
                                               float(_r["x1"]), float(_r["y1"]))
                    except Exception:
                        continue
                    _area = max(1e-9, (_x1 - _x0) * (_y1 - _y0))
                    _cx, _cy = (_x0 + _x1) / 2, (_y0 + _y1) / 2
                    _is_title = str(_b.get("role") or "") in ("title", "heading")
                    for _c in _cards:
                        _ix = max(0.0, min(_x1, _c[2]) - max(_x0, _c[0]))
                        _iy = max(0.0, min(_y1, _c[3]) - max(_y0, _c[1]))
                        _center_in = (_c[0] - 0.01 <= _cx <= _c[2] + 0.01
                                      and _c[1] - 0.01 <= _cy <= _c[3] + 0.01)
                        if (_ix * _iy / _area >= 0.6) or (_is_title and _center_in):
                            # v1.53.3：图内隐藏块改 role=figure_text（阅读器仍隐藏；翻译跳过；
                            # 侧车重生成后由 hover 承载），不再让它们以 body 进入翻译/覆盖率。
                            _b["_hidden_inside_figure"] = True
                            if str(_b.get("role") or "") not in ("caption", "figure", "table"):
                                _b["role"] = "figure_text"
                            break
        except Exception:
            pass
        try:
            # v1.53.0：**非首页 + ≥2 张表**时，`affiliation/contact` 角色几乎都是表格行/模型名
            # 被误判（Qwen p18/p19、DeepSeek p25 的 4–13 张 affiliation 卡）→ 隐藏，由表卡承载；
            # 首页作者带不受影响（page==1 不触发）。
            if page > 1:
                _n_tab = sum(1 for b in blocks if str(b.get("role") or "") == "table")
                if _n_tab >= 2:
                    for b in blocks:
                        if str(b.get("role") or "") in ("affiliation", "contact") and not b.get("fig"):
                            b["role"] = "junk"; b["junk"] = True; b["_hidden_table_affil"] = True
        except Exception:
            pass
        _tbl_extra_lines: list = []
        try:
            # v1.53.1：表格整表重建 + 表内 cell 隔离（P0-01/03/04）。
            # 必须在 TOC 合并/公式收尾之前：行几何（lines）→ 一张整表卡；表内 body/formula/junk
            # 不再进入后续任何管线；结构校验失败 → 整表 raw 降级（不输出残表）。
            if _env_on("ZJNOTE_TABLEPIPE", "1"):
                from labs_reading import tablepipe as _tablepipe
                _extra_lines = []
                # v1.53.2（P0-14/15）：表格页用 fitz 单页词框做**文本真值兜底**（pdfplumber 行可能漏行/
                # 漏 cell/表头）；只在含 Table 题注/表块的页上取，不 bump LAYOUT_VERSION、不改常规行。
                try:
                    # 含表块/表题注的页取 fitz 文本兜底。注意：`role=table` 但无 tbl 的块
                    # 也可能是 PDF 真表（DS p31 表6、DS p25 等）；不能只看 tbl。
                    _has_tab = any(
                        str(b.get("role") or "") == "table"
                        or re.match(r"^\s*(?:table|Table|TABLE|表)\s*[0-9IVX]+", str(b.get("text") or ""))
                        for b in blocks)
                    if (_has_tab and _env_on("ZJNOTE_TABLE_PDF_FALLBACK", "1")):
                        from labs_core import files as _files_pf
                        from labs_reading import pdfsrc as _pdfsrc_pf
                        _dom_pf, _pid_pf = doc_id.split("/", 1)
                        _pdf_pf = _files_pf.pdf_path(settings, _dom_pf, _pid_pf)
                        if _pdf_pf is not None and _pdfsrc_pf.fitz_available():
                            _extra_lines = _pdfsrc_pf.fitz_page_lines(str(_pdf_pf), page) or []
                            _tbl_extra_lines = _extra_lines
                except Exception as _exc_pf:                     # noqa: BLE001
                    try:
                        from labs_reading import figtruth as _ft_pf
                        _ft_pf.report_failure("layout/table_pdf_fallback", _exc_pf)
                    except Exception:
                        pass
                blocks, _tpinfo = _tablepipe.rebuild_tables(blocks, lines, extra_lines=_extra_lines)
                # v1.54.0（A3 · P1）：① "页眉行+题注"粘块拆成 junk 页眉 + 独立 caption；
                # ② 表头单独成块、数据行碎成 heading/body 的表格（acc-lib 仅 1 页命中）→
                #    用 fitz 行重建整表原样 raw 卡，并隐藏表带碎行（保守 post-pass，不改重建主逻辑）。
                try:
                    split_caption_after_running_header(blocks, lines)
                except Exception:
                    pass
                try:
                    _tablepipe.consolidate_fragmented_table_bands(
                        blocks, lines, extra_lines=_tbl_extra_lines)
                except Exception as _exc_tb2:                   # noqa: BLE001 - 显式上报
                    try:
                        from labs_reading import figtruth as _ft_tb2
                        _ft_tb2.report_failure("layout/table_band_consolidate", _exc_tb2)
                    except Exception:
                        pass
        except Exception as _exc_tp:                             # noqa: BLE001 - 显式上报（G-NOSILENT）
            try:
                from labs_reading import figtruth as _ft_tp
                _ft_tp.report_failure("layout/tablepipe", _exc_tp)
            except Exception:
                pass
        try:
            merge_toc_groups(blocks)
        except Exception:
            pass
        try:
            decouple_card_from_body(blocks)
            split_figure_text_blocks(blocks, lines)
            mark_formula_blocks(blocks)
            group_formula_fragments(blocks, lines)
            rescue_prose_continuation(blocks)
            mark_formula_skip_neighbors(blocks)
            # v1.54.0（A2）：**只在污染重抽页**执行的两项"还回/补卡"整理，保证干净页零影响
            if _line_sanitized:
                rescue_absorbed_prose(blocks)
            try:
                repair_caption_placeholders(blocks, settings=settings, doc_id=doc_id, page=page)
            except Exception:
                pass
            formula_cards_to_images(blocks, settings, doc_id, page, lines)
            trim_table_caption_headers(blocks)
            trim_fig_against_body(blocks)
            cut_caption_from_fig(blocks)
            # v1.54.0（A2 · P0）：被图卡切在外面的公式碎片（如 (6) 行）补原图卡，保证公式不丢
            # （必须放在 cut_caption_from_fig 之后：否则图卡先盖住 (6)、再被题注切掉 → 公式悬空）
            if _line_sanitized:
                cover_orphan_math_blocks(blocks, settings=settings, doc_id=doc_id,
                                         page=page, lines=lines)
            # v1.54.0（A2 · P0）：高风险页残留碎片 → 原页区域裁图卡兜底（可回源、不输出乱序词块）
            fragment_region_fallback(blocks, settings=settings, doc_id=doc_id, page=page)
            try:
                from labs_reading import figbind as _fb_cut
                _fb_cut.refresh_changed_card_crops(settings, doc_id, page, blocks)
            except Exception:
                pass
            drop_control_garbage(blocks)
            gate_caption_by_geometry(blocks)
        except Exception:
            pass
        _payload = {"doc_id": doc_id, "page": page, "pages": int(total or 0),
                    "width": row["width"] or 0, "height": row["height"] or 0,
                    "columns": cols, "lv": row["lv"] or 0, "cont_in": cont_in,
                    "blocks": blocks}
        _store_blocks(conn, doc_id, page, _sig, total, cont_in, blocks)
        return _payload
    finally:
        if own:
            conn.close()


_CHROME_RE = re.compile(
    r"^(arxiv:\s*\d{4}\.\d{4,5}(v\d+)?|\d{1,4}|page\s*\d+(\s*of\s*\d+)?|"
    r"\d{1,2}\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*\d{4})$", re.I)

FLOW_ROLES = ("body", "heading", "caption")
_TERM = (".", "。", "!", "！", "?", "？")


def flow_blocks(blocks: list[dict]) -> list[dict]:
    """阅读流里的块（正文/小标题/题注）；table/junk/contact 不参与续接判定。"""
    return [b for b in blocks
            if b.get("role") in FLOW_ROLES and (b.get("text") or "").strip()]


def tail_head_continue(prev_blocks: list[dict], blocks: list[dict]) -> bool:
    """上一页末块与下一页首块是否同一段（跨页续接）。

    实测（2610.02240）：15 页里 8 个页界处的末块没有句末标点，7 个下一页首词是小写
    （`…there is no` / `operand asymmetry anywhere…`）——它们是**同一段被页界切开**，
    阅读器若不识别就会显示两张半句卡，两半都不以句末结尾。
    """
    def bodies(bs):
        return [b for b in bs if b.get("role") == "body" and (b.get("text") or "").strip()]
    # 只看**正文块**：双栏论文下一页首块常是浮动表格/题注，真正的续句在其后。
    p, n = bodies(prev_blocks), bodies(blocks)
    if not p or not n:
        return False
    tail = (p[-1].get("text") or "").strip()
    head = (n[0].get("text") or "").strip()
    if not tail or tail.endswith(_TERM + (":", "：")):
        return False
    if tail.endswith("-"):
        return True
    h = (head or "").lstrip("—–-•·\"'“‘（(\u3000 ").lstrip()
    return bool(h) and (h[0].islower() or h[0].isdigit())


def _caps_ratio(text: str) -> float:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if c.isupper()) / len(letters)


def looks_captionish(text: str, size: float = 0.0, med: float = 0.0) -> bool:
    """题注被页界/分栏切掉 "TABLE X" 前缀后的残片（全大写、短、无句读）。

    `ISO -BUDGET RESULTS ON MNIST`、`VII EVALUATIONS, ALL METHODS)`、
    `III ACROSS LANGUAGE BINDINGS` 都是题注后半截（前半截 "TABLE VII" 落在上一栏/上一页）。
    **字号**是最硬的判据：IEEE 题注小一号（6.4pt vs 正文 10pt），而小节标题更大；
    纯单词的全大写小节名（`CONCLUSION`/`REFERENCES`）与带点编号的 `IV. CONCLUSION` 都不算。
    """
    t = (text or "").strip()
    if not t or len(t) > 100 or _caps_ratio(t) < 0.85:
        return False
    if t.endswith((".", "。", "!", "！", "?", "？")):
        return False
    # v1.15.0（R13-①）：**带编号的小节标题永远不是题注**，必须在字号判据**之前**判。
    # 实测 2609.36111 p1：`I. INTRODUCTION` 只有 10pt、本页最大字号 17.4pt（标题字），
    # 于是被"小一号的全大写 = 题注"命中 → caption → 又被"题注残片"规则清成 junk，
    # 读者视角就是"引言标题整块消失"。
    if re.match(r"^(?:[A-Z]\.|\d+(?:\.\d+)*\.?|[IVX]+\.)\s", t):
        return False
    if size and med and size <= med * 0.92:      # 小一号的全大写 = 图表题注
        return True
    return bool(re.search(r"\d", t)) or len(t.split()) >= 5


def _looks_author_row(b: dict, text: str) -> bool:
    """页首作者行（"Tong Quan, Yuanlong Wan, … Member, IEEE"）：不是表格行。

    v1.27.0：通栏作者行整行合到一起后，姓名之间的空隙（12–70pt）被 `is_table_like` 当成
    "列缝"，两个姓名行凑够 2 个列缝就判成 table（不译、等宽）——读者在首页作者区看到一张
    等宽表。判据与 `refine_roles` 里的作者行判据一致（页首 + 人名密度高 + 逗号多）。
    """
    if float((b.get("rect") or {}).get("y0") or 1) > 0.30:
        return False
    if not text or text.count(",") < 3:
        return False
    if re.search(r"(?:Member|Fellow|Student Member),\s*IEEE", text):
        return True
    # "First Last" 形态的姓名 ≥3 个（"Tong Quan, Yuanlong Wan, …"）
    return len(re.findall(r"[A-Z][a-z]+(?:\s+[A-Z]\.)?\s+[A-Z][a-z]+", text)) >= 3


_ABS_RE = re.compile(r"^(?:abstract|摘要)\s*[:：]?$", re.I)
_REFS_HEAD_RE = re.compile(r"^\s*(?:\d+\.?\s*)?(?:references|bibliography|参考文献)\s*$", re.I)
_NAME_TOK = re.compile(r"^[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?$")


def fix_roles_v137(blocks: list[dict]) -> list[dict]:
    """三条**位置/形态**规则（v1.37.0 / 第三十六轮 · R3）。全部只改 `role` 与块的切分，
    不改变任何块的几何与文本内容（除 R3a 的拆分，拆分只是把同一批行分到两个块）。

    R3a `Abstract` 必须独立成块：实测《AgentSSL》p1 的 `b1 affiliation` 文本是
        `Ethan Lin 1 ∗ / Akanksha Sarkar 1 ∗ / Abstract / 1 Cornell Uni…`
        —— 摘要标题被并进作者块，阅读器里就看不到"Abstract"这个标题。
    R3b `reference` 只在 References 标题**之后**成立（按 y 坐标判，不按顺序）：实测《Parrot》p1
        的 Introduction 首段被判成 `reference`（不译）。
    R3c 姓名行不得判 `table`：实测 AgentSSL p1 的 `b2 table` 内容是
        `Ziang Liu 1 Kristin Branson 2 Jennifer J. Sun 1`（无逗号，旧判据 `text.count(",")>=3` 漏掉）。
    """
    out: list[dict] = []
    # ---- R3a：把 "Abstract" 行从块里切出来，单独成 heading ----
    for b in blocks:
        ls = b.get("_lines") or []
        idx = next((i for i, l in enumerate(ls)
                    if _ABS_RE.match(str(l.get("t") or "").strip())), None)
        _parts_txt = str(b.get("text") or "").split("\n")
        _has_abs_line = any(_ABS_RE.match(x.strip()) for x in _parts_txt)
        if idx is None and _has_abs_line:
            # 兜底：头区块（`head_merged`）的 `_lines` 可能只有一条（作者行被合并为单行），
            # 但文本里带着 "Abstract"。这时按**文本行**切：把 "Abstract" 前后的文本各成一块。
            parts = _parts_txt
            if len(parts) >= 2:
                head_txt, tail_txt = "", ""
                seen = False
                for x in parts:
                    if _ABS_RE.match(x.strip()):
                        seen = True
                        continue
                    if not seen:
                        head_txt += ("\n" if head_txt else "") + x
                    else:
                        tail_txt += ("\n" if tail_txt else "") + x
                r0 = b.get("rect") or {}
                # 作者区必须仍是**一个**通栏块（W2b）：把 Abstract 前后两段**合回一块**，
                # 只把 "Abstract" 单独抽成 heading。旧写法拆成 3 块 → 实测
                # `net.dc-network/2609.15889 p1` 的作者行变成 b1/b3/b4 三块，para 门红。
                _au = "\n".join(x for x in (head_txt, tail_txt) if x).strip()
                if _au:
                    nb = dict(b)
                    nb["text"] = _au
                    nb["role"] = "affiliation"
                    nb["head_row"] = True
                    nb.pop("_lines", None)
                    out.append(nb)
                hb = dict(b)
                hb["text"] = "Abstract"
                hb["role"] = "heading"
                hb["block_id"] = f"{b.get('block_id')}_lab"
                y0, y1 = float(r0.get("y0") or 0), float(r0.get("y1") or 0)
                hb["rect"] = {"x0": r0.get("x0", 0), "x1": r0.get("x1", 1),
                              "y0": y0, "y1": min(y1, y0 + 0.03)}
                hb.pop("_lines", None)
                hb.pop("head_row", None)
                out.append(hb)
                continue
        if idx is None or len(ls) < 2:
            out.append(b)
            continue
        parts = [ls[:idx], [ls[idx]], ls[idx + 1:]]
        for k, part in enumerate(p for p in parts if p):
            nb = dict(b) if k else b
            for junk_key in ("unit", "fig", "tbl", "merged_from", "caption_auto", "cont_in"):
                nb.pop(junk_key, None)
            nb["_lines"] = sorted(part, key=lambda l: (round(float(l.get("y0", 0)), 4),
                                                       float(l.get("x0", 0))))
            _rebuild_block_from_lines(nb)
            # 判定"这一块就是 Abstract 标题"必须看**它自己的文本**，不能靠下标 `k`：
            # 上面的 parts 是过滤后的列表，`rest` 为空时下标会错位，
            # 结果把 "Abstract" 留成 affiliation（实测 `2410.12247 p1` 因此被 W32 判成
            # "摘要被切成 8 字窄块"）。
            if _ABS_RE.match((nb.get("text") or "").strip()):
                nb["role"] = "heading"
            if (nb.get("text") or "").strip():
                out.append(nb)
    blocks = out

    # ---- R3b：References 标题之前的 reference → body（用 y 坐标判） ----
    refs_y = None
    for b in blocks:
        if _REFS_HEAD_RE.match(str(b.get("text") or "").strip()):
            refs_y = float((b.get("rect") or {}).get("y0") or 0.0)
            break
    _PROSE_WORDS = (" we ", " the ", " this ", " which ", " are ", " is ", " that ", " our ")
    # 书目**正式形态**（v1.37.0 R3b-2）：只看排版事实，不看"提到过的名词"。
    # 条目开头：可带 `[12]` / `12.` 编号，随后是**作者或机构名**（大写字母或纯数字年份），
    # 且第二个词不得是 and/the/for/of 这类虚词（正文碎片常长这样）。
    _BIB_START_RE = re.compile(r"^(?:\[\d{1,3}\]\s*|\d{1,3}\.\s*)?[A-Z][\w.'\u2019-]{1,30}[,\s]+"
                               r"(?!(?:and|the|for|of|in|is|are|we|this|that|which|with)\b)")
    _BIB_VENUE_RE = re.compile(
        r"(?:pp?\.\s*\d|vol\.\s*\d|no\.\s*\d|\bdoi\b|\barxiv\b|\bisbn\b|"
        r"\bin proceedings\b|\bproceedings of\b|\bproc\.\s|"
        r"\b(?:springer|wiley|elsevier|mit press|usenix|acm press|ieee press)\b|"
        r"https?://|\burl\s)", re.I)

    def _bib_like(text: str) -> bool:
        """书目条目形态（v1.37.0：**必须同时排除散文**）。

        旧判据"含年份 + ≥2 个逗号"太松：实测《Parrot》p1 的 Introduction 首段
        `The rapid development of Large Language Models (LLMs), such as GPT-4 (Radford et al., 2018; …`
        同时满足"有年份 + 多逗号"，于是被当成参考文献（不译）。
        现在的判据：
          · 必须含年份，且**出现在前 80 字符**内（书目条目年份通常紧跟在作者后）；
          · 长度 ≤260 字符；
          · 必须含**出版特征**（pp./vol./doi/arXiv/Press/Proceedings/Journal 等），
            "仅逗号多"不再算证据；
          · 命题性散文词（we/the/this/which/are/is/that/our）出现 ≥2 次 → 是正文。
        """
        t = (text or "").strip()
        if not t or len(t) > 900:
            return False
        # 参考文献续页**没有 "References" 标题**，条目常常是多行合并（>260 字符）。
        # 因此不能拿"长度"和"年份必须在前 80 字符"当硬门 —— 那样会把真条目降级成 body
        # （后果很直接：参考文献被当正文翻译，W50 也找不到样本页）。
        if not re.search(r"\b(?:19|20)\d{2}\b", t):
            return False
        # v1.37.0（R3b-2，2026-11-17）：**只有"正式出版形态"才算书目证据**。
        # 旧判据把 `ACM|IEEE|Proceedings|Conference|Journal|Nature|Science` 这些**裸词**当证据，
        # 于是正文段落里只要提到 "IEEE" / "Conference" 就被判成参考文献（→ 不翻译）。
        # 实测（200 页抽样，页内无 References 标题的那批）：18 个正文段落中招，例如
        # `... (DPO) (Rafailov et al., 2023) as post-`、`The MATH and AIME) (Cobbe et al., 2021a; ...`。
        # 现在要求**卷期页/DOI/出版社形态**这类"排版事实"，而不是出现过的名词。
        if _BIB_VENUE_RE.search(t):
            return True
        # 无正式形态：先按散文否决，再要求"短、无句末标点"（条目不会以句号收尾）。
        if sum(1 for w in _PROSE_WORDS if w in f" {t.lower()} ") >= 2:
            return False
        if len(t) > 200:
            return False
        # 最后一道：**条目必须以"作者/机构"开头**。实测残留的正文碎片都以小写字母开头
        # （`timization (DPO) (Rafailov et al., 2023) as post-`、`languages (Multi-IF) ...`），
        # 或第二个词是虚词（`MATH and AIME) ...`）—— 那是被行尾切断的段落，不是书目。
        # ⚠ 这里**不能**再用"结尾没有句号"当判据：真条目 `[12] Smith J. 2019. A study of things.`
        # 就是以句号收尾的（实测会把它降成正文 → 参考文献被翻译）。散文由上面的
        # 虚词否决 + 开头形态两条守住就够了。
        return bool(_BIB_START_RE.match(t))

    if refs_y is not None:
        for b in blocks:
            if b.get("role") != "reference":
                continue
            if float((b.get("rect") or {}).get("y0") or 0.0) < refs_y - 0.01:
                b["role"] = "body"
    else:
        # 当页没有 References 标题（参考文献可能从下一页开始）：只保留**书目形态**的块。
        # 实测《Parrot》p1 的 Introduction 首段被判成 reference（不译）——它既无年份也无书目特征，
        # 这条兜底把它改回 body。
        for b in blocks:
            if b.get("role") == "reference" and not _bib_like(str(b.get("text") or "")):
                b["role"] = "body"

    # ---- R3d：页脚会议行（"Proceedings of the 42nd …"）不是参考文献 ----
    # 实测《Parrot》p1：页脚 "Proceedings of the 42nd International Conference on Machine
    # Learning" 被判成 `reference`（于是被当文献条目留着）；它是**页面装饰**。
    for b in blocks:
        if b.get("role") not in ("reference", "body"):
            continue
        y0 = float((b.get("rect") or {}).get("y0") or 0.0)
        t = str(b.get("text") or "")
        # 判据放宽到"页脚带 + 明确的会议/版权句式"：实测既出现过
        # `Proceedings of the 42nd International Conference…`（Parrot p1，y≈0.87），
        # 也出现过 `40th Conference on Neural Information Processing Systems (NeurIPS 2026)`（AgentSSL p1，y≈0.92）。
        if y0 >= 0.80 and len(t) <= 200 and re.match(
                r"^\s*(?:proceedings of|published in|accepted (?:at|by)|©|copyright|"
                r"\d{1,3}(?:st|nd|rd|th)\s+(?:conference|annual|international|ieee|acm))",
                t, re.I):
            b["role"] = "junk"
            b["junk"] = True

    # ---- R3c：无逗号的姓名行不得判 table ----
    for b in blocks:
        if b.get("role") != "table":
            continue
        text = str(b.get("text") or "")
        y0 = float((b.get("rect") or {}).get("y0") or 1.0)
        # ⚠ 只处理**页首作者带**（y0 ≤ 0.30）的块，并且必须不是真表格：
        # 表头行也满足"≥3 个首字母大写词、无长数字"，旧判据会把表头判成 affiliation
        # → 整张表结构消失（实测 `2609.30914 p7` 从 4 张表退化到 3 张、最后一张只剩 1 行，
        # ui 门 W12 直接红）。
        if y0 > 0.30 or re.search(r"\d{2,}", text):
            continue
        try:
            if b.get("tbl") or is_table_like(b.get("_lines") or []):
                continue
        except Exception:
            pass
        toks = [t.strip(",.∗*†‡0123456789") for t in text.split()]
        names = [t for t in toks if _NAME_TOK.match(t)]
        if len(names) >= 3 and len(names) >= 0.5 * max(1, len(toks)):
            b["role"] = "affiliation"
    return blocks


def refine_roles(blocks: list[dict]) -> None:
    """合并之后**重判角色**（就地改 role）。

    真病因：合并只认"开口 + 同栏"，会把两行表格碎片并成一个长块，而角色在前一步就定了，
    于是 `Python pybind11 [9] …` 这样的表格行以 body 身份留在正文里（实测 p5 b1）。
    这里用合并后的行集合重新判一遍：表格 → 代码 → 题注，顺序固定，不可逆降级。
    """
    sizes = [float(b.get("size") or 0) for b in blocks
             if b.get("role") in ("body", "heading") and b.get("size")]
    ref = max(sizes) if sizes else 0.0
    # 正文字号的**中位数**（v1.27.0）：机构/作者行判据用得上——大字号块是标题，不是作者行。
    # 实测 2609.36763 p1：通栏标题（23.9pt、全大写词多）被 `_name_token_ratio>=0.55` 判成
    # affiliation，阅读器里就变成一张"机构行（不译）"卡片，标题整行没有中文。
    body_sz = 0.0
    if sizes:
        _s = sorted(sizes)
        body_sz = _s[len(_s) // 2]
    # 各栏左边界（判断"缩进短行群"用；图框/框图里的标签总是缩进且等宽短行）
    left_edge: dict = {}
    for b in blocks:
        c = b.get("col", -1)
        x0 = (b.get("rect") or {}).get("x0", 1.0)
        left_edge[c] = min(left_edge.get(c, 1.0), x0)
    for b in blocks:
        role = b.get("role")
        if role not in ("body", "heading", "caption", "reference", "junk"):
            continue
        lines = b.get("_lines") or []
        text = b.get("text") or ""
        if lines and role in ("body", "heading") and not _CAPTION_HEAD_RE.match(text) and (
                _looks_figure_interior(lines)
                or _looks_indented_labels(lines, (b.get("rect") or {}).get("x0", 0.0),
                                          left_edge.get(b.get("col", -1), 0.0))):
            b["role"] = "junk"          # 图内标签群（有图题或明显缩进都算）
        elif lines and is_code_lines(lines) and role in ("body", "heading", "junk"):
            b["role"] = "code"
        elif (lines and is_table_like(lines)
              and not (_AFFIL_RE.search(text) or _PLACE_RE.search(text) or _looks_author_row(b, text))):
            # v1.13.0：机构/地址行（"1 CNIT,Pisa,Italy ..."）会被 is_table_like 当成表格行，
            # 变成 table 后**不翻译**，G8「机构行翻译率 ≥95%」直接掉到 0%。机构行必须译。
            b["role"] = "table"
        elif lines and is_code_like(text):
            b["role"] = "code"
        elif (role in ("body", "heading")
              and not _is_section_label(text)
              # **编号小节标题不是作者网格续行**：`6.3. Load Balance & Pipeline Utilization`
              # 这类被页首带重排挪到页首后，会被"姓名 token 比例"规则吞成 affiliation
              # （实测 `2609.30998 p13` b4：小节标题变成机构行 ⇒ 卡片题注不显示、UI 门 W65/W66 红）。
              and not re.match(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+\S", text)
              and float((b.get("rect") or {}).get("y0") or 1) <= 0.35
              and len(text) <= 400
              and _name_token_ratio(text) >= 0.55
              and float(b.get("size") or 0) <= 1.5 * body_sz):
            # ⚠ 节标签豁免（v1.37.0）：`Abstract` 这种单词标签的"姓名 token 比例"是 1.0，
            # 会被这条"作者网格续行"规则吞成 affiliation（实测 `2410.12247 p1` →
            # 摘要标题消失，W32 把它当 8 字窄摘要）。
            b["role"] = "affiliation"     # 作者网格的续行（纯人名/机构串）
        elif (role in ("body", "heading")
              and float((b.get("rect") or {}).get("y0") or 1) <= 0.30
              and float(b.get("size") or 0) <= 1.5 * body_sz
              and len(text) <= 70
              and re.search(r"(?:Group|Universit|Institut|Lab\b|College|School|Academy|"
                            r"Department|Center|Centre|Corporation|Inc\b|Ltd\b)", text)
              and not re.search(r"[.!?。]$", text)):
            b["role"] = "affiliation"     # 作者带里的机构碎片（"Alibaba Group Shanghai Jiao" 之类）
        elif (role == "heading" and float((b.get("rect") or {}).get("y0") or 1) <= 0.30
              and float(b.get("size") or 0) <= 1.5 * body_sz
              and not re.match(r"^(?:[A-Z]\.|\d+(?:\.\d+)*\.?|[IVX]+\.)\s", text)
              and len(text) < 90 and text.count(" ") <= 5
              and re.search(r"[A-Z][a-z]+\s+[A-Z][a-z]+", text)
              and not re.search(r"\b(?:Introduction|Related|Method|Result|Discussion|"
                                r"Conclusion|Abstract|References|Acknowled)\w*", text, re.I)):
            b["role"] = "affiliation"     # 首页作者带里的"人名行"不是标题
        elif role in ("body", "heading") and looks_captionish(
                text, float(b.get("size") or 0), ref):
            b["role"] = "caption"

def mark_caption_runs(blocks: list[dict], prev_tail: dict | None = None) -> None:
    """把题注残片认成题注（就地改 role）。

    实测（2609.30914）：p7 `VII EVALUATIONS, ALL METHODS)`、p10 `ISO-BUDGET LOTKA–VOLTERRA C`
    与 `(2,000 EVALUATIONS, 10 RESTARTS)` 都是题注后半截，前面的 "TABLE X" 落在上一栏/上一页，
    结果被当成三个"半句正文段"，既要翻译又要占卡片。
    `prev_tail` 保留参数位（跨页题注续接），当前判定已不依赖上下文。
    """
    # 用**本页正文字号上限**作参照：表格文字常比正文小（8pt vs 10pt），
    # 取中位数会被表格拉低，反而认不出 8pt 的题注（实测 p5 中位数=8.0 → 判定失效）。
    sizes = [float(b.get("size") or 0) for b in blocks
             if b.get("role") in ("body", "heading") and b.get("size")]
    med = max(sizes) if sizes else 0.0
    for b in blocks:
        if b.get("role") in ("heading", "body") and looks_captionish(
                b.get("text") or "", float(b.get("size") or 0), med):
            b["role"] = "caption"
    # 题注续行（无前缀、全大写、短）：并入前一个题注块，避免它被当正文译进段落
    for i, b in enumerate(blocks):
        if b.get("role") != "caption" or i == 0:
            continue
        prev = blocks[i - 1]
        t = (b.get("text") or "").strip()
        if prev.get("role") == "caption" and t and len(t) <= 140 \
                and _caps_ratio(t) >= 0.85 and len(t.split()) <= 16 \
                and len(prev.get("text") or "") < 260:
            prev["text"] = (prev["text"] + " " + t).strip()
            prev["line_to"] = b.get("line_to")
            prev["rect"] = {k: (min(prev["rect"][k], b["rect"][k]) if k in ("x0", "y0")
                                else max(prev["rect"][k], b["rect"][k]))
                            for k in ("x0", "y0", "x1", "y1")}
            b["role"] = "junk"
        # 题注残片（"ISO -BUDGET LOTKA–VOLTERRA C" / "TABLE ALIBRATION"）：
        # 全大写、无小写实词、短 → 是排版碎片，翻译它只会得到一个假的半句
        if b.get("role") == "caption":
            t = (b.get("text") or "").strip()
            if (len(t) <= 40 and not re.search(r"[a-z]", t)
                    and not re.match(r"^(?:[A-Z]\.|\d+(?:\.\d+)*\.?|[IVX]+\.)\s", t)):
                b["role"] = "junk"      # 带编号的是小节标题（`I. INTRODUCTION`），不是题注残片


def is_chrome_line(line: dict) -> bool:
    """页眉/页脚/arXiv 侧标/页码：不译、不占卡片（用户实测页首出现 `6202`、`S` 等碎块）。"""
    t = (line.get("t") or "").strip()
    if not t:
        return True
    if _CHROME_RE.match(t):
        return True
    # 极短且无实词的行（单字母上标、装饰符号）
    if len(t) <= 3 and not re.search(r"[A-Za-z]{2,}|[\u4e00-\u9fff]{2,}", t):
        return True
    # v1.15.0（R13-①）：**贴页顶的通栏页眉**（y<3%）。
    # DDR5 那篇的页眉是 `PREPRINT PATEL AND MAJUMDER: A` + `UTOMATED …`（跨栏缝写成两截），
    # 右半截 `UTOMATED` 还被 group_lines 粘进了作者行，渲染成
    # "…and Anirban Majumder (Member, IEEE) UTOMATED Google LLC…"。
    # 判据：贴页顶 + 全大写（≥90%）+ ≤10 个词 + 不是图/表题注（题注可能在页顶）。
    try:
        if float(line.get("y0", 1)) < 0.030 and not _CAPTION_HEAD_RE.match(t):
            letters = [ch for ch in t if ch.isalpha()]
            if letters and sum(1 for ch in letters if ch.isupper()) / len(letters) >= 0.9 \
                    and len(t.split()) <= 10:
                return True
    except Exception:
        pass
    return False


_SEC_RE = re.compile(r"^([A-Z]\.|\d+(\.\d+)*\s|[IVX]+\.)\s*\S")
_AFFIL_RE = re.compile(
    r"\b(university|institute|laborator\w*|department|school|college|academy|inc\.|ltd|gmbh|"
    r"corp\.|research|centre|center|india|china|japan|korea|germany|usa|singapore|"
    r"bengaluru|beijing|shanghai|tokyo)\b", re.I)
_CONTACT_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://|www\.", re.I)


_FORMULA_RE = re.compile(r"[=\u2208\u2264\u2265\u2211\u222b\u00d7\u00b7][^A-Za-z]{0,6}")


# 参考文献条目：必须同时有"出版项特征"**和**年份。
# 旧规则把单独的 `(19|20)\d{2}` 也算命中 → 任何含年份的正文段落都被判成参考文献
# （实测 2610.02240 p6「…residuals from 20,000 GEMMs…」被误吞），既漏掉覆盖率统计又误导阅读器。
_REF_RE = re.compile(
    r"(press|publishing|springer|wiley|elsevier|acm|ieee|usenix|vol\.|pp\.|"
    r"proceedings|conference on|journal of|arxiv:\s*\d{4}\.\d{4,5}|et al\.)", re.I)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
# 散文度：虚词/代词出现次数。用来把"带作者-年份行内引用的正文"和"文献条目"分开。
_PROSE_RE = re.compile(r"\b(?:is|are|was|were|be|been|that|which|this|these|those|it|its|"
                       r"we|our|they|their|has|have|had|can|will|not|but|with|from|"
                       r"for|into|than|also|such|each|other)\b", re.I)

# 图表题注（"TABLE IX 12-SECTOR WIND ROSE…" / "Fig. 4. Convergence comparison…"）
# 为什么单列一类：题注**不是句子**，既不该算"半句段"，也不该和表格数字混成一块去翻译。
# 大写 TABLE/FIGURE 才算题注；正文里的 "Table 3 shows…"（混合大小写）不算。
_CAPTION_RE = re.compile(r"^(?:TABLE|FIGURE)\b|^Fig(?:ure)?\.?\s*\d+\s*[.:]|^Fig\.\s+\S")
# v1.15.0（R13-3）：**题注永不被判成图内垃圾**。Piper p5 的 `Fig. 1: Piper framework…` 贴着大图，
# 被"图内标签"规则（面积重叠≥60%）连带清掉，于是那张大图没有卡片（用户报的"Fig1 没识别到"）。
_CAPTION_HEAD_RE = re.compile(r"^\s*(?:Fig(?:ure)?\.?|图|TABLE|Table|LISTING|Algorithm)\s*[0-9IVXivx]+")
# 题注头**严格版**：编号后面必须紧跟分隔符（`:`/`.`/`：`/`—`）或大写起头的标题词，
# 否则是正文里的引用句——"Figure 10 shows that …" 以编号+小写动词开头，不是题注。
# 为什么单列一条：2609.29364 p23 的 `Figure 10: Sensitivity…`（365 字）被表格区域
# 吞成 junk 后，修复判据因长度上限 300 没能救回来，卡片里就只剩 Table 3。
_CAPTION_SEP_RE = re.compile(
    r"^\s*(?:Fig(?:ure)?\.?|图|TABLE|Table|LISTING|Algorithm)\s*[0-9IVXivx]+"
    r"\s*(?:[:：.．|｜\-–—]|\s+[A-Z0-9(\[])")


def _is_caption_head(text: str, limit: int = 600) -> bool:
    """这段文字是不是**题注开头**（可直接当 caption 用）。"""
    t = (text or "").strip()
    if not t or len(t) > limit:
        return False
    return bool(_CAPTION_SEP_RE.match(t))

_NUMTOK_RE = re.compile(r"^[-+(]?[\d.,]*\d[\d.,)%]*(?:[×x]\s*10[-−]?\d+)?$")


def is_caption_line(text: str) -> bool:
    return bool(_CAPTION_RE.match((text or "").strip()))


_FORMULA_SYM = set("=≤≥∑∫×·±∇∂αβγδεθλμνπρστφχψωΔΣΩ√∞≈≠≡→←↔⊂⊃∪∩⟨⟩∘⊗!()[]{}|/+-^_")


def _is_formulaish(text: str) -> bool:
    """短且符号/数字占多 → 是公式残片（不该当表格/正文卡）。"""
    t = (text or "").strip()
    if not t or len(t) > 200:
        return False
    letters = sum(1 for c in t if c.isalpha())
    symbols = sum(1 for c in t if c in _FORMULA_SYM or c.isdigit())
    return letters <= 12 and symbols >= len(t) * 0.25


_LIST_ITEM_RE = re.compile(r"^(?:\d+\)|\(\d{1,2}\)|[a-h]\))\s+\S")
_TRAIL_LABELS = ("Abstract", "ABSTRACT", "摘要", "Index Terms", "Keywords", "Key words")


def merge_list_runs(blocks: list[dict]) -> list[dict]:
    """把**连续的编号清单块**并成一张卡（v1.13.0，视觉验收修复）。

    实测 `2609.30914` p4：`1) Create an optimizer instance` / `a) population size` … 共 8 个
    小条目各自成卡（视觉专员把它们当成"图内子标签空壳卡"，卡片数 24 vs 预期 17）。
    判据：同栏、y 相邻（间隔 <0.03 页高）、每条 ≤90 字、且都以 `1)` / `a)` 这类编号开头。
    并出来的块打 `listing=True`，文本用换行拼接（保留条目结构）。
    """
    out: list[dict] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        t = (b.get("text") or "").strip()
        if not (_LIST_ITEM_RE.match(t) and len(t) <= 90 and not b.get("junk")):
            out.append(b)
            i += 1
            continue
        run = [b]
        j = i + 1
        while j < len(blocks):
            nb = blocks[j]
            nt = (nb.get("text") or "").strip()
            if nb.get("junk") or not _LIST_ITEM_RE.match(nt) or len(nt) > 90:
                break
            if nb.get("col") != b.get("col"):
                break
            gap = float((nb.get("rect") or {}).get("y0") or 0) - float((run[-1].get("rect") or {}).get("y1") or 0)
            if gap > 0.03:
                break
            run.append(nb)
            j += 1
        if len(run) == 1:
            out.append(b)
            i += 1
            continue
        keep = run[0]
        keep["text"] = "\n".join((x.get("text") or "").strip() for x in run)
        rs = [x.get("rect") or {} for x in run]
        keep["rect"] = {"x0": min(float(r.get("x0", 0)) for r in rs),
                        "y0": min(float(r.get("y0", 0)) for r in rs),
                        "x1": max(float(r.get("x1", 1)) for r in rs),
                        "y1": max(float(r.get("y1", 1)) for r in rs)}
        keep["line_ids"] = [li for x in run for li in (x.get("line_ids") or [])]
        keep["listing"] = True
        keep["merged_from"] = [x.get("block_id") for x in run]
        out.append(keep)
        i = j
    for idx, b in enumerate(out):
        b["block_id"] = f"b{idx}"
        b["order"] = idx
    return out


def split_trailing_labels(blocks: list[dict]) -> list[dict]:
    """把粘在行尾的章节标签拆成独立小标题卡（v1.13.0，视觉验收修复）。

    实测 `2610.02240` p1：作者行块结尾粘着 `… October 5, 2026 Abstract`，
    视觉专员看到的是"作者行里混进摘要标签、且少一张 Abstract 标题卡"。
    只处理**行尾**出现且块内还有别的内容的情形。
    """
    out: list[dict] = []
    for b in blocks:
        t = (b.get("text") or "").rstrip()
        if b.get("junk") or b.get("role") in ("heading", "title", "caption"):
            out.append(b)
            continue
        hit = None
        for lab in _TRAIL_LABELS:
            if t.endswith(lab) and len(t) > len(lab) + 8:
                hit = lab
                break
        if not hit:
            out.append(b)
            continue
        head = t[: -len(hit)].rstrip(" -—:：|")
        b["text"] = head
        lab_block = {
            "block_id": b.get("block_id") + "_lab", "role": "heading", "text": hit,
            "line_from": b.get("line_to"), "line_to": b.get("line_to"),
            "char_start": b.get("char_end"), "char_end": b.get("char_end"),
            "rect": dict(b.get("rect") or {}), "size": b.get("size"), "col": b.get("col"),
            "order": b.get("order"), "junk": False, "sentences": [],
            "label_split": True,
        }
        out.append(b)
        out.append(lab_block)
    for idx, b in enumerate(out):
        if not b.get("label_split"):
            b["block_id"] = f"b{idx}"
        b["order"] = idx
    return out


def repair_geometry(blocks: list[dict], lines: list[dict]) -> list[dict]:
    """**行归属修复**（v1.13.0，T1）：让"块的 rect"与"它真正拥有的行"一致。

    背景（实测）：合并与补丁（`merge_fragments`/跨栏合并/代码块切分）会写出
    `line_from..line_to` **交错**的块 —— 例如 `2501.../megatron-lm` p1 里
    `b22`(body, lines 78–99) 把 `b23`(code, lines 79–88) 整个包住，于是两块 rect 交叠 100%：
    点任何位置都命中"更大那个"，这就是"点第⑧段却跳到第⑤段"的**结构性**原因之一
    （抽检 30 页有 94 个交叠对、12 页 52 个）。

    做法（不改文本，只改几何与归属 —— 改文本会让已落盘的译文对不上）：
      1. 每个非空行只归一个块：在"覆盖该行的块"里，取 **x 跨度与该行 x 跨度 IoU 最大**者
         （同分取行数更少者 —— 更具体的块优先）；
      2. 每块 rect = 自己拥有行的 bbox；同时把 `_lines_owned` 记下来供门禁核对；
      3. 一行都没拥有的块（完全被别的块重复覆盖）→ `junk=True`（隐藏，避免重复卡）；
      4. 保留 `rect_claimed` 原值，便于对比与排查。
    """
    if not blocks or not lines:
        return blocks

    def _span(ln):
        return (float(ln.get("x0") or 0.0), float(ln.get("x1") or 0.0))

    def _ids(b):
        """块声称拥有的行号：**优先 line_ids**（合并时逐项相加，不会吞中间行）。"""
        ids = b.get("line_ids")
        if isinstance(ids, list) and ids:
            return [int(x) for x in ids if isinstance(x, int) or str(x).isdigit()]
        # **不要**退回 line_from..line_to 区间：合并块的区间会把中间那些"属于别人的行"
        # 一并声称拥有（2609.30914 p1 的 b0 因此声称 0–95 行、rect 撑成半页）。
        # 没有显式行集合 ⇒ 不参与归属重算，rect 保持建块时的原值（那是它自己行的并集）。
        return []

    # ===== 第四十四轮 A3 修复：**按行号取行，不能按列表下标取行** =====
    # 现场（G 金标 200 页 A/B 抓到 5 页退化）：`lines` 进这里是**阅读顺序**的列表，
    # 而 `line_ids` 是**行号 `n`**。旧实现写 `lines[li]`（按下标），依赖"下标 == 行号"这个
    # **隐含不变量**；A3 的页首带重排会改变列表顺序（行号不变），于是下标与行号错位：
    # `ml.efficiency/2609.22743 p1` 的摘要块（行 14–20）拿到了作者区的行 ⇒ 块 rect 被写成
    # 作者区矩形（0.248,0.232)-(0.737,0.293)，点击/高亮全偏（`2605.00555 p1` 同因）。
    # 现在显式用 `n` 建映射；没有 `n` 的旧数据才退回下标。
    _by_n: dict[int, dict] = {}
    for _l in lines or []:
        _n = _l.get("n") if isinstance(_l, dict) else None
        if isinstance(_n, int):
            _by_n[_n] = _l

    def _line_of(li: int) -> dict | None:
        if _by_n:
            return _by_n.get(li)
        return lines[li] if isinstance(li, int) and 0 <= li < len(lines) else None

    owners: dict[int, int] = {}
    for bi, b in enumerate(blocks):
        for li in _ids(b):
            ln = _line_of(li)
            if not ln or not (ln.get("t") or "").strip():
                continue
            lx0, lx1 = _span(ln)
            cur = owners.get(li)
            if cur is None:
                owners[li] = bi
                continue
            cb = blocks[cur]
            cx0 = float((cb.get("rect") or {}).get("x0") or 0.0)
            cx1 = float((cb.get("rect") or {}).get("x1") or 1.0)
            ci = max(0.0, min(cx1, lx1) - max(cx0, lx0))
            cl = max(1e-6, (cx1 - cx0) + (lx1 - lx0) - ci)
            bx0 = float((b.get("rect") or {}).get("x0") or 0.0)
            bx1 = float((b.get("rect") or {}).get("x1") or 1.0)
            bi_i = max(0.0, min(bx1, lx1) - max(bx0, lx0))
            bl = max(1e-6, (bx1 - bx0) + (lx1 - lx0) - bi_i)
            iou_cur, iou_new = ci / cl, bi_i / bl
            if iou_new > iou_cur + 1e-9:
                owners[li] = bi
            elif abs(iou_new - iou_cur) <= 1e-9:
                n_cur = int(cb.get("line_to", 0)) - int(cb.get("line_from", 0))
                n_new = int(b.get("line_to", 0)) - int(b.get("line_from", 0))
                if n_new < n_cur:
                    owners[li] = bi

    for bi, b in enumerate(blocks):
        if b.get("rects"):
            # 多矩形块（跨栏/跨块续接）已经知道自己的每一片，别用并集覆盖
            continue
        owned = [li for li in _ids(b) if _line_of(li) is not None and owners.get(li) == bi]
        b["_lines_owned"] = len(owned)
        if not owned:
            continue                        # rect 保持原值（可能本来就是整栏容器）
        _ols = [_line_of(li) for li in owned]
        x0 = min(float(l.get("x0") or 0.0) for l in _ols)
        x1 = max(float(l.get("x1") or 0.0) for l in _ols)
        y0 = min(float(l.get("y0") or 0.0) for l in _ols)
        y1 = max(float(l.get("y1") or 0.0) for l in _ols)
        old_rect = b.get("rect") or {}
        # ===== 第四十五轮：**只拥有 1 行时不许把矩形缩掉一大半** =====
        # 现场（`ic.general/intelligent-computing… p1 b1`）：作者带几块被并成一块（文本 150 字、
        # `rect_claimed` 是整条作者带的 0.083–0.904），但 `line_ids` 只留了第一块的 1 条 ⇒
        # 这里按那 1 行重算 ⇒ rect 被缩成 0.083–0.150（"150 字塞进 0.066 页宽"的自相矛盾块）。
        # 全库同族 **112 块 / 103 页**。规则：**只有 1 行**且新宽度不到原宽度 60% ⇒ 保留原矩形
        # （宁可矩形略大，也不产生"文字塞不进框"的块）；真正的"块霸占别人行"（拥有很多行）
        # 仍然照常被这条 pass 修掉。
        _mg_on3 = str(__import__("os").environ.get("ZJNOTE_META_GEOM", "1")).strip().lower() in ("1","true","yes","on")
        if _mg_on3 and len(owned) == 1 and old_rect:
            _ow = float(old_rect.get("x1", 1)) - float(old_rect.get("x0", 0))
            if _ow > 0 and (x1 - x0) < 0.6 * _ow:
                b["rect_keep_claimed"] = True
                b["_lines_owned"] = len(owned)
                continue
        if old_rect and (abs((x1 - x0) - (old_rect.get("x1", 1) - old_rect.get("x0", 0))) > 0.02
                         or abs((y1 - y0) - (old_rect.get("y1", 1) - old_rect.get("y0", 0))) > 0.02):
            b.setdefault("rect_claimed", dict(old_rect))
            b["rect_repaired"] = True
        b["rect"] = {"x0": round(x0, 4), "y0": round(y0, 4),
                     "x1": round(x1, 4), "y1": round(y1, 4)}
    return blocks


def _looks_figure_interior(lines: list[dict]) -> bool:
    """框图内的短标签群（不是段落）。

    判据：≥3 行、**每行都短**（<58 字符）、行内无句末标点、且含项目符号或图题标记。
    真实案例：`2609.30914` p4 的 Figure 1（"Thin Wrapper Layer" / "• Python dict → C++ …"）。
    """
    texts = [(l.get("t") or "").strip() for l in lines]
    texts = [t for t in texts if t]
    if len(texts) < 3:
        return False
    # 图题行可以很长（"Fig. 1. Layered architecture …"），不参与"短行"判定
    body_texts = [t for t in texts if not re.match(r"(?:Fig\.?|Figure|TABLE)\b", t)]
    if not body_texts:
        return False
    if not all(len(t) < 58 for t in body_texts):
        return False
    ends = ("。", "！", "？")
    if any(t.endswith((".", "?", "!") + ends) for t in texts[:-1]):
        return False
    has_bullet = any(t[:1] in "•·-" for t in texts)
    has_caption = any(re.match(r"(?:Fig\.?|Figure|TABLE)\b", t) for t in texts)
    if not (has_bullet or has_caption):
        return False
    # v1.13.0（T2）：**贡献列表 ≠ 图内标签**。2609.30914 p2 的「This work makes the following
    # novel contributions:」+ 4 条 `•` 要点被这条判据吃成 role=junk → CSV 里
    # `.rail .par.junk{display:none}` 把已译好的卡片整段藏掉（用户看到"②④⑤⑥缺失"）。
    # 决定性信号用**虚词/散文性**：图内标签是名词短语（"Shared C++ Core"），
    # 而正文要点是完整句（含 the/of/to/that/with/we …）。散文行占比高 ⇒ 不是图内标签。
    FUNC = re.compile(
        r"\b(?:the|of|to|that|with|and|for|in|is|are|was|were|we|our|this|these|"
        r"by|as|on|from|it|its|can|which|while|across|between)\b", re.I)
    prose = sum(1 for t in body_texts if FUNC.search(t))
    if prose / max(1, len(body_texts)) >= 0.4:
        return False
    if len(body_texts) < 4:
        return False


def _looks_indented_labels(lines: list[dict], x0: float, left: float) -> bool:
    """缩进的等宽短行群 = 图框/框图里的标签（没有图题也要能认）。

    实测 `2609.30914` p4：Figure 1 框内 5 行标签（"Shared C++ Core — …"、"Algorithm Logic: …"）
    全部缩进到 x0=0.156，而该栏正文左边界是 0.08 —— 缩进 0.076、行首像素几乎完全对齐、
    且每行都短、无句末标点。这种块逐段翻译会得到 "IV." 之类的垃圾译文。
    """
    texts = [(l.get("t") or "").strip() for l in lines]
    texts = [t for t in texts if t]
    if len(texts) < 3 or len(texts) > 12:
        return False
    if left <= 0 or x0 - left < 0.03:
        return False
    if not all(len(t) < 58 for t in texts):
        return False
    xs = [round(float(l.get("x0") or 0), 3) for l in lines if (l.get("t") or "").strip()]
    if xs and (max(xs) - min(xs)) > 0.012:
        return False                     # 行首不对齐 → 不是框内标签
    return not any(t.endswith((".", "?", "!", "。", "！", "？")) for t in texts)


_PROSE_FUNC = frozenset(
    "a an the of and or but nor to in on at by for from with without within into onto over under "
    "through throughout across among between during after before since until about above below "
    "is are was were be been being am do does did has have had can could may might must shall "
    "will would should not no we our us it its their theirs they them he she his her i you your "
    "this that these those there here which who whom whose what when where why how than then thus "
    "so such also both each every other another same own only very more most less least as if "
    "while because although though unless per via".split())


def _prose_not_table(text: str) -> bool:
    """判断一个"表"块的文本是否**明确是散文句子**（v1.37.0 / R3e）。

    用途极窄：只用来撤掉"**没有任何结构证据**又被判成表"的块。
    `is_table_like` 只看"短行 + 列缝"，而双栏里右栏行尾参差、左栏行首对齐，一行正文
    很容易被数出 ≥2 个缝隙；真正的表在 T7 会用词级重建拿回 `tbl` 结构，拿不到结构就说明
    **没有列可对齐**。此时若文本还是完整句子（≥8 词、以句号收尾、虚词占比 ≥15%），
    它只能是正文 —— 视觉裁决已逐页确认（v1.37 R6，flash 视觉专员）：

      · `net.disaggregation/2610.22716 p2 b17` = "Memory disaggregation has been pursued
        through a variety of technologies, including RDMA, CXL, and proprietary technologies."
      · `hpc.heterogeneous/2610.14280 p2 b8` = "• We design a capability-driven adapter …"
    200 页抽样：`role=table` 共 38 块，其中**无 `tbl` 结构仅 2 块**，且正是上面这两段散文。
    """
    t = " ".join(str(text or "").split())
    if not t.endswith((".", "。", "!", "？")):
        return False
    toks = t.split()
    if len(toks) < 8:
        return False
    low = sum(1 for w in toks if w.strip(",.();:•-—'\"").lower() in _PROSE_FUNC)
    return low >= 4 and low / len(toks) >= 0.15


def is_table_like(lines: list[dict]) -> bool:
    """表格内容：①数字密集短行 ②列结构化（行内有 ≥2 个列缝）→ 都不是段落。

    翻译它只会产出假句子（实测把 "BQPhy (QIEO) 1.92 × 10−2 238 1" 翻成中文毫无意义），
    阅读器按等宽块展示，且不进译文覆盖率的分母。
    """
    texts = [(l.get("t") or "") for l in lines]
    gs = [int(l.get("g") or 0) for l in lines]
    # v1.15.0（R13-③）：**单行也能是表格行**。实测 2609.30914 p5 的 TABLE II 被栏缝切开后，
    # 每个单元格行单独成块（`Python pybind11 [9] C++ template-based …`：列缝 g=2、无句末标点、
    # 只有一行）。旧判据要求 ≥2 行 → 它们留成 body：阅读器里以正文卡片出现，还把 V3 半句块
    # 顶到 2.7%（阈值 2%）。判据保守：真的有两处以上列缝 + 无句末标点 + ≥4 个词。
    if len(texts) == 1:
        t0 = texts[0].strip()
        if (gs and gs[0] >= 2 and t0 and len(t0) <= 160 and len(t0.split()) >= 4
                and not t0.endswith((".", "。", "?", "!", "！", "？"))):
            return True
        return False
    if len(texts) < 2:
        return False
    has_end = any(t.rstrip().endswith((".", "。", "?", "!", "！", "？")) for t in texts)
    # 单元格碎片：每行都很短、无句末标点 → 表格/代码残渣（实测 p4 表头 2 行、p12 清单尾 5 行）
    if not has_end and all(len(t) < 34 for t in texts):
        return True
    # 两行且都有列缝 → 表头两行（"Mode Target Parallelism Model" / "CPU Single-core…"）
    if len(texts) == 2 and all(g >= 2 for g in gs):
        return True
    # 多行、含列缝、每行都不长 → 多行单元格表格（p4 的 Table III）
    if len(texts) >= 3 and any(g >= 2 for g in gs) and all(len(t) < 44 for t in texts) \
            and not has_end:
        return True
    if len(texts) < 3:
        return False
    col_struct = sum(1 for l in lines if int(l.get("g") or 0) >= 2) / len(lines)
    # 列结构化 + 行内无句末标点（表格单元不会以句号结尾，正文段落几乎总会）
    ends = any(t.rstrip().endswith((".", "。", "?", "!", "！", "？")) for t in texts[:-1])
    if col_struct >= 0.4 and not ends:
        return True
    ratios = []
    for t in texts:
        toks = t.split()
        if not toks:
            ratios.append(0.0)
            continue
        ratios.append(sum(1 for x in toks if _NUMTOK_RE.match(x)) / len(toks))
    short = sum(1 for t in texts if len(t) < 60) / len(texts)
    return median(ratios) >= 0.45 and short >= 0.6


# 代码清单判据（≥1 条强特征 + 共 ≥2 条）：成员调用 / 赋值+调用 / 分号结尾 /
# 行首控制关键字 / 调用后分号。实测 2609.30914 p5 的 MATLAB 清单被当成正文段落，
# 翻译输出是假的，而且它永远不以句末标点结尾 → 被算成"半句段"。
_CODE_STRONG = (
    re.compile(r"[A-Za-z_]\w*\.[A-Za-z_]\w*\("),                     # obj.method(
    # v1.26.0：**行锚定**。旧口径 `(?<![\w.\]])\w+\s*=\s*[A-Za-z_]\w*\(` 会命中
    # 句子中间的数学式（实测 PipeDRAM p4：`…which computes C out,i = MAJ( Ai, B i …`
    # 整段正文被判成"代码清单·不译"）。真实代码的赋值几乎总在行首。
    re.compile(r"^\s*[\w\[\].]+\s*=\s*[A-Za-z_]\w*\(", re.M),          # x = f(  （行首）
    re.compile(r"\)\s*;"),                                           # f(x);
    re.compile(r"^\s*(?:for|while|if|else|elseif|return|import|def|class|function|end)\b",
               re.M),
    # v1.26.0：**命令行片段**（shell 请求体、pip/conda 安装）也算代码清单。
    # 旧口径靠"字符串字面量 + f(a,b)"间接命中；行锚定后需要显式补这一条。
    re.compile(r"^\s*(?:curl|wget|pip3?|python3?|npm|npx|git|docker|ssh|export|conda)\s+",
               re.M),
)
# 机构行常见"城市,国家"：粘连 PDF 里 "UniversitasMercatorum,Rome,Italy" 匹配不到
# `_AFFIL_RE` 的 university，于是靠地名兜底（v1.13.0）
_PLACE_RE = re.compile(r",\s*(?:Italy|USA|U\.S\.|China|Japan|Germany|France|UK|Korea|Taiwan|Canada|Spain|India|Brazil|Australia|Netherlands|Sweden|Switzerland|Singapore|Israel|Belgium|Denmark|Norway|Finland|Austria)\b")
# 预处理/编译指示行（`#pragma vectorisation Thrust`、`#include <x>`）：v1.13.0 视觉复核发现
# 它被判成 body，成了"没有句末标点的半句块"，也进了翻译队列（翻出来是假句子）。
_CODE_PREPROC = re.compile(r"^\s*#\s*(?:pragma|include|define|ifdef|ifndef|endif)\b")
_CODE_WEAK = (
    re.compile(r"\"[^\"]{2,}\"|'[^']{2,}'"),                         # 字符串字面量
    re.compile(r"\b[A-Za-z_]\w*\([^()]*,[^()]*\)"),                  # f(a, b)
)


def is_code_like(text: str) -> bool:
    t = text or ""
    if _CODE_PREPROC.match(t):
        return len(t) < 400
    if len(t) < 12 or len(t) > 1600:
        return False
    if sum(ch.isalpha() for ch in t) <= 6:
        return False
    # v1.26.0：**散文护栏**。正文段落里出现一行数学式（`i = MAJ(`）不该判成代码。
    # 判据：≥2 个句号收尾（". " 或 "。"）+ 平均每行 ≥8 个词 ⇒ 是散文，直接否决。
    _lines = [ln for ln in t.splitlines() if ln.strip()]
    _sent = t.count(". ") + t.count("。")
    if _lines and _sent >= 2 and (sum(len(ln.split()) for ln in _lines) / len(_lines)) >= 8:
        return False
    strong = sum(1 for rx in _CODE_STRONG if rx.search(t))
    weak = sum(1 for rx in _CODE_WEAK if rx.search(t))
    # 行锚定的强特征必须**至少两行**才算代码清单（单行赋值/单条命令在正文里太常见）
    _anchored = sum(len(list(rx.finditer(t))) for rx in (_CODE_STRONG[1], _CODE_STRONG[4]))
    if _anchored < 2 and strong >= 1 and strong + weak < 3:
        return False
    return strong >= 1 and strong + weak >= 2


def is_code_lines(lines: list[dict]) -> bool:
    """等宽字体行占比 ≥60% → 代码清单（版面抽取时已按字体名标记 `mono`）。"""
    if not lines:
        return False
    return sum(1 for l in lines if l.get("mono")) >= 0.6 * len(lines)


def _role_of(text: str, size: float, med: float) -> str:
    """块角色：title/heading/body/caption/table/affiliation/contact/reference/junk。

    为什么要分这么多类：阅读器和门禁都需要知道"这段是什么"——
    机构行要译但不能算段落、邮箱不该占卡、公式噪声该丢、小节标题要加粗、
    图表题注单独成块、表格数字不进翻译（翻出来是假句子）。
    实测（2026-10-30）：`Bengaluru, India`、`abhishekchopra@bqpsim.com`、`k k k k k k`
    都被算成"半句段"，其实是角色没分类。
    """
    t = (text or "").strip()
    if not t:
        return "junk"
    # 图内缩写表/图例：≥3 个 "缩写: 说明" 结构，不是段落（翻译它只会产出假句子）
    if len(re.findall(r"\b[A-Z][A-Za-z]{1,6}:\s", t)) >= 3 and len(t) < 400:
        return "junk"
    # 关键词行（"Index Terms —quantum-inspired evolutionary optimization, …"）：
    # v1.13.0（T10）改判 body——旧版归 contact（"元信息，不译"），视觉验收实测关键词卡**没有译文**
    # （用户视角就是"这段没翻"）。关键词是读者要检索的内容，必须翻译；它不带句末标点，
    # 但后面紧跟小节标题（heading）会截断续接，不会把引言吞进来。
    if re.match(r"^(?:Index Terms|Keywords|Key words|ACM CCS|CCS Concepts)\b", t, re.I):
        return "body"
    if is_caption_line(t):
        if re.fullmatch(r"(?:TABLE|FIGURE|FIG\.?|LISTING|ALGORITHM)", t):
            return "junk"        # 只剩 "TABLE" 一个词的残片（题注正文在别的块里）
        return "caption"
    # 图内标签（"RCHITECTURE TABLE" 这类被拆散的标题），不是题注也不是句子
    if (len(t) <= 40 and _caps_ratio(t) >= 0.6 and re.search(r"\b(?:TABLE|FIGURE)\b", t)):
        return "junk"
    # **机构行优先于联系方式**：既含邮箱又含机构/地名的块是"单位+邮箱"的作者区块，
    # 按 affiliation 处理（会翻译）；只含邮箱/URL 的短行才是 contact（按设计不译）。
    # 现场（用户反馈 ③④ 的同类）：`Aman Mittal … BQP BQP Bengaluru, India
    # aman.mittal@bqpsim.com` 因为带邮箱被判 contact ⇒ 整块**不翻译**，
    # 而 reader 门 G8 又按"机构行必须翻译"考核 ⇒ 0%（实测反复红）。
    # 判据：机构/地名命中且块不长（<400 字）⇒ affiliation。
    if _AFFIL_RE.search(t) and len(t) < 400 and len(re.findall(r"[.!?。！？]\s", t)) < 3:
        return "affiliation"
    # 联系方式（邮箱 / URL）**只有在短行里**才判 contact。v1.13.0 视觉复核实测：
    # 2501.07451 p1 的整段 Abstract（1322 字、7 个句子）因为文末带一个 GitHub 链接被判 contact，
    # 于是**整段摘要不翻译**，卡片上只剩「原文保留（作者/邮箱行）」占位符。
    # 判据：句末标点出现 ≥4 次 ⇒ 是散文，不是联系行。
    if _CONTACT_RE.search(t) and len(re.findall(r"[.!?。！？]\s", t)) < 4:
        return "contact"
    # 作者行的角标（`Bin Lin∗ Chen` / `Xiafei Qiu †`）：这是作者，不是小节标题。
    # v1.13.0 实测：不排除会让整页作者行变成 heading，`merge_head_rows` 也就并不到一起，
    # 首页被拆成 26 张碎片卡。
    # v1.54.0（A2 附带）：数学星号 `∗`（U+2217，`e = ∂sf(w+, s)∗[e+]`）与作者角标同形——
    # 完整句子（≥6 词且句末标点收尾）不是作者行，否则公式说明句会被判成 affiliation
    # （`localize_affiliation` 会按机构行处理 → 正文被当机构串）。
    if re.search(r"[∗†‡]", t) and len(t) < 120:
        if not (len(t.split()) >= 6 and re.search(r"[.!?。！？]\s*$", t)):
            return "affiliation"
    letters = {c.lower() for c in t if c.isalpha()}
    if len(letters) <= 3 or len(re.sub(r"[^A-Za-z\u4e00-\u9fff]", "", t)) <= 3:
        return "junk"
    # 参考文献条目（"Gene H. Golub and Charles F. Van Loan. Matrix Comp…" 之类）
    # v1.13.0（T12）：正文里的作者-年份**行内引用**（"[Hochschild et al., 2021]"）也会命中
    # `_REF_RE`+年份，于是整段正文被判 reference（reference 不译 → 读者看到整段没中文）。
    # 加"散文度"闸：出现 ≥3 个虚词/代词就是正文，不是文献条目。
    _prose = len(_PROSE_RE.findall(t))
    if (_prose < 3 and _REF_RE.search(t) and _YEAR_RE.search(t)
            and sum(ch.isalpha() for ch in t) > 20):
        return "reference"
    # 编号参考文献条目（"[29] T. Akiba, S. Sano…"）与"多位作者 + 年份"的条目
    if re.match(r"^\[\d{1,3}\]\s", t) and len(t) > 30:
        return "reference"
    if len(re.findall(r"[A-Z][a-z]+ [A-Z]\.", t)) >= 3 and _YEAR_RE.search(t):
        return "reference"
    # 参考文献块永远不是机构行（v1.13.0：`REFERENCES [1] K.-H. Han … Institute …` 曾被判 affiliation）
    # 参考文献块永远不是机构行（v1.13.0：`REFERENCES [1] K.-H. Han … Institute …` 曾被判 affiliation）
    # v1.13.0（T10）：**正文里三个行内引用**不等于参考文献条目。旧判据只看 `\[\d+\]` ≥3，
    # 把"…OpenMP for shared-memory CPU parallelism [7], CUDA for NVIDIA GPUs [3], and HIP [8]…"
    # 这种正常正文判成 reference（reference 不翻译 → 读者看到整段没有中文）。
    if re.match(r"^(?:references|bibliography|参考文献)\b", t, re.I) \
            or (_prose < 3 and len(re.findall(r"\[\d{1,3}\]", t)) >= 3
                and (_YEAR_RE.search(t) or re.search(r"\bet al\.|\bpp\.|\bdoi\b", t, re.I))):
        return "reference"
    if _AFFIL_RE.search(t) and len(t) < 200 and not re.fullmatch(
            r"[A-Z][a-z]+(?: [A-Z][a-z]+){0,3}(?: [A-Z]{2,6}){0,3}", t):
        return "affiliation"
    # 纯公式行（"d = Ce, d′ = A(Be), (1)"）：不当段落
    if len(t) < 90 and _FORMULA_RE.search(t) and sum(c.isalpha() for c in t) < 12:
        return "junk"      # 只有**短**公式行才丢；长段摘要里含 "=" 不算公式
    # 全大写罗马数字小节标题（"III ACROSS LANGUAGE BINDINGS"）：v1.13.0 视觉复核发现它被判 body，
    # 既没进目录也成了"半句块"。只认"短 + 罗马数字 + 全大写"这一种形态，避免误伤正文。
    if (len(t) <= 60 and re.match(r"^[IVXLC]{1,6}[.)]?\s+\S", t)
            and sum(1 for ch in t if ch.isupper()) >= 0.6 * max(1, sum(1 for ch in t if ch.isalpha()))):
        return "heading"
    # 章节标题：允许前面带页标/罗马数字（"i X 1 Introduction"）
    # v1.13.0（T6）：`1. Introduction` / `3. Results and Discussion` 之前**匹配不到**——
    # 正则 `\d+(\.\d+)*\s+` 要求点号后紧跟数字（"1.2 "），而常见写法是 "1. Introduction"。
    # 这一条漏判的后果很实在：摘要会把整节引言吞进去（用户报的"Abstract 吃掉了引言"）。
    # 逗号密集的短行是机构/作者行，不是标题（"1 CNIT,Pisa,Italy" 曾被判 heading）
    _comma_heavy = t.count(",") >= 1 and len(t) < 120
    if ((_SEC_RE.match(t) and not _comma_heavy)
            or ("," not in t and re.match(r"^.{0,8}\b\d+(?:\.\d+)*\.?\s+[A-Z]", t))
            or (len(t) <= 40 and t.strip().rstrip(":").lower() in _SECTION_LABELS)
            or (med and size >= med * 1.08 and len(t) < 160 and not _comma_heavy)):
        return "heading"
    return "body"


_HEAD_LINE = re.compile(r"^(?:[IVX]{1,5}\.|[A-Z]\.|\d+(?:\.\d+)*\.?|\d+\)|[a-z]\))\s+\S")
# 无编号的节标签行（"Abstract" / "Introduction" / "References" …）也是独占行标题：
# 实测 `2401.02669` p1 把"作者名 + 单位 + Abstract + 整段摘要"并成了一个 36 行的块。
_SECTION_LABELS = {
    "abstract", "introduction", "background", "related work", "method", "methods",
    "approach", "results", "evaluation", "experiments", "discussion", "conclusion",
    "conclusions", "references", "acknowledgment", "acknowledgments",
    "acknowledgement", "acknowledgements", "appendix", "preliminary", "preliminaries",
    "motivation", "implementation", "limitations", "summary",
}


def is_display_heading(text: str) -> bool:
    """**独占一行的标题**（"III. METHODOLOGY AND SYSTEM DESIGN" / "A. Computational Model"）。

    为什么单独判：这类标题行没有句末标点、长度短、以编号+大写开头；它们必须**自成一块**，
    否则会被并进下面的正文段（实测 `2609.30914` p3：一个块里塞了 2 级标题 + 正文，
    逐段翻译时标题会被当句子译进段落里）。
    行内标题（"1) Problem Formulation: We consider…"）不算——标题与正文在同一行，切不开也不该切。
    """
    t = (text or "").strip()
    if not t or len(t) > 80:
        return False
    if t.endswith((".", "。", "!", "！", "?", "？", ":", "：")):
        return False
    # 脚注/图例（"1 Pronounced "Knoo-us"; the name comes from …"）不是标题：
    # 带分号、或单词数 >9 的行一律不算
    if ";" in t or len(t.split()) > 9:
        return False
    # 行内标题+正文（"2 Background We provide some background on the performance…"）：
    # 前 3 个词之后以小写词为主 → 这是段落首行，不是独占行标题
    # 无编号节标签（整行只有 "Abstract" 这种词）
    if t.lower().strip(" .:：") in _SECTION_LABELS:
        return True
    w = t.split()
    if len(w) > 6:
        tail = w[3:]
        if sum(1 for x in tail if x[:1].islower()) / max(1, len(tail)) > 0.5:
            return False
    # 行内标题（"1) Problem Formulation: We consider…" / "A. Foo: bar"）：标题与正文同行，
    # 切开只会留下一个没有正文的"标题块" → 不算独占行标题
    if re.match(r"^(?:[IVX]{1,5}\.|[A-Z]\.|\d+\)|[a-z]\))\s+[^:]{1,40}:\s", t):
        return False
    if _HEAD_LINE.match(t):
        return True
    # 全大写短行（小型大写标题被接合后仍可能是全大写）：至少 2 个词，避免把
    # "IEEE" / "QIEO" 这类单个缩写当成标题
    return _caps_ratio(t) >= 0.85 and 2 <= len(t.split()) <= 10


MAX_BLOCK_CHARS = 1200      # 单块目标长度
MAX_BLOCK_HARD = 1900
# 跨栏续排合并的**体积上限**（字符）：超过就不并，宁可留两个块也不做跨栏巨块。
_XGUT_MAX_CHARS = 1200       # 硬上限：允许超到 1.6 倍，只为等到句末再断（避免半个词开头的块）


# ⚠ 只对**极少见、不会出现在表格/正文里的**单词节标签做"无条件断点"。
# 实测教训：把整个 `_SECTION_LABELS` 都当断点会命中 `Method`（表格表头/正文常用词）→
# `2609.30914 p7` 的 "Method | TABLE IX" 被拆成两块，并连带让一张 4×10 表消失（ui 门 W12 红）。
_BREAK_LABELS = frozenset({"abstract", "摘要"})


def _hits_break_label(text: str) -> bool:
    t = (text or "").strip().strip(" .:：")
    return bool(t) and len(t) <= 24 and t.lower() in _BREAK_LABELS


def _is_section_label(text: str) -> bool:
    """无歧义的独占行节标签（`Abstract` / `Introduction` / `References` …）。

    v1.37.0（R3a）：分块时"标题前是否断开"原本只认"上一行已收句"（句末标点）。
    实测《AgentSSL》p1 的作者行 `Akanksha Sarkar 1 ∗` 结尾没有标点 → `Abstract`
    被并进作者块，阅读器里连"Abstract"这个标题都不见了。这类**单词节标签**没有歧义，
    允许无条件断点。
    """
    t = (text or "").strip().strip(" .:：")
    return bool(t) and len(t) <= 24 and t.lower() in _SECTION_LABELS


def _glued_ratio(lines: list[dict]) -> float:
    """页面文字"粘连"程度：长词（>18 字符、无空格）占比。

    LaTeX/部分厂商 PDF 的行内词间空格缺失（"Inthiswork,we"），若行间仍插换行或空格，
    会把一个词拆成 "deci"/"sions" 两段，翻译与对齐都会坏。此比例用于选连接策略。
    """
    words = " ".join(l.get("t") or "" for l in lines).split()
    if not words:
        return 0.0
    return sum(1 for w in words if len(w) > 18) / len(words)




def detect_body_gutters(lines: list[dict], *, bands: int = 3, min_side: int = 3,
                        max_cross: float = 0.08) -> list[tuple[float, float, float]]:
    """按 y 分带检测栏缝（第四十四轮 A3-lite）：返回 `[(y0, y1, gutter_x), ...]`。

    为什么需要"分带"：用户点名的几页是**混合版式**——
    上段"通栏标题/摘要 + 窄左栏徽标"，下段"真双栏"（FeFET p1、IC p1、FEA p4）。
    整页只取一条栏缝时，上段的通栏行会把下段的栏缝"投票投掉"；分带各取一条就都能对上。
    这里的输出只用于**聚块时切分/分组**（不写 `cols_json`、不改 `kind`），所以不会动到
    已定型的版面抽取结果，也不需要 `lv` 升版。
    """
    rows = [l for l in lines if isinstance(l, dict) and l.get("t")]
    if len(rows) < 15:
        return []
    ys = sorted(float(l.get("y0") or 0) for l in rows)
    lo_all, hi_all = ys[0], ys[-1]
    span = hi_all - lo_all
    if span <= 0.2:
        return []
    out: list[tuple[float, float, float]] = []
    step = span / max(1, bands)
    for k in range(bands):
        y0 = lo_all + k * step
        y1 = lo_all + (k + 1) * step + 0.02
        win = [l for l in rows if y0 - 1e-9 <= float(l.get("y0") or 0) <= y1]
        if len(win) < 8:
            continue
        spans = [(float(l.get("x0") or 0), float(l.get("x1") or 1)) for l in win]
        edges = sorted({round(x, 3) for sp in spans for x in sp if 0.22 <= x <= 0.78})
        best = None
        for a, b in zip(edges, edges[1:]):
            if b - a < 0.008:
                continue
            if any(x0 < a + 1e-6 and x1 > b - 1e-6 for x0, x1 in spans):
                continue
            left = sum(1 for x0, x1 in spans if x1 <= a + 1e-6)
            right = sum(1 for x0, x1 in spans if x0 >= b - 1e-6)
            cross = len(spans) - left - right
            if left < min_side or right < min_side:
                continue
            if cross > max(2, int(max_cross * len(spans))):
                continue
            score = min(left, right) / max(1, len(spans)) * (b - a)
            if best is None or score > best[0]:
                best = (score, round((a + b) / 2.0, 4))
        if best:
            out.append((round(y0, 3), round(y1, 3), best[1]))
    return out



def reorder_body_columns(lines: list[dict], cols: dict | None,
                         *, min_side: int = 4) -> list[dict]:
    """**按"页首通栏带 + 两栏正文带"重排阅读顺序**（第四十四轮 A3，修正版）。

    现场（`math.optimization/2609.30914` p1，用户反馈的"正文混入作者信息/半句块"）：
    版式是"通栏标题（y 0.066–0.172，末词 `Interfaces` 落在右半页）+ 双栏作者网格
    （y 0.22–0.35，左右各一组）+ 双栏正文（y 0.41 起）"。`cols.kind` 判成 `two` 是对的，
    但**阅读顺序**是"整条左栏 → 整条右栏"：左栏从作者网格一路排到 y 0.896 的正文末行，
    然后才回到右栏 y 0.172 的标题尾巴/作者，再排右栏正文。
    后果有两个，都是用户能直接看到的：
      ① 左栏末行 "…where BQPhy" 与右栏首行 "replaces native Julia solvers…" 被作者块隔开，
         同一句被切成两个块（reader 门 V1 跨块断句 / V3 半句块的真因）；
      ② 标题尾巴、作者信息在正文之后被 `assemble_title` 回捞，容易与正文串味。

    做法（**只改顺序，不改 `cols.kind`，不改任何聚块/合并判据**）：
      1. 用"正文行"（长度 ≥40 且字号≈正文字号中位数）的最低 y 定出正文上沿 `body_top`；
      2. `body_top` 以上是**页首通栏带**，按 (y, 左右, x) 排序——标题按行序、作者按行序左右成对；
      3. `body_top` 以下是**正文带**，先左栏（按 y）再右栏（按 y）⇒ 跨栏续排自然相邻，
         由既有的 `col_switch` + 小写续排判据并成一块；
      4. 任何可疑情形**原样返回**（正文带里出现 ≥25 字的通栏行、两侧行数不足、
         两栏 x 区间重叠、找不到正文行）——零风险回退到旧顺序。
    """
    import os as _os
    if str(_os.environ.get("ZJNOTE_BAND_ORDER", "1")) == "0":
        return lines
    rows = [l for l in lines if isinstance(l, dict) and (l.get("t") or "").strip()]
    if len(rows) < 24 or len(rows) != len(lines):
        return lines
    # **混合版式（按 y 分带）不碰**：那条路径已有 `order_blocks_by_columns()` 的带内排序，
    # 这里再按"页首带+正文带"重排会把带边界与列边界搅在一起（零收益、有风险）。
    for _bd in (cols or {}).get("bands") or []:
        if isinstance(_bd, dict) and ("y0" in _bd or "y1" in _bd):
            return lines
    try:
        g = float((cols or {}).get("gutter") or 0.5)
    except Exception:
        g = 0.5
    # 正文字号用**众数**（按"长行"计数）：作者网格行也可能 ≥40 字（邮箱行），
    # 但正文行的行数远多于它 —— 取中位数会取到作者字号，把正文上沿定在作者带里（实测踩过）。
    _affil = re.compile(r"(?i)(?:@|\b(?:universit(?:y|ies)|institute|department|dept\.?|"
                        r"laborator(?:y|ies)|college|school of|academy|inc\.|ltd\.|gmbh|corp\.)\b)")
    long_rows = [l for l in rows if len((l.get("t") or "").strip()) >= 40
                 and not _affil.search(l.get("t") or "")]
    if len(long_rows) < 12:
        return lines
    from collections import Counter as _Counter
    med = _Counter(round(float(l.get("size") or 0), 1) for l in long_rows).most_common(1)[0][0]
    body_like = [l for l in long_rows if abs(float(l.get("size") or 0) - med) <= 1.0]
    if len(body_like) < 8:
        return lines
    body_top = min(float(l.get("y0") or 0) for l in body_like)
    head = [l for l in rows if float(l.get("y1") or 1) <= body_top + 0.004]
    body = [l for l in rows if float(l.get("y1") or 1) > body_top + 0.004]
    if len(head) < 3 or len(body) < 12:
        return lines
    # ===== 硬门①：页首带与正文带之间必须有**可见空白带** =====
    # 实测反例 `ml.training/…-ffeb8b p1`：y=0.187 这一排左右两栏**不是同一语义带**
    # （左栏是摘要首行 "Abstract —Mixture-of-Experts"，右栏是模板表格行
    # "analytical model operator by operator: 20"），正文从 y=0.200 紧接其上（行距级间隙）。
    # 这种页把"页首带"当作者带重排，会把摘要首行塞进作者块、把表格行挪到左栏（实测退化）。
    # 真作者带（`2609.30914` p1）与正文之间有 4 倍行距以上的空白（0.052 vs 0.0126）。
    _ys = sorted(float(l.get("y0") or 0) for l in body)
    _gaps = [b - a for a, b in zip(_ys, _ys[1:]) if 0.002 < b - a < 0.06]
    _pitch = sorted(_gaps)[len(_gaps) // 2] if _gaps else 0.012
    _head_bottom = max(float(l.get("y1") or 0) for l in head)
    if (_pitch <= 0) or ((body_top - _head_bottom) < 1.0 * _pitch):
        return lines
    # 硬门②：页首带里不许有"非标题字号的正文行"（≥40 字且不是标题/作者信息）
    for ln in head:
        _t = (ln.get("t") or "").strip()
        if (len(_t) >= 40 and float(ln.get("size") or 0) < med * 1.4
                and "@" not in _t and not _affil.search(_t)):
            return lines

    def _side(ln: dict) -> int:
        if float(ln.get("x1") or 1) <= g + 0.01:
            return 0
        if float(ln.get("x0") or 0) >= g - 0.01:
            return 1
        return -1

    # 正文带里出现"真通栏内容"就放弃重排（跨栏表格/通栏段落/跨栏图注：顺序有版面含义）
    for ln in body:
        if _side(ln) < 0 and len((ln.get("t") or "").strip()) >= 25:
            return lines
    left = [l for l in body if _side(l) == 0]
    right = [l for l in body if _side(l) == 1]
    if len(left) < min_side or len(right) < min_side:
        return lines
    if max(float(l.get("x1") or 1) for l in left) >= min(float(l.get("x0") or 0) for l in right) - 0.004:
        return lines
    yk = lambda l: (float(l.get("y0") or 0), float(l.get("x0") or 0))          # noqa: E731
    out = (sorted(head, key=lambda l: (round(float(l.get("y0") or 0), 3), _side(l), float(l.get("x0") or 0)))
           + sorted(left, key=yk)
           + sorted(right, key=yk)
           + sorted([l for l in body if _side(l) < 0], key=yk))
    if len(out) != len(rows):
        return lines
    # **校准行上的栏标记 `c`**（就地改会污染缓存里的原行，这里浅拷贝）：
    #   ① 页首通栏带里**标题字号**的行（≥1.4× 正文）统一标 -1 —— 通栏标题被页级栏缝切成
    #      "…Multi-Language" | "Interfaces" 两段（`Interfaces` 的 x0 落在右半页，`c` 被标 1），
    #      不校准就会被 `col_switch` 判成换栏 ⇒ 标题末词掉进作者块（实测 107→96 字）。
    #   ② 正文带的行按**几何左右**重标 0/1，续排行才能被 `col_switch` + 小写判据认出。
    _t = med * 1.4
    fixed: list[dict] = []
    for ln in out:
        cp = dict(ln)
        if float(ln.get("y1") or 1) <= body_top + 0.004:
            if float(ln.get("size") or 0) >= _t:
                cp["c"] = -1
        else:
            sd = _side(ln)
            if sd in (0, 1):
                cp["c"] = sd
            elif cp.get("c") in (0, 1):
                cp["c"] = -1
        fixed.append(cp)
    return fixed


def detect_body_gutter(lines: list[dict], *, min_side: int = 4,
                       max_cross: float = 0.06) -> float | None:
    """从**已存行**里找"正文区栏缝"（第四十四轮 A2；只用于分组，不改 kind）。

    为什么不能沿用页级判据：`rag.index._columns_v2()` 认为双栏的栏缝必须落在页面中部
    [0.42,0.55]，且左右各要 8 条"散文行"——而真实论文首页常见
    **窄左栏（作者/单位/引用）+ 宽右栏（摘要/正文）**，栏缝在 0.35 附近，
    外加通栏标题把整页栏缝堵死 ⇒ 页级判成单栏，块就把左右两栏并成一句
    （实测 FeFET p1：作者尾巴 + `Check for updates` + 摘要并成 1,239 字的 body）。

    这里的判据换成**几何事实**（不假设栏缝位置）：
    在若干 y 窗口内，找一条"**没有行跨过**的竖直空带" [a,b]（宽 ≥0.008 页宽，0.22≤a、b≤0.78），
    且带左/右侧各有 ≥`min_side` 条行、跨带行 ≤`max_cross` 比例 ⇒ 认定栏缝 = (a+b)/2。
    找不到返回 None（分组行为与旧版一致，零风险）。
    """
    rows = [l for l in lines if isinstance(l, dict) and l.get("t")]
    if len(rows) < 12:
        return None
    ys = sorted(float(l.get("y0") or 0) for l in rows)
    if ys[-1] - ys[0] <= 0.15:
        return None
    step = max(1, len(ys) // 6)
    best = None
    for i in range(0, len(ys) - 8, step):
        lo, hi = ys[i], ys[-1]
        if hi - lo < 0.18:
            continue
        win = [l for l in rows if lo - 1e-9 <= float(l.get("y0") or 0) <= hi + 1e-9]
        if len(win) < 8:
            continue
        spans = [(float(l.get("x0") or 0), float(l.get("x1") or 1)) for l in win]
        # 性能：候选边界只取"行端点直方图"里出现≥1 次的点，并按**带宽降序**取前 8 条后再判定
        # （原来是 edges × spans 的二次扫描；400+ 行的页会明显变慢）。
        edges = sorted({round(x, 3) for sp in spans for x in sp if 0.22 <= x <= 0.78})
        bands = [(b - a, a, b) for a, b in zip(edges, edges[1:]) if b - a >= 0.008]
        bands.sort(reverse=True)
        for _w, a, b in bands[:8]:
            if any(x0 < a + 1e-6 and x1 > b - 1e-6 for x0, x1 in spans):
                continue                      # 有行跨过这段 ⇒ 不是空带
            left = sum(1 for x0, x1 in spans if x1 <= a + 1e-6)
            right = sum(1 for x0, x1 in spans if x0 >= b - 1e-6)
            cross = len(spans) - left - right
            if left < min_side or right < min_side:
                continue
            if cross > max(2, int(max_cross * len(spans))):
                continue
            score = min(left, right) / max(1, len(spans)) * (b - a)
            if best is None or score > best[0]:
                best = (score, round((a + b) / 2.0, 4))
    return best[1] if best else None


def group_lines(lines: list[dict], *, glued: float | None = None,
                gutter: float | None = None) -> list[dict]:
    if not lines:
        return []
    # 第四十四轮 A1：**跨栏禁并**（硬约束）。给了 gutter（页级 or 弱通道检出）时，
    # 分处两侧的两行**永不并块**——旧版只靠 y 间距/水平不重叠判断，两栏同基线的行
    # 会被并成一句（实测 FEA p4 左栏正文 + 右栏 Fig.6 题注）。
    _g = float(gutter) if gutter else None
    _gc = str(__import__('os').environ.get('ZJ_CROSSCOL_GUARD', '1')) != '0'

    lines = [l for l in lines if not is_chrome_line(l)]
    if glued is None:
        glued = _glued_ratio(lines)
    sep = "" if glued > 0.18 else " "        # 粘连文本直接拼接（复原被换行拆开的词）
    sizes = [l.get("size", 0) for l in lines if l.get("size")]
    med = median(sizes) if sizes else 0
    # 各栏左边界（用于"首行缩进 = 新段落"判定；学术 PDF 段落首行普遍缩进）
    left_edge: dict[int, float] = {}
    for l in lines:
        c = l.get("c", -1)
        left_edge[c] = min(left_edge.get(c, 1.0), l["x0"])
    blocks: list[dict] = []
    cur: list[dict] = []

    def flush():
        nonlocal _cur_cont
        if not cur:
            return
        # 行间连接：连字符断行（"serv-" + "vice"）必须接合。实测真截断 41% 的主因
        # 就是块边界切在半词上（译文只能翻半句），不是模型偷懒。
        parts, joins, spans = [], [], []
        pos = 0
        for i, ln in enumerate(cur):
            t = ln["t"]
            if i:
                prev = cur[i - 1]["t"].rstrip()
                nxt = (t or "")[:1]
                if prev.endswith("-") and nxt.islower():
                    parts[i - 1] = prev[:-1]
                    joins.append("")
                    pos -= 1                      # 去掉的连字符要回退一位
                else:
                    joins.append(sep)
                    pos += len(sep)
            bfrom = pos
            parts.append(t)
            pos += len(t)
            spans.append([bfrom, pos, ln.get("n")])
        text = (parts[0] + "".join(j + x for j, x in zip(joins, parts[1:]))).strip()
        sizes_b = [l.get("size", 0) for l in cur if l.get("size")]
        size_b = max(sizes_b) if sizes_b else 0
        # 小节标题（"B. Portability–Performance Trade-off"）常只比正文大 10%，
        # 旧的 1.25 倍阈值识别不到 → 被当成半句段。放宽到 1.08 且限制长度。
        role = _role_of(text, float(size_b), med)
        # T2b（v1.13.0）：**heading 必须像标题**。实测 2609.30914 p4 里
        #   `1) Create an optimizer instance` / `a) population size`（编号列表项）与
        #   `Table IV reports wall-clock speedup relative…`（135 字整句）都被判成 heading，
        #   渲染成小标题后既抢层级又丢段落样式。判据：长度 >90、或带句末标点、或编号列表项 ⇒ body。
        _b_nomerge = False
        if role == "heading":
            _t = (text or "").strip()
            # 列表项/整句被降级成 body 后，**必须拦住后续合并**：否则它们会和下一段
            # 粘成一个几十行的巨块（实测 2603.03736 p3 出现 41 行 / 3409 字的单块，
            # W2「块均行数 3–12」直接红）。结构断点比"看起来是 heading"更重要。
            # 注意：**不能**把 `1. Introduction` 这类"章节编号"当列表项降级 ——
            # 列表项的特征是 `1)` / `(1)` / `a)` 这种圆括号形态；`1.` 是章节号。
            # （v1.13.0 实测：这条曾把 `1. Introduction` 降成 body，摘要又把它吞回去。）
            _is_list_item = bool(re.match(r"^(?:\d+\)|\(\d{1,2}\)|[a-h]\))\s", _t))
            if len(_t) > 90 or _t.endswith((".", "。", "!", "！", "?", "？")) or _is_list_item:
                role = "body"
                _b_nomerge = True
        # 表格内容：数字密集短行 → 不是段落。翻译它只会产出假句子（实测把
        # "BQPhy (QIEO) 1.92 × 10−2 238 1" 翻成中文毫无意义），阅读器按等宽块展示。
        # 图内文字（框图里的短标签 + 图题混在一起）：整块行都短、几乎都以非句末结尾、
        # 且含项目符号或图题 → 不是段落。实测 2609.30914 p4 b4 是 Figure 1 的框图文，
        # 逐段翻译会产出 "IV." 这种垃圾译文。
        if (role in ("body", "heading") and _looks_figure_interior(cur)
                and not _CAPTION_HEAD_RE.match(text)):
            role = "junk"
        # 等宽字体是最硬的信号：整段清单里的 `end` / `else` 曾被判成 junk 被隐藏，
        # 结果一页 MATLAB 清单在阅读器里被切成"代码块 + 空洞"（实测 p15 藏了 9 行）。
        if role in ("body", "heading", "junk") and is_code_lines(cur):
            role = "code"
        elif (role in ("body", "caption", "heading", "reference") and is_table_like(cur)
              and not (_AFFIL_RE.search(text) or _PLACE_RE.search(text)
                       or _looks_author_row({"rect": {"y0": min(float(l.get("y0") or 0) for l in cur)}},
                                            text))):
            # 机构/地址行常是"多段、带逗号、含数字"的短行，会被 is_table_like 误判成表格；
            # 变成 table 后**不翻译** → G8 机构行翻译率掉到 0（v1.13.0 实测）。
            # v1.27.0 追加作者行：通栏作者行（"…, Member, IEEE, …"）姓名之间的空隙成了列缝。
            role = "table"
        elif role in ("body", "heading") and is_code_like(text):
            role = "code"        # 代码清单：不译、不按段落排版、不算半句段
        cols = [l.get("c", -1) for l in cur]
        col = max(set(cols), key=cols.count) if cols else -1
        # 跨栏续排的块：col 标 -1（通栏），供下游按"通栏块"处理（与既有语义一致）
        if len({l.get("c", -1) for l in cur if l.get("c", -1) >= 0}) > 1:
            col = -1
        blocks.append({
            "block_id": f"b{len(blocks)}",
            "role": role,
            "text": text,
            "line_from": cur[0]["n"], "line_to": cur[-1]["n"],
            "line_ids": [l["n"] for l in cur],          # 显式行集合（合并时逐项相加）
            "char_start": cur[0]["cs"], "char_end": cur[-1]["ce"],
            "rect": {"x0": min(l["x0"] for l in cur), "y0": min(l["y0"] for l in cur),
                     "x1": max(l["x1"] for l in cur), "y1": max(l["y1"] for l in cur)},
            "size": round(float(size_b), 1),
            "col": col,
            **({"no_merge_after": True} if _b_nomerge else {}),
            "order": len(blocks),
            "head": 1 if (role == "heading" and is_display_heading(text)) else 0,
            "junk": bool(len(text) < 3 or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", text)),
            # 第四十四轮 A3：**跨栏续排块**标记（"左栏末行 → 右栏首行" 的同一句被接起来的块）。
            # 生产侧打标记、消费侧（A/B 度量、验收脚本）直接读，避免按行号反推——
            # 实测 `merge_gutter_flow_lines()` 会重排行号，按 `line_ids` 反推会得到错结论
            # （`2610.20981 p11` 明明是正确续排，却被判成"非续排跨栏块"）。
            **({"cont_cross": True} if _cur_cont and col == -1 else {}),
            "_lines": cur,
            "_sep": sep,
            "_spans": spans,
        })
        _cur_cont = False

    _cur_cont = False                      # 当前块是否是"跨栏续排"接起来的
    for l in lines:
        if not cur:
            cur = [l]
            continue
        prev = cur[-1]
        h = max(1e-6, prev["y1"] - prev["y0"])
        gap = l["y0"] - prev["y1"]
        new_para = False
        # 换栏检测（双栏论文）：行在竖直方向"倒退"或水平方向不重叠 → 一定是新的一段/新的一栏
        # 连字符断行禁止作为块边界（"ex-"|"isting" 被切成两个块 → 两块都只翻半句）
        if prev["t"].rstrip().endswith("-") and (l.get("t") or "")[:1].islower():
            new_para = False
            cur.append(l)
            continue
        # v1.54.0（A2）：干净重抽的行带 fitz 文本块边界（`_fitz_blk`）。**跨原 PDF 块必断**：
        # 题注/公式行/正文段在 PDF 里就是不同的 block，不借助 fitz 边界时 caption 与下一段
        # 正文会因行距 <0.9 行高被并成一块。仅污染页重抽的行带此标记，干净页不受影响。
        _bp, _bc = prev.get("_fitz_blk"), l.get("_fitz_blk")
        _blk_break = bool(_bp is not None and _bc is not None and _bp != _bc)
        c_prev, c_now = prev.get("c", -1), l.get("c", -1)
        if c_prev != c_now and c_prev != 0 and c_now != 0:   # -1(通栏) 与某栏相邻不算换栏
            col_switch = True
        elif c_prev == c_now and c_prev in (0, 1):
            col_switch = False
        else:
            col_switch = (l["y0"] < prev["y0"] - 0.004) or (l["x0"] > prev["x1"] - 0.02) \
                or (l["x1"] < prev["x0"] + 0.02)
        # 独占行标题：自己成块，且不与后面的正文并块（T2）。
        # 关键限制：**只在句末边界处**让标题另起一块——否则会在句子中间切开，
        # 制造新的"半句块"（实测不加这条：单栏 71→93 块、真截断 0→4、双栏 0→10）。
        _term = (".", "。", "!", "！", "?", "？")

        def _head(ln: dict) -> bool:
            # "像标题" + "role 判成标题"双条件：否则表格单元（'Method Lr Hidden Layers'）
            # 这种全大写短行也会被当标题，导致段落被切碎（实测 91/105 块、真截断 2/7）
            t = (ln.get("t") or "").strip()
            return is_display_heading(t) and _role_of(t, float(ln.get("size") or 0), med) == "heading"

        if _head(prev):
            new_para = True                    # 标题后必断（标题独占一块）
        elif _head(l) and (prev["t"].rstrip().endswith(_term)
                           or (str(__import__("os").environ.get("ZJ_V137", "1")) != "0"
                               and _hits_break_label(l.get("t") or ""))):
            # 标题前断：上一行已收句，**或**这一行是无歧义节标签（Abstract/Introduction/…）
            new_para = True
        cur_chars = sum(len(x["t"]) for x in cur)
        if _gc and _g:
            _p_side = 0 if float(prev.get("x1") or 1) <= _g + 0.01 else (
                1 if float(prev.get("x0") or 0) >= _g - 0.01 else -1)
            _c_side = 0 if float(l.get("x1") or 1) <= _g + 0.01 else (
                1 if float(l.get("x0") or 0) >= _g - 0.01 else -1)
            if _p_side >= 0 and _c_side >= 0 and _p_side != _c_side:
                col_switch = True          # 左右两侧 ⇒ 一定是新段落（跨栏禁并）
        # 第四十四轮修正（reader 门 V1/V3）：**跨栏续排不是新段落**。
        # 两栏论文的正文常从左栏末行流到右栏首行（同一句被栏缝断开）；旧逻辑见 `col_switch`
        # 就断段 ⇒ 产生 "…where BQPhy" | "replaces native Julia…" 这样的半句块
        # （实测 `2609.30914` p1：V1 跨块断句 2.4%、V3 半句块 3/17）。
        # 判据（保守）：换栏时，若**上一行没有句末标点**且**本行以小写字母开头** ⇒ 判为续排，
        # 不断段，并把整块标记为跨栏（flush 时 col=-1）。其它换栏照旧断段。
        _cont_flow = False
        if col_switch:
            try:
                _pt = (prev.get("t") or "").rstrip()
                _ct = (l.get("t") or "").lstrip()
                if (not _pt.endswith((".", "。", "!", "?", ":", ";", "！", "？", "；"))
                        and _ct[:1].islower()
                        # **合并后不许太胖**：跨栏续排只该多带一句，不该把整栏正文并成巨块
                        # （实测 `ml.training/2408.04307 p11`：997+910=1,907 字的跨栏块，
                        #  高亮/翻译粒度都会退化 —— A/B 的 `max_block` 立刻翻倍报警）。
                        and cur_chars + len((l.get("t") or "")) <= _XGUT_MAX_CHARS):
                    _cont_flow = True
            except Exception:
                _cont_flow = False
        if _cont_flow:
            _cur_cont = True
        if col_switch and not _cont_flow:
            new_para = True
        elif cur_chars >= MAX_BLOCK_HARD:
            # 超长块优先在**句末**断开：否则会出现 "deci|sions" 这种半词开头，
            # 句级翻译与对齐都会跟着坏掉（实测 2401.02669 p2 首块即此问题）。
            cut = len(cur)
            for k in range(len(cur) - 1, max(0, len(cur) - 12), -1):
                if cur[k]["t"].rstrip().endswith((".", "。", "?", "！", "!", ":", "；", ";")):
                    cut = k + 1
                    break
            if cut < len(cur):
                tail = cur[cut:]
                cur = cur[:cut]
                flush()
                cur = tail + [l]
                continue
            new_para = True
        elif (abs((l.get("size") or 0) - (prev.get("size") or 0)) > 3.0
              or (float(l.get("y0") or 1) < 0.30
                  and abs((l.get("size") or 0) - (prev.get("size") or 0)) >= 1.5)
              # 第四十四轮 A1b：**"短横幅行 → 长正文行"必须断**。
              # 实测 FeFET p1：作者尾巴 `& Genquan Han 1,2`（9.2pt，23 字）
              # + 左侧徽标 `Check for updates`（8.0pt）+ 摘要首行（10.0pt，66 字）被并成
              # 一块 1,239 字的 body —— 用户说的"摘要混入作者块信息"就是这个。
              # 旧规则只认"字号突变 >3pt"或"页首 30% 内 ≥1.5pt"，而 y=0.358 已在 30% 之外、
              # 字号差只有 1.2–2.0pt，于是整段被吞。这里补一条**版式语义**判据：
              # 上一行短（≤40 字，像作者/单位/徽标）+ 本行是长行（≥60 字，像正文）+ 字号不同 ⇒ 断。
              or (len((prev.get("t") or "").strip()) <= 40
                  and len((l.get("t") or "").strip()) >= 60
                  and abs((l.get("size") or 0) - (prev.get("size") or 0)) >= 1.0)):
            # 正文区只看 >3pt 的字号突变（避免上标把每行都断开）；
            # 页首 30%（标题/作者/单位区）>=1.5pt 就断——实测作者行 12pt 与单位行 10pt
            # 会被并成一块，进而和摘要粘成 36 行巨块。
            # 字号突变才算换段：旧阈值 1.5pt 会被上标/公式/字体微差触发，
            # 导致**每一行都断成一块**（"一排一翻"的直接原因之一）
            new_para = True
        elif gap > h * 1.25:
            # 行距明显变大（>1.25 行高）是**最强的分段信号**，单凭它就够
            new_para = True
        elif (l["x0"] - left_edge.get(l.get("c", -1), 0.0) > 0.013
              and prev["t"].rstrip().endswith((".", "。", "?", "！", "!", ":", "；", ";"))
              and len(cur) >= 2):
            # 缩进 + 上一行已句末 → 新段；**单独缩进不足以断段**
            # （旧规则导致列表项/悬挂缩进每行都断成一块 → "一排一翻"）
            new_para = True
        elif glued > 0.18 and (l.get("t") or "")[:1].islower() and not prev["t"].rstrip().endswith(
                (".", "。", "?", "！", "!", ":", "；", ";")):
            new_para = False          # 粘连文本的换行只是版心换行，不是新段
        elif gap > h * 0.9 and prev["t"].rstrip().endswith((".", "。", "?", "！", "!", ":")):
            new_para = True
        if _blk_break:
            new_para = True                   # 原 PDF 文本块边界优先级最高（v1.54.0 A2）
        if new_para:
            flush()
            cur = [l]
        else:
            cur.append(l)
    flush()
    # 题注残片必须**在合并之前**定好角色：否则 "VII EVALUATIONS, ALL METHODS)" 会被当成
    # 开口正文，把真正续句（"piecewise-linear power curve…"）抢过去并进题注块。
    mark_caption_runs(blocks)
    # v1.54.0（A2）：干净重抽页的 fitz 文本块边界也是**合并边界** —— 否则题注/公式标签
    # （`▷Compute update,` 这类开口短块）会被 `merge_fragments` 重新并进下一段正文。
    try:
        for _i in range(len(blocks) - 1):
            _la = (blocks[_i].get("_lines") or [{}])[-1].get("_fitz_blk")
            _lb = (blocks[_i + 1].get("_lines") or [{}])[0].get("_fitz_blk")
            if _la is not None and _lb is not None and _la != _lb:
                blocks[_i]["no_merge_after"] = True
    except Exception:
        pass
    merged = blocks
    for _ in range(6):                    # 迭代到不动点（一次合并后可能又露出新的开口块）
        nxt = merge_fragments(merged)
        if len(nxt) == len(merged):
            break
        merged = nxt
    assert len(merged) <= len(blocks), "合并后块数不应增加"
    refine_roles(merged)
    merged = stitch_caption_siblings(merged)   # 通栏题注的左右半行拼回一句（v1.13.0 T11）
    merged = merge_head_fragments(merged)  # 作者带碎片并块（v1.13.0）
    merged = merge_head_rows(merged)      # 首页作者行跨栏合并（W2b）
    merged = merge_heading_continuation(merged)   # 两行小节标题（R13-①，2026-11-03）
    # v1.27.0：通栏段后面紧跟的窄续行并回去（修"摘要被切开"，W32）
    try:
        merged = _merge.merge_span_continuation(merged)
        merged = _merge.merge_open_body_continuation(merged)
        # v1.27.0：竖排比特域表（`SIGN` / `[14:11]` / `EXPONENT HIGH`…）合成一张表
        merged = _merge.merge_bitfield_rows(merged)
    except Exception:
        pass
    # ===== 第四十五轮：给**合并出来**的跨栏续排块补 `cont_cross` 标记 =====
    # `group_lines` 只在"分组时就认出续排"的块上打这个标记；`merge_span_continuation` /
    # `merge_open_body_continuation` 再并出来的跨栏块没有标记，下游 `split_cross_gutter_blocks`
    # 就少了"这是续排、别拆"这个强信号（实测全库仍有 10 页属这一类）。
    # 开关 `ZJNOTE_CONT_CROSS_MARK`（**默认关**：它会改变跨栏拆分判据，需单独 A/B 后才转正）。
    try:
        import os as _os_cc
        if str(_os_cc.environ.get("ZJNOTE_CONT_CROSS_MARK", "0")).strip().lower() in ("1", "true", "yes", "on"):
            _mark_cont_cross(merged, None)   # 行映射用块自带的 `_lines` / `line_ids`
    except Exception:
        pass
    # 第四十四轮 A1：跨栏/横幅拆分**移到 page_blocks 的最后一步**（见那里的注释）——
    # 放在这里会让后面的图卡绑定/表格重排看到"被切开"的中间块，实测 2602.20656 p7
    # 从 4.6 s 涨到 9.8 s（块最终完全相同）。拆分是纯读路径的后置整理，必须排最后。
    # 注意：不要对跨栏块做 bbox 裁剪（`fix_span_bbox` 已弃用）——
    # 裁剪后句矩形会落到块 bbox 之外，G5 立刻红（实测 47 例）；而且"bbox 是并集"
    # 是跨栏合并的正常语义，真正要防的"同一批行被算两次"已由 W2b 的行区间检查覆盖。
    return merged




def _mark_cont_cross(blocks: list[dict], by_n: dict[int, dict] | None = None) -> None:
    """给"合并出来的跨栏续排块"补 `cont_cross`（第四十五轮，开关 `ZJNOTE_CONT_CROSS_MARK`）。

    判据（与 `group_lines` 里打标记的口径一致，全部可测）：
      1. `col == -1`、角色 body、没有 `cont_cross`；
      2. 自己的行里，**有整行落在左半边**、也有**整行落在右半边**（按 0.5 分界）；
      3. 左半的 y 比右半的 y **大**（左栏底部 → 右栏顶部，是续排不是并排）；
      4. 左半最后一行的收尾不是句号、右半第一行以小写字母开头（同一句被栏缝切开）。
    只打标记、不动文本与几何；下游拿它当"别拆"的强信号。
    """
    if not blocks:
        return
    for b in blocks:
        if b.get("cont_cross") or str(b.get("role")) != "body" or b.get("col") != -1:
            continue
        lines = b.get("_lines") or []
        if not lines and by_n:
            lines = [by_n[n] for n in (b.get("line_ids") or []) if n in by_n]
        if len(lines) < 3:
            continue
        left = [l for l in lines if float(l.get("x1", 0)) <= 0.52]
        right = [l for l in lines if float(l.get("x0", 0)) >= 0.48]
        if not left or not right:
            continue
        left.sort(key=lambda l: float(l.get("y0", 0)))
        right.sort(key=lambda l: float(l.get("y0", 0)))
        if float(left[-1].get("y0", 0)) <= float(right[0].get("y0", 0)):
            continue                                   # 左半不在右半下方 ⇒ 可能是并排，不标
        lt = str(left[-1].get("t") or "").rstrip()
        rf = str(right[0].get("t") or "").lstrip()
        if not lt or not rf:
            continue
        if lt.endswith((".", "。", "!", "?", ":", "；", "！", "？", ";")):
            continue
        if not rf[:1].islower():
            continue
        b["cont_cross"] = True
        b["cont_cross_src"] = "merged_pass"


def _split_banner_transitions(blocks: list[dict], all_lines: list[dict] | None = None) -> list[dict]:
    """把"短横幅行 + 长正文行"被**后置合并 pass** 吞掉的块重新切开（第四十四轮 A1b）。

    为什么循环里的断点不够：`group_lines()` 的循环确实在"字号/宽度变化"处断开了，
    但紧随其后的 `merge_fragments` / `merge_open_body_continuation` 只看"上一块没以句号收尾"
    就继续并 —— 于是 FeFET p1 里 `& Genquan Han 1,2`（9.2pt，23 字）+
    `Check for updates`（8.0pt）+ 摘要（10.0pt，66 字/行）又被并成一块 1,239 字的 body。
    用户看到的"摘要混入作者块信息"就是这个。

    判据（保守，只在**明确的前缀**上切）：块内相邻两行的字号差 ≥1.0pt，
    且**前半部分** ≤40 字、**后半部分** ≥60 字 ⇒ 在前半部分末尾切开。
    找不到这样的点就整块不动（零风险）。
    """
    by_n = {l.get("n"): l for l in (all_lines or []) if isinstance(l.get("n"), int)}
    out: list[dict] = []
    for b in blocks:
        lines = b.get("_lines") or []
        if not lines and by_n:
            lines = [by_n[n] for n in (b.get("line_ids") or []) if n in by_n]
        if len(lines) < 3:
            out.append(b)
            continue
        # 第四十四轮修正（para/W2b 门红）：**页首作者带不许拆**。
        # 实测 `2609.30914` / `2610.24328` 首页：拆分会把作者行切成 2 块，而 W2b 要求
        # "首页作者行是 1 个通栏块"。作者行是通栏语义，与正文分栏无关。
        try:
            _y0g = min(float(l.get("y0") or 0) for l in lines)
            _txtg = " ".join((l.get("t") or "").strip() for l in lines)
            if _y0g < 0.30 and (_looks_author_row({"rect": {"y0": _y0g}}, _txtg)
                                or _AFFIL_RE.search(_txtg) or "Member, IEEE" in _txtg):
                out.append(b)
                continue
        except Exception:
            pass
        # ⚠ 一个块里可能**连续**有两处过渡（实测 FeFET p1：`& Genquan Han 1,2` → 徽标 →
        # 摘要三连），所以要把所有合格切点都找出来，不能找到第一个就 break
        # （第一版就是 break，导致"作者尾巴"切出去了、徽标+摘要仍然粘着）。
        # ⚠ 收紧（G 金标 200 页第一次跑出 18 页退化，全部是"切出半句块"）：
        # 只允许在**明确的前缀**后切：①前缀是横幅语义（作者名+上标 / 徽标词 / 极短无句读）；
        # ②后缀首字符是**大写字母或数字**（真句子/编号标题），否则会制造 `fragment_start`。
        _BADGE = re.compile(r"^(Check for updates|Article\b|Received:|Accepted:|Citation:|Published|"
                            r"https?://|doi\b)", re.I)
        _NAME = re.compile(r"[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+")
        # 性能：前缀长度一次算好（原来每个 i 都 join 两遍 ⇒ 大页 O(n²)，实测 2602.20656 p7
        # 从 4.8 s 涨到 9.8 s，虽然块完全相同 —— 这是纯负优化，必须避免）。
        texts = [(l.get("t") or "").strip() for l in lines]
        cum = [0]
        for _t in texts:
            cum.append(cum[-1] + len(_t) + (1 if _t else 0))
        total = cum[-1]
        cuts: list[int] = []
        for i in range(1, len(lines)):
            prev_sz = float(lines[i - 1].get("size") or 0)
            now_sz = float(lines[i].get("size") or 0)
            if abs(now_sz - prev_sz) < 1.0:
                continue
            head = " ".join(texts[:i]).strip()
            tail_first = texts[i]
            tail_len = max(0, total - cum[i])
            if len(head) > 40 or tail_len < 60 or not tail_first:
                continue
            if not (tail_first[:1].isupper() or tail_first[:1].isdigit()):
                continue                       # 后缀是小写开头 ⇒ 真半句，别切
            # 后缀以**章节标签**开头（Abstract / Index Terms / Introduction …）时**不切**：
            # 那是阅读器自己会识别的语义边界；强行切开会让"首页作者带"变成 2 块
            # （实测 `net.collective/2610.24328` 的 W2b 门因此失败）。
            if re.match(r"^(Abstract|ABSTRACT|摘要|Index Terms|Introduction|Keywords)\b",
                        tail_first):
                continue
            head_banner = (bool(_BADGE.match(head)) or bool(_NAME.search(head))
                           or (len(head.split()) <= 6 and not head.rstrip().endswith((".", "。"))))
            if head_banner:
                cuts.append(i)
        if not cuts:
            out.append(b)
            continue
        for a, c in zip([0] + cuts, cuts + [len(lines)]):
            chunk = lines[a:c]
            if not chunk:
                continue
            nb = dict(b)
            nb["_lines"] = chunk
            nb["line_ids"] = [l.get("n") for l in chunk]
            nb["text"] = " ".join((l.get("t") or "").strip() for l in chunk).strip()
            nb["line_from"] = chunk[0].get("n")
            nb["line_to"] = chunk[-1].get("n")
            nb["char_start"] = chunk[0].get("cs")
            nb["char_end"] = chunk[-1].get("ce")
            nb["rect"] = {"x0": min(float(l.get("x0") or 0) for l in chunk),
                          "y0": min(float(l.get("y0") or 0) for l in chunk),
                          "x1": max(float(l.get("x1") or 1) for l in chunk),
                          "y1": max(float(l.get("y1") or 1) for l in chunk)}
            sizes = [float(l.get("size") or 0) for l in chunk]
            nb["size"] = round(sum(sizes) / len(sizes), 1)
            cols = [int(l.get("c", -1)) for l in chunk]
            nb["col"] = max(set(cols), key=cols.count) if cols else -1
            nb["junk"] = bool(len(nb["text"]) < 3
                              or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", nb["text"]))
            out.append(nb)
    for i, b in enumerate(out):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return out


def _split_cross_gutter_blocks(blocks: list[dict], gutter: float | None,
                               all_lines: list[dict] | None = None) -> list[dict]:
    """把"同时含左右两栏行"的块**按侧拆开**（第四十四轮 A1 的最终执行点）。

    为什么必须放在这里：`group_lines()` 在聚块之后还有一串合并 pass
    （`merge_fragments` / `merge_head_rows` / `merge_span_continuation` /
    `merge_open_body_continuation` …），它们按"句子没结束"继续并块，**不看栏**。
    实测 FeFET p1：作者尾巴（右栏）+ `Check for updates`（左栏）+ 摘要（右栏）
    被并成一块 1,239 字的 body —— 用户看到的就是"摘要混入作者块信息"。
    与其在每个 pass 里各加一遍判据（容易漏），不如在出口做一次**统一硬约束**：
    一块里若既有"完全在缝左"的行、又有"完全在缝右"的行，就按相邻同侧行分段拆开；
    只要出现**真正跨缝**的行（通栏元素），整块保持原样（不拆），避免破坏通栏摘要/宽表。
    """
    if not gutter or not blocks:
        return blocks
    g = float(gutter)
    # ⚠ 合并 pass 会**丢掉 `_lines`**（只留 `line_ids`）⇒ 必须按 line_ids 从原始行表重建，
    # 否则这个出口约束对"被合并过的块"完全失效（第一版就是这么白跑的：块数 9→9）。
    by_n = {l.get("n"): l for l in (all_lines or []) if isinstance(l.get("n"), int)}
    out: list[dict] = []
    for b in blocks:
        lines = b.get("_lines") or []
        if not lines and by_n:
            lines = [by_n[n] for n in (b.get("line_ids") or []) if n in by_n]
        if len(lines) < 2:
            out.append(b)
            continue
        # 第四十四轮修正（para/W2b 门红）：**页首作者带不许拆**。
        # 实测 `2609.30914` / `2610.24328` 首页：拆分会把作者行切成 2 块，而 W2b 要求
        # "首页作者行是 1 个通栏块"。作者行是通栏语义，与正文分栏无关。
        try:
            _y0g = min(float(l.get("y0") or 0) for l in lines)
            _txtg = " ".join((l.get("t") or "").strip() for l in lines)
            if _y0g < 0.30 and (_looks_author_row({"rect": {"y0": _y0g}}, _txtg)
                                or _AFFIL_RE.search(_txtg) or "Member, IEEE" in _txtg):
                out.append(b)
                continue
        except Exception:
            pass
        sides = []
        has_span = False
        for l in lines:
            x0, x1 = float(l.get("x0") or 0), float(l.get("x1") or 1)
            if x1 <= g + 0.01:
                sides.append(0)
            elif x0 >= g - 0.01:
                sides.append(1)
            else:
                has_span = True
                sides.append(-1)
        if has_span or 0 not in sides or 1 not in sides:
            out.append(b)
            continue
        runs: list[list[dict]] = []
        for l, sd in zip(lines, sides):
            if runs and runs[-1][0] == sd:
                runs[-1][1].append(l)
            else:
                runs.append([sd, [l]])
        # 第四十四轮修正（reader 门 V1/V3 半句块）：**只在句末/横幅处按侧切**。
        # 实测 `2609.30914` p1：一段正文从左栏末行流到右栏首行（两栏论文的正常续排），
        # 直接按侧切会把句子劈成 "…where BQPhy" | "replaces native Julia…" 两个半句块
        # （V1 跨块断句 2.4% > 2%、V3 半句块 3/17）。判据与"横幅断句"一致：
        # 前半必须以句末标点收尾，或前半本身是横幅（作者/徽标/≤6 词无句读）；否则不切。
        _ok_runs = True
        for k in range(len(runs) - 1):
            _head_txt = " ".join((l.get("t") or "").strip() for l in runs[k][1]).strip()
            if _head_txt.endswith((".", "。", "!", "?", ":", ";", "！", "？", "；")):
                continue
            # 横幅长度必须**短**（≤60 字）——不加这条，一句 600 字的正文里只要出现两个
            # 连续首字母大写的词（"Julia Solvers"）就会被判"横幅"，仍然切出半句块（实测 `2609.30914` p1）。
            _is_banner = len(_head_txt) <= 60 and (
                len(_head_txt.split()) <= 8
                or bool(re.search(r"(Check for updates|Article|Received|Accepted|Citation)", _head_txt)))
            if not _is_banner:
                _ok_runs = False
                break
        if not _ok_runs:
            out.append(b)
            continue
        left_edge2 = {}
        for _, chunk in runs:
            sub = [dict(b) for _ in (0,)]
            nb = dict(b)
            nb.pop("_lines", None)
            nb["_lines"] = chunk
            nb["line_ids"] = [l.get("n") for l in chunk]
            nb["text"] = " ".join((l.get("t") or "").strip() for l in chunk).strip()
            nb["line_from"] = chunk[0].get("n")
            nb["line_to"] = chunk[-1].get("n")
            nb["char_start"] = chunk[0].get("cs")
            nb["char_end"] = chunk[-1].get("ce")
            nb["rect"] = {"x0": min(float(l.get("x0") or 0) for l in chunk),
                          "y0": min(float(l.get("y0") or 0) for l in chunk),
                          "x1": max(float(l.get("x1") or 1) for l in chunk),
                          "y1": max(float(l.get("y1") or 1) for l in chunk)}
            cols = [int(l.get("c", -1)) for l in chunk]
            nb["col"] = max(set(cols), key=cols.count) if cols else -1
            nb["junk"] = bool(len(nb["text"]) < 3
                              or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", nb["text"]))
            out.append(nb)
    for i, b in enumerate(out):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return out


def merge_heading_continuation(blocks: list[dict]) -> list[dict]:
    """把"小节标题的第二行"从后面那个正文块里剥回来（v1.15.0，R13-①）。

    实测 2609.36111 p1 右栏：
      y=0.798  `II. BACKGROUND AND CURRENT MEMORY`      （自己成块 → heading）
      y=0.813  `CONTROLLER VERIFICATION CHALLENGES`      （被并进下一块 → body 开头）
      y=0.835  `In a classical pre-silicon verification flow, …`
    结果标题只剩半句、正文块以一句全大写开头，读者看到的就是"标题断了"。

    判据（保守）：紧邻（同栏、y 间隙 ≤2.5% 页高）、下一块首行**全大写**（≥85%）、
    不长（≤80 字）、行首与标题行首对齐（±2%）、且不以句末标点收尾。
    """
    out: list[dict] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if b.get("role") == "heading" and nxt and nxt.get("role") == "body":
            try:
                hlines = b.get("_lines") or []
                nlines = nxt.get("_lines") or []
                if hlines and len(nlines) >= 2:
                    first = (nlines[0].get("t") or "").strip()
                    hr = b.get("rect") or {}
                    nr = nxt.get("rect") or {}
                    same_col = int(b.get("col", -1)) == int(nxt.get("col", -2))
                    close = float(nr.get("y0", 1)) - float(hr.get("y1", 0)) <= 0.025
                    aligned = abs(float(nlines[0].get("x0", 0)) - float(hlines[0].get("x0", 1))) <= 0.02
                    caps = _caps_ratio(first) >= 0.85
                    okline = (first and len(first) <= 80 and len(first.split()) >= 2
                              and not first.endswith((".", "。", "!", "！", "?", "？")))
                    if same_col and close and aligned and caps and okline:
                        b["text"] = (b.get("text") or "").strip() + " " + first
                        b["line_to"] = nlines[0].get("n", b.get("line_to"))
                        b["line_ids"] = list(b.get("line_ids") or []) + [nlines[0].get("n")]
                        b["rect"] = {"x0": min(float(hr.get("x0", 0)), float(nlines[0].get("x0", 0))),
                                     "y0": float(hr.get("y0", 0)),
                                     "x1": max(float(hr.get("x1", 1)), float(nlines[0].get("x1", 1))),
                                     "y1": max(float(hr.get("y1", 0)), float(nlines[0].get("y1", 0)))}
                        left = nxt.get("text") or ""
                        if left.startswith(first):
                            nxt["text"] = left[len(first):].lstrip()
                        nxt["_lines"] = nlines[1:]
                        nxt["line_from"] = nlines[1].get("n", nxt.get("line_from"))
                        nxt["char_start"] = nlines[1].get("cs", nxt.get("char_start"))
            except Exception:
                pass
        out.append(b)
        i += 1
    return out


def _rebuild_block_from_lines(b: dict) -> None:
    """按 (y, x) 重排 `_lines` 并重建文本/包围盒/行号（题注拼接用）。"""
    lines = sorted(b.get("_lines") or [],
                   key=lambda l: (round(float(l.get("y0", 0)), 4), float(l.get("x0", 0))))
    b["_lines"] = lines
    b["line_ids"] = [l.get("n") for l in lines if l.get("n") is not None]
    b["text"] = " ".join((l.get("t") or "").strip() for l in lines if (l.get("t") or "").strip())
    if lines:
        b["rect"] = {"x0": min(float(l.get("x0", 0)) for l in lines),
                     "x1": max(float(l.get("x1", 1)) for l in lines),
                     "y0": min(float(l.get("y0", 0)) for l in lines),
                     "y1": max(float(l.get("y1", 1)) for l in lines)}
        b["char_start"] = min(int(l.get("cs", 0)) for l in lines)
        b["char_end"] = max(int(l.get("ce", 0)) for l in lines)
    b.pop("cont_in", None)
    b.pop("cont_kind", None)



def stitch_caption_siblings(blocks: list[dict]) -> list[dict]:
    """把**通栏题注**被栏缝切开的多个半行拼回一句（v1.13.0，T11）。

    症状（视觉验收实测）：
      · 2609.30914 p4：`Fig. 1. … framework. A` 之后直接接 `across all language bindings…`，
        中间半行（右栏那句 `single C++ implementation … and shared`）跑到正文里 —— 题注断句、词序错；
      · 2401.02669 p3：`Figure 2. Resource` / `under-utilization` / `across instances in a cluster`
        被切成三片，中间那片还落在 table 块里。
    做法：**按基线整行拼**。同一基线上字号相同的碎片先收集、判相邻（每段缝隙 ≤ 0.02 页宽），
    全部相邻才真搬（否则一行都不动，宁可不拼），搬完按 (y, x) 重排。
    """
    if not blocks:
        return blocks
    caps = [b for b in blocks if b.get("role") == "caption" and (b.get("_lines") or [])]
    for cap in caps:
        for anchor in list(cap.get("_lines") or []):
            ay, asz = float(anchor.get("y0", 0)), float(anchor.get("size", 0))
            picked: list[tuple[dict, dict]] = []          # (块, 行)
            for other in blocks:
                if other is cap or other.get("role") == "title":
                    continue
                for l in (other.get("_lines") or []):
                    if l is anchor or abs(float(l.get("y0", 0)) - ay) > 0.004:
                        continue
                    if abs(float(l.get("size", 0)) - asz) > 0.6:
                        continue
                    txt_l = (l.get("t") or "").strip()
                    # 只认"句子碎片"：小写/逗号开头，或无数字的纯文字行
                    if not (txt_l[:1].islower() or txt_l[:1] in ",;"
                            or (not any(ch.isdigit() for ch in txt_l) and " " in txt_l)):
                        continue
                    picked.append((other, l))
            if not picked:
                continue
            row = [anchor] + [l for _, l in picked]
            row.sort(key=lambda l: float(l.get("x0", 0)))
            gaps = [float(b2.get("x0", 0)) - float(a2.get("x1", 1)) for a2, b2 in zip(row, row[1:])]
            if any(g > 0.02 for g in gaps):        # 中间断了 → 一行都不搬
                continue
            for other, l in picked:
                other["_lines"].remove(l)
                cap["_lines"].append(l)
                if not other["_lines"]:
                    blocks = [b for b in blocks if b is not other]
                else:
                    _rebuild_block_from_lines(other)
        _rebuild_block_from_lines(cap)
    return blocks


def _join_flow_run(run: list[dict], gutter: float) -> dict:
    """一条"通栏行"的若干片段：判定能否合回一行，能就返回合并后的行，否则返回首片段。"""
    if len(run) < 2:
        return run[0]
    x0 = min(float(q.get("x0", 0)) for q in run)
    x1 = max(float(q.get("x1", 1)) for q in run)
    y0 = min(float(q.get("y0", 0)) for q in run)
    txt = " ".join(str(q.get("t") or "").strip() for q in run if str(q.get("t") or "").strip())
    letters = sum(1 for ch in txt if ch.isalpha())
    digits = sum(1 for ch in txt if ch.isdigit())
    n = max(1, len(txt))
    if y0 < 0.035:                       # 页眉（刊名缩写 | 标题缩写）不是通栏续接
        return run[0]
    # ⓪ **行尾连字符 ⇒ 这是"栏内换行"，不是通栏行被切开**（第四十四轮 A5j）。
    # 现场（FeFET p1）：左栏末行 `… require real-time and accu-` 与右栏首行 `accumulatecomputa…`
    # 同基线、两截都贴着缝 ⇒ 旧判据（touch）把两条**栏内行**并成一条通栏行，
    # 于是出现 `tation, and intelligent manufacturing … accu- accumulatecomputa` 这种
    # 跨栏半句块（用户反馈 ③"段落被切断"的现场之一）。
    # 判据：左片段以 `-` 收尾 = 换行连字符；通栏行被切开时不会在缝前留连字符。
    if str(run[0].get("t") or "").rstrip().endswith("-"):
        return run[0]
    straddle = any(float(q.get("x0", 0)) < gutter - 0.005
                   and float(q.get("x1", 1)) > gutter + 0.005 for q in run)
    touch = (abs(float(run[0].get("x1", 0)) - gutter) <= 0.02
             and abs(float(run[-1].get("x0", 1)) - gutter) <= 0.02)
    margins = x0 <= 0.13 and x1 >= 0.87 and (x1 - x0) >= 0.55
    ok = False
    if straddle and letters / n >= 0.5 and digits / n <= 0.25:
        ok = True                       # 有片段骑在缝上：只有通栏行才这样
    elif (x1 - x0) >= 0.55 and touch:
        ok = True                       # 左右两截都贴着缝
    elif margins and letters / n >= 0.62 and digits / n <= 0.15:
        ok = True                       # 整幅宽 + 左右贴页面边界 + 像正文
    if not ok:
        return run[0]
    out = dict(run[0])
    out.update({"t": txt, "x0": x0, "x1": x1, "y0": y0,
                "y1": max(float(q.get("y1", 0)) for q in run),
                "cs": min(int(q.get("cs", 0) or 0) for q in run),
                "ce": max(int(q.get("ce", 0) or 0) for q in run),
                "c": -1})
    return out


def reorder_lines_in_band(lines: list[dict], gx: float, band: tuple[float, float],
                          *, min_side: int = 3) -> list[dict]:
    """**band 内双栏重排**：只在"已验明栏缝的那个纵向窗口"里把左右栏分开排（B-3）。

    为什么需要（用户报的"跨栏揉合"，实测 `low-power-edge-detection…` p1）：
      版式是"通栏标题 + 作者块 + 双栏正文"，`cols.kind` 判成 `one`（页首通栏把整页栏缝堵住），
      `body_gutter=0.505` 只被用来**切行**、没被用来**重排** ⇒ 块顺序仍是"按行跨栏"，
      于是出现「…require real-time and accu- **accumulate**computations,greatlyacc…」
      这种左右栏粘字，以及摘要与作者块串味（阅读器 ④a/④b）。

    做法（**只改顺序，不改任何角色/合并判据**）：
      1. 取 y 中心落在 `band` 内的行；
      2. 左右栏各需 ≥`min_side` 行，且 band 内**不许有跨缝行**（有就说明这不是双栏带）——
         任意一条不满足就原样返回（宁可不改，也不要改错）；
      3. band 内按"整条左栏（按 y）→ 整条右栏（按 y）"排列，band 外的行保持原位与原序。
    开关：`ZJNOTE_BAND_REORDER=1`（默认关，由调用方判定）。
    """
    if not lines or not band:
        return lines
    try:
        lo, hi = float(band[0]), float(band[1])
    except Exception:
        return lines
    inside: list[tuple[int, dict]] = []
    outside: list[tuple[int, dict]] = []
    for i, l in enumerate(lines):
        yc = (float(l.get("y0", 0)) + float(l.get("y1", 0))) / 2.0
        (inside if lo - 0.012 <= yc <= hi + 0.012 else outside).append((i, l))
    if len(inside) < 2 * min_side:
        return lines
    def _is_left(l):
        return float(l.get("x1", 0)) <= gx + 1e-3

    def _is_right(l):
        return float(l.get("x0", 0)) >= gx - 1e-3

    def _is_cross(l):
        return (not _is_left(l)) and (not _is_right(l))

    # 跨缝行（通栏行）**不是"别动"的理由，而是"带内分段"的分隔符**：
    # 实测 FF p1 的 band[0.66,0.91] 里恰好有 4 条通栏行（表格/图注那种整幅行），
    # 若"有跨缝行就整页不动"，这类页永远修不好。因此按 y 扫一遍：
    # 每遇到一条跨缝行就把当前子带（整条左栏 → 整条右栏）吐出来，再吐这条通栏行。
    _key = lambda p: (float(p[1].get("y0", 0)), float(p[1].get("x0", 0)))   # noqa: E731
    ordered: list[dict] = []
    sub: list[dict] = []
    # 中位字号：`_role_of` 判 heading 需要"比正文大"，没有中位数就没法判。
    try:
        _sizes = sorted(float(l.get("size") or 0) for _, l in inside if l.get("size"))
        _med = _sizes[len(_sizes) // 2] if _sizes else 0.0
    except Exception:
        _med = 0.0

    def _band_is_meta(band_lines: list[dict]) -> bool:
        """该子带是不是**元信息带**（机构/联系/参考文献/题注）——是的话不许按栏重排。

        现场（第四十五轮 B-3 实测 `low-power-edge-detection…` p1）：页脚那条 band 里
        每条行是一个机构（`1 Hangzhou Institute…` / `2 Faculty…` / `3 Research Center…`），
        按栏重排后 4 条**并成了一个 `body` 块**，机构行逐条成卡的形态被破坏
        （role 也跟着变成 body，等于把"机构行不译"的约定冲掉）。
        判据用**内容角色的多数票**，与 `_role_of` 同源，不看几何顺序 —— 这样
        "作者/机构带"无论被排到哪儿都不会被当成正文带。
        """
        if not band_lines:
            return False
        _meta = 0
        for l in band_lines:
            t = str(l.get("text") or "").strip()
            if not t:
                continue
            try:
                r = _role_of(t, float(l.get("size") or 0), _med)
            except Exception:
                r = ""
            if r in ("affiliation", "contact", "reference", "caption", "title", "heading"):
                _meta += 1
        return _meta >= max(1, int(0.5 * len(band_lines)))

    def _is_meta_line(l: dict) -> bool:
        """单行是不是元信息（机构/联系/参考文献/题注/标题）。

        为什么按**行**判、而不是按子带整体判：本次实测的退化是"3 条机构行被并成一块"，
        它们位于 band 边缘、和正文行混在同一子带里，按子带整体判会漏。按行判之后，
        这类行当作**分隔符**（与跨缝行同处理）：它会先把当前子带吐出来、再把自己按原序吐出，
        于是机构行之间的"每行一块"边界得以保留 —— 角色判据（`_role_of`）也就不会被合并动作打破。
        """
        t = str(l.get("text") or "").strip()
        if not t:
            return False
        try:
            r = _role_of(t, float(l.get("size") or 0), _med)
        except Exception:
            return False
        return r in ("affiliation", "contact", "reference", "caption", "title")

    def _flush() -> None:
        if not sub:
            return
        if _band_is_meta(sub):
            ordered.extend(sorted(sub, key=lambda l: (float(l.get("y0", 0)), float(l.get("x0", 0)))))
            sub.clear()
            return
        _l = [l for l in sub if _is_left(l)]
        _r = [l for l in sub if _is_right(l)]
        _c = [l for l in sub if _is_cross(l)]
        if len(_l) < min_side or len(_r) < min_side:
            ordered.extend(sorted(sub, key=lambda l: (float(l.get("y0", 0)), float(l.get("x0", 0)))))
        else:
            _sorted = (sorted(_l, key=lambda l: (float(l.get("y0", 0)), float(l.get("x0", 0))))
                       + sorted(_r, key=lambda l: (float(l.get("y0", 0)), float(l.get("x0", 0))))
                       + sorted(_c, key=lambda l: (float(l.get("y0", 0)), float(l.get("x0", 0)))))
            # **稳定重排**：元信息行（机构/联系/文献/题注）**钉在原槽位**，只用排好的正文行
            # 依次填空。为什么必须这样：实测 `low-power-edge-detection… p1` 页脚那三条
            # "每行一个机构"的行，整带重排后会变成**相邻**，`group_lines` 就把它并成一块，
            # 合并文本的句号数 ≥3 使 affiliation 判据失效 ⇒ 整块被判 body（机构行被当正文送翻译）。
            # 钉住槽位后，机构行之间的原有间隔（以及"每行一块"的边界）不受重排影响。
            _meta_slots = [i for i, l in enumerate(sub) if _is_meta_line(l)]
            if not _meta_slots:
                ordered.extend(_sorted)
            else:
                _prose = [l for l in _sorted if not _is_meta_line(l)]
                _pi = 0
                _rebuilt: list[dict] = []
                for i, _orig in enumerate(sub):
                    if _is_meta_line(_orig):
                        _rebuilt.append(_orig)          # 元信息行原位不动
                    elif _pi < len(_prose):
                        _rebuilt.append(_prose[_pi])
                        _pi += 1
                    else:                                # 理论上不会发生，保底
                        _rebuilt.append(_orig)
                _rebuilt.extend(_prose[_pi:])
                ordered.extend(_rebuilt)
        sub.clear()

    for _i, l in sorted(inside, key=_key):
        if _is_cross(l) or _is_meta_line(l):
            _flush()
            ordered.append(l)
        else:
            sub.append(l)
    _flush()
    first = min(i for i, _ in inside)
    out = [l for i, l in outside if i < first]
    out.extend(ordered)
    out.extend(l for i, l in outside if i > first)
    return out


def merge_gutter_flow_lines(lines: list[dict], gutter: float) -> list[dict]:
    """把**通栏行**里被栏缝切开的片段合回一条（v1.15.0，R13-1）。

    背景（用户报的 R13-①，2609.36111 p1）：标题/作者行/摘要都是整幅通栏，但 pdfplumber 的
    字符流不带空格，切词后按栏缝分组，**一行就被拆成三条 line 记录**：
      左 `Abstract —External memory interfaces (such as`  (x 0.103–0.428)
      中 `LPDDR5/4`                                       (x 0.432–0.509，骑在缝上)
      右 `and DDR5) are essential components …`            (x 0.512–0.897)
    再往下按栏分组 → 左半块 + 右半块，读起来是"摘要被排成双栏、句子读不通"。

    做法（**按基线聚行，不跨行**）：同一基线的相邻片段，间隙 <1% 页宽即视为同一行被切开；
    再要求满足任一"通栏证据"（见 `_join_flow_run`）：骑缝 / 两截贴缝 / 整幅宽且贴页面边界。
    真实双栏正文行的间隙 ≥1.7% 页宽（518 样本 p05=1.95%），第一条就把它们挡住了。

    顺序：**保留原始行序**（`_idx`）。按 y 重排成行优先会让 `group_lines` 看到左右栏交替的
    序列、把每行都判成独立块（实测 Piper p2 从 17 块炸到 68 块）。
    """
    if not lines:
        return lines
    for i, l in enumerate(lines):
        l.setdefault("_idx", i)
    order = sorted(lines, key=lambda l: float(l.get("y0", 0)))
    rows: list[list[dict]] = []
    for l in order:
        if rows and abs(float(l.get("y0", 0)) - float(rows[-1][0].get("y0", 0))) <= 0.004:
            rows[-1].append(l)
        else:
            rows.append([l])
    merged: list[dict] = []
    for row in rows:
        row.sort(key=lambda l: float(l.get("x0", 0)))
        runs: list[list[dict]] = [[row[0]]]
        for l in row[1:]:
            prev = runs[-1][-1]
            gap = float(l.get("x0", 1)) - float(prev.get("x1", 0))
            same = abs(float(l.get("size", 0) or 0) - float(prev.get("size", 0) or 0)) <= 0.6
            if gap < 0.010 and same:
                runs[-1].append(l)
            else:
                runs.append([l])
        # v1.37.0（R5）：**不合并也不许丢行**。
        # `_join_flow_run` 判定"不是通栏续接"时返回 `run[0]`，旧写法直接把它 extend 进结果，
        # 于是同一基线上的其余片段**被静默丢弃**（实测《Parrot》p1 标题后半句
        # `Visual Instruction Tuning` 整段消失，reading 侧只剩 "Parrot: Multilingual"）。
        for run in runs:
            _j = _join_flow_run(run, gutter)
            if len(run) > 1 and _j is run[0]:
                merged.extend(run)          # 没有合并 → 原样保留全部片段
            else:
                merged.append(_j)
    merged.sort(key=lambda l: int(l.get("_idx", 0)))
    for k, l in enumerate(merged):
        l["n"] = k
        l.pop("_idx", None)
    return merged


AUTHOR_ROLES = {"contact", "affiliation"}
TOPBAND_Y1 = 0.40


_AUTHORISH_RE = re.compile(
    r"^(?:[A-Z][a-zA-Z.\\-]*)(?:\\s+[A-Z][a-zA-Z.\\-]*){0,3}$|"
    r"^(?:Alibaba|Microsoft|Google|Meta|Baidu|Tencent|Huawei|NVIDIA|Intel|IBM|"
    r"University|Institute|Group|Lab)$", re.I)


def _name_token_ratio(text: str) -> float:
    """人名/机构串的"像名字"比例：逐词看是否 NameCase 或机构词。

    作者网格的续行常是 `Alibaba Group Li Zhigang Ji Group Shanghai Jiao Tong University`
    这种纯名字/机构堆叠；正文段的单词里总有动词/介词（小写），比例会明显更低。
    """
    toks = [t for t in re.split(r"\s+", (text or "").strip()) if t]
    if not toks:
        return 0.0
    good = 0
    for t in toks:
        if re.fullmatch(r"[A-Z][a-zA-Z.\-]*", t) or re.fullmatch(r"[A-Z]{2,}", t):
            good += 1
        elif t.lower() in ("group", "university", "institute", "lab", "inc", "ltd", "of",
                           "and", "the", "dept", "department"):
            good += 1
    return good / len(toks)


def merge_head_fragments(blocks: list[dict]) -> list[dict]:
    """把首页作者带里的**碎片块**并进作者/机构块（v1.13.0，视觉验收修复）。

    实测 `2401.02669` p1：四列作者网格被切成 `Wencong` / `Alibaba` / `Zhipeng` /
    `Alibaba` / `Shen Alibaba Yong Alibaba` 五张碎片卡（视觉专员判"首页信息区碎片化"）。
    判据（宁可少并不可错并）：单行、≤3 词、≤30 字、无句末标点、位于页首 35% 带内；
    并进同带内最靠上的 contact/affiliation 块，重复内容直接丢。
    """
    if not blocks:
        return blocks

    def _frag(b) -> bool:
        t = (b.get("text") or "").strip()
        if not t or "\n" in t or len(t) > 40 or len(t.split()) > 4:
            return False
        if t.endswith((".", "。", "!", "？", "?")):
            return False
        return float((b.get("rect") or {}).get("y0") or 1) <= 0.35

    head = [b for b in blocks
            if b.get("role") in ("contact", "affiliation") and not b.get("junk")
            and float((b.get("rect") or {}).get("y0") or 1) <= 0.35]
    if not head:
        return blocks
    head.sort(key=lambda b: float((b["rect"] or {}).get("y0") or 0))
    keep = head[0]
    drop: set[int] = set()
    for b in blocks:
        if b is keep or b.get("junk") or not _frag(b):
            continue
        t = (b.get("text") or "").strip()
        if t.lower() in (keep.get("text") or "").lower():
            b["junk"] = True
            drop.add(id(b))
            continue
        keep["text"] = ((keep.get("text") or "") + "\n" + t).strip()
        # ===== 第四十五轮：**并文本必须同时并几何与行号** =====
        # 现场（`ic.general/intelligent-computing… p1`）：作者带碎片（`REVIEW` + 作者 + 引用串）
        # 被并进第一块后，文本涨到 150 字，而 `rect` 还是第一行那 0.066 页宽、`line_ids` 只有 1 条
        # ——全库扫出 **112 块 / 103 页**"文本 ≥80 字但宽 <0.12 页"的自相矛盾块，
        # 前端热区/锚点全会落到错位置。旧写法只拼 text，几何与行号不动。
        _kr = keep.get("rect") or {}
        _br = b.get("rect") or {}
        _mg_on2 = str(__import__("os").environ.get("ZJNOTE_META_GEOM", "1")).strip().lower() in ("1","true","yes","on")
        if _kr and _br and _mg_on2:
            keep["rect"] = {"x0": min(float(_kr.get("x0", 0)), float(_br.get("x0", 0))),
                            "y0": min(float(_kr.get("y0", 0)), float(_br.get("y0", 0))),
                            "x1": max(float(_kr.get("x1", 1)), float(_br.get("x1", 1))),
                            "y1": max(float(_kr.get("y1", 1)), float(_br.get("y1", 1)))}
        _ids = list(keep.get("line_ids") or [])
        for _n in (b.get("line_ids") or []):
            if _n not in _ids:
                _ids.append(_n)
        if _ids:
            keep["line_ids"] = _ids
            keep["line_from"] = min(_ids, key=lambda x: int(x))
            keep["line_to"] = max(_ids, key=lambda x: int(x))
        if keep.get("col", "") != b.get("col", keep.get("col")):
            keep["col"] = -1                     # 跨多列拼起来的块按通栏处理
        b["junk"] = True
        drop.add(id(b))
    out = [b for b in blocks if id(b) not in drop]
    for i, b in enumerate(out):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return out


def merge_head_rows(blocks: list[dict]) -> list[dict]:
    """首页**整个作者/机构区**合并成一个通栏块（v1.10.0，W2b）。

    现象（`2609.30914` p1）：作者区是 3 列网格，栏缝扫描把它切成多块：
    左半/右半各一块（y 0.224–0.285），第二行又各一块（y 0.303–0.363）。
    每块里都带同一串机构文本 → 译文侧出现两张卡、机构串重复一遍，
    读者看到的就是"作者块在左栏和右栏分别出现"（视觉专员实测：卡2/卡3 各重复一次）。

    做法：把页首带（y0 ≤ 0.35）里所有 contact/affiliation 块**整体合并成一块**，
    按 (y, x) 阅读顺序拼文本，并对**重复的行**（同一串机构/邮箱被栏缝各抓一次）去重。
    合并块 `col=-1`（通栏）、打 `head_row`。
    """
    if not blocks:
        return blocks
    def _has_section_label(b: dict) -> bool:
        """块里是否含"Abstract/Introduction…"这类独占节标签行。

        v1.37.0（R3a 收口）：含节标签的块**不参与作者区合并**，否则合并后的块文本里
        会留下 "…\nAbstract\n…"（摘要标题被吞），而合并块又没有 `_lines`，只能靠文本
        兜底拆，拆出来的标题矩形是父块的整幅宽（错位）。
        """
        # ⚠ 收窄（v1.37.0 回归修复）：只有"**整块就是**一个节标签"时才排除，
        # 不再"含节标签就排除"。否则"作者行 + Abstract 混在一块"的页面会被拆成 3 个作者块
        # （实测 `net.dc-network/2609.15889` p1 → para 门 W2b 红：作者行应 1 个通栏块）。
        t = str(b.get("text") or "").strip()
        return "\n" not in t and _is_section_label(t)

    head = [b for b in blocks
            if b.get("role") in AUTHOR_ROLES
            and not _has_section_label(b)
            and float((b.get("rect") or {}).get("y0") or 1) <= TOPBAND_Y1]
    if len(head) < 2:
        return blocks
    head.sort(key=lambda b: (round(float((b.get("rect") or {}).get("y0") or 0), 3),
                             float((b.get("rect") or {}).get("x0") or 0)))
    keep = head[0]
    # 文本：按阅读顺序拼，并去掉**重复行**（同一机构串被左右两栏各抓一次）
    seen: set[str] = set()
    segs: list[str] = []
    for b in head:
        for line in (b.get("text") or "").split("\n"):
            t = " ".join(line.split())
            if not t:
                continue
            key = "".join(t.lower().split())
            if key in seen:
                continue
            seen.add(key)
            segs.append(t)
    keep["text"] = "\n".join(segs)
    keep["rect"] = {"x0": min((b["rect"] or {}).get("x0", 0) for b in head),
                    "x1": max((b["rect"] or {}).get("x1", 1) for b in head),
                    "y0": min((b["rect"] or {}).get("y0", 0) for b in head),
                    "y1": max((b["rect"] or {}).get("y1", 1) for b in head)}
    keep["col"] = -1
    keep["head_row"] = True
    keep["head_merged"] = len(head)
    # ===== 第四十五轮：**并块必须并行号**（否则 `repair_geometry` 会把矩形缩回第一块）=====
    # 现场（`ic.general/intelligent-computing… p1 b1`）：作者带 3~5 块并进来、文本 150 字，
    # 但 `line_ids` 只有第一块的 1 条 ⇒ `repair_geometry` 用那 1 行的 bbox 覆盖 rect
    # ⇒ 出现"150 字的块只有 0.066 页宽"的自相矛盾块（全库 112 块/103 页同族）。
    _hids: list[int] = []
    _mg_on = str(__import__("os").environ.get("ZJNOTE_META_GEOM", "1")).strip().lower() in ("1","true","yes","on")
    for _hb in (head if _mg_on else ()):
        for _n in (_hb.get("line_ids") or []):
            if _n not in _hids:
                _hids.append(_n)
    if _hids:
        keep["line_ids"] = _hids
        keep["line_from"] = min(_hids, key=lambda x: int(x))
        keep["line_to"] = max(_hids, key=lambda x: int(x))
    drop = {id(b) for b in head[1:]}
    kept = [b for b in blocks if id(b) not in drop]
    for i, b in enumerate(kept):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return kept


def fix_span_bbox(blocks: list[dict]) -> list[dict]:
    """跨栏块（col=-1）的 bbox 不许覆盖别的正文块（v1.10.0）。

    实测 `2609.30914` p1 有个 `col=-1` 的 body 块 bbox 是 y 0.412–0.907、x 全页宽 ——
    它把两栏正文都"盖住"了（并不是真的通栏段落），点它时锚点会落到页中央。
    规则：col=-1 且 y 跨度 >0.5 页高、同时又与 ≥2 个其它 body 块 bbox 明显重叠 ⇒
    只保留**首个行片段**的矩形（用 `_lines` 不可得时退化为原 bbox 的上半）。
    """
    for b in blocks:
        r = b.get("rect") or {}
        if b.get("col") != -1 or b.get("role") != "body":
            continue
        h = float(r.get("y1", 0)) - float(r.get("y0", 0))
        if h <= 0.35:
            continue
        others = [o for o in blocks if o is not b and o.get("role") == "body"
                  and float((o.get("rect") or {}).get("y1", 0)) > float(r.get("y0", 0))
                  and float((o.get("rect") or {}).get("y0", 1)) < float(r.get("y1", 1))]
        if len(others) >= 2:
            b["rect"] = {**r, "y1": round(float(r.get("y0", 0)) + min(h, 0.12), 4)}
            b["span_fixed"] = True
    return blocks


def assemble_title(lines: list[dict]) -> tuple[dict | None, list[dict]]:
    """从**行**装配标题（不依赖"已是 heading 的块"）。

    实测教训：`Cross-Backend QIEO…` 标题被切成 3 段，中间那段被归为 body，
    按"合并 heading 块"只会拼出 "Cross-Backend OpenMP 5, CUDA,"（丢词）。
    正确特征：页首（y0<0.25）且字号 ≥ 本页最大字号 88% 的所有行，按阅读顺序拼。
    """
    if not lines:
        return None, lines
    sizes = sorted(float(l.get("size") or 0) for l in lines)
    if not sizes:
        return None, lines
    mx = sizes[-1]
    med_size = sizes[len(sizes) // 2]
    # 关键：只有当"最大字号明显大于正文中位字号"时才可能存在标题。
    # 否则正文页（全是 10pt）会把首行误判成标题——实测 p2 首行被当 title。
    if mx < 13 or mx < med_size * 1.15:
        return None, lines
    cand = [l for l in lines
            if float(l.get("size") or 0) >= 0.88 * mx and float(l["y0"]) < 0.25]
    if not cand:
        return None, lines
    cand.sort(key=lambda l: (float(l["y0"]), float(l["x0"])))
    text = " ".join((l.get("t") or "").strip() for l in cand).strip()
    if len(text) < 8:
        return None, lines
    rect = {"x0": min(l["x0"] for l in cand), "y0": min(l["y0"] for l in cand),
            "x1": max(l["x1"] for l in cand), "y1": max(l["y1"] for l in cand)}
    title = {"block_id": "b0", "role": "title", "text": text,
             "line_from": cand[0].get("n"), "line_to": cand[-1].get("n"),
             "line_ids": [l.get("n") for l in cand if isinstance(l.get("n"), int)],
             "char_start": cand[0].get("cs"), "char_end": cand[-1].get("ce"),
             "rect": rect, "size": round(mx, 1), "col": -1, "order": 0, "junk": False,
             "sentences": [{"i": 0, "text": text, "from": cand[0].get("cs", 0),
                            "to": cand[-1].get("ce", len(text)),
                            "line_from": cand[0].get("n"), "line_to": cand[-1].get("n"),
                            "rects": [{"x0": round(rect["x0"], 4), "y0": round(rect["y0"], 4),
                                       "x1": round(rect["x1"], 4), "y1": round(rect["y1"], 4)}]}]}
    rest = [l for l in lines if l not in cand]
    return title, rest


def merge_title_blocks(blocks: list[dict]) -> list[dict]:
    """把页首**所有**连续的 heading 块合并成一个标题块。

    实测问题：`Cross-Backend QIEO: Universal Runtime Portability across /
    OpenMP 5, CUDA, HIP, and Multi-Language Interfaces` 被切成 3 个 heading 块，
    旧实现只合并前两块 → 标题变成 "Cross-Backend OpenMP 5, CUDA,"（丢词）。
    这里改成：从第 0 块起，凡 heading 且字号相近就一路并下去。
    """
    if not blocks or blocks[0].get("role") != "heading":
        return blocks
    base_size = float(blocks[0].get("size") or 0)
    group = [blocks[0]]
    for b in blocks[1:]:
        if b.get("role") != "heading":
            break
        if abs(float(b.get("size") or 0) - base_size) > 3:
            break
        if (b.get("rect") or {}).get("y0", 1) > 0.45:
            break
        group.append(b)
    if len(group) == 1:
        return blocks
    rects = [g["rect"] for g in group]
    merged = {
        "block_id": group[0]["block_id"], "role": "title",
        "text": " ".join(g["text"].strip() for g in group).strip(),
        "line_from": group[0]["line_from"], "line_to": group[-1]["line_to"],
        "line_ids": [li for g in group for li in (g.get("line_ids") or [])],
        "char_start": group[0]["char_start"], "char_end": group[-1]["char_end"],
        "rect": {"x0": min(r["x0"] for r in rects), "y0": min(r["y0"] for r in rects),
                 "x1": max(r["x1"] for r in rects), "y1": max(r["y1"] for r in rects)},
        "size": base_size, "col": group[0].get("col", -1), "order": 0, "junk": False,
        "_lines": [l for g in group for l in (g.get("_lines") or [])],
        "_sep": " ",
        "_spans": [sp for g in group for sp in (g.get("_spans") or [])],
    }
    return [merged] + blocks[len(group):]


def page_text_from_blocks(blocks: list[dict]) -> str:
    return "\n\n".join(b["text"] for b in blocks)


def infer_columns(lines: list[dict]) -> dict:
    """旧版行（无 cols_json）按几何现算栏结构，保证阅读器行为一致。"""
    if not lines:
        return {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}], "inferred": True}
    narrow = [l for l in lines if (l["x1"] - l["x0"]) < 0.5]
    left = [l for l in lines if l["x1"] < 0.55]
    right = [l for l in lines if l["x0"] > 0.45]
    is_two = (len(narrow) >= 0.6 * len(lines) and len(left) >= 0.15 * len(lines)
              and len(right) >= 0.15 * len(lines))
    if not is_two:
        return {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}], "inferred": True}
    gap = 0.5
    if left and right:
        gap = round((max(l["x1"] for l in left) + min(l["x0"] for l in right)) / 2, 4)
    return {"kind": "two", "gutter": gap, "inferred": True,
            "bands": [{"i": 0, "x0": 0.0, "x1": gap}, {"i": 1, "x0": gap, "x1": 1.0}]}


def split_cross_gutter_blocks(blocks: list[dict], cols: dict | None) -> list[dict]:
    """把**跨栏合并**的正文块按行拆开（v1.37.0 · R2）。

    只处理 `body/reference`，且必须同时满足三条守卫（缺一不动）：
      ① 该块有 ≥2 行落在**双栏带**内（带内才谈得上左右栏）；
      ② 这些行**没有任何一行本身跨 gutter**（否则那是真正的通栏段落/公式，拆了就是错）；
      ③ 拆完左右两侧各至少 1 行，且重建后文本非空。

    拆出来的新块会丢掉 `unit/fig/tbl/merged_from`（避免凭空生成图卡/表卡）。
    """
    if not blocks or not isinstance(cols, dict):
        return blocks
    bands = [b for b in (cols.get("bands") or []) if isinstance(b, dict)]
    two = [b for b in bands if b.get("kind") == "two"]
    if not two and str(cols.get("kind") or "") == "two":
        # ⚠ 实测坑：`_columns_v2` 产出的双栏带只有 `{i,x0,x1}`，**没有 `kind` 字段**，
        # 于是本函数对"整页已判双栏"的页直接 return（A/B 里 9 个跨栏页一个没修）。
        # 页面本身 kind=two 时，整页都是双栏带。
        two = [{"i": b.get("i", 0), "y0": b.get("y0", 0.0), "y1": b.get("y1", 1.0)}
               for b in bands] or [{"i": 0, "y0": 0.0, "y1": 1.0}]
    if not two:
        return blocks
    g = float(cols.get("gutter") or 0.5)

    def _in_two(l: dict) -> bool:
        y = (float(l.get("y0", 0)) + float(l.get("y1", 0))) / 2
        return any(float(b.get("y0", 0)) <= y <= float(b.get("y1", 1)) for b in two)

    out: list[dict] = []
    for b in blocks:
        ls = b.get("_lines") or []
        if b.get("role") not in ("body", "reference") or len(ls) < 2:
            out.append(b)
            continue
        # ⚠ 表格守卫（v1.37.0 回归修复）：宽表在这个阶段可能还是 `body` 角色
        # （`refine_roles`/表格管线在其后），一旦被当成"跨栏正文"拆开，表格结构就废了
        # （实测 `2609.30914 p7` 的 5 列表被拆成 1 行 → ui 门 W12 红）。
        try:
            # 只避开"已经解析出表结构"的块；**不用** `is_table_like(ls)` 做判据 ——
            # 实测它会误伤普通短行（单测 `test_split_cross_gutter_blocks_separates_columns`
            # 的四行短文本被判成表格，于是不再拆分）。
            if b.get("tbl"):
                out.append(b)
                continue
        except Exception:
            pass
        band_lines = [l for l in ls if _in_two(l)]
        if len(band_lines) < 2:
            out.append(b)
            continue
        if any(float(l.get("x0", 0)) < g - 0.02 and float(l.get("x1", 1)) > g + 0.02
               for l in band_lines):
            out.append(b)                      # 守卫②：真通栏行 → 不拆
            continue
        left = [l for l in band_lines if (float(l.get("x0", 0)) + float(l.get("x1", 0))) / 2 < g]
        right = [l for l in band_lines if (float(l.get("x0", 0)) + float(l.get("x1", 0))) / 2 >= g]
        if not left or not right:
            out.append(b)
            continue
        # ===== 第四十四轮 A3：**跨栏续排不拆**（reader 门 V1/V3 的真因就在这一处）=====
        # 两栏论文的正文常"左栏排到底 → 右栏接着排"，同一句被栏缝隔开。上游
        # `group_lines` 已经用"上一行无句末标点 + 本行小写开头"把它们并成一块（并标 `col=-1`），
        # 但本函数是**无条件按侧拆**，于是又把句子劈回 "…where BQPhy" | "replaces native Julia…"
        # （实测 `math.optimization/2609.30914` p1：V1 跨块断句 2.35%、V3 半句块 3/17）。
        # 判据与上游一致，且要求左栏末行**不是短横幅**（作者/徽标/图注那种该拆）。
        try:
            import os as _os3
            if str(_os3.environ.get("ZJ_XGUT_CONT", "1")) != "0":
                _lk = lambda l: (float(l.get("y1", 0)), float(l.get("x0", 0)))           # noqa: E731
                _rk = lambda l: (float(l.get("y0", 0)), float(l.get("x1", 0)))           # noqa: E731
                _left_s = sorted(left, key=_lk)
                _lt = (_left_s[-1].get("t") or "").rstrip()
                _rf = (min(right, key=_rk).get("t") or "").lstrip()
                _lens = [len((l.get("t") or "").strip()) for l in _left_s]
                _avg = (sum(_lens) / len(_lens)) if _lens else 0.0
                # "正文续排" vs "横幅+正文"的区分不能用长度（实测左栏末行 59 字，
                # 既有正文行也有横幅）：用**左栏整体是正文**（≥3 行、行均 ≥40 字）来判定。
                _prose_left = len(_left_s) >= 3 and _avg >= 40.0
                _tot = sum(len((l.get("t") or "").strip()) for l in _left_s) + \
                    sum(len((l.get("t") or "").strip()) for l in right)
                # `col == -1` **不能**单独当证据：通栏行/标题带合并也会给出 -1，
                # 那类块照样要按侧拆（单测 `test_split_cross_gutter_blocks_separates_columns`
                # 就是这么红的）。只认两个强信号：左半是正文，或上游打了 `cont_cross`。
                if (_prose_left or bool(b.get("cont_cross"))) and _tot <= _XGUT_MAX_CHARS and \
                        not _lt.endswith((".", "。", "!", "?", ":", ";", "！", "？", "；")) and \
                        _rf[:1].islower():
                    out.append(b)              # 跨栏续排：保持整块（`col` 已由上游标 -1）
                    continue
        except Exception:
            pass
        band_ids = {id(l) for l in band_lines}
        rest = [l for l in ls if id(l) not in band_ids]
        parts = ([rest] if rest else []) + [left, right]
        for k, part in enumerate(parts):
            nb = dict(b) if k else b
            for junk_key in ("unit", "fig", "tbl", "merged_from", "caption_auto"):
                nb.pop(junk_key, None)
            nb["_lines"] = sorted(part, key=lambda l: (round(float(l.get("y0", 0)), 4),
                                                       float(l.get("x0", 0))))
            _rebuild_block_from_lines(nb)
            if (nb.get("text") or "").strip():
                out.append(nb)
    return out


def order_blocks_by_columns(blocks: list[dict], cols: dict | None) -> list[dict]:
    """`mixed` 页的阅读顺序：先按**带**自上而下，带内按**列**（左→右），再按 y/x（R2）。

    只对 `mixed` 生效；`two` 页沿用既有顺序（它们本来就有 col/order），避免无谓改动。
    """
    if not blocks or not isinstance(cols, dict) or cols.get("kind") != "mixed":
        return blocks
    bands = [b for b in (cols.get("bands") or []) if isinstance(b, dict)]
    if not bands:
        return blocks
    g = float(cols.get("gutter") or 0.5)

    def _key(b: dict) -> tuple:
        r = b.get("rect") or {}
        y = (float(r.get("y0", 0)) + float(r.get("y1", 0))) / 2
        bi, kind = len(bands), "one"
        for bd in bands:
            if float(bd.get("y0", 0)) <= y <= float(bd.get("y1", 1)):
                bi, kind = int(bd.get("i", 0)), str(bd.get("kind") or "one")
                break
        col = 0
        if kind == "two":
            col = 0 if (float(r.get("x0", 0)) + float(r.get("x1", 0))) / 2 < g else 1
        return (bi, col, float(r.get("y0", 0)), float(r.get("x0", 0)))

    out = sorted(blocks, key=_key)
    for i, b in enumerate(out):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return out

    if not lines:
        return {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}], "inferred": True}
    narrow = [l for l in lines if (l["x1"] - l["x0"]) < 0.5]
    left = [l for l in lines if l["x1"] < 0.55]
    right = [l for l in lines if l["x0"] > 0.45]
    is_two = (len(narrow) >= 0.6 * len(lines) and len(left) >= 0.15 * len(lines)
              and len(right) >= 0.15 * len(lines))
    if not is_two:
        return {"kind": "one", "bands": [{"i": 0, "x0": 0.0, "x1": 1.0}], "inferred": True}
    gap = 0.5
    if left and right:
        gap = round((max(l["x1"] for l in left) + min(l["x0"] for l in right)) / 2, 4)
    return {"kind": "two", "gutter": gap, "inferred": True,
            "bands": [{"i": 0, "x0": 0.0, "x1": gap}, {"i": 1, "x0": gap, "x1": 1.0}]}
