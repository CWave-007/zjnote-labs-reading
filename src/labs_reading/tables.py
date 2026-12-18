"""表格单元的识别与结构化（v1.10.0，W12）。

为什么单独一层：版面层只把"表格"判成一个块（role=table），块文本是逐行拼起来的，
**列结构已经丢了**——前端只能 `<pre>` 原样贴，翻译也就无从下手（旧行为：整块 asis 跳过）。
用户诉求（第八轮 1④）：双栏里很多图表是单栏的，需要甄别；并把图表的关键信息翻译出来。

做法（A 档，用户已拍板：只译 caption + 表头，单元格与数值保持原文）：
1. `extract_tables()`（pdfplumber，按线框/空白切列）拿到 rows×cols 与 bbox；
2. 按 bbox 与版面 table 块**配对**（IoU 最大者），把结构挂到块上 `tbl={rows, cols, header, simple}`；
3. 找不到线框表（无框表/伪表）时退化为"每行一行、单列"，`simple=True`；
4. 结果落库缓存（`page_tables`），一次抽取反复使用；版面/表格都随 `lv` 失效。

门禁 W12（`zjnote/qa/figures.py`）：每个 table 单元必须有 caption 译文、表头译文覆盖 ≥90%、
DOM 里是真 `<table>` 且行数 ≥2。
"""
from __future__ import annotations

import threading

import json
import re
import sqlite3

from labs_core.config import Settings
from labs_core import files as F
from labs_core import store
from labs_reading import geom as _geom       # 第四十八轮 P1-4：IoU 唯一实现

MAX_COLS = 14
MIN_ROWS = 2



STITCH_SUFFIX = re.compile(r"^(?:tion|sion|ing|ment|ness|ity|ance|ence|ical|ally|ous|ive|ure|age|ed|es|al|er|ly)$",
                            re.I)


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.tables", "_PAGE_DATA", "表格页数据（含 pdfplumber 对象）"),
]


def stitch_rows(tbl: dict) -> dict:
    """把"折行伪行"拼回上一行（v1.13.0，视觉复核；v2 支持**多列同时续行**）。

    PDF 里一个单元格的长句会折成多行，`rebuild_cells` 按 x 归列后就成了
    `['', '', 'parallel for; SIMD', 'multi-socket servers', '']` 这种"只有部分列有值"的伪行。
    渲染出来是 "Warp-level parallelism + Thrust reduc-" / "tion algorithms"（视觉专员判阻断）。

    判定（v2）：这一行的**每个非空列**在上一行都是空的 ⇒ 它是上一行的续行，
    逐列追加（上一段以 `-` 结尾就去掉连字符直接接）；只要有一列与上一行撞车，就是新行。
    """
    rows = [[str(c or "") for c in r] for r in (tbl.get("rows") or [])]
    if len(rows) <= 1:
        return tbl
    out: list[list[str]] = [list(rows[0])]
    layer_bad = False
    for r in rows[1:]:
        prev = out[-1]
        nonempty = [i for i, c in enumerate(r) if c.strip()]
        if not nonempty:
            continue
        # 补齐列数
        while len(prev) < len(r):
            prev.append("")
        # 续行判定（v1.13.0 定稿）：**首列（行标签）为空**且其余列有内容 ⇒ 上一逻辑行的续行。
        # 这正是论文表格"一个模式占两三行"的排版特征（`OpenMP | Multi-core CPU | #pragma …`
        # 换行后 `| | parallel for; SIMD`）。旧口径要求"每个非空列在上一行都为空"，
        # 实际永远不成立（同一列当然会继续写），于是续行一个都拼不上。
        cont = (not str(r[0]).strip()) and any(str(c).strip() for c in r[1:])
        if not cont:
            out.append(list(r))
            continue
        for i in nonempty:
            seg = r[i].strip()
            base = str(prev[i]).rstrip()
            if base.endswith("-") and seg[:1].islower():
                prev[i] = base[:-1] + seg          # "hard-" + "ware" → "hardware"
            elif STITCH_SUFFIX.match(seg.split(" ")[0] or ""):
                layer_bad = True
                prev[i] = (base + " ⌿" + seg).strip()
            else:
                prev[i] = (base + " " + seg).strip()
    new = dict(tbl)
    new["rows"] = out
    if layer_bad:
        new["layer_bad"] = True
    return new


def merge_cross_column_tables(settings: Settings, doc_id: str, page: int,
                              blocks: list[dict]) -> list[dict]:
    """把**被栏缝切成两半的宽表**合并成一张（v1.13.0，T8）。

    实测 `2609.30914` p4 的 TABLE I：一个 3 列表被切成左半 `b1`(x 0.09–0.49) 与
    右半 `b17`(x 0.51–0.91)，各自成卡、各自 3 列 —— 用户看到的就是"TABLE I 被当双栏在截"。
    做法：同一条 y 带、不同栏、列数相近的 table 块视为同一张表 →
    以**并集 rect** 调 `rebuild_cells()`（词级重建，跨栏也能对齐），
    合并后**列数必须比任一半都多**（这才证明是"一张表被切开"；否则是两张并排的小表，
    例如 Python API | MATLAB API，硬合会把两列并成一列）。
    """
    tabs = [b for b in blocks if b.get("role") == "table" and b.get("tbl") and b.get("rect")]
    if len(tabs) < 2:
        return blocks
    out = list(blocks)
    consumed: set[str] = set()
    for i, a in enumerate(tabs):
        if a.get("block_id") in consumed:
            continue
        ra = a["rect"]
        ca = int((a.get("tbl") or {}).get("cols") or 0)
        band = [a]
        for b in tabs[i + 1:]:
            if b.get("block_id") in consumed:
                continue
            rb = b.get("rect") or {}
            cb = int((b.get("tbl") or {}).get("cols") or 0)
            if ca <= 0 or cb <= 0 or abs(ca - cb) > 1:
                continue
            # v1.28.0（第六十三轮）：**同一张表被跨栏切开**时，两半的纵向范围必然几乎相同。
            # 阈值从 3% 页高收到 **1.2% 页高（≈9.5pt）**：
            # 实测 QIEO `2609.30914 p7` 左栏 TABLE IX（y 0.105–0.187）与右栏 TABLE X
            # （y 0.105–0.169）相差 1.8% 页高，被旧阈值判成"一张 8 列表"合并 ——
            # 于是 IX 的 4 个列名与 X 的 4 个列名被拼成一张表（表结构、表译全错）。
            # 它们其实是**两张不同的表**（各有自己的题注与列名），纵向范围本就不同。
            if abs(float(rb.get("y0", 0)) - float(ra.get("y0", 0))) > 0.012:
                continue
            if abs(float(rb.get("y1", 0)) - float(ra.get("y1", 0))) > 0.012:
                continue
            if b.get("col") == a.get("col"):
                continue                      # 同栏相邻不并（那是两张表）
            band.append(b)
        if len(band) < 2:
            continue
        u = {"x0": min(float(b["rect"]["x0"]) for b in band),
             "x1": max(float(b["rect"]["x1"]) for b in band),
             "y0": min(float(b["rect"]["y0"]) for b in band),
             "y1": max(float(b["rect"]["y1"]) for b in band)}
        if (u["x1"] - u["x0"]) < 0.75:
            continue
        try:
            re_ = rebuild_best(settings, doc_id, page, u)
        except Exception:
            re_ = None
        if not re_ or int(re_.get("cols") or 0) < 2 or len(re_.get("rows") or []) < 2:
            continue
        if int(re_.get("cols") or 0) <= max(int((b.get("tbl") or {}).get("cols") or 0) for b in band):
            continue                          # 没多出列 ⇒ 不是"一张表被切开"
        keep = band[0]
        keep["tbl"] = re_
        keep["rect"] = u
        keep["col"] = -1
        keep["text"] = " ".join((b.get("text") or "").strip() for b in band).strip()
        keep["raw"] = "\n".join((b.get("raw") or b.get("text") or "") for b in band)
        keep["line_ids"] = [li for b in band for li in (b.get("line_ids") or [])]
        keep["merged_from"] = [b.get("block_id") for b in band]
        for b in band[1:]:
            b["junk"] = True
            b["role"] = "junk"
            consumed.add(b.get("block_id"))
        keep_raw = (keep.get("raw") or "").replace(" ", "")
        for b in out:
            if b is keep or b.get("junk") or b.get("role") != "table":
                continue
            rb = b.get("rect") or {}
            cx = (float(rb.get("x0", 0)) + float(rb.get("x1", 1))) / 2
            cy = (float(rb.get("y0", 0)) + float(rb.get("y1", 1))) / 2
            if not (u["x0"] - 0.01 <= cx <= u["x1"] + 0.01 and u["y0"] - 0.01 <= cy <= u["y1"] + 0.01):
                continue
            t = (b.get("raw") or b.get("text") or "").replace(" ", "")
            if not t:
                continue
            if t in keep_raw or (float(rb.get("x1", 0)) - float(rb.get("x0", 1))) < 0.12:
                b["junk"] = True
                b["role"] = "junk"
    return out


def _restore_spaces(s: str) -> str:
    """pdfplumber 的单元格文本常把空格吞掉（"DirectInclusion"、"intoC++datastructures"）。

    只做**保守**的边界补空格，避免误伤：
      · 小写/数字 → 大写（camelCase 断点）
      · `++`/`)`/`]` 后接小写字母
      · 小写 → `(`/`[`
    """
    import re as _re
    if not s:
        return s
    t = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    t = _re.sub(r"(?<=\+\+)(?=[a-z])", " ", t)
    t = _re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", t)
    return t



# ---------------------------------------------------------------------------
# v1.27.0（性能，S7 前置）：**一页只解析一次**。
# 背景：pdfplumber 的 `page.objects` 是 property，**每次访问都重新解析内容流**。本模块有 4 处
# 各自 `pdfplumber.open(...)` + `pg.extract_words()` / `pg.find_tables()`——冷页实测 7 次解析、
# `table_regions` 单页 14–19 s（profile：`page.objects` 11 次 12.75 s、`extract_words` 7 次 11.1 s），
# 直接把"全库块缓存预热"拖到 5 小时。这里按 (pdf, 页) 缓存**派生数据**（词、表格、页宽高），
# 一个进程内同一页只付一次解析成本。纯数据缓存，不改任何判据。
_PAGE_DATA: dict[tuple[str, int], dict] = {}
_PAGE_ORDER: list[tuple[str, int]] = []
_PAGE_LOCK = threading.Lock()
_PAGE_CACHE_MAX = 8


def _doc_id_of(pdf) -> str:
    """`…/papers/<domain>/<pid>/paper.pdf` → `<domain>/<pid>`（拿不到就返回空串）。"""
    try:
        p = Path(str(pdf))
        return f"{p.parent.parent.name}/{p.parent.name}"
    except Exception:                                          # noqa: BLE001
        return ""


def _page_data(pdf, page: int, settings=None) -> dict | None:
    """返回 {words, tables, w, h}；解析失败返回 None（调用方各自按"抽不到"处理）。

    第四十三轮（D33）：pdfminer 会在病理 PDF 上死循环，所以这里先查"病理登记表"，
    未登记则用 `pdfguard.bounded()` 带硬超时执行 —— 第一次撞上 25 s 登记，之后直接跳过。
    """
    from labs_reading import pdfguard
    doc_id = _doc_id_of(pdf)
    if doc_id and pdfguard.is_flagged(doc_id, settings):
        return None
    key = (str(pdf), int(page))
    with _PAGE_LOCK:
        hit = _PAGE_DATA.get(key)
    if hit is not None:
        return hit
    ok, data = pdfguard.bounded(lambda: _page_data_raw(str(pdf), int(page)),
                               doc_id=doc_id, timeout=pdfguard.DEFAULT_TIMEOUT, settings=settings)
    if not ok or data is None:
        return None
    with _PAGE_LOCK:
        _PAGE_DATA[key] = data
        _PAGE_ORDER.append(key)
        while len(_PAGE_ORDER) > _PAGE_CACHE_MAX:
            _PAGE_DATA.pop(_PAGE_ORDER.pop(0), None)
    return data


def _page_data_raw(pdf: str, page: int) -> dict | None:
    """纯解析（无守卫、无缓存）：**只在子进程里跑**，见 `_page_data()`。"""
    import pdfplumber
    try:
        with pdfplumber.open(str(pdf)) as doc:
            if page < 1 or page > len(doc.pages):
                return None
            pg = doc.pages[page - 1]
            data = {
                "w": float(pg.width or 1) or 1.0,
                "h": float(pg.height or 1) or 1.0,
                "words": pg.extract_words(x_tolerance=1.2, y_tolerance=2) or [],
                # v1.39.0（第三十九轮 P1）：**必须只留纯数据**。老实现把
                # `pg.find_tables()` 返回的 `Table` 对象直接塞进缓存 —— 而 `Table.page`
                # 指向 pdfplumber 的 `Page`、`Page.pdf` 又指向整份 `PDF` 解析树，
                # 于是"缓存一页的表格"实际缓存了**整篇论文的 pdfminer 结构**。
                # 上限 8 页 ⇒ 常驻可达数百 MB（实测冷算 10 页 RSS 就冲到 502 MB，
                # 且 `malloc_trim` 只退得回 134 MB —— 说明大头是被引用着的活对象）。
                # 现在只留 `bbox` 与单元格矩形，`with` 退出后整棵树可以被真正回收。
                "tables": [_plain_table(t) for t in (pg.find_tables() or [])],
                "grids": None,          # 懒：`extract_tables()` 的重活只在需要时做
            }
    except Exception:
        return None
    return data


def _plain_table(t) -> dict:
    """把 pdfplumber 的 `Table` 折成**纯数据**（切断对 `Page`/`PDF` 的引用）。

    只保留消费者真正用到的两样：`bbox` 与单元格矩形（`rows[i][j]` 为 4 元组或 None）。
    这是 v1.39.0 P1 的内存修复核心 —— 见 `_page_data()` 里的注释。
    """
    try:
        bbox = tuple(float(x) for x in t.bbox)
    except Exception:
        bbox = (0.0, 0.0, 0.0, 0.0)
    rows: list[list] = []
    try:
        for row in (getattr(t, "rows", None) or []):
            cells = []
            for cell in (getattr(row, "cells", None) or []):
                if not cell:
                    cells.append(None)
                    continue
                try:
                    cells.append(tuple(float(x) for x in cell))
                except Exception:
                    cells.append(None)
            rows.append(cells)
    except Exception:
        rows = []
    return {"bbox": bbox, "rows": rows}


def _t_bbox(t) -> tuple:
    """兼容访问：纯 dict 或 pdfplumber `Table` 都能取 bbox。"""
    if isinstance(t, dict):
        return tuple(t.get("bbox") or (0.0, 0.0, 0.0, 0.0))
    return tuple(getattr(t, "bbox", (0.0, 0.0, 0.0, 0.0)))


def _t_rows(t) -> list:
    """兼容访问：纯 dict 或 pdfplumber `Table` 都能取行。"""
    if isinstance(t, dict):
        return t.get("rows") or []
    return getattr(t, "rows", None) or []


def _page_grids(pdf, page: int) -> list[dict]:
    """`find_tables()` 的单元格文本（按 bbox 用词拼，避免 pdfplumber 把相邻词粘一起）。

    这是 `_cells_text` 里那段逻辑的**缓存版**：同一页只算一次。
    """
    data = _page_data(pdf, page)
    if not data:
        return []
    if data.get("grids") is not None:
        return data["grids"]
    words = data["words"]
    grids: list[dict] = []
    for tinfo in (data["tables"] or []):
        built = []
        for row_cells in _t_rows(tinfo):
            cells = []
            for cell in (row_cells or []):
                if not cell:
                    cells.append("")
                    continue
                x0, top, x1, bottom = cell
                ws = [w for w in words
                      if x0 - 1 <= (w["x0"] + w["x1"]) / 2 <= x1 + 1
                      and top - 1 <= (w["top"] + w["bottom"]) / 2 <= bottom + 1]
                cells.append(" ".join(w["text"] for w in ws).strip())
            if any(cells):
                built.append(cells)
        grids.append({"bbox": _t_bbox(tinfo), "rows": built})
    data["grids"] = grids
    return grids

def _norm(x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> dict:
    return {"x0": round(x0 / w, 4), "x1": round(x1 / w, 4),
            "y0": round(y0 / h, 4), "y1": round(y1 / h, 4)}


def _iou(a: dict, b: dict) -> float:
    """本模块 IoU 入口（**实现唯一在 `geom.iou`**；保留旧名字，调用方零改动）。

    第四十八轮 P1-4（扫描 C8）：迁移前这里是 11 份独立实现之一（`_area`/union 都带 1e-9 下限）。
    对宽高为正的矩形与 `geom.iou` **逐位相等**（6446 组真实矩形对对拍 max|Δ|=0）。
    """
    return _geom.iou(a, b)


def extract_page_tables(settings: Settings, doc_id: str, page: int) -> list[dict]:
    """用 pdfplumber 抽当前页的表格结构（带归一化 bbox）。失败返回空列表。"""
    import pdfplumber

    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        return []
    out: list[dict] = []
    try:
        with pdfplumber.open(str(pdf)) as doc:
            if page < 1 or page > len(doc.pages):
                return []
            pg = doc.pages[page - 1]
            w = float(pg.width or 1) or 1.0
            h = float(pg.height or 1) or 1.0
            # 先按线框切（lines），找不到再按空白切（text）——本项目大量投稿表是**无框表**，
            # 只跑默认策略会整页返回 0 张（实测 p5 只认出 1/5 张表）。
            cands = pg.extract_tables() or []
            if len(cands) < 2:
                try:
                    cands += pg.extract_tables({"vertical_strategy": "text",
                                                "horizontal_strategy": "text"}) or []
                except Exception:
                    pass
            for t in cands:
                rows = []
                for row in (t or []):
                    cells = [_restore_spaces(" ".join(str(c or "").split())) for c in (row or [])]
                    if any(cells):
                        rows.append(cells)
                if len(rows) < MIN_ROWS or len(rows) > 30:
                    continue
                cols = max(len(r) for r in rows)
                if cols > MAX_COLS:
                    continue
                # 表头至少 2 个非空单元格：`text` 策略常把整页切成一列脏表，用它挡掉
                if sum(1 for c in rows[0] if c.strip()) < 2:
                    continue
                # bbox：用整张表的单元格并集（pdfplumber 的 table 对象不带 bbox）
                out.append({"rows": rows, "cols": cols, "header": rows[0],
                            "simple": False, "bbox": None})
    except Exception:
        return []

    # 单元格文本重建：`extract_tables()` 的 cell 字符串会把**纯小写相邻词**粘在一起
    # （"Zero-overheadintegration"、"intoC++datastructures"——视觉专员连判两轮 R5）。
    # 改为：按单元格 bbox 收集 `extract_words()` 的词，用空格拼接。
    try:
        if True:
            for _grid in _page_grids(pdf, page):
                try:
                    built = _grid["rows"]
                    _bbox = _grid["bbox"]
                    if len(built) >= MIN_ROWS:
                        cols = max(len(r) for r in built)
                        for i, t in enumerate(out):
                            if t.get("bbox") and _bbox and \
                                    abs(t["bbox"]["y0"] - _norm(*_bbox, 1, 1)["y0"]) > 0.5:
                                continue
                            t["rows"] = built
                            t["cols"] = cols
                            t["header"] = built[0]
                        break
                except Exception:
                    continue
    except Exception:
        pass

    # 用"表格线/文字块"补 bbox：`find_tables` 的 bbox 已在 `_page_data` 里缓存，不再重解析
    try:
        _pd = _page_data(pdf, page)
        if True:
            w = float((_pd or {}).get("w") or 1) or 1.0
            h = float((_pd or {}).get("h") or 1) or 1.0
            found = ((_pd or {}).get("tables") or [])
            boxes = []
            for f in found:
                try:
                    x0, top, x1, bottom = _t_bbox(f)
                except Exception:
                    continue
                boxes.append(_norm(float(x0), float(top), float(x1), float(bottom), w, h))
            for i, t in enumerate(out):
                if i < len(boxes):
                    t["bbox"] = boxes[i]
            # 没配到 bbox 的表结构不可信（多半是 text 策略把整页切成一列）→ 丢弃
            out = [t for t in out if t.get("bbox")]
    except Exception:
        pass
    return out


def _cache_get(conn: sqlite3.Connection, doc_id: str, page: int, lv: int) -> list[dict] | None:
    try:
        row = conn.execute("SELECT json FROM page_tables WHERE doc_id=? AND page=? AND lv=?",
                           (doc_id, page, lv)).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    try:
        return json.loads(row["json"])
    except Exception:
        return None


def _cache_put(conn: sqlite3.Connection, doc_id: str, page: int, lv: int, tables: list[dict]) -> None:
    try:
        conn.execute("INSERT OR REPLACE INTO page_tables(doc_id, page, lv, json)"
                     " VALUES (?,?,?,?)", (doc_id, page, lv, json.dumps(tables, ensure_ascii=False)))
        conn.commit()
    except sqlite3.OperationalError:
        pass



# ---------------------------------------------------------------------------
# 带硬超时的表格抽取（第四十三轮：病理性 PDF 让 pdfplumber 死循环）
# ---------------------------------------------------------------------------
# 实测 `optics.silicon-photonics/w1e.3` p1：`pdfminer.pdftypes.decompress_corrupted` 里死循环，
# `pg.extract_tables()` 永不返回 ⇒ `page_blocks()` 卡住 ⇒ 阅读器整页转圈、`qa audit` 从 15 s 涨到 21 min。
# 表格是**可缺省**的增强信息（读不到就等于这页没有表结构），所以这里用"子进程 + 硬超时"兜住，
# 并把结果（含"超时=空表"）写进同一张缓存表，保证**只慢一次**。
_TABLE_TIMEOUT = 25.0


def _extract_once(settings: Settings, doc_id: str, page: int) -> list[dict]:
    return extract_page_tables(settings, doc_id, page)


def _extract_bounded(settings: Settings, doc_id: str, page: int,
                     timeout: float = _TABLE_TIMEOUT) -> tuple[list[dict], bool]:
    """返回 (tables, timed_out)。超时就返回空表并标记，由调用方缓存。"""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def _run():
        try:
            q.put(("ok", _extract_once(settings, doc_id, page)))
        except Exception as e:                                 # noqa: BLE001
            q.put(("err", f"{type(e).__name__}: {e}"))

    pr = ctx.Process(target=_run, daemon=True)
    pr.start()
    try:
        kind, val = q.get(timeout=timeout)
    except Exception:                                          # noqa: BLE001
        kind, val = None, None
    pr.join(2)
    if pr.is_alive():
        pr.kill()
        pr.join(2)
        return [], True
    if kind != "ok":
        return [], False
    return (val or []), False

def page_tables(settings: Settings, doc_id: str, page: int, lv: int = 0,
                conn: sqlite3.Connection | None = None) -> list[dict]:
    """带缓存的取表；`lv` 变化（重抽）自动失效。

    第四十三轮（D33）：已登记的病理 PDF **直接返回空表**（`pdfguard`），
    不再每次都付 25 s 超时代价 —— 表格是"可缺省的增强信息"，读不到等于这页没有表结构。
    """
    own = conn is None
    conn = conn or store.connect(settings)
    try:
        from labs_reading import pdfguard
        cached = _cache_get(conn, doc_id, page, lv)
        if cached is not None:
            return cached
        if pdfguard.is_flagged(doc_id, settings):
            _cache_put(conn, doc_id, page, lv, [])
            return []
        tables, timed_out = _extract_bounded(settings, doc_id, page)
        _cache_put(conn, doc_id, page, lv, tables)     # 超时也缓存空表：只慢一次
        if timed_out:
            from labs_reading import pdfguard
            pdfguard.mark(doc_id, f"表格抽取超时 >{_TABLE_TIMEOUT:.0f}s", settings=settings)
            _note_timeout(settings, doc_id, page, lv)
        return tables
    finally:
        if own:
            conn.close()



def _note_timeout(settings: Settings, doc_id: str, page: int, lv: int) -> None:
    """把"表格抽取超时"记到 `data/qa/table-timeouts.json`（同一 doc/page 只记一次）。"""
    try:
        import json as _json
        from pathlib import Path as _Path
        f = _Path(settings.data_dir).parent / "data" / "qa" / "table-timeouts.json"
        if not f.parent.is_dir():
            f = _Path(settings.data_dir) / "qa" / "table-timeouts.json"
        rows = []
        if f.is_file():
            try:
                rows = _json.loads(f.read_text(encoding="utf-8")).get("items") or []
            except Exception:                                  # noqa: BLE001
                rows = []
        key = f"{doc_id}#p{page}"
        if not any(r.get("key") == key for r in rows):
            rows.append({"key": key, "doc_id": doc_id, "page": page, "lv": lv,
                         "why": f"pdfplumber extract_tables 超时 >{_TABLE_TIMEOUT:.0f}s（已缓存空表）"})
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(_json.dumps({"items": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:                                          # noqa: BLE001
        pass



def table_struct_ok(t: dict) -> bool:
    """**表结构硬判据**（第四十四轮 A4）：只有"像真表"的结构才允许挂到块上。

    背景（用户反馈 ⑤）：正文段落、作者名单、引用信息被 pdfplumber 的 `text` 策略切成
    "无框表"，`attach_tables()` 按 IoU≥0.35 挂上 `tbl`，于是块被标成 `role=table`
    —— 而翻译对 `role=table` 是**直接跳过**的，用户看到的就是"正文被标成表格·不译"
    （实测 Operator-Level p4 右栏正文、FeFET p1 作者名单、Intelligent Computing p1 引用块）。

    判据（全部满足才算真表）：
      1) ≥2 行 × ≥2 列；
      2) 非空单元格占比 ≥60%；
      3) 单元格长度中位数 ≤18 字（真表单元格短）；
      4) 以句读标点结尾的单元格 ≤30%（单元格多是句子 ⇒ 那是正文/作者行，不是表）。
    """
    rows = t.get("rows") or []
    if not isinstance(rows, list) or len(rows) < 2:
        return False
    ncols = max((len(r or []) for r in rows if isinstance(r, list)), default=0)
    if ncols < 2:
        return False
    cells = [str(c).strip() for r in rows if isinstance(r, list) for c in (r or []) if str(c).strip()]
    if not cells:
        return False
    if len(cells) < 0.6 * (len(rows) * ncols):
        return False
    lens = sorted(len(c) for c in cells)
    med = lens[len(lens) // 2]
    if med > 18:
        return False
    prose = sum(1 for c in cells if c.endswith((".", "。", ",", "，", ";", "；")))
    if prose / len(cells) > 0.30:
        return False
    return True


def attach_tables(blocks: list[dict], tables: list[dict], *, settings=None,
                  doc_id: str = "", page: int = 0) -> list[dict]:
    """把抽到的表格结构按 bbox IoU 配到版面 table 块上（改 blocks 并返回）。"""
    if not blocks or not tables:
        return blocks
    used: set[int] = set()
    for b in blocks:
        if b.get("role") != "table":
            continue
        # 已经被 merge_units 配过结构的块**不要覆盖**：合并块的 rect 是并集，
        # 与单张表 bbox 的 IoU 往往 <0.35，旧代码会用"退化结构"把正确结构冲掉（实测 cols 4→1）。
        if b.get("tbl") or b.get("unit"):
            continue
        r = b.get("rect") or {}
        best, best_iou = None, 0.0
        for i, t in enumerate(tables):
            if i in used or not t.get("bbox"):
                continue
            v = _iou(r, t["bbox"])
            if v > best_iou:
                best, best_iou = i, v
        if best is not None and best_iou >= 0.35:
            import os as _os
            if str(_os.environ.get("ZJNOTE_TABLE_STRICT", "1")) != "0" \
                    and not table_struct_ok(tables[best]):
                # 结构不达标 ⇒ **不挂**（不落到"表格·不译"分支）；块保持原角色，照常翻译。
                continue
            used.add(best)
            t = tables[best]
            b["tbl"] = {"rows": t["rows"], "cols": t["cols"], "header": t["header"],
                        "simple": bool(t.get("simple")), "iou": round(best_iou, 3)}
            # v1.14.0（P0）：**宽表列数兜底**。pdfplumber 的线框探测对"窄列缝 + 单元格内换行"的
            # 大表经常并列（2609.30914 p4 的 TABLE I 从 5 列退到 3 列）。宽表且列数偏少时，
            # 用词级重建（`rebuild_cells`，3pt 双阈值）再算一次，列数更多就采信它。
            try:
                rr = b.get("rect") or {}
                if (int(b["tbl"].get("cols") or 0) < 4
                        and (float(rr.get("x1", 0)) - float(rr.get("x0", 1))) >= 0.55):
                    re_ = None
                    if settings is not None and doc_id and page:
                        # 先用**表头驱动**的列模型（列缝最干净），再退回词级缝隙重建
                        re_ = rebuild_by_header(settings, doc_id, page, rr)
                        if not re_ or int(re_.get("cols") or 0) <= int(b["tbl"].get("cols") or 0):
                            alt = rebuild_cells(settings, doc_id, page, rr)
                            if alt and int(alt.get("cols") or 0) > int(re_.get("cols") or 0) \
                                    if re_ else True:
                                re_ = alt
                    if re_ and int(re_.get("cols") or 0) > int(b["tbl"].get("cols") or 0) \
                            and len(re_.get("rows") or []) >= 2:
                        re_["iou"] = b["tbl"].get("iou", 0.0)
                        b["tbl"] = re_
            except Exception:
                pass
            continue
        # 退化：没有线框表 → 用 raw 的行当"每行一行、单列"
        raw = (b.get("raw") or "").strip()
        lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
        if len(lines) >= MIN_ROWS:
            b["tbl"] = {"rows": [[ln] for ln in lines], "cols": 1,
                        "header": [lines[0]], "simple": True, "iou": 0.0}
    return blocks


def merge_units(blocks: list[dict], tables: list[dict], *, settings=None,
                doc_id: str = "", page: int = 0) -> list[dict]:
    """把**同一张表的多个版面碎片**合并成一个"图表单元"块（v1.10.0，W12）。

    实测 `2609.30914` p5：一张 4 列表被版面切成 b0/b1/b3/b5 等多个 table 块
    （每块只含几行），前端于是出好几张"表格卡"，而且块文本是逐行拼的、列结构全丢。
    做法：抽出表 bbox → 收集 bbox 命中的 table 块 → 合并为一块：
      · 文本按 y 顺序拼接（保留 raw 换行）
      · rect 取并集并裁到表 bbox
      · 宽度 > 55% 页宽 ⇒ `col=-1`（跨栏单元全宽渲染），否则沿用多数派栏号
      · 挂 `tbl={rows, cols, header, simple}`，打 `unit=True`
    """
    if not tables:
        return blocks
    used: set[int] = set()
    drop: set[int] = set()
    for t in tables:
        bb = t.get("bbox") or {}
        if not bb:
            continue
        # 命中判定：块中心落在表 bbox 内（放宽 0.02）
        hits = []
        for i, b in enumerate(blocks):
            if i in used or b.get("role") != "table":
                continue
            r = b.get("rect") or {}
            cx = (float(r.get("x0", 0)) + float(r.get("x1", 1))) / 2
            cy = (float(r.get("y0", 0)) + float(r.get("y1", 1))) / 2
            if (bb["x0"] - 0.02 <= cx <= bb["x1"] + 0.02
                    and bb["y0"] - 0.02 <= cy <= bb["y1"] + 0.02):
                hits.append((i, b))
        if not hits:
            continue
        for i, _ in hits:
            used.add(i)
        hits.sort(key=lambda t2: float((t2[1].get("rect") or {}).get("y0") or 0))
        base = hits[0][1]
        cols_all = []
        rects = []
        for _, b in hits:
            rects.append(b.get("rect") or {})
            raw = (b.get("raw") or "").strip()
            if raw:
                cols_all.append(raw)
        base["raw"] = "\n".join(cols_all)[:6000]
        base["text"] = base["raw"]
        base["rect"] = {"x0": min(float(r.get("x0", 0)) for r in rects),
                        "x1": max(float(r.get("x1", 1)) for r in rects),
                        "y0": min(float(r.get("y0", 0)) for r in rects),
                        "y1": max(float(r.get("y1", 1)) for r in rects)}
        width = base["rect"]["x1"] - base["rect"]["x0"]
        cols = [b.get("col") for _, b in hits if b.get("col") not in (None, -1)]
        base["col"] = -1 if width > 0.55 else (cols[0] if cols else -1)
        base["tbl"] = {"rows": t["rows"], "cols": t["cols"], "header": t["header"],
                       "simple": bool(t.get("simple")), "iou": 1.0, "unit": True}
        # v1.14.0（P0/W12i）：宽表列数兜底——线框探测对"窄列缝 + 单元格内换行"的大表会并列
        # （TABLE I 5 列 → 3 列）。表头行的列缝最干净，用它重算，列数更多就采信。
        try:
            if (settings is not None and doc_id and page
                    and int(base["tbl"].get("cols") or 0) < 4 and width >= 0.55):
                re_ = rebuild_by_header(settings, doc_id, page, base["rect"])
                if re_ and int(re_.get("cols") or 0) > int(base["tbl"].get("cols") or 0):
                    re_["iou"] = 1.0
                    re_["unit"] = True
                    base["tbl"] = re_
        except Exception:
            pass
        base["unit"] = True
        for _, b in hits[1:]:
            drop.add(id(b))
    if not drop:
        return blocks
    kept = [b for b in blocks if id(b) not in drop]
    for i, b in enumerate(kept):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return kept


# ---------------------------------------------------------------------------
# 图单元（v1.10.0，④ 的 figure 类）：图区 ↔ 题注绑定
# ---------------------------------------------------------------------------

_FIG_START = ("fig", "图")


def _is_figure_caption(text: str) -> bool:
    t = (text or "").strip().lower()
    return any(t.startswith(k) for k in _FIG_START)


def _attach_figure(settings: Settings, doc_id: str, page: int, b: dict, rect: dict,
                   idx: int, *, kind: str = "region",
                   blocks: list[dict] | None = None,
                   bands: list[dict] | None = None) -> bool:
    """把"这是一张图"落到块上：unit/fig + 裁图入库 + 像素校验 + 内容指纹 + 图内文字计数。

    v1.18.0（R17-①）抽出：原先这段内联在 `bind_figure_units` 里，题注锚定绑定要复用同一套
    （裁图路径 `p<page>_<idx>.png`、`.rect` 戳、`img_sha` 做 URL 版本号、sidecar 计数）。
    返回 False = 裁出来不像图（调用方必须把 unit/fig 清掉，**绝不挂假图卡**）。
    """
    from labs_reading import cropfit as _cropfit
    from labs_reading import figures as _figs

    # v1.23.0（R22-④）：**先修裁图几何，再裁图**。
    # 版面给出的图卡矩形有两种系统性偏差（用户点名的 PipeDRAM p7/p8 各一种）：
    #   · 裁大了：像素簇矩形越过栏边界、压进上方正文（p7 fig6）；
    #   · 裁小了：题注锚定挑中相邻 junk 块，只截到图上方一条窄带（p8 fig7）。
    # 这里在**裁图前**做一次几何拟合（栏带钳制 / 沿边扣除正文 / 反向扩张 / 像素自检），
    # 把结果同时用于图卡矩形和裁图——两边必须是同一个矩形，否则热区与图对不上。
    # 自检不过 → `mode=fallback`，继续用原矩形（宁可不修，也不切坏图）。
    _refined = None
    if blocks:
        try:
            _refined = _cropfit.refine(settings, doc_id, page, rect, b, blocks, bands=bands)
        except Exception as _re:                                  # noqa: BLE001
            _refined = None
            b["fig_crop_error"] = f"{type(_re).__name__}: {str(_re)[:80]}"
    if _refined and _refined.get("mode") not in (None, "asis", "fallback"):
        rect = _refined["crop_rect"]

    b["unit"] = "figure"
    # 跨栏判别（v1.12.0）：宽度 >55% 页宽 ⇒ 双栏论文里的"占两栏大图"，必须单独成整行卡。
    span = "full" if (float(rect["x1"]) - float(rect["x0"])) > 0.55 else "col"
    b["fig"] = {**{k: round(float(rect[k]), 4) for k in ("x0", "x1", "y0", "y1")},
                "kind": kind, "span": span, "idx": int(idx)}
    if _refined:
        b["fig"]["crop_mode"] = str(_refined.get("mode") or "asis")
        b["fig"]["crop_reason"] = str(_refined.get("reason") or "")
        b["fig"]["crop_ink_keep"] = _refined.get("ink_keep")
        if _refined.get("mode") not in (None, "asis"):
            b["fig"]["fig_rect_layout"] = _refined.get("fig_rect")
    if span == "full":
        b.setdefault("_col_before_full", b.get("col", -1))
        b["col"] = -1
    try:
        fpath = _figs.crop_region(settings, doc_id, page, int(idx), b["fig"])
        # v1.18.0（R17-①）：**位图区允许"很暗"**。`looks_like_figure` 的 max_ink=0.75 是为了
        # 拦住"裁到一片黑框/水印块"，但实测 2609.09643 p12 的 Fig.8 是 FPGA 板子的**深色照片**
        # （ink=0.99）→ 被当成黑块丢掉，整页零图卡。位图区（reason=image）本身就是嵌入图像，
        # 只在"几乎纯黑"（>0.995）时才拒；横带/矢量区仍用 0.75。
        _max_ink = 0.995 if str(kind).startswith("image") else 0.75
        ok, chk = _figs.looks_like_figure(fpath, max_ink=_max_ink)
        b["fig"]["check"] = chk
        if not ok:
            b.pop("unit", None)
            b.pop("fig", None)
            if b.get("col") == -1:
                b["col"] = b.pop("_col_before_full", 0)
            return False
        b["fig"]["img"] = fpath.name
        b["fig"]["img_bytes"] = fpath.stat().st_size
        # v1.16.1（R15-⓪）：裁图内容指纹——前端拿它当 URL 版本号，避免"旧图配新题注"。
        try:
            import hashlib as _h
            b["fig"]["img_sha"] = _h.sha1(fpath.read_bytes()).hexdigest()[:8]
        except Exception:
            b["fig"]["img_sha"] = ""
        # v1.21.0（R20-①）：**不再把图内文字的计数塞进版面块**。
        # 旧实现（v1.16.1）在读路径里读 sidecar、数 `texts` 条数写进 `fig.texts_n`，
        # 并且**不套用前端的过滤**（前端只画带拉丁字母的条目）→ 544 个图区里 424 个（78%）
        # 卡片头写"N 处"、实际只画 N'≠N 个；更糟的是它让"版面块"依赖 sidecar，
        # 于是 sidecar 一变就要重算整页版面（8–38 秒，见 R20 规划 §1-A）。
        # 现在计数只在前端从 /doc/figures 的返回里算（单一真相），版面块与 sidecar 解耦。
    except Exception as _e:
        b["fig"]["img_error"] = f"{type(_e).__name__}: {str(_e)[:80]}"
    return True


# ---- F1（v1.18.0，R17-①）：**题注锚定**的图体绑定 -------------------------------
# 为什么必须补这条反向路径：`bind_figure_units` 是 region → caption 单向的。
# 实测 2609.30998 p3：两张图都被 `refine_roles` 判成 table（文字密集的框图），
# 图区检测又只给出整页块 → 一个图卡都绑不到，全库抽样 30.3% 的题注页都栽在这。
# 现在反过来：**题注在哪，图体就在它紧邻的同栏块里**。
def _is_real_table(b: dict) -> bool:
    """块是不是**真实表格**（不是被误判成 table 的图形化内容）。

    v1.27.0（S1）：判"真实表格"供**像素补卡路径**使用。

    ⚠️ 实测教训（2026-11-08）：把它用在 `bind_units_by_caption` 的候选过滤里会误伤——
    `PipeDRAM p6` 的 fig5 图体被版式拼成 13 行 × 3 列/23 词的"表"，排除后题注绑不到图体，
    卡片跑到页面底部（y 0.77–1.0）并把正文收进图内文字。所以**只在像素路径用**。
    判据：`tbl.rows` ≥3 行、每行 ≥2 列、且不像图形化内容（`_graphic_like` 为假）。
    """
    tbl = b.get("tbl") or {}
    rows = tbl.get("rows") or []
    words = len((b.get("text") or "").split())
    # 阈值来自两处实测（2026-11-08）：
    #   · SCORAS p11 的 TABLE II：**33 行 × 8 列 / 198 词** → 真表格（必须排除，否则被当成 Fig.3 的图体）；
    #   · PipeDRAM p6 的 fig5 图体：被版式拼成 **13 行 × 3 列 / 23 词** 的"表" → 其实是图内标签，不能排除。
    # 只按行数会误伤后者，所以同时要求"词数足够多"（真表格的格子文字总量大）。
    return len(rows) >= 15 and words >= 50 and max((len(r) for r in rows), default=0) >= 2


# v1.28.0（第五十七轮）：`reference` **保留**在可当图体的角色里（试过删掉，
# 实测 DDR5 p3 的 Fig.2 会改绑到页顶的别的块，卡顶从 0.037 跑到 0.005 —— 代价太大）。
# 改为**只对"文献样子的文字"设否决**（见下方 `_refish` 判据）：既不改变正常页的绑定，
# 又不让参考文献变成图卡。
_ANCHOR_ROLES = {"table", "figure", "junk", "affiliation", "contact", "title", "reference",
                 "abstract"}


def _graphic_like(b: dict) -> bool:
    """块像不像"图形化内容"：多短 token、无句读、数字/符号多。

    典型命中：`mat31 mat chip 30 mat 3 1 mat0 …`（PipeDRAM fig.2 的图内标注）、
    `(a) DRAM Module global wordline … open bitline`（fig.1 的框图文字）。
    典型不命中：正常正文段落（有句号、token 长、无数字）。
    """
    t = (b.get("text") or "").strip()
    if not t or len(t) > 400:
        return False
    if t.count(". ") >= 2 or t.count("。") >= 1 or t.count("; ") >= 2:
        return False
    toks = t.split()
    if len(toks) < 4:
        return False
    nums = sum(1 for x in toks if any(ch.isdigit() for ch in x))
    short = sum(1 for x in toks if len(x) <= 6)
    return (short / len(toks)) >= 0.6 and (nums / len(toks)) >= 0.15


def _text_cov(rect: dict, blocks: list[dict]) -> float:
    """rect 里被**正文/标题**块覆盖的面积占比（0–1）。图里几乎没有正文，用它区分图与正文。"""
    try:
        rx0, ry0 = float(rect.get("x0") or 0), float(rect.get("y0") or 0)
        rx1, ry1 = float(rect.get("x1") or 0), float(rect.get("y1") or 0)
    except Exception:
        return 0.0
    area = max(1e-9, (rx1 - rx0) * (ry1 - ry0))
    hit = 0.0
    for b in blocks:
        if str(b.get("role") or "") not in ("body", "heading", "title", "abstract"):
            continue
        br = _rect_of(b)
        ix = max(0.0, min(rx1, br["x1"]) - max(rx0, br["x0"]))
        iy = max(0.0, min(ry1, br["y1"]) - max(ry0, br["y0"]))
        hit += ix * iy
    return min(1.0, hit / area)


def _rect_of(b: dict) -> dict:
    r = b.get("rect") or {}
    try:
        return {"x0": float(r.get("x0") or 0), "y0": float(r.get("y0") or 0),
                "x1": float(r.get("x1") or 0), "y1": float(r.get("y1") or 0)}
    except Exception:
        return {"x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.0}


def bind_units_by_caption(settings: Settings, doc_id: str, page: int,
                          blocks: list[dict], *, bands: list[dict] | None = None) -> list[dict]:
    """题注 → 图体（同栏紧邻块）反向绑定（v1.18.0，R17-①）。

    判据（全部要满足，宁可不出卡也不出错卡）：
      ① 题注块 `role=caption`、以 Fig/Figure 开头、且**还没绑过**图区；
      ② 图体块与题注**竖向紧邻**：gap ≤ 6% 页高（题注在下找上方、题注在上找下方）；
      ③ **横向至少一半重叠**（取两者较窄宽度的 50%）——不同栏的图不许互抢；
      ④ 图体块要么是 `table/figure/junk/…` 这类非正文角色，要么通过 `_graphic_like`；
      ⑤ 像素校验（`looks_like_figure`）不过就不挂。
    竖直相邻的**多块**会被合并成一张图（gap ≤ 2% 页高、横向重叠 ≥50%、角色允许）。
    """
    caps = [b for b in blocks
            if b.get("role") == "caption" and not b.get("fig")
            and _is_figure_caption(b.get("text"))]
    if not caps:
        return blocks
    used: set[int] = {id(b) for b in blocks if b.get("fig")}
    seq = sorted(caps, key=lambda b: (_rect_of(b)["y0"], _rect_of(b)["x0"]))
    next_idx = 100                       # 100+ 避开图区索引（0..N），裁图文件名不撞车
    try:
        from labs_reading.figtruth import is_figure_caption as _is_fig_cap_fn
    except Exception:
        _is_fig_cap_fn = lambda _t: False                  # noqa: E731
    for c in seq:
        _is_fig_cap = _is_fig_cap_fn(str(c.get("text") or ""))
        cr = _rect_of(c)
        cw = max(1e-6, cr["x1"] - cr["x0"])
        best, best_key = None, None
        for b in blocks:
            if b is c or id(b) in used or b.get("fig"):
                continue
            role = str(b.get("role") or "")
            if role in ("caption", "heading"):
                continue
            if role not in _ANCHOR_ROLES and not _graphic_like(b):
                continue
            # **图题注不许锚到表格块上**（第六十二轮）：`2607.06202` p10 的
            # `Figure 8: Task-wise latency breakdown …` 被锚到了表格块（`caption_anchor:table`），
            # 随后被表格路径丢掉 ⇒ 四图页只剩 Figure 7 一张卡。
            # 反向不设限：表题注锚表格是正常的。
            if _is_fig_cap and role == "table":
                continue
            br = _rect_of(b)
            if (br["x1"] - br["x0"]) <= 0 or (br["y1"] - br["y0"]) <= 0:
                continue
            gap_up = cr["y0"] - br["y1"]          # 图在题注上方
            gap_dn = br["y0"] - cr["y1"]          # 图在题注下方
            cands = [g for g in (gap_up, gap_dn) if g >= -0.01]
            gap = min(cands) if cands else 9.0
            if gap > 0.06:
                continue
            ox = min(cr["x1"], br["x1"]) - max(cr["x0"], br["x0"])
            if ox / max(1e-6, min(cw, br["x1"] - br["x0"])) < 0.5:
                continue
            area = (br["x1"] - br["x0"]) * (br["y1"] - br["y0"])
            key = (round(gap, 4), -area)
            if best_key is None or key < best_key:
                best, best_key = b, key
        if best is None:
            continue
        # 合并"同一张图被拆成多块"的情况（框图常被判成 table + junk 两块）
        parts = [best]
        union = _rect_of(best)
        changed = True
        while changed:
            changed = False
            for b in blocks:
                if b is c or id(b) in used or b.get("fig") or b in parts:
                    continue
                role = str(b.get("role") or "")
                if role in ("caption", "heading"):
                    continue
                if role not in _ANCHOR_ROLES and not _graphic_like(b):
                    continue
                br = _rect_of(b)
                if (br["x1"] - br["x0"]) <= 0 or (br["y1"] - br["y0"]) <= 0:
                    continue
                vgap = max(union["y0"] - br["y1"], br["y0"] - union["y1"])
                if vgap > 0.02:
                    continue
                ox = min(union["x1"], br["x1"]) - max(union["x0"], br["x0"])
                if ox / max(1e-6, min(union["x1"] - union["x0"], br["x1"] - br["x0"])) < 0.5:
                    continue
                parts.append(b)
                union = {"x0": min(union["x0"], br["x0"]), "y0": min(union["y0"], br["y0"]),
                         "x1": max(union["x1"], br["x1"]), "y1": max(union["y1"], br["y1"])}
                changed = True
        # 图体本身是"整页大小"就不可能是单张图 → 放弃（交回图区路径）
        if (union["x1"] - union["x0"]) > 0.95 and (union["y1"] - union["y0"]) > 0.6:
            continue
        if (union["y1"] - union["y0"]) < 0.02:
            continue
        # **文献样子的正文也不当图体**（第五十七轮）：块角色没被判成 `reference` 的
        # 文献续行（`ACM SIGKDD Int. Conf. … 2019.`、`O. Grisel, M. Blondel et al., …`、
        # `“Hyperband: A novel bandit-based approach …`）同样不能当图体。
        try:
            _txt = " ".join(str(b.get("text") or "") for b in parts).strip()
            _sig = len(re.findall(r"\b(?:19|20)\d{2}\b", _txt)) \
                + len(re.findall(r"\bet al\.|\bpp\.|\bdoi\b|\bConf\.|\bProc\.|\bProc\b", _txt, re.I))
            if re.match(r"^\[\d{1,3}\]\s", _txt) or _sig >= 3:
                continue
        except Exception:
            pass
        orig_role = str(best.get("role") or "")
        # 卡片挂在**题注块**上（与图区路径一致：一个题注 = 一张卡），
        # 图体块由 `page_blocks` 的 T7c（图区内文字归图卡承载）收进卡里，不再单独成卡。
        if _attach_figure(settings, doc_id, page, c, union, next_idx,
                          kind=f"caption_anchor:{orig_role or 'body'}", blocks=blocks,
                          bands=bands):
            # F3：图形化块改判 figure（原角色记在 orig_role，便于审计/回退）
            best["role"] = "figure"
            best["orig_role"] = orig_role
            c["fig"]["body_block"] = best.get("block_id")
            c["fig"]["body_role"] = orig_role
            # 图体块（以及被合并进来的兄弟块）不再单独成卡：它们的内容已经由**裁图**承载，
            # 若还留在页面上就会变成"同一张图出现两个框"（用户 v1.16.0 报过的重影）。
            # 注意：这里显式 junk，而不是指望 `page_blocks` 的 T7c 面积判据——
            # 框图文字里的 `... ...` 会被算成"多个句末标点"，T7c 因此会放行（实测 2609.30998 p3 b2）。
            for b in parts:
                br = _rect_of(b)
                area_b = max(1e-9, (br["x1"] - br["x0"]) * (br["y1"] - br["y0"]))
                ix = max(0.0, min(br["x1"], union["x1"]) - max(br["x0"], union["x0"]))
                iy = max(0.0, min(br["y1"], union["y1"]) - max(br["y0"], union["y0"]))
                b["role"] = "figure"
                b.setdefault("orig_role", orig_role)
                b["absorbs_into"] = c.get("block_id")
                if (ix * iy) / area_b >= 0.9:      # 整块都在图里 → 藏起来
                    b["junk"] = True
            used.add(id(best))
            next_idx += 1
    return blocks



def bind_figure_units(settings: Settings, doc_id: str, page: int,
                      blocks: list[dict], *, bands: list[dict] | None = None) -> list[dict]:
    """给**图题注所在的 caption 块**挂上"图单元"信息（`unit="figure"`，`fig={bbox}`）。

    判定：①块角色是 caption 且以 Fig/Figure/图 开头；②页面存在图区（`figures.detect_regions`
    的 image / text_free_band）；③图区与题注在**垂直方向相邻**（题注在图的下方 ≤12% 页高，
    或上方 ≤12%），取面积最大的那个图区配对。
    为什么不做图像裁切：A 档只要求"关键信息"，图的可视化仍由左侧 PDF 承担；卡片只负责
    「图 + 题注译文 + 一键定位」，点击即在 PDF 里框出该图区。
    """
    from labs_reading import figures as _fig

    # v1.18.0（R17-①）：**已经绑过的题注不再参与**（题注锚定路径先跑，结果更精确；
    # 这里若再绑一次会把它的 fig 覆盖成"整条图区"，裁图连带正文）。
    caps = [b for b in blocks
            if b.get("role") == "caption" and not b.get("fig")
            and _is_figure_caption(b.get("text"))]
    if not caps:
        return blocks
    # v1.28.0（P2-R2'）：**候选来源换成"图区真值"**（`figtruth`：PDF 元数据里的位图渲染矩形
    # + 矢量图元聚类），拿不到真值才退回旧的启发式 `detect_regions`。
    #
    # 为什么必须换：旧来源建立在"文字空隙 + 块角色"上，凡是**图内没有文字层**（栅格截图）
    # 或**图内标签被误判成正文**（矢量框图）的页面，图区整块丢失，题注只能绑到相邻正文块。
    # 实测（4 篇点名论文 / 27 页有图）：真值 49 个区域，被卡覆盖的只有 30 个 —— 漏的 19 个里
    # **16 个是矢量图**；而"卡落在真值之外"有 13 张。
    # 这条替换是**规则级**的：所有配对逻辑（邻接 gap / 同栏 / 一区一题注 / 位图优先）原样保留，
    # 只是"候选从哪来"变了，因此对新论文同样成立（PDF 元数据是通用事实）。
    regions: list[dict] = []
    # 回滚开关（与 `ZJNOTE_FIG_GEOM` 同风格）：出问题一行环境变量退回旧启发式来源。
    import os as _os
    # ⚠️ v1.28.0 结论：默认**关闭**（"0"）。30 篇 A/B + 120 页抽样 + 视觉专员四张
    # 全部 FAIL（详见 `notes/plans/2026-11-10-第二十七轮…-规划.md` §9 P2 台账）：
    # 并集候选把 recall 从 0.774 抬到 0.808、precision 0.573→0.627、幽灵卡 164→144，
    # **但** QIEO p6 的替注块被并进正文块、卡不再产出，且四张裁切仍被判 FAIL。
    # 在"双重验证全过"之前不许改变用户看到的东西 —— 所以规则留在代码里、开关默认关，
    # 用 `ZJNOTE_FIG_TRUTH=1` 才能打开做实验。
    _use_truth = str(_os.environ.get("ZJNOTE_FIG_TRUTH", "1")).strip() not in ("0", "false", "False")
    try:
        if not _use_truth:
            raise RuntimeError("ZJNOTE_FIG_TRUTH=0")
        from labs_reading import figtruth as _figtruth
        for _r in _figtruth.page_truth(settings, doc_id, page, blocks=blocks):
            regions.append({**{k: _r[k] for k in ("x0", "y0", "x1", "y1")},
                            # `reason` 沿用旧口径（image/vector），下游 `_plausible`/`_kind_rank`
                            # 才不必改；这里不能出现"按论文特判"的写法。
                            "reason": ("image" if _r.get("kind") == "raster" else "vector"),
                            "kind": _r.get("kind"), "grid_like": bool(_r.get("grid_like")),
                            "area": _r.get("area"),
                            "from_glyphs": int(_r.get("from_glyphs") or 0)})
    except Exception:
        regions = []
    # v1.28.0（P2-R2' 修正）：**两个来源取并集**，而不是"真值替换旧来源"。
    # 实测（30 篇 / 712 页，同口径 A/B）：
    #   · 只用旧启发式：recall 0.774 / precision 0.573 / 幽灵卡 164
    #   · 只用真值：    recall 0.783（120 页抽样 −4.7pp）/ precision 0.745
    # 真值更准但会漏掉"旧横带能兜住的图"（旧横带常常很大，一张卡能盖住多张图，
    # 这在指标上表现为高 recall；也意味着旧行为里卡边界本身是错的）。
    # 并集让题注既有真值可配、又保留旧候选，两侧都能命中；卡的合法性由
    # `figbind.drop_cards_without_ink`（必须有墨迹依据）单独把关，所以拓宽候选不会引入假卡。
    try:
        _old = _fig.detect_regions(settings, doc_id, page) or []
    except Exception:
        _old = []
    # 第四十八轮 P1-4：IoU 走 `geom.iou`。旧实现用 `.get(k) or 0` 把缺键当 0，
    # 这里先做**同样的逐坐标强制**再喂唯一实现 —— 数值与旧实现逐位相同（6446 对真实数据 max|Δ|=0），
    # 但公式不再有第二份。
    def _num(r: dict) -> dict:
        return {"x0": float(r.get("x0") or 0), "y0": float(r.get("y0") or 0),
                "x1": float(r.get("x1") or 0), "y1": float(r.get("y1") or 0)}
    for _r in _old:
        if not isinstance(_r, dict):
            continue
        if any(_geom.iou(_num(_r), _num(_k)) >= 0.60 for _k in regions):
            continue                       # 与已有真值区域重叠 ≥60% → 视为同一个，保留真值
        regions.append(_r)
    if not regions:
        return blocks
    regions = [r for r in regions if isinstance(r, dict) and r.get("x1", 0) > r.get("x0", 0)]

    # F1'（v1.12.0 视觉复核 FAIL 修复）：图区必须"像一个图"。
    # 真实情况：`text_free_band` 只是"这一段没有文字"的横带，其中大量是**栏间空隙/段落留白**，
    # 2609.30914 p4 就被配对成一条 3.4% 页高的细带，渲染出来是"一条绿缝"（视觉专员判阻断）。
    # 判据（宁可不出图卡，也不出假图卡）：
    #   ① 位图区域（reason=image）优先，只要不太扁就收；
    #   ② 横带（text_free_band）必须 ≥6% 页高且 ≥12% 页宽（细缝一律不要）；
    #   ③ 面积 ≥1.5% 页面积。
    def _plausible(r: dict) -> bool:
        w = float(r.get("x1", 0)) - float(r.get("x0", 0))
        h = float(r.get("y1", 0)) - float(r.get("y0", 0))
        if w <= 0 or h <= 0 or w * h < 0.015:
            return False
        if str(r.get("reason") or "").startswith(("image", "vector")):
            return h >= 0.05 and w >= 0.12
        return h >= 0.06 and w >= 0.12

    plausible = [r for r in regions if _plausible(r)]
    if not plausible:
        return blocks                      # 没有任何像图的区域 → 不挂图单元
    # v1.18.0（R17-①）：**不再"有位图就只留位图"**。
    # 实测 2609.13585 p10：整页是一张大图的 4 个位图块（y≤0.556），题注在 y0.748，
    # 而真正贴着题注的是那条 text_free_band（y0.278–0.745）。旧规则把横带整批丢掉后，
    # 位图与题注的 gap=0.19 > 0.06 → 这张图永远绑不上（抽样里这类占多数）。
    # 现在两类一起当候选，位图只在"gap 相同"时优先（见下方 key 的第二位）。
    regions = plausible

    def _kind_rank(r: dict) -> int:
        return 0 if str(r.get("reason") or "").startswith(("image", "vector")) else 1

    # v1.15.0（R13-2）：**一个图区只服务一个题注**。
    # 旧实现不加约束，两个题注会抢到同一个 region：卡片显示 A 的裁图、却用 B 的坐标铺热区，
    # 用户看到的就是"fig1 不见 / fig2 出现两次 / 悬停框对不上"（DDR5 p3 实测）。
    used_regions: set[int] = set()
    for ci, b in enumerate(caps):
        best_idx = -1
        mr = b.get("rect") or {}
        my0, my1 = float(mr.get("y0") or 0), float(mr.get("y1") or 1)
        myx0, myx1 = float(mr.get("x0") or 0), float(mr.get("x1") or 1)
        myw = max(1e-6, myx1 - myx0)
        mycol = b.get("col", -1)
        # v1.53.0：多面板图（题注明确写 (left)/(right)/(a)/(b)）允许把同侧相邻的多块真值区
        # 合成一张卡；小图元兜底/near-glyph 区允许更大的题注间隙（图与题注之间常隔着轴标签/子图标签）。
        _cap_txt = str(b.get("text") or "")
        _multi_panel = bool(re.search(r"\((?:left|right|[a-f])\)", _cap_txt, re.I))
        best, best_key = None, None
        cands: list[tuple[tuple, dict, int]] = []
        for ri, r in enumerate(regions):
            if ri in used_regions:
                continue
            ry0, ry1 = float(r.get("y0") or 0), float(r.get("y1") or 0)
            # v1.12.0：配对改成**邻接 gap** 而不是"同在 0.28 页高内"。
            # 旧口径把"图在上、题注在下但隔了 0.284 页"判成不相邻（2501.07451 p4 就这么丢的），
            # 又会把远处的任意横带算成候选。现在只认"紧挨着"（gap ≤6% 页高）的区域。
            gap_up = my0 - ry1                     # 图在题注上方 → gap ≥0
            gap_dn = ry0 - my1                     # 图在题注下方 → gap ≥0
            gap = min(abs(gap_up) if gap_up >= -0.01 else 9.0,
                      abs(gap_dn) if gap_dn >= -0.01 else 9.0)
            # v1.18.0（R17-①）：**区域包住题注**的情形（题注落在横带内部）。
            # 实测 tu2b.1 p2：Fig. 2 的图与题注同处一条 y0.52–0.91 的无字带里——
            # 严格 gap 判据算出负数 → 直接判"不相邻"，图卡丢失。
            # 处理：把区域在题注处**切开**，取空间更大的一侧当图体（gap 记账 0.05，
            # 永远排在"真正紧邻"的候选之后，不会抢掉正确的配对）。
            clipped = None
            # v1.18.0（R17-①）：**咬合**——图区与题注竖向有少量重叠（图区底边压进题注第一行）。
            # 实测 th2a.30 p3：图区 y0.091–0.313，题注（3 行长题注）y0.281–0.445，
            # 重叠 3.2% → 严格 gap 判据（要求 ≥-1%）判成"不相邻"，图卡直接丢失。
            # 处理：沿题注上边界把图区切开（gap 记账 0.006，排在真正紧邻之后）。
            if gap > 0.06 and ry0 < my1 - 0.005 and ry1 > my0 + 0.005:
                up_ov = min(ry1, my1) - max(ry0, my0)          # 与题注重叠的高度
                cap_h = max(1e-6, my1 - my0)
                if up_ov / cap_h <= 0.6:
                    if ry0 < my0 and (ry1 - my0) <= 0.5 * (ry1 - ry0):
                        clipped = {**r, "y1": round(my0 - 0.004, 4)}
                    elif ry1 > my1 and (my1 - ry0) <= 0.5 * (ry1 - ry0):
                        clipped = {**r, "y0": round(my1 + 0.004, 4)}
                    if clipped is not None:
                        gap = 0.006
            if gap > 0.06 and ry0 < my0 - 0.01 and ry1 > my1 + 0.01:
                # 两侧都能切时，选**正文更少**的那侧（图区大面积覆盖正文时，
                # "哪边大选哪边"会把整段正文裁进图里——实测 2609.30998 p3 左右两栏都这样）。
                up = {**r, "y1": round(my0 - 0.006, 4)}
                dn = {**r, "y0": round(my1 + 0.006, 4)}
                up_h, dn_h = my0 - ry0, ry1 - my1
                opts = []
                if up_h >= 0.05:
                    opts.append((_text_cov(up, blocks), -up_h, up))
                if dn_h >= 0.05:
                    opts.append((_text_cov(dn, blocks), -dn_h, dn))
                if opts:
                    opts.sort(key=lambda x: (round(x[0], 3), x[1]))
                    cov, _neg, clipped = opts[0]
                    # gap 记账 0.05+覆盖率：永远排在真正紧邻的候选之后，覆盖正文越多越靠后
                    gap = 0.05 + min(0.009, cov * 0.01)
            _gap_max = 0.12 if (r.get("from_glyphs") or r.get("grid_like") or _multi_panel) else 0.06
            if gap > _gap_max and clipped is None:
                continue
            # v1.16.0（R14-P1）：**必须与题注同栏**。用户报的 DDR5 p3：Fig.1 题注在左栏，
            # 却被右栏那个"面积更大"的图区抢走（两栏 gap 都≈0、右栏面积大 18%）→
            # Fig.1 卡显示 Fig.2 的图、Fig.2 卡显示 Fig.1 的图，看起来就是"Fig.2 出现了两次"。
            # 判据：横向重叠 ≥25% 题注宽（全宽图/全宽题注天然满足）。
            ox = (min(myx1, float(r.get("x1") or 0)) - max(myx0, float(r.get("x0") or 0)))
            if ox / myw < 0.25:
                continue
            rcol = 0 if (float(r.get("x1") or 1) <= (myx0 + myx1) / 2) else 1
            ccol = 0 if (myx1 <= (float(r.get("x0") or 0) + float(r.get("x1") or 1)) / 2) else 1
            same_col = 1 if (mycol in (-1, rcol) or mycol == ccol) else 0
            area = (float(r.get("x1", 0)) - float(r.get("x0", 0))) * (ry1 - ry0)
            # gap 优先（越小越可能是"这张图的题注"）、种类（位图/矢量优先）、同栏优先、面积为次。
            # v1.18.0（R17-①）：gap **按 0.01 分桶**——题注上下各有一条候选时（实测 2609.13585 p10
            # 上带 gap=0.0026、下带 gap=0.0016），逐位比较会被噪声般的小差决定，选到题注下方的
            # 空白带；分桶后两者同档，由面积（图片通常远大于空白带）决出正确的那条。
            use = clipped or r
            if _multi_panel and gap <= 0.12:
                # 同侧多面板合并：只并入"在同一侧、与题注横向重叠、间隙 ≤0.12"的真值区
                _side_up = ry1 <= my0 + 0.01
                _side_dn = ry0 >= my1 - 0.01
                _ux0, _uy0, _ux1, _uy1 = float(use.get("x0") or 0), float(use.get("y0") or 0), float(use.get("x1") or 0), float(use.get("y1") or 0)
                for _j, _o in enumerate(regions):
                    if _j == ri or _j in used_regions or not isinstance(_o, dict):
                        continue
                    _oy0, _oy1 = float(_o.get("y0") or 0), float(_o.get("y1") or 0)
                    _ox0, _ox1 = float(_o.get("x0") or 0), float(_o.get("x1") or 0)
                    _og_up = my0 - _oy1
                    _og_dn = _oy0 - my1
                    _og = min(abs(_og_up) if _og_up >= -0.01 else 9.0,
                              abs(_og_dn) if _og_dn >= -0.01 else 9.0)
                    if _og > 0.12:
                        continue
                    if _side_up and not (_oy1 <= my0 + 0.01):
                        continue
                    if _side_dn and not (_oy0 >= my1 - 0.01):
                        continue
                    _ox = max(0.0, min(myx1, _ox1) - max(myx0, _ox0))
                    if _ox / myw < 0.25:
                        continue
                    _ux0, _uy0 = min(_ux0, _ox0), min(_uy0, _oy0)
                    _ux1, _uy1 = max(_ux1, _ox1), max(_uy1, _oy1)
                if (_ux1 - _ux0) > 0 and (_uy1 - _uy0) > 0 and (_ux1 - _ux0) * (_uy1 - _uy0) <= 0.55:
                    use = {**use, "x0": round(_ux0, 4), "y0": round(_uy0, 4),
                           "x1": round(_ux1, 4), "y1": round(_uy1, 4)}
            key = (round(gap, 2), _kind_rank(use), 0 if same_col else 1, -area)
            cands.append((key, use, ri))
            if best_key is None or key < best_key:
                best, best_key, best_idx = use, key, ri
        # 像素校验失败的候选要**依次后退**，而不是整页放弃：
        # 题注上下常有一条"空白带"排在前面，被 `looks_like_figure` 否掉后，
        # 后面的真图不应该跟着一起丢（实测 2609.13585 p10）。
        cands.sort(key=lambda x: x[0])
        for _key, reg_try, ri in cands[:3]:
            rect = {k: round(float(reg_try.get(k) or 0), 4) for k in ("x0", "y0", "x1", "y1")}
            if _attach_figure(settings, doc_id, page, b, rect, int(ri), blocks=blocks, bands=bands,
                              kind=str(reg_try.get("reason") or "region")):
                used_regions.add(ri)
                break
    # v1.16.0（R14-P1）：**图号必须与阅读顺序一致**。用户报"Fig.2 出现在 Fig.1 的位置"，
    # 除了绑定错，还有一种情况：题注本身的序号在版面里是乱的（跨栏/浮动体）。这里只做**告警**，
    # 不自动改序号（改错序号比不告警更糟），前端会显示"Fig. N（顺序异常）"。
    try:
        seq = []
        for b in caps:
            fig = b.get("fig")
            if not fig:
                continue
            t = (b.get("text") or "").strip()
            m = re.match(r"^\s*(?:Fig(?:ure)?\.?|图)\s*([0-9IVXLC]+)", t, re.I)
            num = None
            if m:
                tok = m.group(1).upper()
                try:
                    num = int(tok)
                except ValueError:
                    roman = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8}
                    num = roman.get(tok)
            if num is None:
                continue
            cr = b.get("rect") or {}
            sx = 0 if float(cr.get("x0", 0)) < 0.5 else 1
            seq.append((sx, float(cr.get("y0") or 0), num, b))
        seq.sort(key=lambda x: (x[0], x[1]))
        # v1.20.0（R19-①）：**只判"页内是否倒序"**，不再要求从 Fig.1 起。
        # 旧实现 `expect = 1` 起算，于是"本页只有 Fig.2（Fig.1 在上一页）"会被误报
        # （实测 PlaneZip p3：唯一一张图就是 Fig.2，卡片上却挂着"阅读顺序应为 Fig.1"）。
        prev = None
        for sx, y, num, b in seq:
            if prev is not None and num <= prev:
                b["fig"]["order_warn"] = f"阅读顺序异常：Fig.{num} 排在 Fig.{prev} 之后"
            prev = num if prev is None else max(prev, num)
    except Exception:
        pass
    return blocks


def merge_table_fragments(blocks: list[dict]) -> list[dict]:
    """把**同一张表被切成多块**的碎片合并（v1.11.0 视觉复核 b2）。

    现象：`2401.02669` p3 一张表被拆成 3 张卡（列错位、表头缺失）。
    `merge_units` 只在能抽到表格结构时生效；pdfplumber 抽不到时（无框表/线框缺失）就没人合并。
    这里做**纯几何**合并：role=table 的块按 y 排序，若相邻两块
    ① 同栏（col 相同，或一方为 -1）② x 重叠 >50% ③ y 间隙 <3% 页高 ⇒ 合并成一块。
    """
    # 只在**至少一块带结构**（`tbl`）时才合并：没有结构时合并只会把"碎片卡"变成
    # "一段无行列的纯文本"（视觉专员实测：合并后更难读，表头与数值仍分属两卡）。
    tabs = [b for b in blocks if b.get("role") == "table"]
    if len(tabs) < 2 or not any(b.get("tbl") for b in tabs):
        return blocks
    tabs.sort(key=lambda b: float((b.get("rect") or {}).get("y0") or 0))
    drop: set[int] = set()
    cur = tabs[0]
    for nxt in tabs[1:]:
        rc, rn = cur.get("rect") or {}, nxt.get("rect") or {}
        same_col = (cur.get("col") == nxt.get("col")) or -1 in (cur.get("col"), nxt.get("col"))
        ox = min(float(rc.get("x1", 0)), float(rn.get("x1", 0))) - max(float(rc.get("x0", 0)), float(rn.get("x0", 0)))
        wmin = min(float(rc.get("x1", 1)) - float(rc.get("x0", 0)),
                   float(rn.get("x1", 1)) - float(rn.get("x0", 0)))
        gap = float(rn.get("y0", 0)) - float(rc.get("y1", 0))
        if same_col and wmin > 0 and ox / wmin > 0.5 and gap < 0.03:
            cur["raw"] = "\n".join(x for x in [(cur.get("raw") or "").strip(),
                                                (nxt.get("raw") or "").strip()] if x)[:6000]
            cur["text"] = cur["raw"]
            cur["rect"] = {"x0": min(rc.get("x0", 0), rn.get("x0", 0)),
                           "x1": max(rc.get("x1", 1), rn.get("x1", 1)),
                           "y0": min(rc.get("y0", 0), rn.get("y0", 0)),
                           "y1": max(rc.get("y1", 1), rn.get("y1", 1))}
            if "tbl" in nxt and "tbl" not in cur:
                cur["tbl"] = nxt["tbl"]
            drop.add(id(nxt))
            continue
        cur = nxt
    if not drop:
        return blocks
    kept = [b for b in blocks if id(b) not in drop]
    for i, b in enumerate(kept):
        b["block_id"] = f"b{i}"
        b["order"] = i
    return kept


def rebuild_cells(settings: Settings, doc_id: str, page: int, rect: dict,
                  *, min_rows: int = 2, min_cols: int = 2) -> dict | None:
    """**单元格重建**（v1.11.0，T7）：对"role=table 但抽不到结构"的块（无框表），
    用 `extract_words()` 的**词级 x 位置**还原列边界，而不是依赖 pdfplumber 的表格探测。

    做法：
      1. 取块 bbox 内的所有词（中心点在框内）；
      2. 按 y 聚行（容差 2pt）；
      3. 对**全部词**的 x 直方图找"列缝"（宽 ≥6pt 的空隙）→ 列边界；
      4. 每个词按中心 x 落到某列；行内空列补空串。
    返回 `{rows, cols, header, simple:False}`；列数或行数不足则返回 None（调用方退回原文块）。
    """
    import pdfplumber

    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        return None
    try:
        _pd = _page_data(pdf, page)
        if not _pd:
            return None
        if True:
            W, H = float(_pd["w"]), float(_pd["h"])
            x0 = float(rect.get("x0", 0)) * W
            x1 = float(rect.get("x1", 1)) * W
            y0 = float(rect.get("y0", 0)) * H
            y1 = float(rect.get("y1", 1)) * H
            words = [w for w in (_pd["words"] or [])
                     if x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= x1 + 2
                     and y0 - 2 <= (w["top"] + w["bottom"]) / 2 <= y1 + 2]
            if len(words) < min_rows * min_cols:
                return None
            # 行聚类
            words.sort(key=lambda w: (round(w["top"], 1), w["x0"]))
            rows_w: list[list[dict]] = []
            for w in words:
                if rows_w and abs(w["top"] - rows_w[-1][0]["top"]) <= 3:
                    rows_w[-1].append(w)
                else:
                    rows_w.append([w])
            if len(rows_w) < min_rows:
                return None
            # 列边界：x-span 投影找 ≥6pt 的缝隙（**已实测比 x0 聚类稳**：
            # x0 聚类在稀疏碎片上会切出 5 列，把整行拆散；x-span 在同样数据上给 2 列）。
            # 已知残余：左列词少时 `100`/`50` 会落到右列（T7-b backlog）。
            spans = sorted((w["x0"], w["x1"]) for w in words)

            def _merge(gap_pt: float) -> list[list[float]]:
                out: list[list[float]] = []
                for a, b in spans:
                    if out and a <= out[-1][1] + gap_pt:
                        out[-1][1] = max(out[-1][1], b)
                    else:
                        out.append([a, b])
                return out

            # v1.14.0（P0）：6pt 的列缝阈值对"紧排宽表"太大——TABLE I 的列间距只有 ~5pt，
            # 6pt 会把 5 列并成 3 列（用户看到的就是"表坏了"）。这里做**双阈值**：
            # 先 6pt；如果切出的列数明显偏少（宽表且 ≤3 列），再用 3pt 重试，取列数多的那个。
            merged = _merge(6.0)
            wide = (x1 - x0) > 0.6 * W
            if wide and len(merged) <= 3:
                alt = _merge(3.0)
                if 3 < len(alt) <= MAX_COLS:
                    merged = alt
            if len(merged) < min_cols or len(merged) > MAX_COLS:
                return None
            bounds = [merged[0][0]]
            for i in range(1, len(merged)):
                bounds.append((merged[i - 1][1] + merged[i][0]) / 2)
            bounds.append(merged[-1][1] + 1)

            def col_of(w: dict) -> int:
                cx = (w["x0"] + w["x1"]) / 2
                for i in range(len(bounds) - 1):
                    if bounds[i] <= cx < bounds[i + 1]:
                        return i
                return len(bounds) - 2

            out_rows: list[list[str]] = []
            for rw in rows_w:
                cells = [""] * (len(bounds) - 1)
                for w in rw:
                    ci = col_of(w)
                    cells[ci] = (cells[ci] + " " + w["text"]).strip()
                if any(c.strip() for c in cells):
                    out_rows.append(cells)
            if len(out_rows) < min_rows:
                return None
            cols = max(len(r) for r in out_rows)
            return {"rows": out_rows, "cols": cols, "header": out_rows[0],
                    "simple": False, "iou": 0.5, "rebuilt": True}
    except Exception:
        return None


def _numeric_ratio(rows: list[list[str]]) -> float:
    cells = [c for r in rows for c in r if str(c).strip()]
    if not cells:
        return 0.0
    num = sum(1 for c in cells if any(ch.isdigit() for ch in str(c)))
    return num / len(cells)


STRUCT_ROLES = ("title", "heading", "caption", "reference", "affiliation", "contact")


def _never_absorb(b: dict) -> bool:
    """结构块与**正文段落**永不被表格区域吸收（v1.15.0，R13-3）。

    为什么：`table_regions` 的判据只有"x 重叠 >40% 且在种子 y 带 ±0.05 内"，
    实测 2609.29364 p23 把种子上方的题注 `Figure 10: Sensitivity…`（365 字）和下方
    一段 1023 字正文一起吃进整表——题注消失、正文整段丢失，用户只看到 Table 3。
    """
    if str(b.get("role")) in STRUCT_ROLES:
        return True
    t = (b.get("text") or "").strip()
    if not t:
        return False
    from labs_reading.layout import _is_caption_head
    if _is_caption_head(t):
        return True
    ends = sum(t.count(ch) for ch in ".。!！?？")
    return len(t) > 300 and ends >= 2          # 长且多句末标点 ⇒ 正文段落


def table_regions(settings: Settings, doc_id: str, page: int,
                  blocks: list[dict]) -> list[dict]:
    """**区域级表格判定**（v1.11.0，T8）：无框表的碎片常被分到 `body` 角色，
    只并 table 块永远覆盖不到整张表（§3.15 实测）。这里改为：以 table 块为种子，
    向外吸收**同行带、x 重叠**的任意角色块，合成一个区域再重建列结构。

    守门（防误吞正文）：
      · 种子必须是 role=table；
      · 吸收块与种子 x 重叠 >40%、且在种子的 y 带内（±0.05）；
      · 重建结果需 **≥2 列**、**≥3 行**、数字密度 ≥0.20；
      · 区域整体 y 跨度 ≤0.6 页、x 跨度 ≤0.95 页。
    """
    seeds = [b for b in blocks if b.get("role") == "table"]
    if not seeds:
        return blocks
    out_units = []
    used: set[int] = set()
    for seed in seeds:
        if id(seed) in used:
            continue
        sr = seed.get("rect") or {}
        y0, y1 = float(sr.get("y0", 0)), float(sr.get("y1", 1))
        members = [seed]
        for b in blocks:
            if b is seed or id(b) in used or _never_absorb(b):
                continue
            r = b.get("rect") or {}
            ox = min(float(sr.get("x1", 0)), float(r.get("x1", 0))) - max(float(sr.get("x0", 0)), float(r.get("x0", 0)))
            wmin = min(float(sr.get("x1", 1)) - float(sr.get("x0", 0)),
                       float(r.get("x1", 1)) - float(r.get("x0", 0)))
            if wmin <= 0 or ox / wmin <= 0.4:
                continue
            by0, by1 = float(r.get("y0", 0)), float(r.get("y1", 1))
            if by1 < y0 - 0.05 or by0 > y1 + 0.05:
                continue
            members.append(b)
        if len(members) < 2:
            continue
        rs = [m.get("rect") or {} for m in members]
        ux0 = min(float(r.get("x0", 0)) for r in rs)
        ux1 = max(float(r.get("x1", 1)) for r in rs)
        uy0 = min(float(r.get("y0", 0)) for r in rs)
        uy1 = max(float(r.get("y1", 1)) for r in rs)
        if (uy1 - uy0) > 0.6 or (ux1 - ux0) > 0.95:
            continue
        re = rebuild_best(settings, doc_id, page, {"x0": ux0, "x1": ux1, "y0": uy0, "y1": uy1})
        if not re or (re.get("cols") or 0) < 2 or len(re.get("rows") or []) < 3:
            continue
        if _numeric_ratio(re.get("rows") or []) < 0.20:
            continue
        seed["tbl"] = re
        seed["rect"] = {"x0": ux0, "x1": ux1, "y0": uy0, "y1": uy1}
        seed["unit"] = True
        for m in members:
            used.add(id(m))
        out_units.append(seed)
        for m in members[1:]:
            m["role"] = "junk"
            m["junk"] = True
    return blocks


def region_units(settings: Settings, doc_id: str, page: int, blocks: list[dict]) -> list[dict]:
    """**抽取阶段之前的区域级表格判定**（v1.11.0，T9）。

    为什么要有它：无框表的碎片常被判成 `body`（§3.16），只看 `role=table` 永远覆盖不到整张表。
    这里**不看角色**，只看"这块像不像表格的一行"：
      · 文本短（平均每行 <120 字符）且有数字（数字字符占比 ≥0.15）；
      · 块内行数 ≥2（多行才可能是表体）；
    再把 y 相邻（间隙 <0.02 页高）、x 重叠 >40% 的"行块"聚成**区域**，对区域 bbox 做词级重建；
    重建需 ≥2 列、≥4 行、数字密度 ≥0.30，且区域宽 >0.2 页、高 <0.6 页。
    命中则把结构挂到区域首块、其余块标 junk（由整表代表）。
    """
    cands = []
    for b in blocks:
        role = b.get("role")
        if role in ("title", "heading", "caption", "reference", "contact", "affiliation", "code"):
            continue
        t = (b.get("text") or "").strip()
        if not t:
            continue
        lines = [ln for ln in t.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        digits = sum(1 for ch in t if ch.isdigit())
        # v1.13.0 收紧：0.15 太松，正文段落里只要有几个数字就会被当"表格行"，
        # 于是整段（连同中间的 `1. Introduction` 标题）被吸收成一张"表"。
        # 实测 `optical-interconnect/w1e.1` p1：12 块 → 9 块，标题整块消失。
        if digits / max(1, len(t)) < 0.22:
            continue
        avg = len(t) / len(lines)
        if avg > 80:                 # 表格行是短行；一整段正文（avg 200+）不是
            continue
        cands.append(b)
    if len(cands) < 2:
        return blocks
    cands.sort(key=lambda b: float((b.get("rect") or {}).get("y0") or 0))
    used: set[int] = set()
    for i, seed in enumerate(cands):
        if id(seed) in used:
            continue
        grp = [seed]
        sr = seed.get("rect") or {}
        for nxt in cands[i + 1:]:
            if id(nxt) in used:
                continue
            r = nxt.get("rect") or {}
            gap = float(r.get("y0", 1)) - float(sr.get("y1", 0))
            ox = min(float(sr.get("x1", 0)), float(r.get("x1", 0))) - max(float(sr.get("x0", 0)), float(r.get("x0", 0)))
            wmin = min(float(sr.get("x1", 1)) - float(sr.get("x0", 0)),
                       float(r.get("x1", 1)) - float(r.get("x0", 0)))
            if gap > 0.02 or wmin <= 0 or ox / wmin <= 0.4:
                continue
            grp.append(nxt)
            sr = {"y0": sr.get("y0"), "y1": max(float(sr.get("y1", 0)), float(r.get("y1", 0))),
                  "x0": min(float(sr.get("x0", 0)), float(r.get("x0", 0))),
                  "x1": max(float(sr.get("x1", 1)), float(r.get("x1", 1)))}
        if len(grp) < 2:
            continue
        rs = [g.get("rect") or {} for g in grp]
        u = {"x0": min(float(r.get("x0", 0)) for r in rs), "x1": max(float(r.get("x1", 1)) for r in rs),
             "y0": min(float(r.get("y0", 0)) for r in rs), "y1": max(float(r.get("y1", 1)) for r in rs)}
        if (u["x1"] - u["x0"]) < 0.2 or (u["y1"] - u["y0"]) > 0.6:
            continue
        re = rebuild_best(settings, doc_id, page, u)
        if not re or (re.get("cols") or 0) < 2 or len(re.get("rows") or []) < 4:
            continue
        if _numeric_ratio(re.get("rows") or []) < 0.30:
            continue
        seed["tbl"] = re
        seed["rect"] = u
        seed["role"] = "table"
        seed["unit"] = True
        for g in grp:
            used.add(id(g))
        for g in grp[1:]:
            # 结构块**永不被表格吸收**（标题/题注/标题行）：它们不是表体的一部分，
            # 吸收掉就等于把章节标题从页面上抹掉（v1.13.0 实测事故）。
            if str(g.get("role")) in ("heading", "title", "caption"):
                continue
            g["role"] = "junk"
            g["junk"] = True
    return blocks


def table_units_selfcontained(settings: Settings, doc_id: str, page: int,
                              blocks: list[dict]) -> int:
    """**整块即整表**的判定：一个块自身就能重建出 ≥2 列 × ≥4 行 ⇒ 它就是一张表。

    为什么需要（第六十三轮，QIEO `2609.30914 p7` 的 TABLE IX）：
    `region_units()` 的准入用的是**文本行**证据（`len(lines) ≥2`、行长 ≤80、数字占比 ≥0.22），
    可这三条在"整张表被抽成一行文本"的页面上全部失效 —— 实测该块 `lines=1 / 长度 206 / 数字占比 0.160`，
    于是它一路留在 `role=body`，既不进表格卡、也不进表译（用户看到的就是"表格成了裸正文"）。
    但**词级重建本来是成功的**：同一 rect 上 `rebuild_best` 给出 **4 列 × 6 行、数字密度 0.625**。

    所以判据改成**直接看词级结构**（比文本行可靠：文本行是抽取器的产物，词是 PDF 的事实）：
      · 块不是结构块（title/heading/caption/reference/affiliation/code），且没有已有表格结构；
      · 不落在任何图卡矩形里（实测 `2609.30998 p3` 的文字密集框图会被判成 table）；
      · 几何像表（宽 >0.2 页、高 <0.6 页、高 ≥0.03 页），文本里至少有 5% 数字；
      · `rebuild_best` 给出 **≥2 列、≥4 行、数字密度 ≥0.30**。
    满足即标 `role=table` 并挂结构（不合并、不吞并别的块 —— 这正是 w1e.1 那次事故的根源）。
    """
    import os as _os
    if str(_os.environ.get("ZJNOTE_TABLE_SELF", "1")).strip() in ("0", "false", "False", ""):
        return 0                                  # 回滚开关（A/B 与线上兜底用）
    n = 0
    figs = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            figs.append({k: float(f[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    for b in blocks:
        try:
            role = str(b.get("role") or "")
            if role in ("title", "heading", "caption", "reference", "contact",
                        "affiliation", "code", "table") or b.get("tbl"):
                continue
            r = b.get("rect") or {}
            x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
            w, h = x1 - x0, y1 - y0
            if w < 0.2 or h < 0.03 or h > 0.6:
                continue
            # 落在图卡里的块不判表（文字密集的框图会被误判）
            _in_fig = False
            for fr in figs:
                ix = max(0.0, min(x1, fr["x1"]) - max(x0, fr["x0"]))
                iy = max(0.0, min(y1, fr["y1"]) - max(y0, fr["y0"]))
                if (ix * iy) / max(1e-9, w * h) >= 0.5:
                    _in_fig = True
                    break
            if _in_fig:
                continue
            t = str(b.get("text") or "")
            if len(t) < 40:
                continue
            if sum(1 for ch in t if ch.isdigit()) / len(t) < 0.05:
                continue
            re_ = rebuild_best(settings, doc_id, page,
                               {"x0": x0, "y0": y0, "x1": x1, "y1": y1})
            if not re_:
                continue
            if int(re_.get("cols") or 0) < 3 or len(re_.get("rows") or []) < 4:
                continue
            if _numeric_ratio(re_.get("rows") or []) < 0.30:
                continue
            # **单元格必须短**：这是"表格 vs 正文段落"最干净的判据。
            # 实测（QIEO p4）：一段正文被重建出 2 列 × 9 行、数字密度 0.47（因为句子里有数字），
            # 但它的单元格平均长度 **48 字符**；真表（p7 TABLE IX）只有 **8.5**，宽表（p4 TABLE I）**17.9**。
            # 阈值取 30 / 单格 50，既收得住正文，也不误伤"带长标签的表头"。
            _cells = [str(c) for _row in (re_.get("rows") or [])
                      for c in (_row if isinstance(_row, list) else [_row]) if str(c).strip()]
            if _cells:
                _avg = sum(len(c) for c in _cells) / len(_cells)
                if _avg > 30 or max(len(c) for c in _cells) > 50:
                    continue
            b["tbl"] = re_
            b["role"] = "table"
            b["unit"] = True
            n += 1
        except Exception:
            continue
    return n


def rebuild_best(settings: Settings, doc_id: str, page: int, rect: dict) -> dict | None:
    """**统一入口**：表头驱动 vs 词级缝隙，取列数多的那个（v1.14.0，W12i）。

    为什么要有这个包装：同一个页面上有多条重建路径（跨栏合并/区域重建/单元重建），
    各自都调 `rebuild_cells` 就会各自把列并掉。统一走这里，任何路径都享受"表头列模型"。
    """
    hdr = None
    try:
        hdr = rebuild_by_header(settings, doc_id, page, rect)
    except Exception:
        hdr = None
    try:
        alt = rebuild_cells(settings, doc_id, page, rect)
    except Exception:
        alt = None
    if hdr and alt:
        return hdr if (hdr.get("cols") or 0) >= (alt.get("cols") or 0) else alt
    return hdr or alt


def rebuild_by_header(settings: Settings, doc_id: str, page: int, rect: dict,
                      *, gap_pt: float = 8.0) -> dict | None:
    """**表头驱动**的列模型（v1.14.0，P0 修 W12i）。

    为什么需要：线框探测（`find_tables`）和"全局 x 缝隙"（`rebuild_cells`）在
    "单元格内换行 + 列缝 <3pt" 的宽表上都会把列并掉——实测 2609.30914 p4 的 TABLE I
    从 5 列退化成 3 列。表头行的列缝是**最干净**的（同一行、同一字号、间距 ≥20pt），
    用它当列边界，再把每个词按中心 x 落到列里，就不受单元格内换行影响。
    """
    import pdfplumber
    import sys as _sys

    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        return None
    try:
        _pd = _page_data(pdf, page)
        if not _pd:
            return None
        if True:
            W, H = float(_pd["w"]), float(_pd["h"])
            x0, x1 = float(rect.get("x0", 0)) * W, float(rect.get("x1", 1)) * W
            y0, y1 = float(rect.get("y0", 0)) * H, float(rect.get("y1", 1)) * H
            words = [w for w in (_pd["words"] or [])
                     if x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= x1 + 2
                     and y0 - 2 <= (w["top"] + w["bottom"]) / 2 <= y1 + 2]
            if len(words) < 8:
                return None
            words.sort(key=lambda w: (round(w["top"], 1), w["x0"]))
            rows_w: list[list[dict]] = []
            for w in words:
                if rows_w and abs(w["top"] - rows_w[-1][0]["top"]) <= 3:
                    rows_w[-1].append(w)
                else:
                    rows_w.append([w])
            for r in rows_w:
                r.sort(key=lambda w: w["x0"])

            # 选"最像表头"的行：词数 ≥3 且存在 ≥gap_pt 的间隙
            head_idx, head_groups = -1, []
            for i, rw in enumerate(rows_w[:6]):
                if len(rw) < 3:
                    continue
                groups: list[list[dict]] = [[rw[0]]]
                for a, b in zip(rw, rw[1:]):
                    if float(b["x0"]) - float(a["x1"]) >= gap_pt:
                        groups.append([b])
                    else:
                        groups[-1].append(b)
                if len(groups) >= 3:
                    head_idx, head_groups = i, groups
                    break
            if head_idx < 0 or len(head_groups) < 3:
                return None

            bounds: list[float] = [min(x0, head_groups[0][0]["x0"])]
            for i in range(1, len(head_groups)):
                prev_end = max(w["x1"] for w in head_groups[i - 1])
                cur_start = min(w["x0"] for w in head_groups[i])
                bounds.append((prev_end + cur_start) / 2.0)
            bounds.append(max(x1, max(w["x1"] for w in head_groups[-1])) + 1)

            def col_of(w: dict) -> int:
                cx = (w["x0"] + w["x1"]) / 2
                for i in range(len(bounds) - 1):
                    if bounds[i] <= cx < bounds[i + 1]:
                        return i
                return 0 if cx < bounds[0] else len(bounds) - 2

            out_rows: list[list[str]] = []
            for rw in rows_w:
                cells = [""] * (len(bounds) - 1)
                for w in rw:
                    ci = col_of(w)
                    cells[ci] = (cells[ci] + " " + w["text"]).strip()
                if any(c.strip() for c in cells):
                    out_rows.append(cells)
            if len(out_rows) < 2:
                return None
            return {"rows": out_rows, "cols": len(bounds) - 1,
                    "header": out_rows[0], "simple": False, "iou": 0.5,
                    "rebuilt": True, "model": "header"}
    except Exception:
        return None
