"""图区提议层（v1.25.0，S1）：**从页面像素与图元里把"图在哪"找出来**。

为什么必须换掉旧做法：v1.24.0 的图区候选完全建立在"文字/块角色"这个代理上
（`tables._ANCHOR_ROLES`、`_graphic_like`、`detect_regions` 的 image/band/vector 三路），
于是凡是**版面没把图判成图块**的页面就永远出不了卡：

  实证（v1.24.0 全量视觉排查，74 篇 257 个题注页里的 22 个漏检）：
  · `2610.22716 p1` 板卡照片：照片里的标注被版面判成 body/heading/junk 4 块 → 无候选；
  · `2610.07230 p11` 一页 8 张小位图：每张单独面积 <3% 被逐个否掉 → 无候选；
  · `dsv2-findings p3` 41 条曲线：整页聚类被 `_oversize_region` 丢掉 → 无候选；
  · `2610.17644 p2` 彩色堆叠柱：块被判成 body → 无候选。

本模块的三路提议（互相兜底、最终按 IoU 去重）：
  A) **墨迹分块**（像素）：整页渲染 → 只遮"真正文段落" → 墨迹连通域 → 竖向合并多面板；
  B) **图元分组**：pdfplumber 的 images/curves/lines/rects 用**自适应间隙**并查集聚组
     （修"小位图逐个被 MIN_AREA 否掉"）；
  C) **旧三路兼容**：`figures.detect_regions` 原样保留（`cropfit` 仍只读它，裁图行为零变化）。

坐标一律**归一化**（0–1），与 `figures._norm_rect` 同口径。
本模块只做"提议 + 特征"，不做取舍——取舍在 `figscore`（打分）与 `figbind`（准入）。
"""
from __future__ import annotations

import copy as _copy
from collections import OrderedDict

import numpy as np

from labs_core.config import Settings
from labs_reading import geom as _geom       # 第四十八轮 P1-4：IoU 唯一实现
from labs_reading import render

SEG_DPI = 120                # 像素提议的渲染精度：120 dpi 足够分辨"图 vs 正文行"
INK_GRAY = 190               # 灰度低于此值算墨
CHROMA_MIN = 50              # 彩度高于此值算"彩色墨"（浅色柱状图/示意图）
PROSE_ROLES = ("body", "heading", "title", "abstract", "reference")
PROSE_MIN_WORDS = 20         # 只遮"散文段落"：图内标注通常 <20 词，不会被误遮
KIND = "figfind"             # 提议层版本标记（写进 fig.admit，便于回滚/排障）


# ---------------------------------------------------------------------------
# 像素路（A）
# ---------------------------------------------------------------------------

def _arr(img) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """RGB → (gray, chroma, ink_raw, W, H)。"""
    a = np.asarray(img.convert("RGB"), dtype=np.uint8)
    H, W = a.shape[:2]
    gray = (a[..., 0].astype(np.float32) * 0.299 + a[..., 1].astype(np.float32) * 0.587
            + a[..., 2].astype(np.float32) * 0.114)
    mx = a.max(axis=2).astype(np.int16)
    mn = a.min(axis=2).astype(np.int16)
    chroma = (mx - mn).astype(np.int16)
    ink = ((gray < INK_GRAY) | ((chroma > CHROMA_MIN) & (gray < 246))).astype(np.uint8)
    return gray, chroma, ink, W, H


def _prose_mask(blocks: list[dict], W: int, H: int) -> np.ndarray:
    """只遮**散文段落**：role 属于正文族 + 词数 ≥20 + 块高 ≥1.5% 页高。

    这是本层"与文字角色解耦"的关键取舍：遮得太狠会把图内标注一起抹掉（图就散了），
    遮得太松会把正文留在墨迹里（正文段落会自己变成一个"候选图区"）。
    """
    m = np.zeros((H, W), np.uint8)
    for b in blocks:
        if str(b.get("role") or "") not in PROSE_ROLES:
            continue
        if len(str(b.get("text") or "").split()) < PROSE_MIN_WORDS:
            continue
        r = b.get("rect") or {}
        try:
            x0, x1 = int(float(r["x0"]) * W), int(float(r["x1"]) * W)
            y0, y1 = int(float(r["y0"]) * H), int(float(r["y1"]) * H)
        except Exception:
            continue
        if (y1 - y0) < 0.015 * H:
            continue
        m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 1
    return m


def _bboxes(mask: np.ndarray, *, min_w: int, min_h: int, min_area: int) -> list[tuple[int, int, int, int]]:
    import cv2

    n, _lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
                      int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT]))
        if w < min_w or h < min_h or w * h < min_area:
            continue
        out.append((x, y, x + w, y + h))
    return out


def _drop_text_lines(ink: np.ndarray) -> tuple[np.ndarray, float]:
    """把"正文段落"从墨迹里去掉，返回 (剩余墨迹, 中位行高)。

    v1.25.0 S1 第一版把"矮 + 密 + 不满页宽"的连通域一律当文字行删掉，实测**把矢量框图
    整张删没了**（`2609.23301 p6`：`keep=0.0001`，页面上的框/箭头全被判成"文字行"）。
    矢量化框图的每个方框，形状上和一行文字几乎一样（矮、宽、有填充）。

    现在的判据——**"成段"才算文字**（经典的段落检测）：
      ① 单行候选：高 ≤2.2×中位行高、宽高比 ≥3、原始墨迹填充率 0.12–0.62
         （横线/色块填充率 >0.62 直接排除；细框线 <0.12 也排除）；
      ② 至少 **3 行左对齐成段**（|x0−段左边| ≤5% 页宽、高度比 ≤1.5、竖向 gap ≤3×中位行高）
         才整段删除。
    孤立的方框、单条的轴/箭头、图例色块都不构成"段"，因此全部保留。
    """
    import cv2

    H, W = ink.shape
    kw = max(5, int(W * 0.012))
    lines = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    comps: list[dict] = []
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) <= 30:
            continue
        x, y = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
        w, h = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
        roi = ink[y:y + h, x:x + w]
        comps.append({"i": i, "x": x, "y": y, "w": w, "h": h,
                      "raw": float(roi.mean()) if roi.size else 0.0})
    med_h = float(np.median([c["h"] for c in comps])) if comps else 10.0
    cand = [c for c in comps
            if c["h"] <= 2.2 * med_h and c["w"] / max(1, c["h"]) >= 3.0
            and 0.12 <= c["raw"] <= 0.62]
    # 左对齐聚类成"段"
    cand.sort(key=lambda c: (c["y"], c["x"]))
    runs: list[dict] = []
    for c in cand:
        placed = False
        for r in runs:
            if (abs(c["x"] - r["x0"]) <= 0.05 * W
                    and max(c["h"], r["h"]) / max(1, min(c["h"], r["h"])) <= 1.5
                    and c["y"] - r["y1"] <= 3.0 * med_h):
                r["members"].append(c)
                r["y1"] = max(r["y1"], c["y"] + c["h"])
                r["h"] = int((r["h"] + c["h"]) / 2)
                placed = True
                break
        if not placed:
            runs.append({"x0": c["x"], "y1": c["y"] + c["h"], "h": c["h"], "members": [c]})
    drop = {c["i"] for r in runs if len(r["members"]) >= 3 for c in r["members"]}
    keep = ink.copy()
    for c in comps:
        if c["i"] not in drop:
            continue
        sub = lab[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
        keep[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]][sub == c["i"]] = 0
    return keep, med_h


def _merge_stacked(rects: list[dict], *, vgap: float, xov: float) -> list[dict]:
    """把竖向相邻、横向重叠的候选并成一块（多面板图 (a)(b) → 一张卡）。"""
    items = [dict(r) for r in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                gap = max(a["y0"] - b["y1"], b["y0"] - a["y1"])
                ox = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                ow = min(a["x1"] - a["x0"], b["x1"] - b["x0"])
                if gap > vgap or ow <= 0 or ox / max(1e-9, ow) < xov:
                    continue
                items[i] = {"x0": min(a["x0"], b["x0"]), "y0": min(a["y0"], b["y0"]),
                            "x1": max(a["x1"], b["x1"]), "y1": max(a["y1"], b["y1"]),
                            "src": a.get("src", "ink")}
                items.pop(j)
                changed = True
                break
            if changed:
                break
    return items


def _ink_bands(keep: np.ndarray, bands: list[dict], W: int, H: int) -> list[dict]:
    """栏内"墨迹带"分割：按栏取行投影 → 找有墨的行段 → 段内再取 x 范围。

    为什么光靠连通域不够：矢量框图（`2609.23301 p6/p13`）的方框、箭头、标签之间
    隔着 40–80 px 的白，连通域只能切出"一条条横带"（高 4–8%），
    真正的一张图被切成 4–6 个碎片。行投影对**散落**的元素免疫：
    只要某一行里有墨，这一行就属于图；上下留白超过 3% 页高才断开。
    """
    out: list[dict] = []
    spans_bands = bands or [{"x0": 0.0, "x1": 1.0}]
    for bd in spans_bands:
        try:
            bx0 = max(0, int(float(bd["x0"]) * W))
            bx1 = min(W, int(float(bd["x1"]) * W))
        except Exception:
            continue
        if bx1 - bx0 < int(0.10 * W):
            continue
        sub = keep[:, bx0:bx1]
        rowsum = sub.sum(axis=1)
        thr = max(2.0, 0.004 * (bx1 - bx0))          # 该行至少 0.4% 栏宽有墨
        has = rowsum >= thr
        # 合并"gap ≤3% 页高"的有墨行段
        runs: list[list[int]] = []
        i = 0
        while i < H:
            if not has[i]:
                i += 1
                continue
            j = i
            last = i
            while j < H and (has[j] or j - last <= 0.03 * H):
                if has[j]:
                    last = j
                j += 1
            runs.append([i, last])
            i = last + 1
        for ys, ye in runs:
            if (ye - ys) < 0.035 * H:
                continue
            seg = keep[ys:ye + 1, bx0:bx1]      # **只在栏内**取 x 范围，否则会横跨两栏
            xprof = seg.sum(axis=0)
            cols = np.nonzero(xprof > 0)[0]
            if cols.size < 2:
                continue
            x0, x1 = bx0 + int(cols[0]), bx0 + int(cols[-1]) + 1
            if (x1 - x0) < 0.05 * W:
                continue
            out.append({"x0": x0 / W, "y0": ys / H, "x1": x1 / W, "y1": (ye + 1) / H,
                        "src": "inkband"})
    return out


def ink_regions(blocks: list[dict], img, bands: list[dict] | None = None) -> list[dict]:
    """像素路：整页 → 候选图区（归一化 rect）。两条互补的子路：

    · **连通域**（紧凑图：照片、折线图、柱状图——它们本身是连通的）；
    · **栏内墨迹带**（散落的矢量框图——元素之间大段留白，连通域会切碎）。
    """
    import cv2

    gray, chroma, ink, W, H = _arr(img)
    pm = _prose_mask(blocks, W, H)
    ink = (ink & (1 - pm)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    keep, _med_h = _drop_text_lines(ink)
    kx, ky = max(6, int(W * 0.025)), max(6, int(H * 0.020))
    blob = cv2.morphologyEx(keep, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky)))
    boxes = _bboxes(blob, min_w=int(W * 0.05), min_h=int(H * 0.035), min_area=int(W * H * 0.006))
    # v1.25.0 护栏：`_merge_stacked` 是 O(n³) 的两两比较，密排页面（整页表格/扫描件）
    # 能产生数百个候选 → 单页跑到分钟级。只保留面积最大的 80 个，够用且把最坏情况钉住。
    if len(boxes) > 80:
        boxes = sorted(boxes, key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))[:80]
    rects = [{"x0": x0 / W, "y0": y0 / H, "x1": x1 / W, "y1": y1 / H, "src": "ink"}
             for x0, y0, x1, y1 in boxes]
    rects = _merge_stacked(rects, vgap=0.06, xov=0.40)
    try:
        rects.extend(_ink_bands(keep, list(bands or []), W, H))
    except Exception:
        pass
    rects = _split_by_gutter(rects, list(bands or []), keep, W, H)
    # 同一块被两条子路都给出时只留一个（大者胜）
    rects.sort(key=lambda r: -((r["x1"] - r["x0"]) * (r["y1"] - r["y0"])))
    kept: list[dict] = []
    for r in rects:
        if any(_cover(r, k) >= 0.80 for k in kept):
            continue
        kept.append(r)
    return kept


def _split_by_gutter(rects: list[dict], bands: list[dict],
                     keep: np.ndarray, W: int, H: int) -> list[dict]:
    """把**横跨两栏**的候选按栏切开（v1.25.0 实测必做）。

    `2609.23301 p6` 的左栏框图与右栏文字被连成一个 x0.10–0.83 的宽条（aspect 7–8），
    于是 ①评分层当"细横条"扣分 ②裁图会把右栏正文一起截进来。
    切法：候选与某栏带的横向重叠 ≥该候选宽度的 30% ⇒ 在该栏内重算一个子候选。
    """
    if not bands:
        return rects
    out: list[dict] = []
    for r in rects:
        w = r["x1"] - r["x0"]
        if w <= 0.52:
            out.append(r)
            continue
        # 先验证"这条缝真的是空的"：整幅跨栏大图（x0.06–0.94 那种）栏缝里是有墨的，
        # 硬切会把一张完整的多面板图切成两半 —— 实测视觉复核里 3/6 的碎片就是这么来的。
        y0p, y1p = int(r["y0"] * H), int(r["y1"] * H)
        seam_ink = 1.0
        for bd in bands[1:]:
            try:
                gx = float(bd["x0"])
            except Exception:
                continue
            gx0 = max(0, int((gx - 0.012) * W))
            gx1 = min(W, int((gx + 0.012) * W))
            if gx1 <= gx0:
                continue
            seg = keep[y0p:y1p, gx0:gx1]
            if seg.size:
                seam_ink = min(seam_ink, float(seg.mean()))
        if seam_ink > 0.004:            # 缝里有墨 ⇒ 是一张跨栏图，别切
            out.append(r)
            continue
        parts = []
        for bd in bands:
            try:
                bx0, bx1 = float(bd["x0"]), float(bd["x1"])
            except Exception:
                continue
            ox = min(r["x1"], bx1) - max(r["x0"], bx0)
            if ox <= 0 or ox / max(1e-9, w) < 0.30:
                continue
            sub = {"x0": max(r["x0"], bx0), "x1": min(r["x1"], bx1),
                   "y0": r["y0"], "y1": r["y1"], "src": r.get("src", "ink")}
            if (sub["x1"] - sub["x0"]) * (sub["y1"] - sub["y0"]) >= 0.006:
                parts.append(sub)
        if len(parts) >= 2:
            out.extend(parts)
        else:
            out.append(r)
    return out


def _cover(a: dict, b: dict) -> float:
    """a 被 b 覆盖的面积比（用 b 的面积做分母）。"""
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    ab = max(1e-9, (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
    return min(1.0, inter / ab)


# ---------------------------------------------------------------------------
# 图元路（B）
# ---------------------------------------------------------------------------

def image_groups_from_page(pg) -> list[dict]:
    """pdfplumber 页对象里的位图 → **自适应间隙并查集**分组（修"小位图逐个被否"）。"""
    boxes: list[tuple[float, float, float, float]] = []
    w = float(pg.width or 1) or 1.0
    h = float(pg.height or 1) or 1.0
    for im in getattr(pg, "images", []) or []:
        try:
            boxes.append((float(im["x0"]), float(im["top"]),
                          float(im["x1"]), float(im["bottom"])))
        except Exception:
            continue
    if len(boxes) < 2:
        return [_norm(b, w, h) for b in boxes]
    hs = sorted((b[3] - b[1]) for b in boxes)
    med_h = hs[len(hs) // 2] if hs else 0.0
    gap = max(0.015 * h, 0.55 * med_h)          # 自适应间隙：随图元自身尺寸伸缩
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            vgap = max(a[1] - b[3], b[1] - a[3])
            hgap = max(a[0] - b[2], b[0] - a[2])
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            ow = min(a[2] - a[0], b[2] - b[0])
            oh = min(a[3] - a[1], b[3] - b[1])
            ok = ((vgap <= gap and ox >= 0.30 * max(1e-6, ow))
                  or (hgap <= gap and oy >= 0.30 * max(1e-6, oh)))
            if ok:
                union(i, j)
    groups: dict[int, list[tuple[float, float, float, float]]] = {}
    for i, b in enumerate(boxes):
        groups.setdefault(find(i), []).append(b)
    out = []
    for g in groups.values():
        u = (min(b[0] for b in g), min(b[1] for b in g),
             max(b[2] for b in g), max(b[3] for b in g))
        r = _norm(u, w, h)
        if (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]) < 0.006:
            continue
        out.append(r)
    return out


def _norm(box: tuple[float, float, float, float], w: float, h: float) -> dict:
    x0, y0, x1, y1 = box
    return {"x0": round(max(0.0, min(1.0, x0 / w)), 4), "y0": round(max(0.0, min(1.0, y0 / h)), 4),
            "x1": round(max(0.0, min(1.0, x1 / w)), 4), "y1": round(max(0.0, min(1.0, y1 / h)), 4),
            "src": "images"}


# ---------------------------------------------------------------------------
# 特征与合并
# ---------------------------------------------------------------------------

def features(arr: tuple, rect: dict, blocks: list[dict], masks: tuple | None = None) -> dict:
    """候选的特征（全部零 LLM）。`cap_*` 由 `figbind` 另补（要先知道题注在哪）。

    `arr` 是 `_arr(img)` 的结果：**整页只转一次**（v1.25.0 首版每算一个候选就整页转换一次，
    单页 6 个候选时白烧 500 ms）。
    """
    import cv2

    gray, chroma, ink, W, H = arr
    x0 = max(0, int(rect["x0"] * W)); x1 = min(W, int(rect["x1"] * W) + 1)
    y0 = max(0, int(rect["y0"] * H)); y1 = min(H, int(rect["y1"] * H) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {}
    sub_ink = ink[y0:y1, x0:x1]
    sub_gray = gray[y0:y1, x0:x1]
    sub_ch = chroma[y0:y1, x0:x1]
    area = (x1 - x0) * (y1 - y0) / float(W * H)
    edge = float(cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3).__abs__().mean()) / 255.0

    # 正文覆盖（只算散文段落，口径与 `figfind._prose_mask` 一致）
    hit = 0.0
    for b in blocks:
        if str(b.get("role") or "") not in PROSE_ROLES:
            continue
        if len(str(b.get("text") or "").split()) < PROSE_MIN_WORDS:
            continue
        br = b.get("rect") or {}
        try:
            bx0, bx1 = float(br["x0"]), float(br["x1"])
            by0, by1 = float(br["y0"]), float(br["y1"])
        except Exception:
            continue
        ix = max(0.0, min(rect["x1"], bx1) - max(rect["x0"], bx0))
        iy = max(0.0, min(rect["y1"], by1) - max(rect["y0"], by0))
        hit += ix * iy
    text_cov = min(1.0, hit / max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"])))
    # 边框墨迹：完整图四周有留白（≈0）；被页边/栏缝切断的碎片，某一侧会顶满（>0.3）。
    (ink_all, keep_all) = (masks or (ink, ink))
    side = max(2, int(0.02 * (x1 - x0)))
    sides = [sub_ink[:side, :], sub_ink[-side:, :], sub_ink[:, :side], sub_ink[:, -side:]]
    # 用**四边均值**而不是最大值：候选框本来就贴着墨迹的极值点，最大值恒为正、没有判别力；
    # 完整图只有 1–2 条边沾到墨（坐标轴），均值低；被页边/栏缝切断的碎片，整条边是点满的。
    edge_ink = (sum(float(s.mean()) for s in sides) / 4.0) if sides else 0.0
    # 文字墨迹占比：候选内的墨有多少来自"被判定为正文段落"的部分
    sub_all = ink_all[y0:y1, x0:x1]
    sub_keep = keep_all[y0:y1, x0:x1]
    tot = float(sub_all.sum())
    text_ratio = 1.0 - (float(sub_keep.sum()) / tot) if tot > 0 else 0.0
    # 连通块个数：一张图由**多个**元素组成（轴、曲线、柱、框图、图例…）；
    # 一条文字带往往只有 1–2 个连通块（实测 `2610.22716 p1` 的 "Index Terms" 行就是这么混进来的）。
    n_comp = 0
    try:
        # 先**横向膨胀**把字母连成词/行，否则一行字会被数成上百个连通块（v1.25.0 踩过）。
        kw = max(3, int(0.02 * (x1 - x0)))
        dil = cv2.dilate(sub_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
        n, _l, st2, _c = cv2.connectedComponentsWithStats(dil, connectivity=8)
        min_a = max(12, int(0.001 * (x1 - x0) * (y1 - y0)))
        n_comp = sum(1 for i in range(1, n) if int(st2[i, cv2.CC_STAT_AREA]) >= min_a)
    except Exception:
        n_comp = 0
    return {
        "edge_ink": round(edge_ink, 4),
        "text_ratio": round(max(0.0, min(1.0, text_ratio)), 4),
        "n_comp": n_comp,
        "area": round(area, 4),
        "aspect": round((rect["x1"] - rect["x0"]) / max(1e-6, rect["y1"] - rect["y0"]), 3),
        "ink": round(float(sub_ink.mean()), 4),
        "fill": round(float((sub_gray < 246).mean()), 4),
        "edge": round(edge, 4),
        "sat": round(float((sub_ch > CHROMA_MIN).mean()), 4),
        "text_cov": round(text_cov, 4),
    }


def _iou(a: dict, b: dict) -> float:
    """本模块 IoU 入口（**实现唯一在 `geom.iou`**）。

    第四十八轮 P1-4（扫描 C8）：迁移前这里是 11 份独立实现之一（`_area` 带 1e-9 下限，
    union **不带**下限 —— 退化矩形会除零）。对宽高为正的矩形与唯一实现**逐位相等**
    （6446 组真实矩形对对拍 max|Δ|=0）。
    """
    return _geom.iou(a, b)


def page_masks(img, blocks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """整页的 (原始墨迹, 去掉正文段后的墨迹)。`figbind` 给"已有卡"算特征时也要用。"""
    gray, chroma, ink0, W0, H0 = _arr(img)
    pm = _prose_mask(blocks, W0, H0)
    ink_m = (ink0 & (1 - pm)).astype(np.uint8)
    keep_m, _mh = _drop_text_lines(ink_m)
    return ink0, keep_m


# ===== 第四十四轮 A3 附带修复：**提议层记忆化**（纯性能，零行为变化）=====
# 现场：`page_blocks` 在一页里会调 `proposals()` **三次**（`figbind.admit` 的 judge、
# `rebind_cards_from_proposals`、`assign_captions_one_to_one`），每次 ~500 ms：
# 渲染 55 ms + 块掩码 80 ms + 墨迹分块 85 ms + "墨迹无候选时的 pdfplumber 兜底" ~300 ms。
# 实测 `ml.training/…-ffeb8b p5` 因此从 4.5 s 涨到 5.9 s（A/B 判为退化）。
# 提议是 (PDF 页 + 行/块几何 + 带) 的纯函数，同一页同一 blocks 状态下重复算没有意义。
# 两级缓存：①按页缓存 pdfplumber 兜底结果（与 blocks 无关）；②按 (页, blocks 签名, 带) 缓存
# 整份提议（命中即直接返回深拷贝，避免调用方就地改写污染缓存）。
_PDF_CANDS: "OrderedDict[tuple[str, int], list[dict]]" = OrderedDict()
_PDF_CANDS_MAX = 32
_PROP_CACHE: "OrderedDict[tuple, list[dict]]" = OrderedDict()
_PROP_CACHE_MAX = 16


def _blocks_sig(blocks: list[dict]) -> tuple:
    """blocks 的**几何+角色**签名（提议只依赖这两样：掩码用矩形、特征用重叠）。"""
    out = []
    for b in blocks or []:
        r = b.get("rect") or {}
        try:
            out.append((str(b.get("role") or ""), round(float(r.get("x0") or 0), 3),
                        round(float(r.get("y0") or 0), 3), round(float(r.get("x1") or 1), 3),
                        round(float(r.get("y1") or 1), 3), len(b.get("line_ids") or [])))
        except Exception:
            continue
    return tuple(out)


def _bands_sig(bands: list[dict] | None) -> tuple:
    return tuple((round(float(b.get("x0") or 0), 3), round(float(b.get("x1") or 1), 3))
                 for b in (bands or []) if isinstance(b, dict))


def proposals(settings: Settings, doc_id: str, page: int, blocks: list[dict],
              bands: list[dict] | None = None) -> list[dict]:
    """三路提议 → 去重 → 带特征。返回按面积降序的候选列表（**结果内存记忆化**，见下）。"""
    key = (str(doc_id), int(page), _blocks_sig(blocks), _bands_sig(bands))
    hit = _PROP_CACHE.get(key)
    if hit is not None:
        _PROP_CACHE.move_to_end(key)
        return _copy.deepcopy(hit)
    out = _proposals_uncached(settings, doc_id, page, blocks, bands)
    _PROP_CACHE[key] = _copy.deepcopy(out)
    while len(_PROP_CACHE) > _PROP_CACHE_MAX:
        _PROP_CACHE.popitem(last=False)
    return out


def _proposals_uncached(settings: Settings, doc_id: str, page: int, blocks: list[dict],
                        bands: list[dict] | None = None) -> list[dict]:
    from labs_reading import figures as _figs

    try:
        img = render.page_image(settings, doc_id, page, dpi=SEG_DPI)
    except Exception:
        img = None
    cands: list[dict] = []
    masks = None
    if img is not None:
        try:
            masks = page_masks(img, blocks)
        except Exception:
            masks = None
        try:
            cands.extend(ink_regions(blocks, img, bands))
        except Exception:
            pass
    # 兜底：像素路一个候选都没有时，才去开 PDF 拿"位图分组 + 旧三路区域"。
    # 为什么不在常规路径里开：9p 盘上 pdfplumber 打开 + `extract_words` 要 200–800 ms，
    # 而 `bind_figure_units` 在同一页已经付过一次这个成本；常规路径只跑像素（~200 ms）。
    if not cands:
        # **页级缓存**：这条兜底是 PDF 页的纯函数（与 blocks/带无关），而它是最贵的一段
        # （9p 盘上 pdfplumber 打开 + extract_words ≈300 ms）。同一页在一趟 `page_blocks`
        # 里会被问 2–3 次，缓存后余下几次直接命中。
        _pk = (str(doc_id), int(page))
        _pc = _PDF_CANDS.get(_pk)
        if _pc is not None:
            _PDF_CANDS.move_to_end(_pk)
            cands.extend(_copy.deepcopy(_pc))
        else:
            _got: list[dict] = []
            try:
                import pdfplumber

                from labs_core import files as _F
                _dom, _pid = _F.split_doc_id(doc_id)
                _pdf = _F.pdf_path(settings, _dom, _pid)
                if _pdf:
                    with pdfplumber.open(str(_pdf)) as _doc:
                        if 1 <= page <= len(_doc.pages):
                            _pg = _doc.pages[page - 1]
                            _got.extend(image_groups_from_page(_pg))
                            for r in _figs.regions_from_page(_pg) or []:
                                _got.append({"x0": float(r["x0"]), "y0": float(r["y0"]),
                                             "x1": float(r["x1"]), "y1": float(r["y1"]),
                                             "src": f"legacy:{r.get('reason') or '?'}"})
            except Exception:
                _got = []
            _PDF_CANDS[_pk] = _got
            while len(_PDF_CANDS) > _PDF_CANDS_MAX:
                _PDF_CANDS.popitem(last=False)
            cands.extend(_copy.deepcopy(_got))
    # 去重：IoU ≥0.55 视为同一块，保留"像素路优先、面积更大"的那个
    cands.sort(key=lambda r: (0 if r.get("src") == "ink" else 1 if r.get("src") == "images" else 2,
                              -((r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))))
    kept: list[dict] = []
    for r in cands:
        if any(_iou(r, k) >= 0.55 for k in kept):
            continue
        kept.append(r)
    arr = _arr(img) if img is not None else None
    out = []
    for r in kept:
        f = features(arr, r, blocks, masks) if arr is not None else {}
        if not f:
            continue
        if f["area"] < 0.006 or f["area"] > 0.45:
            continue
        if f["aspect"] > 9.0:
            continue
        out.append({**r, "feat": f})
    out.sort(key=lambda r: -r["feat"]["area"])
    return out
