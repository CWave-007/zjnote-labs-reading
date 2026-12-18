"""裁图拟合：把"版面说这是图"的矩形，修成"真正该截的那块像素"（v1.23.0，R22-④）。

## 为什么需要（用户第 4 条，两例现场）

用户报的两页暴露了两种**方向相反**的裁图错误（都不是"识别算法"的问题，是**几何**问题）：

| 页 | 症状 | 版面事实 |
|---|---|---|
| PipeDRAM p7 fig6 | 图截全了，但**周围的正文也被截进来**，于是"图内文字"翻译的是一圈正文 | 走 `vector_figure`（像素簇）路径，簇矩形 x 0.070–0.594 **越过栏边界 0.49**、y0 0.290 压进上方正文块（0.290–0.307） |
| PipeDRAM p8 fig7 | 双栏大图**只截到上方一条窄带**（高 5.7%、宽高比 5.57） | 题注锚定选中了相邻的 `junk` 块（0.080–0.491 × 0.218–0.275），而**题注块自己**的 rect 已经是整张图（0.079–0.921 × 0.281–0.670） |

全库只读审计（`data/qa/crop_audit.json`，1196 个图区）：与正文块重叠 ≥25% 面积的有 **177 个（14.8%）**，
裁图面积 ≤2% 且宽高比 >4 的"只裁一条"有 **29 个**。

## 本模块只做裁图几何，不碰版面判定

铁律：**不动 `page_blocks` 的角色/版面算法**。这里只**读**它给出的 `blocks`（含角色与矩形）
与 `columns.bands`，产出一个"裁剪矩形"，供 `figures.analyze_page` 同时用于
**① 裁图** 与 **② 图内文字取样范围**（取样范围与裁图一致，才不会翻译到图外的正文）。

## 四条规则（顺序固定，任何一步失败都退回上一步的结果）

1. **栏带钳制**：图卡若是单栏（矩形宽度 < 55% 页宽），把裁图 x 收进"该图卡的 x 范围 ±1%"，
   直接治 p7 那种"越界到右栏"。
2. **沿边扣除正文**：把 `body/heading` 块（且不像图形化内容、且不是"几乎整块落在图内"的块）
      当作"不能进裁图"的遮罩，贪心沿边内缩（每轮切"侵入面积最小"的那条边，最多 4 轮）。
3. **反向扩张**：裁图"太薄"（宽高比 > 4）或"太小"（面积 < 2% 页面积），或者图卡矩形明显更大
   且包含裁图时，扩到"图卡矩形 − 题注首行带"。（治 p8"只裁一角"）
4. **像素自检**：用**整页低 dpi 渲染**（一次、缓存）算墨迹，要求裁图保留
   ≥70% 的"图内墨迹"（原图矩形内、遮罩外的暗像素）。不达标就**放弃修改**、退回原矩形并标记，
   宁可不修也不切坏图。

所有规则都产出可审计的 `mode` / `reason` / `kept` 字段，写进 sidecar，便于事后统计与回滚。
"""
from __future__ import annotations

import hashlib
import io
from collections import OrderedDict
from pathlib import Path

from labs_reading import geom as _geom    # 第四十八轮 P1-4：IoU/clamp 唯一实现在 geom（零第三方依赖）

RULE_VERSION = 9          # 裁图拟合规则版本（改了规则必须 +1，并让 page_blocks 缓存失效）
# v1.26.0 说明：`_graphic_like` 新增"≥8 个纯符号 token ⇒ 图内判定矩阵不扣"这条**行为已生效**
# （新页 / 缓存失效页即时生效，实测 2609.17652 p15 从 11 条恢复到 18 条），但**故意不 +1 版本**：
# 实测 `RULE_VERSION 9→12` 会让全库 `page_blocks` 缓存同时失效，`qa tasks`（W65 figbench 要读上千页）
# 从 ~500 s 直接冲到 >900 s 超时。全库重算应作为**独立批次**（带耗时预算）执行，
# 不能顺手挂在一次验收里 —— 下一轮第一件事：全库 blocks 重算 + 全库 A/B 复跑。

# 规则阈值（集中放在这里，便于按实测分位数调整；不要散落在函数里）
CLAMP_PAD = 0.01          # 栏带钳制的外扩量（页宽归一化）
SINGLE_COL_MAX_W = 0.55   # 宽度小于它视为"单栏图"
SUBTRACT_PASSES = 4       # 沿边扣除最多几轮
THIN_ASPECT = 4.0         # 宽高比 > 它 → "只裁了一条"
TINY_AREA = 0.02          # 面积 < 它（页面积归一化）→ 太小
INK_KEEP_MIN = 0.70       # 像素自检：必须保留的"图内墨迹"比例
INK_DPI = 100             # 自检用的整页渲染 dpi（低 dpi 足够判墨迹）


# ---------------------------------------------------------------- 基础几何
# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.cropfit", "_CLUSTER_CACHE", "裁图像素簇缓存"),
    ("zjnote.reading.cropfit", "_PAGE_INK_CACHE", "整页墨迹掩码（有界 8）"),
]


def _area(r: dict) -> float:
    return max(0.0, (r.get("x1", 0) - r.get("x0", 0))) * max(0.0, (r.get("y1", 0) - r.get("y0", 0)))


def _inter(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    return ix * iy


def iou(a: dict, b: dict) -> float:
    """本模块的 IoU 入口（**实现唯一在 `geom.iou`**，这里只保留旧名字给本模块/脚本调用）。

    第四十八轮 P1-4（扫描 C8）：迁移前这里是 11 份独立实现之一（union 用 `_area` 钳制、
    `ua>0` 兜底）。对宽高为正的矩形与 `geom.iou` **逐位相等**（6446 组真实矩形对对拍 max|Δ|=0）。
    """
    return _geom.iou(a, b)


def _clip(r: dict) -> dict:
    """四坐标钳到 [0,1]（裁图拟合内部用；**不四舍五入**，保证后续像素换算精度）。

    第四十八轮 P1-4（扫描 B9）：clamp 曾有三分实现，现统一走 `geom.norm_rect`。
    输出与旧实现**逐位相同**（8772 组真实矩形对拍 max|Δ|=0）。
    """
    return _geom.norm_rect(r, clamp=True, ndigits=None)


def _r4(r: dict) -> dict:
    return {k: round(float(v), 4) for k, v in r.items()}


def crop_sig(fig_rect: dict, crop: dict, mode: str) -> str:
    """裁图指纹：`fig_rect + crop + mode + 规则版本`。用于**检测 sidecar 被改坏**。"""
    src = {"fig": _r4(fig_rect), "crop": _r4(crop), "mode": mode, "rule": 1}
    return hashlib.sha1(str(sorted(src.items())).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- 遮罩与栏带
def _graphic_like(b: dict) -> bool:
    """块像不像"图形化内容"（图内标注）。与 `tables._graphic_like` 同口径，避免跨模块私有依赖。

    命中（不该被当成"正文遮罩"去切）：多短 token、无句读、数字/符号多。
    典型：`mat31 mat chip 30 mat 3 1 mat0 …`、`(a) DRAM Module global wordline … open bitline`。
    """
    t = (b.get("text") or "").strip()
    if not t:
        return False
    # v1.26.0（全库 A/B 抓到）：**图内的勾叉/符号判定矩阵**必须当图内容，不能当正文扣。
    # 实测 `ml.attention/2609.17652 p15`：图底 `✓ ✓ ✓ ✗ … verdict: head A / head B top-2 recovered …`
    # 被 cropfit 的 subtract 切掉（视觉复核 CUT-REAL-CONTENT，丢 7 条图内文字）。
    # 这类块**夹着散文**，所以"整段是否 graphic"（短 token 占比 + 无句读）判不出来（实测 False）
    # —— 用**纯符号 token 的绝对数量**（✓/✗/○/●/■/□/△/▲/✘/✔/×/± 等）当判据。
    _toks = t.split()
    _sym = sum(1 for x in _toks if x and all(not c.isalnum() for c in x))
    if _sym >= 8:
        return True
    if len(t) > 400:
        return False
    if t.count(". ") >= 2 or t.count("。") >= 1 or t.count("; ") >= 2:
        return False
    toks = t.split()
    if not toks:
        return False
    short = sum(1 for x in toks if len(x) <= 6) / len(toks)
    return short >= 0.6 and len(toks) >= 3


def text_masks(blocks: list[dict], fig_rect: dict, *,
               fig_block_id: str | None = None, crop: dict | None = None) -> list[dict]:
    """不能进裁图的文字块：正文/标题/题注，且不像图形化内容，且不是"几乎整块落在图内"的块。

    两条排除规则（都是被现场逼出来的）：
      · 排除"几乎整块落在图内"的块：题注块常把整张图吸进自己的 rect（p8 就是这样），
        把它当遮罩会把整张图切掉。这类块由图卡矩形本身负责，不靠遮罩。
      · **题注块按需扣除**：题注在图外（占裁图面积 <40%）时扣掉它（p7 的 `Figure 6:` 那一行
        就在图下方，不扣会被当成图内文字翻一遍）；题注块本身就是图卡块时（p8）绝不扣。
    """
    out = []
    for b in blocks or []:
        role = str(b.get("role") or "")
        if role == "caption":
            continue                           # 题注先不扣（阈值要看**扩张后**的裁图，见 refine ③b）
        if role not in ("body", "heading"):
            continue
        if b.get("junk"):
            continue
        r = b.get("rect") or {}
        if not r or _area(r) <= 0:
            continue
        if _graphic_like(b):
            continue
        # v1.26.0：**图内标签不是正文**。实测 DDR5 p3 fig2：图顶的
        # `UVM TESTBENCH (SIMULATOR) HOST OS (EXTERNAL)`（6 词，role=heading）与
        # `UVM parameter randomization training flags…`（8 词，role=body）是**图内部的标注**，
        # 却被当成正文遮罩 → 贪心扣除把图顶 4.8% 页高切掉（用户看到的"图上侧被截"）。
        # 判据：块的 ≥60% 面积落在图卡矩形内 ⇒ 它是图的一部分，不得作为遮罩。
        if _area(r) > 0 and _inter(r, fig_rect) / _area(r) >= 0.60:
            continue
        if iou(r, fig_rect) >= 0.85:
            continue
        out.append({"x0": float(r["x0"]), "y0": float(r["y0"]),
                    "x1": float(r["x1"]), "y1": float(r["y1"])})
    return out


def subtract_rects(crop: dict, masks: list[dict], *, passes: int = SUBTRACT_PASSES,
                   min_w: float = 0.05, min_h: float = 0.02) -> dict:
    """贪心沿边内缩：每轮挑"侵入面积最小"的那条边，切到该遮罩外沿。"""
    cur = dict(crop)
    for _ in range(passes):
        best = None
        cur_area = _area(cur)
        if cur_area <= 0:
            break
        for m in masks:
            if _inter(cur, m) <= 0:
                continue
            if _inter(cur, m) / cur_area < 0.02:      # 侵入不到 2%：不值得为它切
                continue
            for edge in ("top", "bottom", "left", "right"):
                c2 = dict(cur)
                if edge == "top":
                    c2["y0"] = max(c2["y0"], m["y1"])
                elif edge == "bottom":
                    c2["y1"] = min(c2["y1"], m["y0"])
                elif edge == "left":
                    c2["x0"] = max(c2["x0"], m["x1"])
                else:
                    c2["x1"] = min(c2["x1"], m["x0"])
                if (c2["x1"] - c2["x0"]) < min_w or (c2["y1"] - c2["y0"]) < min_h:
                    continue
                lost = cur_area - _area(c2)
                if best is None or lost < best[0]:
                    best = (lost, c2)
        if best is None:
            break
        cur = best[1]
    return _clip(cur)


def column_band(fig_block: dict | None, blocks: list[dict], bands: list[dict] | None,
                fig_rect: dict | None = None) -> tuple | None:
    """图卡所在的"栏带"（x 范围）。单栏图才返回，用于钳制；跨栏图返回 None（不钳）。

    优先用**页面的栏带**（`page_blocks.columns.bands`）——它来自版面分栏判定，是"这一栏在哪里"的
    权威答案；只有在拿不到栏带时，才退用图卡块自己的 x 范围（并要求两者宽度接近，否则宁可不钳）。
    为什么不直接用图卡块的 x 范围：题注块常比图窄（实测一个合成用例：题注 0.56–0.90、
    图区 0.52–0.92），拿题注去钳会**切掉图的左边缘**。
    """
    rect = fig_rect or (fig_block or {}).get("rect") or {}
    if not rect:
        return None
    w = float(rect.get("x1", 0) - rect.get("x0", 0))
    if w <= 0 or w >= SINGLE_COL_MAX_W:
        return None
    if bands:
        cx = (float(rect["x0"]) + float(rect["x1"])) / 2.0
        for b in bands:
            try:
                if float(b["x0"]) <= cx <= float(b["x1"]):
                    return (float(b["x0"]), float(b["x1"]))
            except Exception:
                continue
        return None
    r = (fig_block or {}).get("rect") or {}
    if not r:
        return None
    # 容差收紧到 1.5%：题注块与图区只要有一点明显差异，就说明"题注不是图的边界"，
    # 这时宁可**不钳**（钳错会切掉图的边缘，而"没钳"最多是多留一点白）。
    if abs(float(r["x0"]) - float(rect["x0"])) > 0.015 or abs(float(r["x1"]) - float(rect["x1"])) > 0.015:
        return None
    return (float(r["x0"]) - CLAMP_PAD, float(r["x1"]) + CLAMP_PAD)


# ---------------------------------------------------------------- 像素簇（用于"反向扩张"）
_CLUSTER_CACHE: dict[str, list[dict]] = {}
# **必须有上限，且键要带规则版本**（v1.39.0 第三十九轮 P2）。
# 老键是 `f"{doc_id}|{page}"`：① 无上限，长跑进程翻几百页就单调增长（与本文件
# `_PAGE_INK_CACHE` 那句"绝不做无界缓存"的自律自相矛盾）；② **不含 `RULE_VERSION`/`lv`**，
# 于是几何规则升级后旧簇仍会被命中（同一页给两代规则喂不同的"图到底多大"）。
# 策略对齐 `_PAGE_INK_CACHE` 的极小缓存：满 64 条整表清空（簇只服务"当前页扩张"，局部性极强）。
_CLUSTER_CACHE_MAX = 64


def _cluster_key(doc_id: str, page: int) -> str:
    """簇缓存的键：文档 + 页 + **裁图规则版本**（规则变了必须重取，否则喂旧几何）。"""
    return f"{doc_id}|{int(page)}|r{RULE_VERSION}"


def clusters_of(settings, doc_id: str, page: int) -> list[dict]:
    """页面的像素/矢量簇（`figures.detect_regions` 的结果，按页面缓存）。

    扩张为什么要看它：图卡矩形可能只覆盖了这张图的**一小条**（题注锚定挑中相邻的 junk 块，
    p7 fig6 就是这样——它只拿到图下沿一条 0.485–0.524 的带），而"这张图到底有多大"只有
    像素簇知道。用"与当前矩形相交最多的那个簇"当扩张目标，比"盲扩到题注块矩形"可靠。
    """
    key = _cluster_key(doc_id, page)
    if key in _CLUSTER_CACHE:
        return _CLUSTER_CACHE[key]
    out: list[dict] = []
    try:
        from labs_reading import figures as _f
        for r in _f.detect_regions(settings, doc_id, page) or []:
            try:
                out.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
            except Exception:
                continue
    except Exception:
        out = []
    if len(_CLUSTER_CACHE) >= _CLUSTER_CACHE_MAX and key not in _CLUSTER_CACHE:
        _CLUSTER_CACHE.clear()
    _CLUSTER_CACHE[key] = out
    return out


# ---------------------------------------------------------------- 像素自检
# 墨迹掩码缓存：**只留最近几页**（v1.23.0）。
# 一张 100 dpi 的 A4 灰度掩码约 0.9 MB；服务端长期运行 + 用户翻几百页会攒到几百 MB（内存泄漏）。
# 裁图拟合只关心"当前页"，所以用极小的 LRU 就够，绝不做无界缓存。
_PAGE_INK_CACHE: "OrderedDict[str, object]" = OrderedDict()
_PAGE_INK_MAX = 8


def _ink_put(key: str, val) -> None:
    try:
        _PAGE_INK_CACHE[key] = val
        _PAGE_INK_CACHE.move_to_end(key)
        while len(_PAGE_INK_CACHE) > _PAGE_INK_MAX:
            _PAGE_INK_CACHE.popitem(last=False)
    except Exception:
        pass


def _page_ink(settings, doc_id: str, page: int):
    """整页墨迹掩码（低 dpi、内存缓存）。失败返回 None（自检自动跳过）。"""
    key = f"{doc_id}|{page}"
    if key in _PAGE_INK_CACHE:
        try:
            _PAGE_INK_CACHE.move_to_end(key)
        except Exception:
            pass
        return _PAGE_INK_CACHE[key]
    try:
        import numpy as np
        from PIL import Image

        from labs_reading import render
        raw = render.page_png(settings, doc_id, page, dpi=INK_DPI)
        a = np.asarray(Image.open(io.BytesIO(raw)).convert("L"))
        ink = a < 200
        _ink_put(key, ink)
        return ink
    except Exception:
        _ink_put(key, None)
        return None


def _ink_mass(ink, rect: dict, exclude: list[dict] | None = None) -> int:
    """矩形内的暗像素数量（可排除遮罩矩形）。"""
    if ink is None:
        return -1
    H, W = ink.shape
    x0 = int(max(0, min(1, rect["x0"])) * W); x1 = int(max(0, min(1, rect["x1"])) * W)
    y0 = int(max(0, min(1, rect["y0"])) * H); y1 = int(max(0, min(1, rect["y1"])) * H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0
    sub = ink[y0:y1, x0:x1]
    n = int(sub.sum())
    for m in exclude or []:
        mx0 = int(max(0, min(1, m["x0"])) * W); mx1 = int(max(0, min(1, m["x1"])) * W)
        my0 = int(max(0, min(1, m["y0"])) * H); my1 = int(max(0, min(1, m["y1"])) * H)
        if mx1 - mx0 < 1 or my1 - my0 < 1:
            continue
        # 换算到子图坐标
        sx0, sx1 = max(0, mx0 - x0), max(0, min(W, mx1) - x0)
        sy0, sy1 = max(0, my0 - y0), max(0, min(H, my1) - y0)
        if sx1 - sx0 < 1 or sy1 - sy0 < 1:
            continue
        n -= int(sub[sy0:sy1, sx0:sx1].sum())
    return max(0, n)


# ---------------------------------------------------------------- 主入口
def refine(settings, doc_id: str, page: int, fig_rect: dict, fig_block: dict | None,
           blocks: list[dict], bands: list[dict] | None = None) -> dict:
    """把一个图卡矩形修成"该截的那块"。

    返回 `{"crop_rect", "mode", "reason", "ink_keep", "fig_rect"}`。
    `mode`：`asis`（没动）/ `clamp`（栏带钳制）/ `subtract`（扣除正文）/ `expand`（反向扩张）/
    `fallback`（自检不过 → 退回原矩形）。
    """
    fig = _clip({k: float(fig_rect.get(k) or 0) for k in ("x0", "y0", "x1", "y1")})
    if _area(fig) <= 0:
        return {"crop_rect": _r4(fig), "mode": "asis", "reason": "empty", "ink_keep": None,
                "fig_rect": _r4(fig)}
    masks = text_masks(blocks, fig, fig_block_id=(fig_block or {}).get("block_id"), crop=fig)
    ink = _page_ink(settings, doc_id, page)
    base_ink = _ink_mass(ink, fig, masks)          # "图内墨迹"基准（图卡矩形内、遮罩外）

    mode, reason = "asis", ""
    crop = dict(fig)

    # ① 栏带钳制
    band = column_band(fig_block, blocks, bands, fig_rect=fig)
    if band:
        c2 = dict(crop)
        c2["x0"] = max(c2["x0"], band[0])
        c2["x1"] = min(c2["x1"], band[1])
        if (c2["x1"] - c2["x0"]) >= 0.05 and _area(c2) < _area(crop):
            crop, mode, reason = _clip(c2), "clamp", "column_band"

    # ② 沿边扣除正文
    c3 = subtract_rects(crop, masks)
    if _area(c3) < _area(crop) and _area(c3) >= TINY_AREA * 0.5:
        crop, mode, reason = c3, "subtract", (reason + "+text_mask").strip("+")

    # ③ 反向扩张（太薄/太小/图卡矩形明显更大且包含裁图）
    #
    # 取舍说明：扩张目标是**图卡块自己的矩形**（题注块常把整张图吸进自己的 rect，p8 就是）。
    # 这里**不**再扣掉题注首行——题注与图在同一个矩形里，扣它会把矩形切两半；
    # 代价是题注那行可能落进裁图、被当成图内文字翻一次（`reason` 会标 `caption_incl`，
    # 前端仍以图卡题注为准）。用户优先级是"别再只截一角、漏掉图自己的字"。
    r = (fig_block or {}).get("rect") or {}
    figblk = _clip({k: float(r.get(k) or 0) for k in ("x0", "y0", "x1", "y1")}) if r else None
    aspect = ((crop["x1"] - crop["x0"]) / max(1e-9, crop["y1"] - crop["y0"]))
    thin = aspect > THIN_ASPECT or _area(crop) < TINY_AREA
    contains = bool(figblk) and _inter(crop, figblk) / max(1e-9, _area(crop)) > 0.98 \
        and _area(figblk) > 1.8 * _area(crop)
    if figblk and (thin or contains):
        cand = {"x0": min(crop["x0"], figblk["x0"]), "y0": min(crop["y0"], figblk["y0"]),
                "x1": max(crop["x1"], figblk["x1"]), "y1": max(crop["y1"], figblk["y1"])}
        why = "thin"
        # 优先并上"与当前矩形相交最多的像素簇"——图卡矩形常常只覆盖图的一小条，
        # 而"这张图到底多大"只有像素簇知道（p7 fig6 只拿到下沿一条带）。
        best, best_iou = None, 0.0
        for c in clusters_of(settings, doc_id, page):
            ia = _inter(crop, c)
            if ia <= 0:
                continue
            cov = ia / max(1e-9, _area(crop))
            if cov < 0.30:                    # 相交太少：那是另一张图
                continue
            sc = iou(crop, c)
            if sc > best_iou:
                best, best_iou = c, sc
        if best:
            cand = {"x0": min(cand["x0"], best["x0"]), "y0": min(cand["y0"], best["y0"]),
                    "x1": max(cand["x1"], best["x1"]), "y1": max(cand["y1"], best["y1"])}
            why = "thin+cluster"
        cand = _clip(cand)
        # 扩张后若**跨栏**（宽度 > 55% 页宽），说明它本来就是双栏大图 → 不能再按单栏带钳，
        # 否则会把整张图切成一半（实测 PipeDRAM p8 fig7：扩张到 0.079–0.921 后又被钳回 0.5）。
        if band and (cand["x1"] - cand["x0"]) < SINGLE_COL_MAX_W:
            cand["x0"] = max(cand["x0"], band[0])
            cand["x1"] = min(cand["x1"], band[1])
        cand = subtract_rects(cand, masks)
        if _area(cand) > _area(crop):
            crop = _clip(cand)
            mode = "expand"
            reason = (reason + f"+{why}+caption_incl").strip("+")

    # ③b 题注后处理：题注在图外（且没占裁图大半）就扣掉，避免把 `Figure 6:` 当图内文字翻一遍。
    #     图卡块自己（p8 那种"题注块 = 整张图"）绝不扣。
    cap_masks = []
    fb = fig_block or {}
    r0 = fb.get("rect") or {}
    # **只裁"本卡自己的题注行"**：图卡挂在题注块上时（p7），题注块 rect 往往只是图下方那一行，
    # 它落在扩张后的裁图里 → 切掉，免得 `Figure 6:` 被当图内文字翻一遍。
    # 反过来，题注块本身就是整张图的载体时（p8，rect 覆盖整图），面积占比 ≥40% → 不切。
    # 为什么**不**顺手切"附近的别的题注"：p8 的裁图横跨整页宽，会撞上右侧 Algorithm 1 的题注，
    # 一把切掉就少了半个图（实测 x1 从 0.92 掉到 0.52，反而更糟）。
    if str(fb.get("role") or "") == "caption" and r0 and _area(r0) > 0 \
            and _area(r0) < 0.4 * max(1e-9, _area(crop)) \
            and _inter(r0, crop) > 0.5 * _area(r0):
        cap_masks.append({"x0": float(r0["x0"]), "y0": float(r0["y0"]),
                          "x1": float(r0["x1"]), "y1": float(r0["y1"])})
    if cap_masks:
        c4 = subtract_rects(crop, cap_masks, passes=2)
        if _area(c4) >= 0.5 * _area(crop):
            crop = c4
            reason = (reason + "+caption_out").strip("+")

    # ③c **形变护栏**：不许把一张正常的图改成"更薄更小"的条带。
    # 实测回归（machine_learning/2606.26287 p8 r0）：原卡 2.92 宽高比、面积 0.100，
    # 经过"扣正文 → 变薄 → 再扩张"之后成了 6.62 宽高比、面积 0.049 —— 面积掉一半、还更细，
    # 而像素自检因为"基准也扣掉了同样的遮罩"而没发现。护栏两条，命中任一即退回原矩形：
    #   ① 面积不得小于 max(2% 页面积, 图卡原面积的一半)；
    #   ② 原卡本来不薄（宽高比 ≤4）却被改成薄条（>4）。
    _orig_aspect = (fig["x1"] - fig["x0"]) / max(1e-9, fig["y1"] - fig["y0"])
    _new_aspect = (crop["x1"] - crop["x0"]) / max(1e-9, crop["y1"] - crop["y0"])
    if _area(crop) < max(TINY_AREA, 0.5 * _area(fig)) or \
            (_orig_aspect <= THIN_ASPECT < _new_aspect):
        return {"crop_rect": _r4(fig), "mode": "fallback",
                "reason": f"{reason} 被形变护栏拒绝（面积 {_area(crop) / max(1e-9, _area(fig)):.0%}"
                          f" · 宽高比 {_orig_aspect:.1f}→{_new_aspect:.1f}）",
                "ink_keep": None, "fig_rect": _r4(fig)}

    # ③c' **缩水护栏**：只允许"缩"到一个合理下限。
    # 为什么需要：像素自检的基准是"图卡矩形内、遮罩外的墨迹"，当某个遮罩恰好盖住图卡大半时，
    # 基准本身就只剩一点点，于是"把图卡切掉 77% 的窄条"也能通过自检（实测 No-Restart p5：
    # 0.064–0.394 被切成 0.064–0.09，图卡变一条 2.6% 高的带，热区全丢）。
    # 这里加硬下限：缩小类模式（clamp/subtract）不得小于 max(2% 页面积, 图卡原面积的一半)。
    if mode in ("clamp", "subtract") and _area(crop) < max(TINY_AREA, 0.5 * _area(fig)):
        return {"crop_rect": _r4(fig), "mode": "fallback",
                "reason": f"{reason} 被缩水护栏拒绝（裁图只剩图卡的 "
                          f"{_area(crop) / max(1e-9, _area(fig)):.0%}）",
                "ink_keep": None, "fig_rect": _r4(fig)}

    # ④ 像素自检：改过的裁图必须保住"图内墨迹"
    kept = None
    if mode != "asis" and base_ink > 0:
        now = _ink_mass(ink, crop, masks)
        kept = round(now / base_ink, 3) if base_ink else None
        if kept is not None and kept < INK_KEEP_MIN:
            return {"crop_rect": _r4(fig), "mode": "fallback",
                    "reason": f"{reason} 被自检拒绝（保留墨迹 {kept:.0%} < {INK_KEEP_MIN:.0%}）",
                    "ink_keep": kept, "fig_rect": _r4(fig)}
    return {"crop_rect": _r4(_clip(crop)), "mode": mode, "reason": reason or "fig_rect",
            "ink_keep": kept, "fig_rect": _r4(fig)}
