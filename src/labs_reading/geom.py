"""几何坐标**单一出口**（第四十八轮 P1-4 / 扫描 B1·B8·B9·C8）。

## 三套坐标（本模块**只处理页面归一化 0–1**）

| 坐标系 | 值域与单位 | 谁产出 | 谁消费 |
|---|---|---|---|
| PDF pt | 点（1/72 inch），如 A4 595.28×841.89 | pdfplumber / pypdfium2 的 `x0…y1` | `figures.detect_regions`、`layout.page_blocks`（入口即换算） |
| 页面归一化 0–1 | `x0,y0,x1,y1 ∈ [0,1]`，左上原点，y 向下 | `figures._norm_rect`、`cropfit.clip_*`、sidecar 的 `rect/crop_rect/box_page`、版面 `fig.rect` | 全部下游：热区、裁图、门禁、前端 |
| 裁图像素 | 像素，按 `dpi/72` 缩放 | `render.crop_png` / `cropfit._page_clusters` | 只在本模块**之外**（像素级自检），不允许进 sidecar |

**本模块的函数一律只接受/返回页面归一化坐标**；pt→归一化在入口做一次（除以页宽/页高），
像素→归一化只在 `render` 内做一次。任何跨单位相乘都是缺陷（历史 v1.19.0「页宽 300 倍框」）。

## 为什么必须单点化（扫描 B1/B8/B9/C8）

迁移前 IoU 有 **11 处独立实现**：epsilon 分 `1e-9` / `1e-12` 两档，union 有
`inter/max(1e-9, A+B-inter)`、`inter/(A+B-inter)`、`inter/ua if ua>0` 三种写法，
前端 `rail.js` 连 epsilon floor 都没有。于是「crop_rect 对齐」阈值（0.95，前后端各算一次）、
「热区吸附」0.5、「卡去重」0.55/0.60/0.35 各配一条公式——**同一对矩形在产线与门禁
会得到不同判定**（borderline 一边过一边不过，历史 v1.21.0 / v1.44.4 同源）。
clamp 也有三份（`figures._norm_rect` / `figtruth._norm` / `cropfit._clip`），
`_to_page_coords` 出口干脆不 clamp（VLM/OCR 的框越界就产出 >1 的坐标进 sidecar，B1）。

## 数值口径（**逐位等价**，不许"差不多"）

`iou()` 的运算顺序与迁移前产线实现**逐位相同**：

```
ix = min(ax1,bx1) - max(ax0,bx0)      # 相减后不 clamp，靠 <=0 提前返回
iy = min(ay1,by1) - max(ay0,by0)
inter = ix*iy
union = (ax1-ax0)*(ay1-ay0) + (bx1-bx0)*(by1-by0) - inter
inter/union
```

对任意宽高为正的矩形，`union` 恒 `> 1e-9`，因此旧写法的 `max(1e-9, union)` 是恒等、
除法操作数逐位相同 ⇒ 结果与旧实现 `==`（含最后一位）。唯一差异在
`union <= EPS(1e-12)` 的退化域：旧实现返回 `inter/1e-9`（≈0 但非 0），本模块返回 `0.0`。
页面归一化矩形面积 1e-12 = 百万分之一像素（1200px 页宽下边长的 3e-5 px），真实数据不可达；
实测 2094 份侧车 / 5846 个矩形的最小面积 8.7e-3，比 EPS 大 9 个数量级。
等价性证据见 `.work/r48/analysis/p1-4-geom.md`（真实数据对拍 max|Δ|=0.0）。

前端的 `web/js/reader/rail.js::_iou` 是**同一公式的 JS 副本**（注释锁定同源、EPS 同为 1e-12）：
前后端不能各自演化，否则 0.95 这类阈值会在两侧给出不同答案。
"""
from __future__ import annotations

import re

# 面积下限：union <= EPS 视为"无面积"，返回 0.0（避免除零，也避免退化矩形刷出 1.0）
EPS = 1e-12

# `region_id` 的合法形态：`r` + 十进制整数（页内 fig_idx）。**不做容错猜测**：
# `"r"` / `"r-1"` / `"R1"` / `"r1.5"` / `""` 一律判非法（历史 A8：`int(rid[1:])` 对
# 非法格式静默归 0 ⇒ 热区铺到 0 号图上）。
_REGION_ID_RE = re.compile(r"r(\d+)\Z")


def _coords(r) -> tuple[float, float, float, float]:
    """rect → `(x0, y0, x1, y1)`（float）。

    接受两种形态（全库只有这两种写法，统一在这里适配，调用方不再各写一遍）：
      · dict：`{"x0":…, "y0":…, "x1":…, "y1":…}`（sidecar / 版面 / 门禁）
      · 4 元组/列表：`(x0, y0, x1, y1)`（临时拼的框、`box_page`）
    缺键/非数值会自然抛 `KeyError`/`TypeError`——**不静默当 0**（旧实现有的 `.get() or 0`
    会把坏矩形算成"在左上角"，那正是 A9 幽灵卡抢热区的同类问题）。
    """
    if isinstance(r, dict):
        return (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
    x0, y0, x1, y1 = r
    return (float(x0), float(y0), float(x1), float(y1))


def iou(a, b, *, eps: float = EPS) -> float:
    """交并比（IoU），输入为**页面归一化 0–1** 矩形，返回 `[0,1]` 的 float。

    `a` / `b`：dict 或 4 元组（见 `_coords`）。`eps`：union 下限（默认 `EPS=1e-12`）。

    口径（**全库唯一实现**，前端 `rail.js::_iou` 是它的 JS 副本）：
      · 交集 = (min x1 − max x0)·(min y1 − max y0)，任一维 ≤0 即 0.0；
      · union = area(a) + area(b) − inter；
      · union ≤ eps ⇒ 0.0（退化矩形不给 1.0，也不除零）。

    对宽高为正的矩形，本函数与迁移前各实现的浮点结果**逐位相等**（见模块 docstring）。
    """
    ax0, ay0, ax1, ay1 = _coords(a)
    bx0, by0, bx1, by1 = _coords(b)
    ix = min(ax1, bx1) - max(ax0, bx0)
    iy = min(ay1, by1) - max(ay0, by0)
    if ix <= 0.0 or iy <= 0.0:
        return 0.0
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    if union <= eps:
        return 0.0
    return inter / union


def clamp01(v) -> float:
    """把单个坐标钳到 `[0,1]`（返回 float）。

    与迁移前 `max(0.0, min(1.0, float(v)))` 逐位等价（同操作、同顺序）。
    为什么必须钳：VLM/OCR 给的 box 常常略微越界（`-0.003` / `1.004`），
    前端只容到 `[-0.01,1.01]`、后端曾经什么都不查 ⇒ 越界坐标原样落进 sidecar（B1）。
    """
    return max(0.0, min(1.0, float(v)))


def norm_rect(r, *, clamp: bool = True, ndigits: int | None = 4, size=None) -> dict:
    """归一化矩形：`(可选按 size 相除) → (可选钳到 0–1) → (可选四舍五入)`，
    返回 `{"x0","y0","x1","y1"}`（顺序固定，保证 JSON 字节稳定）。

    · `size=(w,h)`：输入是 **PDF pt / 裁图像素** 时给页宽页高，先做除法（唯一一处 pt→归一化）；
    · `clamp=True`：钳到 `[0,1]`（默认开——出口不 clamp 就是 B1 的敞口）；
    · `ndigits=4`：全库 sidecar 的精度口径（4 位小数 ≈ 0.01% 页宽，1200px 下 0.12px）；
      传 `None` 保留原始浮点（`cropfit._clip` 用它，裁图拟合内部需要全精度）。

    与迁移前的 `figures._norm_rect`（size 分支 + ndigits=4）和 `cropfit._clip`
    （无 size、ndigits=None）**逐位等价**：除法/钳制/round 的操作与顺序完全一致。
    """
    x0, y0, x1, y1 = _coords(r)
    if size is not None:
        w, h = float(size[0]), float(size[1])
        x0, y0, x1, y1 = x0 / w, y0 / h, x1 / w, y1 / h
    if clamp:
        x0, y0, x1, y1 = clamp01(x0), clamp01(y0), clamp01(x1), clamp01(y1)
    if ndigits is not None:
        x0, y0, x1, y1 = round(x0, ndigits), round(y0, ndigits), round(x1, ndigits), round(y1, ndigits)
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def page_from_reg_box(box, reg, *, clamp: bool = True, ndigits: int | None = 4) -> list[float]:
    """「图区内归一化 box」→「页面归一化 rect」（返回 4 元素 list，与旧 `_to_page_coords` 同型）。

    `box`：裁图内归一化坐标 `[x0,y0,x1,y1]`（0–1，原点在裁图左上）；
    `reg`：图区在页面上的归一化矩形（dict 或 4 元组）。

    公式：`reg.x0 + box[0]*(reg.x1-reg.x0)`（y 同理）。迁移前 `figures._to_page_coords`
    的出口**不 clamp**（B1：VLM 越界框会产出 >1 或 <0 的 `box_page` 落进 sidecar），
    这里默认 `clamp=True` 收口；`clamp` 对真实数据是**恒等**（实测 2094 份侧车、全部
    `box_page` 均在 `[0,1]` 内 ⇒ 迁移后 max|Δ|=0）。

    `labels.py` 里还有一份同公式实现（扫描 B2，`_to_page`/`_zoom_ocr_match`），
    本轮不动（写域冲突），登记为 P1-4b 迁移到本函数。
    """
    rx0, ry0, rx1, ry1 = _coords(reg)
    w = rx1 - rx0
    h = ry1 - ry0
    out = [rx0 + float(box[0]) * w, ry0 + float(box[1]) * h,
           rx0 + float(box[2]) * w, ry0 + float(box[3]) * h]
    if clamp:
        out = [clamp01(v) for v in out]
    if ndigits is not None:
        out = [round(v, ndigits) for v in out]
    return out


def region_idx(region_id) -> int | None:
    """`region_id`（`"r<整数>"`）→ 页内 fig_idx；**格式非法返回 None**（不再静默归 0）。

    历史（扫描 A8）：`int(str(region_id)[1:])` 对任何格式变化（`""`、`"r"`、`"r-1"`、
    `"r1.5"`）都静默变成 0——于是"侧车指向不存在的图卡"看起来像"指向 0 号图"，
    侧车被误判为新鲜、热区铺到错图（v1.38.0 幽灵卡 / v1.44.4 `regions[idx]` 取错同源）。
    调用方拿到 `None` 必须当作「无可信 idx」处理（侧车作废 / 条目跳过），不得再兜底成 0。
    """
    m = _REGION_ID_RE.fullmatch(str(region_id or ""))
    return int(m.group(1)) if m else None
