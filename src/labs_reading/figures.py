"""图内文字翻译：图区检测 → 裁剪 → VLM 识别（含 bbox）→ 翻译 → 热区/浮层数据。

路线选择：**不装 OCR 引擎**（tesseract/PaddleOCR 都要额外二进制与模型）。
实测 DeepSeek-V4.1-Flash 原生收图，并能直接吐出 `{text, box}` 结构化结果
（1 张 900×300 的测试图：1.1s / 995 token ≈ $0.0007），因此图译链路零额外依赖。

交互默认"浮层"：原图不动，鼠标悬停热区显示译文（structure 蓝图 §阶段1 要求）。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
import zlib
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F
from labs_llm import budget, prompts
from labs_reading import labels as _labels      # v1.20.0（R19-①）：必须**顶层**导入。
# 旧代码在 `if rest:` 分支里 `from zjnote.reading import labels as _labels`，而补译块
# （`_labels._norm`）在分支外无条件使用 —— 当所有标签都靠词层吸附（rest 为空）时**必然**
# 抛 `UnboundLocalError`，实测 PlaneZip p3 的 sidecar 里就写着这个错，前端表现是
# "18 处已译"与"图内文字未识别（可点重试）"同时出现。
from labs_reading import geom as _geom       # 第四十八轮 P1-4：几何唯一出口（IoU/clamp/归一化/region_id）
from labs_reading import render
from labs_reading import _writes

MIN_AREA = 0.03          # 图区至少占页面 3%
MAX_REGIONS = 6


def _tr_lang():
    """语言判据的唯一来源（`translate` 模块：`is_zh_label` 等）。

    延迟导入：figures 是启动链上的重模块，顶层 import translate（→ layout）会加重
    `import zjnote.api.app` 的成本；这里只在真正跑图内翻译时取一次（sys.modules 命中）。
    """
    from labs_reading import translate as _t
    return _t


# ---------------------------------------------------------------------------
# 图区检测
# ---------------------------------------------------------------------------

# v1.25.0：**进程内图区缓存**。同一页在一次 `page_blocks` 里会被三处问到图区：
# ①`bind_figure_units` ②`figbind` 准入层 ③`cropfit._page_clusters`（扩张时找像素簇）。
# 每次都 pdfplumber.open + extract_words（9p 盘上 300–800 ms），实测冷页 2.3 s。
# 缓存只活在进程里（派生数据，重启即失效），键含 doc/page/lv，返回副本防调用方改坏。
_REGION_CACHE: dict[tuple[str, int, int], list[dict]] = {}
_REGION_CACHE_MAX = 48


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.figures", "_REGION_CACHE", "图区识别缓存"),
    ("zjnote.reading.figures", "_LLM_GATE", "图内文字 LLM 并发闸门"),
]


# ---------------------------------------------------------------------------
# 并发（第四十八轮 P2-C）
# ---------------------------------------------------------------------------
#
# 现场：用户点一次"图内文字"，一页 1 个图区也要 40 s 上下；4 个图区的页实测 74.9 s
# （`.work/r48/perf/targets-before.json`）。原因不是"每区都要识别+翻译"这件事本身，
# 而是**逐区串行**：N 个图区 = 2N 次模型调用排成一列，每次几秒到几十秒。
#
# 两个闸门（都不要在调用点各写一套）：
#   ① `_fig_concurrency()`   —— **图区级**并行度（阶段一识别 / 阶段二翻译各自按它开线程池），
#      默认 3，上限 4，`ZJNOTE_FIG_CONCURRENCY=0` 可关回串行；
#   ② `_llm_slot()`          —— **本模块内全局 LLM 并发闸门**（默认 4）。图区并行后同时发出去
#      的模型调用会互相抢供应商的并发额度（实测南湖 MaaS 会直接回
#      `429 model_concurrency_limit_exceeded`），所以必须在模块内把"同时在飞的 LLM 调用"
#      钉死；OCR 与翻译**共用**这一个闸门，不是各开一个。
#
# 稳定的结果顺序不靠线程完成顺序：阶段一并行跑完后再按 `region_id` 升序回填，
# 阶段二按 `out["regions"]` 原顺序聚合（见 `_analyze_page` 里的两处回填）。
_FIG_CONC_MAX = 4
_LLM_CONC_MAX = 4


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name) or "").strip() or default)
    except Exception:
        return default


def _fig_concurrency() -> int:
    """图区级并行度（0 = 串行）。默认 3，clamp 到 [0, 4]。"""
    return max(0, min(_FIG_CONC_MAX, _env_int("ZJNOTE_FIG_CONCURRENCY", 3)))


def _llm_concurrency() -> int:
    """本模块内同时最多几个 LLM 调用。默认 4，clamp 到 [1, 4]。"""
    return max(1, min(_LLM_CONC_MAX, _env_int("ZJNOTE_FIG_LLM_CONCURRENCY", _LLM_CONC_MAX)))


_LLM_GATE: threading.BoundedSemaphore | None = None
_LLM_GATE_SIZE = 0
_LLM_GATE_LOCK = threading.Lock()


def _llm_gate() -> threading.BoundedSemaphore:
    """取（必要时建）本模块的 LLM 并发闸门。env 改大小后**下一个**调用即生效。"""
    global _LLM_GATE, _LLM_GATE_SIZE
    size = _llm_concurrency()
    with _LLM_GATE_LOCK:
        if _LLM_GATE is None or _LLM_GATE_SIZE != size:
            _LLM_GATE = threading.BoundedSemaphore(size)
            _LLM_GATE_SIZE = size
        return _LLM_GATE


@contextlib.contextmanager
def _llm_slot(timeout: float = 600.0):
    """占一个 LLM 并发名额（**所有**图内文字链路的模型调用都必须经过它）。

    只在"真正发请求"期间持有：OCR 的裁图/本地 OCR、翻译的拼 prompt 都在闸门外完成，
    否则闸门会退化成"把整个阶段串起来"（那正是我们要消灭的东西）。
    """
    sem = _llm_gate()
    acquired = sem.acquire(timeout=timeout)
    if not acquired:                       # 理论上不会发生；退化为不占名额也要能继续
        yield
        return
    try:
        yield
    finally:
        sem.release()


def _parallel_map(fn, items: list, workers: int, *, readonly: bool = False) -> list:
    """按 `workers` 并行跑 `fn(item)`，**返回顺序与 items 一致**（与线程完成顺序无关）。

    只用于"每个 item 互不共享可变状态"的场景（图区识别 / 图区翻译都是：各写自己的 dict）。
    `workers <= 1` 或只有一个 item 时退化为串行（不建线程池，测试里也更好断言）。

    `readonly=True`（P6-3）：把工作体包进 `_writes.readonly()`。`_writes` 的只读标志是
    **线程本地**的，主线程 `with readonly()` 开出来的区间传不进线程池里的 worker ——
    而 worker 里的 `render.crop_png` / 块缓存写会照常落盘（实测 `persist=False` 仍写
    `data/render`）。所以只读语义必须显式传进来，并且**串行分支也要包**（单区不建线程池）。
    """
    items = list(items)

    def _call(it):
        if readonly:
            with _writes.readonly():
                return fn(it)
        return fn(it)

    if workers <= 1 or len(items) <= 1:
        return [_call(it) for it in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(int(workers), len(items))) as ex:
        return list(ex.map(_call, items))


def _region_cache_get(key: tuple[str, int, int]) -> list[dict] | None:
    v = _REGION_CACHE.get(key)
    return [dict(r) for r in v] if v is not None else None


def _region_cache_put(key: tuple[str, int, int], val: list[dict]) -> None:
    if len(_REGION_CACHE) >= _REGION_CACHE_MAX:
        for k in list(_REGION_CACHE)[: max(1, _REGION_CACHE_MAX // 4)]:
            _REGION_CACHE.pop(k, None)
    _REGION_CACHE[key] = [dict(r) for r in val]


def detect_regions(settings: Settings, doc_id: str, page: int) -> list[dict]:
    """返回页面内的候选图区（归一化 rect + 理由）。"""
    import pdfplumber

    from labs_rag.index import LAYOUT_VERSION as _lv

    key = (doc_id, int(page), int(_lv))
    hit = _region_cache_get(key)
    if hit is not None:
        return hit
    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        return []
    with pdfplumber.open(str(pdf)) as doc:
        if page < 1 or page > len(doc.pages):
            return []
        out = regions_from_page(doc.pages[page - 1])
    _region_cache_put(key, out)
    return out


def regions_from_page(pg) -> list[dict]:
    """从**已打开的 pdfplumber 页对象**算候选图区（v1.25.0 图卡提议层复用同一次打开）。

    v1.25.0：原 `detect_regions` 的整个函数体原样搬到这里（逻辑零改动），
    只为让图卡提议层（`figfind`）在**同一次 pdfplumber 打开**里既拿 image 分组、
    又拿旧三路区域——9p 盘上每次打开 PDF 要 200–500 ms，省一次就是省 0.3 s/页。
    """
    w = float(pg.width or 1) or 1.0
    h = float(pg.height or 1) or 1.0
    regions: list[dict] = []
    # 1) 位图：直接用 pdfplumber 的 image bbox
    for im in getattr(pg, "images", []) or []:
        try:
            x0, x1 = float(im["x0"]), float(im["x1"])
            y0, y1 = float(im["top"]), float(im["bottom"])
        except Exception:
            continue
        regions.append(_norm_rect(x0, y0, x1, y1, w, h, "image"))

    # 2) 矢量图/无文字带：从行覆盖里找"连续空白横带"
    words = pg.extract_words(keep_blank_chars=False, use_text_flow=False)
    if words:
        bands = _text_free_bands(words, w, h)
        regions.extend(bands)

    # 3) **矢量图**（v1.13.0，T7）：`curves` + 短线段聚类。
    # 为什么必须有这一路：实测 2609.30914 p4 的 fig.1 是**矢量框图**
    # （images=0、curves=10、lines=6），老实现只看位图 + 文字空白带，
    # 于是"读图"永远读不到它（用户两次点名 fig.1 没被处理）。
    # 表格/页眉的长横线、长竖线先排除（它们会让整页连成一个块）。
    try:
        boxes: list[tuple[float, float, float, float]] = []
        for c in getattr(pg, "curves", []) or []:
            try:
                boxes.append((float(c["x0"]), float(c["top"]),
                              float(c["x1"]), float(c["bottom"])))
            except Exception:
                continue
        for ln in getattr(pg, "lines", []) or []:
            try:
                x0, x1 = float(ln["x0"]), float(ln["x1"])
                y0, y1 = float(ln["top"]), float(ln["bottom"])
            except Exception:
                continue
            if (x1 - x0) >= 0.60 * w or (y1 - y0) >= 0.60 * h:
                continue                     # 表格横线 / 跨页竖线
            boxes.append((x0, y0, x1, y1))
        for rc in getattr(pg, "rects", []) or []:
            try:
                boxes.append((float(rc["x0"]), float(rc["top"]),
                              float(rc["x1"]), float(rc["bottom"])))
            except Exception:
                continue
        for bx0, by0, bx1, by1 in _cluster_boxes(boxes, gap=8.0):
            # 太小的簇（图例小图标/单条连线）不要
            if (bx1 - bx0) < 40 or (by1 - by0) < 30:
                continue
            # F2（v1.18.0，R17-①）：**巨型簇必须拆散或丢弃**。
            # 实测 2609.30998 p3：左栏图框 + 右栏图框 + 表格线被 gap=8pt 连成一个
            # (0.054,0.064)-(1.0,0.831) 的整页块（占页面积 73%）——它既不能当图卡（裁出来是整页），
            # 也过不了"题注到图区 gap ≤0.06"的判据，于是整页一张卡都没有。
            # 处理：先按页中线分栏重聚（gap 收紧到 4pt）；仍然超限就丢弃（绝不返回整页块）。
            if _oversize_region(bx0, by0, bx1, by1, w, h):
                halves = ([b for b in boxes if (b[0] + b[2]) / 2 < w / 2],
                          [b for b in boxes if (b[0] + b[2]) / 2 >= w / 2])
                for half in halves:
                    for sbx0, sby0, sbx1, sby1 in _cluster_boxes(half, gap=4.0):
                        if (sbx1 - sbx0) < 40 or (sby1 - sby0) < 30:
                            continue
                        if _oversize_region(sbx0, sby0, sbx1, sby1, w, h):
                            continue          # 还是太大 → 丢弃（由题注锚定绑定兜底）
                        regions.append(_norm_rect(sbx0, sby0, sbx1, sby1, w, h,
                                                  "vector_figure"))
                continue
            regions.append(_norm_rect(bx0, by0, bx1, by1, w, h, "vector_figure"))
    except Exception:
        pass
    # 合并重叠、过滤过小、按面积取前 N
    merged = _merge(regions)
    merged = [r for r in merged if (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]) >= MIN_AREA]
    merged.sort(key=lambda r: -((r["y1"] - r["y0"]) * (r["x1"] - r["x0"])))
    return merged[:MAX_REGIONS]


# F2（v1.18.0，R17-①）：图区"太大就不像一张图"的硬阈值（归一化后）。
# 依据：2609.30998 p3 的矢量簇占页面积 73%（0.054,0.064)-(1.0,0.831)，
# 却被当成唯一候选图区，导致整页绑不到任何题注。
OVERSIZE_AREA = 0.35        # 面积 >35% 页面积
OVERSIZE_W = 0.90          # 且宽 >90% 页宽
OVERSIZE_H = 0.50          # 且高 >50% 页高


def _oversize_region(x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> bool:
    """这个簇是不是"大到不可能是单张图"（跨栏/跨页粘连）。"""
    aw = (x1 - x0) / max(1e-6, w)
    ah = (y1 - y0) / max(1e-6, h)
    return (aw * ah) > OVERSIZE_AREA or (aw > OVERSIZE_W and ah > OVERSIZE_H)


def _norm_rect(x0, y0, x1, y1, w, h, reason: str) -> dict:
    """PDF pt → 页面归一化 0–1（唯一换算走 `geom.norm_rect`；此处只保留本模块的调用签名）。

    第四十八轮 P1-4（扫描 B9）：clamp+round 曾有三份独立实现（本函数 / `figtruth._norm` /
    `cropfit._clip`），精度与钳制语义略有差异。现在数值逻辑只有一份，
    本函数退化为"参数适配 + 补 reason"，输出与旧实现**逐位相同**（8781 组真实采样对拍 max|Δ|=0）。
    """
    out = _geom.norm_rect((x0, y0, x1, y1), size=(w, h), clamp=True, ndigits=4)
    out["reason"] = reason
    return out


def _text_free_bands(words: list[dict], w: float, h: float) -> list[dict]:
    """页面上 30%~92% 高度范围内，没有被文字覆盖的连续横带（矢量示意图常在这里）。"""
    band_h = 8.0                                     # 至少 8pt 高
    cover = [0.0] * 400
    for wd in words:
        try:
            top = float(wd["top"]) / h
            bot = float(wd["bottom"]) / h
        except Exception:
            continue
        a = max(0, int(top * 399))
        b = min(399, int(bot * 399))
        for i in range(a, b + 1):
            cover[i] = 1.0
    out: list[dict] = []
    i = int(0.28 * 399)
    end = int(0.93 * 399)
    while i < end:
        if cover[i] == 0.0:
            j = i
            while j < end and cover[j] == 0.0:
                j += 1
            if (j - i) / 400 * h >= band_h:
                out.append({
                    "x0": 0.06, "y0": round(i / 400, 4), "x1": 0.94, "y1": round(j / 400, 4),
                    "reason": "text_free_band",
                })
            i = j
        else:
            i += 1
    return out


def _cluster_boxes(boxes: list[tuple[float, float, float, float]], gap: float = 8.0
                   ) -> list[tuple[float, float, float, float]]:
    """把一堆矢量图元（曲线/短线段）按"bbox 相邻（间距 ≤gap）"聚成连通块。

    纯并查集实现：先把每个 box 外扩 gap，再求互相重叠的连通分量，最后取各分量的并集 bbox。
    """
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    def touch(a, b):
        return not (a[2] + gap < b[0] or b[2] + gap < a[0]
                    or a[3] + gap < b[1] or b[3] + gap < a[1])

    for i in range(n):
        for j in range(i + 1, n):
            if touch(boxes[i], boxes[j]):
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idxs in groups.values():
        xs0 = min(boxes[i][0] for i in idxs)
        ys0 = min(boxes[i][1] for i in idxs)
        xs1 = max(boxes[i][2] for i in idxs)
        ys1 = max(boxes[i][3] for i in idxs)
        out.append((xs0, ys0, xs1, ys1))
    return out


def _merge(regions: list[dict]) -> list[dict]:
    out: list[dict] = []
    for r in sorted(regions, key=lambda x: (x["y0"], x["x0"])):
        placed = False
        for o in out:
            if _geom.iou(r, o) > 0.25:
                o["x0"] = min(o["x0"], r["x0"]); o["y0"] = min(o["y0"], r["y0"])
                o["x1"] = max(o["x1"], r["x1"]); o["y1"] = max(o["y1"], r["y1"])
                placed = True
                break
        if not placed:
            out.append(dict(r))
    return out


# 热区吸附算法版本（改吸附逻辑就 +1，旧 sidecar 自动失效）
_SNAP_VERSION = 22          # v1.53.0：题注/图卡几何与热区规则升级
# v1.53.0 旧值：21          # v1.23.0（R22-④）：裁图拟合最终规则（栏带/扣正文/扩张/像素自检），旧 sidecar 全部失效

# IoU 唯一实现在 `zjnote.reading.geom.iou`（第四十八轮 P1-4 / 扫描 C8：迁移前本模块曾有
# 4 份独立实现，epsilon 1e-9/1e-12 与三种 union 写法混用）。**不要在本模块再写一遍**。



# ---------------------------------------------------------------------------
# 识别 + 翻译
# ---------------------------------------------------------------------------

def _fig_idx_of(f: dict, *, doc_id: str, page: int) -> int:
    """图卡的 `fig.idx` → int，**格式校验**通过才用（第四十八轮 P1-4 / 扫描 A9）。

    旧实现 `int(f.get("idx") or 0)` 是"第三处兜底"：`settle_card_identity`（layout.py:1456）
    已保证"有 fig ⇔ 整数 idx"，这里再兜一次反而**把不变量破裂静默掉**——幽灵卡漏过 settle
    时会变成 `r0` 抢 0 号图的热区（v1.38.0 幽灵卡 206 张同源）。

    为什么是"stderr 上报 + 0 兜底"而不是硬 `assert`：本轮的硬红线是**不许改变任何判定结果**，
    硬断言会让"不变量破裂"从"页面降级"变成"接口 500"（用户侧更糟）。所以行为保持旧兜底，
    但违例不再是静默的——stderr 有痕迹，`figure.text_new_cards` / W 类门禁可据此定位。
    """
    idx = f.get("idx")
    if isinstance(idx, int) and not isinstance(idx, bool):
        return int(idx)
    import sys as _sys
    print(f"[figures] 图卡 idx 非法（非 int）: doc={doc_id} page={page} "
          f"block={f.get('block_id')!r} idx={idx!r} → 按 0 兜底",
          file=_sys.stderr, flush=True)
    return 0


def _page_figure_rects(settings: Settings, doc_id: str, page: int) -> list[tuple[int, dict]]:
    """页面里"真的是图"的矩形（含题注锚定绑出来的那张），返回 [(图 idx, rect)]。

    F5（v1.18.0，R17-①）：图内文字 sidecar 过去只按 `detect_regions` 的枚举下标建
    `r0/r1/...`，而图卡有可能是**题注锚定**路径绑出来的（下标 100+）。两边对不上，
    于是新绑出来的图卡永远显示"图内文字 0 处"。这里改成以**版面里真实存在的图**为准。
    """
    try:
        from labs_reading import layout as _lay
        pb = _lay.page_blocks(settings, doc_id, page)
    except Exception:
        return []
    out: list[tuple[int, dict]] = []
    seen: set[tuple] = set()
    # v1.25.0（R24-③）：**准入层新增的卡不进"图内文字"侧车**。
    # 为什么：侧车的区域集合来自本函数，任何变化都会让 `regions_sig` 失效 →
    # 整页重新 OCR（文字密集页实测 40 s 以上），V43/V49 直接红。
    # 无题注卡（free_region / cap_score / replace_score）的价值是"图能被看到"，
    # 图内文字识别留作后续（开关 `figure.text_new_cards` 可打开）。
    # v1.26.0（S3）：**区域集合 = 卡列表（1:1）**，新类卡带 `text_opt_in` 标记。
    # 上一版直接跳过新类卡 → 它们的 fig_idx 在 manifest 里查不到 → 前端只能报
    # "这张图暂时没有对应的图区（版面绑定缺失）"（用户多次抓到）。
    # 现在：区域照样列出（前端能按 fig_idx 匹配），但**默认不 OCR**（`text_opt_in`），
    # 用户点开时前端带 force=true 再识别——既不整页重扫、也不会"绑定缺失"。
    _kinds_new = ("free_region", "cap_score", "replace_score")
    _with_new = bool((((getattr(settings, "raw", None) or {}).get("figure") or {})
                      .get("text_new_cards", False)))
    for b in pb.get("blocks") or []:
        f = b.get("fig") or {}
        if b.get("unit") != "figure" or not f:
            continue
        # **junk 块不是卡**（第六十九轮）：它们可能带着一个已被撤掉的旧 `fig.idx`
        # （实测 `2401.02669` p3：一张被撤的卡仍是 idx=0 ⇒ 与另一张真卡重号 ⇒
        # 侧车出现两个 `r0`，前端只能匹配到其中一个）。卡集合必须与前端渲染的一致。
        if str(b.get("role")) == "junk" or b.get("junk") is True:
            continue
        _is_new = str(f.get("kind") or "") in _kinds_new and not _with_new
        rect = {k: round(float(f.get(k) or 0), 4) for k in ("x0", "y0", "x1", "y1")}
        key = (rect["x0"], rect["y0"], rect["x1"], rect["y1"])
        if key in seen:
            continue
        seen.add(key)
        # v1.23.0（R22-④）：把"裁图几何是怎么定下来的"一起带出去（写进 sidecar 的 crop_meta），
        # 便于事后统计/审计"哪些页是被自动修过、哪些是自检拒绝保留原样"。
        meta = {"mode": str(f.get("crop_mode") or "asis"),
                "reason": str(f.get("crop_reason") or ""),
                "ink_keep": f.get("crop_ink_keep"),
                "fig_rect_layout": f.get("fig_rect_layout")}
        _rec = {**rect, "reason": str(f.get("kind") or "figure"), "crop_meta": meta}
        if _is_new:
            _rec["text_opt_in"] = True      # 默认不 OCR；前端点开时 force 一次
        out.append((_fig_idx_of(f, doc_id=doc_id, page=page), _rec))
    out.sort(key=lambda x: (x[1]["y0"], x[1]["x0"]))
    return out


def page_sidecar_sig(settings: Settings, doc_id: str, page: int) -> tuple[str, list]:
    """算该页**当前**的区域签名（与 `analyze_page` 同一份算法），返回 `(sig, pairs)`。

    为什么要抽出来（第六十一轮）：`zjnote figures refresh` 原来只用 `snap_version` 判"是否新鲜"，
    而签名里还含**图区 rect** 与**版面 fig rect** —— 几何规则一改（本轮 p11 的卡矩形就变了），
    侧车已经和当前图卡对不上（实测 IoU 0.717），可 `snap_version` 没变 ⇒ CLI 判定"跳过"，
    于是用户看到的是"图区已更新 · 点此重算"，或者更糟：**热区/译文落在旧位置**。
    现在 CLI 也走这份签名：签名不符就重算。
    """
    pairs = _page_figure_rects(settings, doc_id, page)
    if not pairs:
        regions = detect_regions(settings, doc_id, page)
        pairs = list(enumerate(regions))
    # ===== 第四十四轮 A3/A4 修复：签名必须含**块版面** =====
    # 现场（`ml.efficiency/2609.30998 p13`）：本轮把题注绑对了（`caption_src=own`），
    # 图卡矩形没变 ⇒ 旧签名不变 ⇒ 侧车仍用**旧块版面**算出来的文字锚点，
    # 前端一条也铺不出来（`window.__figStatus.total = 0`），于是
    #   · W66「可见文字被译率对账」判"前端没有 __figStatus"；
    #   · W65「无题注卡应显示自动题注」的前提（题注没绑定）也已经不成立。
    # 块版面（角色 + 块矩形 + 文本前缀）一变，图内文字就必须重算——它是**块的子集**。
    _blk = []
    try:
        from labs_reading import layout as _lay2
        _pb = _lay2.page_blocks(settings, doc_id, page)
        for _b in (_pb.get("blocks") or []):
            _r = _b.get("rect") or {}
            _blk.append([str(_b.get("role") or ""),
                         round(float(_r.get("x0") or 0), 3), round(float(_r.get("y0") or 0), 3),
                         round(float(_r.get("x1") or 1), 3), round(float(_r.get("y1") or 1), 3),
                         (_b.get("text") or "")[:32]])
    except Exception:
        _blk = []
    sig_src = {"regions": [[int(i), {k: round(float(r.get(k) or 0), 3)
                                    for k in ("x0", "y0", "x1", "y1")}]
                           for i, r in pairs],
               "fig": [[int(i), {k: round(float(r.get(k) or 0), 3)
                                 for k in ("x0", "y0", "x1", "y1")}]
                       for i, r in pairs],
               "blocks": _blk,
               "snap": _SNAP_VERSION}
    sig = hashlib.sha1(json.dumps(sig_src, sort_keys=True).encode()).hexdigest()[:16]
    return sig, pairs


# ---------------------------------------------------------------------------
# 图内术语闭环（B3-06 / R6）：`terms_sig` + `glossary_ver` 落侧车 + stale 判定 + 补译
# ---------------------------------------------------------------------------
#
# 现场（MC-06 H1/H3，真库实测 8/119 篇图内裸翻 + 10 篇部分裸翻）：
#   · 图内侧车只有 `snap_version/regions_sig`，**没有**术语表指纹 ⇒ 术语表建/换版后，
#     图内旧译文既不失效、也不会被补译（`sidecar_fresh` 说"新鲜"）；
#   · `FIGURE_TRANSLATE` 的 `prompt_version` 刻意不含术语哈希（W78-g 门禁钉住的既有口径：
#     "只影响术语表达、不影响缓存与成本"）⇒ 只能靠**侧车指纹**判 stale，再**显式强制重译**。
#
# 本段的三件事：
#   ① `_terms_sig()`：与正文**同源**的指法（`docterms.sig`，sha1(zh 映射)）；
#   ② `_fill_terms_fields()`：侧车顶层写 `terms_sig` / `glossary_ver` / `terms_pending`
#      （只增字段，不动 regions/texts/几何/manifest）；
#   ③ `stale_figure_pages()` + `retranslate_stale_figures()`：只重译 `texts[].target`，
#      几何/识别一律不动；预算内、可撤销、失败逐页可见、审计可落盘。
FIG_TERMS_VER = "figterms.v1"      # 本段协议的版本（换解释/判定逻辑时递增，历史侧车据此判 stale）
FIG_STALE_MAX_ATTEMPTS = 2         # 单页最多自动补译 2 次（仍 stale 则不再重复烧钱，转"可见"）


def _docterms():
    from labs_reading import docterms as _dt
    return _dt


def _terms_sig(settings: Settings, doc_id: str) -> str:
    """该篇术语表指纹（**与正文侧车同源**：`docterms.sig`）；无表/关闭 → `""`。"""
    try:
        _dt = _docterms()
        if not _dt.enabled(settings):
            return ""
        return str(_dt.sig(settings, doc_id) or "")
    except Exception:                                            # noqa: BLE001
        return ""


def _glossary_ver(settings: Settings, doc_id: str) -> str:
    """术语表建模协议的版本（`docterms.PROMPT_VERSION`）；无表/关闭 → `""`。"""
    try:
        _dt = _docterms()
        if not _dt.enabled(settings):
            return ""
        return str(_dt.PROMPT_VERSION or "")
    except Exception:                                            # noqa: BLE001
        return ""


def _fill_terms_fields(settings: Settings, doc_id: str, data: dict) -> None:
    """把术语表指纹写进侧车顶层（**只增字段**，不改 regions/texts/几何/manifest）。"""
    sig = _terms_sig(settings, doc_id)
    try:
        data["terms_sig"] = sig
        data["glossary_ver"] = _glossary_ver(settings, doc_id)
        data["terms_pending"] = not bool(sig)
        data["fig_terms_ver"] = FIG_TERMS_VER
    except Exception:                                            # noqa: BLE001
        pass


def sidecar_fresh(settings: Settings, doc_id: str, page: int, data: dict) -> bool:
    """侧车是否仍然对应当前版面 **且按当前术语表翻译**。

    三条判据：
      ① `regions_sig` 等于当前签名（覆盖图区 rect、版面 fig rect、吸附版本）；
      ② 每个区域的 `crop_rect`（或 `rect`）与当前 fig rect 的 IoU ≥0.95
         —— 前端就是按这个阈值决定"铺热区"还是提示"点此重算"；
      ③ **B3-06（R6）**：`terms_sig` 与当前文档术语表指纹一致（与正文侧车同源）。
         只在"当前有文档术语表"时要求——没有表时保持旧行为（否则所有历史侧车一次性判旧）。
         术语表建/换版 ⇒ 这页图内译文过期（应由 `retranslate_stale_figures` 只重译 texts 补上）。
    """
    try:
        sig, pairs = page_sidecar_sig(settings, doc_id, page)
    except Exception:
        return True
    if str(data.get("regions_sig") or "") != sig:
        return False
    figs = {int(i): r for i, r in pairs}

    for r in data.get("regions") or []:
        # 第四十八轮 P1-4（扫描 A8）：`region_id` 反解走单一实现 + **格式校验**。
        # 旧写法 `int(str(region_id)[1:])` 对任何格式变化（"" / "r" / "r-1"）静默变成 0，
        # 于是"侧车指向不存在的图卡"看起来像"指向 0 号图"，侧车被误判新鲜。
        idx = _geom.region_idx(r.get("region_id"))
        fig = figs.get(idx) if idx is not None else None
        cr = r.get("crop_rect") or r.get("rect") or {}
        if idx is None:
            # 没有可信 idx ⇒ 无法证明这份侧车还对应得上当前版面：按"不新鲜"处理（触发重建）。
            return False
        if not fig:
            # **侧车指向的图卡已经不存在** ⇒ 一定不新鲜（第六十四轮）。
            # 实测（browser 门 V49 五处红）：版面重绑后卡 idx 从 `0/2` 变成 `100/1/4`、
            # 从 `100` 变成 `1/0`，而旧侧车还在给已经不存在的 idx 铺热区 ——
            # 前端"找不到图卡"只能空着，用户看到的是"这张图的热区没了"。
            # 旧实现遇到 `not fig` 直接 `continue`（当作没事），于是这种侧车永远不会自愈。
            return False
        if not cr:
            continue
        try:
            if _geom.iou(cr, fig) < 0.95:
                return False
        except Exception:
            continue
    _cur = _terms_sig(settings, doc_id)
    if _cur and str(data.get("terms_sig") or "") != _cur:
        return False
    return True


def rebuild_region(settings: Settings, llm, doc_id: str, page: int, idx: int,
                   *, target: str = "zh") -> dict:
    """**只重建这一张卡**的图内文字（v1.30.0 / P2b）。

    为什么要它：旧方案只有"重建这一页"——用户点一次失败后就没有别的路（不，是连点也被锁死，
    P0a 已修）。整页重建的成本是"这张卡的 N 倍"，而多数故障只影响一张卡。
    这里只对 `fig_idx` 那一个区域跑 `_analyze_region`（**1 次 OCR + 该区的翻译**），
    然后把结果并回侧车（同 `region_id` 覆盖），其余区域一字不动。
    """
    from labs_reading import render as _render
    pairs = dict(_page_figure_rects(settings, doc_id, page))
    rect = pairs.get(int(idx))
    if not rect:
        return {"error": f"这一页没有 fig_idx={idx} 的图卡（可能版面已变，先刷新版面）",
                "retryable": True, "binding_missing": True,
                "binding_why": "cards_without_region"}
    all_words = _words_in_region(settings, doc_id, page,
                                 {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0})
    side = _sidecar_path(settings, doc_id, page, target)
    _old = {}
    try:
        _old = json.loads(side.read_text(encoding="utf-8")) or {}
    except Exception:
        _old = {}
    # B3-07（D9-b）：单卡重建也要参与"图内首现解释"——用**当前侧车的整页 regions** 算计划
    # （跨区去重/正文已解释判据都在 `docterms.figure_explain_plan` 里）。
    _fx = {}
    try:
        from labs_reading import docterms as _dt_rb
        _fx = _dt_rb.figure_explain_plan(settings, doc_id, page,
                                         _old.get("regions") or [], target=target)
    except Exception:                                            # noqa: BLE001
        _fx = {}
    item = _analyze_region(settings, llm, doc_id, page, int(idx), rect,
                           target=target, words=all_words, translate=True,
                           fig_explain=_fx.get(int(idx)) if _fx else None)
    if not item:
        return {"error": "这张卡重建失败（裁图或识别没有产出）", "retryable": True}
    item["region_id"] = f"r{int(idx)}"
    data = _old or {"doc_id": doc_id, "page": page, "target": target, "regions": [],
                    "regions_sig": "", "snap_version": _SNAP_VERSION, "stage": "recognized"}
    regs = [r for r in (data.get("regions") or [])
            if str(r.get("region_id")) != str(item["region_id"])]
    regs.append(item)
    data["regions"] = _sanitize_regions(regs)
    # 第四十四轮 B4：`stage` 必须**按 prose 覆盖率**判定，不能只看 `untranslated` 计数。
    # 事故现场：批量短串翻译被 600-token 截断后，48 条 prose 一个都没译，但 `untranslated`
    # 仍是 0（没人给它加过），于是页 `stage="translated"`、UI 显示"已翻译"、门禁也绿——
    # 用户看到的却是"图内文字一处都没翻译"。现在：有 prose 且**任一**没 target ⇒ `partial`。
    _prose = [t for r in data["regions"] for t in (r.get("texts") or [])
              if t.get("kind") == "prose" and str(t.get("source") or "").strip()]
    _miss = [t for t in _prose if not str(t.get("target") or "").strip()]
    data["prose_total"] = len(_prose)
    data["prose_missing"] = len(_miss)
    if _miss:
        data["stage"] = "partial"
        for r in data["regions"]:
            r["untranslated"] = sum(1 for t in (r.get("texts") or [])
                                    if t.get("kind") == "prose"
                                    and str(t.get("source") or "").strip()
                                    and not str(t.get("target") or "").strip())
    else:
        data["stage"] = "translated" if not any(
            int(r.get("untranslated") or 0) for r in data["regions"]) else "recognized"
    try:
        mark_merged_texts(settings, doc_id, page, data["regions"])
        mark_empty_boxes(settings, doc_id, page, data["regions"])
    except Exception:
        pass
    build_manifest(data, list(pairs.items()), binding_missing=False)
    _fill_terms_fields(settings, doc_id, data)          # B3-06：术语表指纹（只增字段）
    try:
        write_sidecar(side, data)
    except Exception:
        pass
    return {"ok": True, "region_id": item["region_id"],
            "texts_total": len(item.get("texts") or []),
            "texts_renderable": sum(1 for t in item.get("texts") or [] if renderable(t)),
            "stage": data["stage"], "manifest": data.get("manifest") or []}


def analyze_page(settings: Settings, llm, doc_id: str, page: int, *, target: str = "zh",
                 force: bool = False, translate: bool = True, persist: bool = True) -> dict:
    """整页图译：返回 [{rect, texts:[{source, target, box}], cached}]。

    v1.19.0（R18-②）：**两段式**。
      阶段一 识别（本地 OCR/词层吸附，不依赖 LLM）→ **立即写 sidecar 并返回**；
      阶段二 翻译标签（LLM，best-effort，45s 超时）→ 成功与否都重写 sidecar。
    这样供应商抖动时用户看到的是"已识别 N 处、暂无译文"，而不是"图内文字失败"。
    `translate=False` 时只做阶段一（门禁 V43 的"断 LLM 复跑"就走这条）。

    ⚠️ v1.33.0（第 32 轮）**数据保护**：`translate=False`（只识别）**不许覆盖已有译文**。
    现场事故：门禁 V43 的"断 LLM 复跑"按 `?translate=false&force=true` 打接口，该路径把
    `stage=translated` 的侧车整体重写成 `stage=recognized`、`target` 全空 —— 实测抹掉 3 篇
    点名文档的 118 条已有译文（`baseline --diff` 的 `with_zh 350 → 232` 就是它）。只识别的结果
    仍照常**返回**（调用方要的就是"OCR 有没有文本"），但**不落盘**。

    `persist=False`（P1-1 隔离）：**只算不落盘**——sidecar / 图卡 / 块缓存 / 渲染缓存都不写，
    返回结构不变。真库回归测试用它避免污染用户数据。

    P6-1（第四十八轮复审）**落盘与否只由显式参数决定**：预览调用要么显式传 `persist=False`
    （HTTP 预取路径见 `api/app.py::doc_figures`），要么是"没有 LLM 且不是强制重建"
    （`llm is None and not force`，即 HTTP 的 `translate=false` 首帧/预取）。
    **不再**从 `region.source == "ocr-only"` 反推 —— 那条判据要求"每个区都带 source"，
    而本地 OCR 无字的区（`texts=[]`）根本没有 source 字段 ⇒ 预览被当权威结果落盘，
    真库出现 `stage=recognized, texts>0` 的侧车，门禁 W67 判红。
    """
    # P6-1：两个**显式参数**（persist / llm+force）决定是否落盘，不看 region 内容。
    _persist = bool(persist) and not (llm is None and not force)
    if _persist:
        return _analyze_page(settings, llm, doc_id, page, target=target,
                             force=force, translate=translate, persist=True)
    with _writes.readonly():
        return _analyze_page(settings, llm, doc_id, page, target=target,
                             force=force, translate=translate, persist=False)


def _analyze_page(settings: Settings, llm, doc_id: str, page: int, *, target: str = "zh",
                  force: bool = False, translate: bool = True,
                  persist: bool = True) -> dict:
    """原 `analyze_page` 实现体（读/写开关由上面的 wrapper 统一处理）。

    `persist=False` 时：侧车/manifest 一律不写（`_persist()` 直接返回），且并发 worker 里
    的写原语（渲染缓存等）也按只读跑（见 `_parallel_map(readonly=...)`）。
    """
    page = int(page)          # 第四十五轮：页码范围强制 int（见 render.crop_png 的现场说明）
    sidecar = _sidecar_path(settings, doc_id, page, target)
    _keep_existing = (not translate) and sidecar.is_file()
    # v1.18.0（R17-①）：优先按**版面里真实绑定的图**取区域（idx 对齐，题注锚定的图也有热区）；
    # 版面里一张图都没有时才退回纯图区检测。
    pairs = _page_figure_rects(settings, doc_id, page)
    # v1.22.0（R21-①）：**不再静默兜底**。版面里没有 fig 却硬用 `detect_regions`，
    # 等于换了一套坐标系——前端拿它跟图卡的 fig rect 对齐必然错配（用户看到"未识别/热区落到别处"）。
    # 这里只在**页面确实没有图卡**时才兜底，并显式标记 `binding_missing`。
    binding_missing = False
    if pairs:
        regions = [r for _, r in pairs]
    else:
        _pb = None
        try:
            from labs_reading import layout as _lay_pb
            _pb = _lay_pb.page_blocks(settings, doc_id, page)
        except Exception:
            _pb = None
        _has_fig_blocks = any((b.get("fig") or None) for b in (_pb or {}).get("blocks") or [])
        binding_missing = bool(_has_fig_blocks)
        # v1.30.0（P2）：**给出"为什么没有图区"**。旧实现只有一句"版面绑定缺失"，
        # 用户无法区分"这页根本没图卡"和"有卡但没映射到图区"，只能反复点"重建这一页"。
        binding_why = ("no_cards" if not _has_fig_blocks else "cards_without_region")
        # v1.28.0（第六十九轮）：**没有图卡就是没有热区**，不再退回 `detect_regions`。
        # 现场：`2609.13585` p1（标题页）本轮已判"无图"并把卡撤掉，但侧车仍靠
        # `detect_regions` 造出一个 r0（那块摘要底色），前端于是在"没有任何图卡"的页上
        # 铺了一个热区 —— 两把尺子（卡 vs 老检测器）又一次对不上。
        # 规则：侧车的区域集合 **= 当前图卡集合**；没有卡 ⇒ 空。绑定缺失时由前端提示"暂无图区"。
        regions = []
        pairs = []
    # v1.13.0：缓存必须带**区域签名**。图区检测逻辑一变（例如新增矢量图聚类），
    # 老 sidecar 里的 region 就和版面里的 fig 对不上（实测 p4 的 IoU 只有 0.103、
    # 热区一个也铺不出来）。签名 = 归一化 rect 排序后的哈希，变了就重分析。
    # v1.15.0（R13-②）：签名里带上**吸附算法版本**。热区吸附逻辑改了（就近校验、
    # 短标签不许乱吸）之后，旧 sidecar 里的 box_page 仍是老坐标 → 用户还是看到"悬停 A 弹 B"。
    # v1.18.0（R17-①）：签名带上**图 idx**——题注锚定把图从 r0 挪到 r100 也要失效重算。
    # v1.21.0（R20-①）：签名再带上**版面里那份 fig 的 rect**。
    # 旧签名只有"图区 rect + 吸附版本"，于是存在这种状态：题注锚定/合并一改，版面 fig rect 变了，
    # 但 region rect 没变 → 签名不变 → 旧 sidecar 被当成"新鲜"继续用，可它的 `crop_rect`
    # 已经和当前 fig 对不上，前端 `IoU(crop, fig) < 0.95` 就**拒绝渲染**、只显示「图区已更新 · 点此重算」。
    # 实测逐字复现了用户 Piper p5 fig1 的现场（stale=true、kept=0、头上还写着"53 处"）。
    # **块版面也必须进签名**（与 `page_sidecar_sig` 同口径；两处签名必须一致，
    # 否则 `sidecar_fresh()` 说"新鲜"、这里说"过期"，用户看到的就是"点重算才生效"）。
    _blk = []
    try:
        from labs_reading import layout as _lay3
        _pb3 = _lay3.page_blocks(settings, doc_id, page)
        for _b in (_pb3.get("blocks") or []):
            _r = _b.get("rect") or {}
            _blk.append([str(_b.get("role") or ""),
                         round(float(_r.get("x0") or 0), 3), round(float(_r.get("y0") or 0), 3),
                         round(float(_r.get("x1") or 1), 3), round(float(_r.get("y1") or 1), 3),
                         (_b.get("text") or "")[:32]])
    except Exception:
        _blk = []
    sig_src = {"regions": [[int(i), {k: round(float(r.get(k) or 0), 3)
                                    for k in ("x0", "y0", "x1", "y1")}]
                           for i, r in pairs],
               "fig": [[int(i), {k: round(float(r.get(k) or 0), 3)
                                 for k in ("x0", "y0", "x1", "y1")}]
                       for i, r in pairs],
               "blocks": _blk,
               "snap": _SNAP_VERSION}
    sig = hashlib.sha1(json.dumps(sig_src, sort_keys=True).encode()).hexdigest()[:16]
    cached_side = None
    if sidecar.exists() and not force:
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
            # v1.21.0（R20-①）：除了签名，还要**逐区核对 crop_rect 与当前 fig rect**。
            # 签名只覆盖"图区 rect + fig rect + 吸附版本"，sidecar 里被人/脚本改坏的
            # `crop_rect` 不在签名里 → 旧实现会把它当"新鲜"，而前端发现
            # `IoU(crop_rect, fig) < 0.95` 就拒绝渲染（用户看到的"图区已更新·点此重算"）。
            # 这里把这类损坏也纳入自愈：不一致就当缓存失效、原地重建。
            _crop_ok = True
            try:
                _figs = {i: r for i, r in pairs}
                for _r in cached.get("regions") or []:
                    _idx = _geom.region_idx(_r.get("region_id"))   # P1-4：统一反解（非法 → None）
                    _fig = _figs.get(_idx) if _idx is not None else None
                    _cr = _r.get("crop_rect") or _r.get("rect")
                    if not _fig:
                        _crop_ok = False          # 指向不存在的图卡 ⇒ 旧侧车作废（见上）
                        break
                    if not _cr:
                        continue
                    _ix = max(0.0, min(float(_cr.get("x1") or 0), _fig["x1"])
                              - max(float(_cr.get("x0") or 0), _fig["x0"]))
                    _iy = max(0.0, min(float(_cr.get("y1") or 0), _fig["y1"])
                              - max(float(_cr.get("y0") or 0), _fig["y0"]))
                    _inter = _ix * _iy
                    _ua = ((float(_cr.get("x1") or 0) - float(_cr.get("x0") or 0))
                           * (float(_cr.get("y1") or 0) - float(_cr.get("y0") or 0))
                           + (_fig["x1"] - _fig["x0"]) * (_fig["y1"] - _fig["y0"]) - _inter)
                    if _ua > 0 and _inter / _ua < 0.95:
                        _crop_ok = False
                        break
                    # v1.29.0（P14 尾随）：**逐坐标 0.002 的一致要求**。原来的判据只有
                    # `IoU < 0.95`，太松：实测库里有 66 个区域的 `crop_rect` 与当前图卡矩形
                    # 差到 **0.06（中位）/ 0.44（最大）页**，IoU 却仍 ≥0.95 —— 热区按 crop_rect
                    # 铺，就会整体错位几十像素（"悬停 A 出 B"）。W60 门禁用的正是 0.002 这把尺子，
                    # 这里与它对齐：超了就当缓存失效、原地重建（OCR/翻译都走模型缓存，代价很小）。
                    if any(abs(float(_cr.get(_k) or 0) - float(_fig.get(_k) or 0)) > 0.002
                           for _k in ("x0", "y0", "x1", "y1")):
                        _crop_ok = False
                        break
            except Exception:
                _crop_ok = True
            if cached.get("regions_sig") == sig and _crop_ok:
                # v1.19.0（R18-②）：两段式下**"只识别"的侧车不能当成"已翻译"返回**——
                # 否则 translate=true 的第二个请求会直接命中缓存，译文永远补不上。
                _done = str(cached.get("stage") or "") == "translated" and not any(
                    int(r.get("untranslated") or 0) for r in cached.get("regions") or [])
                # 第四十八轮 P2-C：**本地 OCR 的识别结果不具权威性**。
                # `translate=false`（无 LLM）那一路只能退到本地 OCR（`_ocr_only_items`），
                # 实测比 VLM 少 6/56 条标签（ml.moe p7：50 vs 56）——它适合"先把热区铺出来"，
                # 不适合固化进侧车。所以：本次请求**有 LLM**（translate=true）时，这类 region
                # 一律不复用、重跑 VLM；"只识别"请求仍可命中它（前端首帧要的就是这个）。
                _provisional = any(str(_r.get("source") or "") == "ocr-only"
                                   for _r in cached.get("regions") or [])
                _upgrade = bool(_provisional and translate and llm is not None)
                if (_done and not _upgrade) or not translate:
                    # 命中缓存也要过一遍几何兜底：旧 sidecar 里可能存在越界框/图区外框
                    # （本轮修的两类），不清洗就会一直复用到前端。
                    # P2（v1.29.0）：`_sanitize_regions` 现在还会**就地**补 `kind`，而它改的是
                    # 同一批 dict 对象——再拿返回值和原值比较**永远相等**（第二次实战踩到：
                    # 接口响应里有 kind、磁盘上却没有，侧车回填等于没发生）。所以先拍快照再比。
                    _before = json.dumps(cached.get("regions") or [], sort_keys=True,
                                         ensure_ascii=False)
                    _regs = _sanitize_regions(cached.get("regions") or [])
                    if json.dumps(_regs, sort_keys=True, ensure_ascii=False) != _before:
                        cached["regions"] = _regs
                        # 第四十八轮 P1-6（扫描 C-09）：**只识别请求不落盘**。
                        # `translate=False` 时哪怕缓存需要几何清洗，也只改内存里的返回值，
                        # 磁盘上的已译侧车一字不动 —— 否则 V43 那类"断 LLM 复跑"仍会
                        # 以"清洗"为名改写用户译文文件（字节级不可复现、无审计）。
                        # 清洗结果仍会随本次响应返回，前端看到的是修好的数据。
                        # P6-1：预览（`persist=False` / 无 LLM 且未强制）一律不写盘。
                        if persist and not _keep_existing:
                            # v1.30.0（第 12 轮）：**写盘前先刷 manifest**。
                            # 旧顺序是"先写盘、后 build_manifest"，于是文件里留下的是**上一次请求**
                            # 算出来的 manifest 矩形；版面变过之后就成了"crop 新 / manifest 旧"，
                            # W60 判 desync（实测 42 处）。manifest 是派生值，写盘时必须与当前版面同源。
                            try:
                                refresh_manifest(settings, cached)
                            except Exception:
                                pass
                            try:
                                write_sidecar(sidecar, cached)
                            except Exception:
                                pass
                    # v1.22.0：缓存命中也要现算 manifest（它依赖**当前**版面 fig，不能缓存）
                    build_manifest(cached, pairs, binding_missing=binding_missing)
                    return cached
                # v1.21.0（R20-①）：crop 与当前 fig 不一致时**绝不能复用**缓存里的 regions。
                # 旧实现只在签名不符时重建，_crop_ok=False 时仍把 cached 当基线复用，
                # 于是「注入损坏的 crop_rect」永远自愈不了（V49b 实测红）。
                cached_side = cached if _crop_ok else None
        except Exception:
            pass
    _have_regions: set[str] = set()
    if cached_side is not None:
        # 侧车已有识别结果：跳过 OCR，直接进阶段二（省时间，也不受 OCR/供应商抖动影响）
        out = cached_side
        out["stage"] = "recognized"
        # ⚠️ 只复用**本次 pairs 里仍然存在**的 region，且下面不再重复分析它们。
        # 旧实现直接 `out["regions"].append(...)`，复用 + 重算各来一份 → 同一图区两份热区
        # （实测 p12 的 4 个 region 对应 2 个真实图区，其中一份坐标还是像素单位）。
        # **复用必须"同 id 且同几何"**（第四十四轮 A5c）。
        # 现场（`ml.efficiency/2609.30998 p13`）：图卡 idx 从 (1,2) 归一成 (0,1) 之后，
        # 旧侧车的 r1（原第 1 张卡）按 id 被复用给了**新 r1（第 2 张卡）**，
        # 于是该 region 的 `rect/crop_rect` 是另一张图的 ⇒ 前端 `IoU(crop, fig) < 0.95`，
        # 直接走"图区已更新 · 点此重算"，图内文字一条都不铺（`__figStatus` 为 `total:0`），
        # W65/W66 双红。现在：id 相同但几何对不上 ⇒ 丢掉缓存，重新分析这一区。
        _want = {f"r{int(i)}": r for i, r in pairs}
        _keep: list[dict] = []
        # 第四十八轮 P2-C：**本地 OCR 的识别结果不是权威结果**，不跨"有没有 LLM"复用。
        # `translate=false` 那一路没有 LLM，只能退到本地 OCR（`_ocr_only_items`）；实测标签条数
        # 比 VLM 少（ml.moe/2603.19289 p7：50 vs 56）。这种 region 只在"只识别"请求里复用
        # （前端首帧要的就是快），一旦本次请求带 LLM（translate=true）就丢掉、重跑 VLM ——
        # 「识别精度只升不降」，也让页面预取（translate=false）不会把 VLM 结果固化成本地 OCR。
        _drop_provisional = bool(translate and llm is not None)
        for _r in (out.get("regions") or []):
            _rid = str(_r.get("region_id"))
            _fig = _want.get(_rid)
            if not _fig:
                continue
            if _drop_provisional and str(_r.get("source") or "") == "ocr-only":
                continue
            _cr = _r.get("crop_rect") or _r.get("rect")
            try:
                if _cr and all(abs(float(_cr.get(_k) or 0) - float(_fig.get(_k) or 0)) <= 0.004
                               for _k in ("x0", "y0", "x1", "y1")):
                    _keep.append(_r)
            except Exception:
                continue
        out["regions"] = _keep
        _have_regions = {str(r.get("region_id")) for r in out["regions"]}
    else:
        out = {"doc_id": doc_id, "page": page, "target": target,
               "regions_sig": sig, "snap_version": _SNAP_VERSION, "regions": [],
               "stage": "recognized"}
    all_words = None

    def _mark_garbage() -> int:
        """给"OCR 字母汤 + 模型拒绝翻译"的条目打 `garbage` 标记（不删、不翻译，只是不再铺热区）。"""
        n = 0
        try:
            _voc = _kb_vocab()
            for _r in out.get("regions") or []:
                for _t in _r.get("texts") or []:
                    if _t.get("garbage"):
                        continue
                    # v1.52.0：未译出的短 OCR 碎片（如 "nts."）不是可译内容，标记为不可用，
                    # 不阻塞整页 stage=translated、也不铺热区（不伪造译文，仅标数据不可用）。
                    _src0 = str(_t.get("source") or "").strip()
                    _kind0 = str(_t.get("kind") or "")
                    _alnum0 = "".join(ch for ch in _src0 if ch.isalnum())
                    if (not str(_t.get("target") or "").strip() and _src0
                            and _kind0 not in ("prose", "figure_text", "formula")
                            and len(_alnum0) <= 4):
                        _t["garbage"] = True
                        _t["garbage_why"] = "short_ocr_fragment"
                        _t["kind"] = "garbage"
                        _t["target"] = _src0
                        _t["skip_reason"] = "untranslatable"
                        n += 1
                        continue
                    if is_garbage_item(_t, _voc):
                        _t["garbage"] = True
                        _t["garbage_why"] = "oov_untranslated"
                        _t["kind"] = "garbage"
                        n += 1
        except Exception:
            return n
        return n

    def _recount() -> None:
        """按**实际数据**重算 stats/stage（v1.37.0 续修）。

        为什么必须重算：`stats.translated/untranslated/stage` 是分阶段累加出来的，
        后续的"补译/复用同文译文/重复条目去重"会改变实际条数，于是出现过这种自相矛盾的侧车：
        **116 条全部有 target，但 stats 写着 translated=115 / untranslated=1、stage=recognized** ——
        门禁 W67（要求 stage=="translated"）因此判红，用户看到的却是"整页都有译文"。
        落盘前按真实数据重算一次，让"侧车说自己是什么"和"侧车里有什么"永远一致。
        """
        try:
            tot = fill = 0
            for _r in out.get("regions") or []:
                for _t in _r.get("texts") or []:
                    tot += 1
                    if str(_t.get("target") or "").strip():
                        fill += 1
            _g = 0
            for _r in out.get("regions") or []:
                for _t in _r.get("texts") or []:
                    if _t.get("garbage"):
                        _g += 1
            st = out.setdefault("stats", {})
            st["texts"] = tot
            st["translated"] = fill
            st["untranslated"] = tot - fill
            if _g:
                st["garbage"] = _g
            for _r in out.get("regions") or []:
                _rt = _r.get("texts") or []
                _rf = sum(1 for _t in _rt if str(_t.get("target") or "").strip())
                if _rt:
                    _r["untranslated"] = len(_rt) - _rf
                    _r["stage"] = ("translated" if _rf == len(_rt)
                                   else ("recognized" if _rf == 0 else "partial"))
            # v1.54.0：空页不再自称 translated —— 状态只从真实计数推
            # （regions=0 → no_regions；有 regions 无 texts → no_texts）。
            out["stage"] = sidecar_stage(len(out.get("regions") or []), tot, fill)
        except Exception:
            pass

    _abort_persist = False               # 见下方"拒绝写空侧车"：一旦置位，本轮不再落盘
    # P6-1（第四十八轮复审）：**"预览"不落盘只由显式参数决定**（见 `analyze_page` 的 wrapper），
    # 这里不再从 `region.source == "ocr-only"` 反推：
    #   现场（p6-review）：`analyze_page(llm=None, translate=False)` 遇到"本地 OCR 无字的区"
    #   （`texts=[]`、没有 source 字段）时，旧判据 `all(source == "ocr-only")` 为 False ⇒
    #   `_persist()` 照写，真库出现 `stage=recognized, texts=1, sources=['ocr-only', None]`
    #   的侧车 —— 门禁 W67（`texts>0 且 stage!="translated"`）判红。整页 `text_opt_in` 的
    #   `_non_pending=[]` 同样漏判。根因就是"拿识别结果的形状当写盘开关"。
    #   现在的口径：`persist` 由 wrapper 按 (persist, llm, force) 三个**入参**算好传进来，
    #   `_persist()` 只看它；来源判定只保留在"要不要复用旧结果"上（那是另一个问题）。
    def _persist() -> None:
        nonlocal _abort_persist
        # v1.52.0（Windows 包实测）：**已有译文不得被更差结果降级覆盖**。
        # 无 Key / 模型超时 / 版面签名变化时，重分析可能产出 partial/0 译文；旧实现即使有
        # 源文合并保护，也会把新结果的 errors/少译文写回，用户预置译文被冲掉。
        # 规则：非 force 时，旧侧车译文条数 > 新结果，或新结果带 translation_error 且旧译文更多
        # ⇒ 保留旧侧车不写（数据只增不减；强制重建才允许覆盖）。
        try:
            if sidecar.is_file() and not force:
                _old_p = json.loads(sidecar.read_text(encoding="utf-8")) or {}
                _old_tr = sum(1 for _rr in (_old_p.get("regions") or [])
                              for _tt in (_rr.get("texts") or [])
                              if str(_tt.get("target") or "").strip())
                _new_tr = sum(1 for _rr in (out.get("regions") or [])
                              for _tt in (_rr.get("texts") or [])
                              if str(_tt.get("target") or "").strip())
                _has_err = any(r.get("translation_error") for r in (out.get("regions") or []))
                if _old_tr and (_new_tr < _old_tr or (_has_err and _new_tr <= _old_tr)):
                    return
        except Exception:
            pass
        # v1.33.0：只识别（`translate=False`）时**不覆盖已有译文**（见函数开头 `_keep_existing`）
        # P6-1：预览请求（`persist=False`）一律不落盘（见 `analyze_page` 的 wrapper）。
        if not persist or _keep_existing or _abort_persist:
            return
        # v1.53.0：**没有图卡就不新建空侧车**（旧实现会给无图页写 0 texts 的空侧车）；
        # 但若磁盘上已有带 region 的侧车（卡被移除/版式变化），仍允许清空写回
        # （test_round45_figprotect::writes_empty_when_page_has_no_cards；v1.53.6 修正）。
        if not pairs and not (out.get("regions") or []):
            try:
                _old = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
            except Exception:
                _old = {}
            if not (_old.get("regions") or []):
                return
        try:                             # 先标垃圾（见 `looks_untranslatable_garbage`），再重算计数
            _mark_garbage()
        except Exception:
            pass
        _recount()                       # 落盘前按真实数据重算 stats/stage（见函数注释）
        try:                             # 同一 region_id 只留一份（见 `_dedupe_regions`）
            _dedupe_regions(out.get("regions") or [], dict(pairs))
        except Exception:
            pass
        try:
            out["regions"] = _sanitize_regions(out.get("regions") or [])
            # 第六十六轮：落盘前统一标"合并框"（框内有 >2% 页宽的词间洞）。
            # 只在识别阶段新算的页上做一次；已有标记的条目保持原样（幂等）。
            try:
                mark_merged_texts(settings, doc_id, page, out["regions"])
            except Exception:
                pass
            # v1.29.0（P3）：空白框（框里没字）也在这里标——判据是**墨迹**，与来源无关。
            try:
                mark_empty_boxes(settings, doc_id, page, out["regions"])
            except Exception:
                pass
            # v1.37.1（M2b）：**同一段文字被识别两次只留一条**（见 `_dedupe_texts`）。
            # 放在 `mark_merged_texts` 之后：先去重会让"框被收紧"这一步少算一次；
            # 而收紧会改变框，去重比 IoU 必须在**收紧后**的框上做才对。
            try:
                _dedupe_texts(out["regions"])
                _recount()                # 删了条目，stats 要跟着重算
            except Exception:
                pass
            # ===== 第四十四轮 A5l：**写盘前把旧译文按 source 并回来** =====
            # 事故（2026-11-25）：预算耗尽时跑 `figures refresh --force`，新结果是
            # `stage=recognized`（0 条译文），旧侧车里本来有译文 ⇒ 直接覆盖就**把译文冲掉了**
            # （实测 1,054 页 / 6,139 条 prose）。规则：新结果里没有译文、旧结果里有
            # ⇒ 按 `source` 原样搬回来（译文只增不减，除非用户显式要求重译）。
            try:
                if sidecar.is_file():
                    _oldb = json.loads(sidecar.read_text(encoding="utf-8")) or {}
                    _old_map = {}
                    for _rr in _oldb.get("regions") or []:
                        for _tt in _rr.get("texts") or []:
                            _k = (str(_tt.get("source") or "").strip(),
                                  str(_tt.get("kind") or ""))
                            if _k[0] and str(_tt.get("target") or "").strip():
                                _old_map.setdefault(_k, _tt.get("target"))
                    if _old_map:
                        _carried = 0
                        for _rr in out.get("regions") or []:
                            for _tt in _rr.get("texts") or []:
                                if str(_tt.get("target") or "").strip():
                                    continue
                                _k = (str(_tt.get("source") or "").strip(),
                                      str(_tt.get("kind") or ""))
                                _old_t = _old_map.get(_k)
                                if _old_t:
                                    _tt["target"] = _old_t
                                    _carried += 1
                        if _carried:
                            try:
                                _recount()
                            except Exception:
                                pass
            except Exception:
                pass
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            # ===== 第四十五轮：**识别失败不许把已有侧车覆盖成空** =====
            # 现场（2026-11-25）：刷新 W60 那 8 页时，有 3 页的 `_analyze_region` 在渲染阶段抛
            # `TypeError`（字符串页码，见 `render.crop_png` 的注释），它按设计返回 None（"这张图
            # 没内容"）⇒ 整页 regions 变 0 ⇒ 这里把**已经存在的**图内文字整体覆盖成
            # `regions: 0, texts: 0`（`ml.serving/…cloudmatrix384` p11/p17/p29 实测被抹），
            # 用户端表现是"图内文字全没了"，而且**没有任何报错**。
            # 规则：当前版面**确实有图卡**（pairs 非空）却一条也没识别出来 ⇒ 判为识别/渲染失败，
            # 保留旧侧车不动；版面本来就无图卡（撤卡、真无图页）时照旧写空 —— 那条路径是"正确清空"。
            if not (out.get("regions") or []) and pairs:
                _old = {}
                try:
                    if sidecar.is_file():
                        _old = json.loads(sidecar.read_text(encoding="utf-8")) or {}
                except Exception:
                    _old = {}
                _old_texts = sum(len(_r2.get("texts") or [])
                                 for _r2 in _old.get("regions") or [])
                if _old_texts:
                    print(f"[figures] **拒绝写空侧车** {doc_id} p{page}: 版面有 "
                          f"{len(pairs)} 个图区、识别结果 0 条 ⇒ 保留旧侧车（{_old_texts} 条文本）",
                          flush=True)
                    # 返回值与磁盘保持一致：把旧区域搬回 `out`（否则接口回 0 处、磁盘却还有，
                    # 前端拿到的是"这一页图内文字消失了"，与保留数据的意图相反）。
                    out["regions"] = _old.get("regions") or []
                    out["stage"] = _old.get("stage") or "recognized"
                    try:
                        _recount()
                    except Exception:
                        pass
                    # **本轮后续所有 `_persist()` 一并停手**：落盘还有两次（翻译后、manifest 后），
                    # 只挡第一次的话，旧区域会被配上**新的** `regions_sig` 写回去 ⇒ 侧车自称
                    # "新鲜"，而它的 crop_rect 其实是上一版版面的 ⇒ 前端 IoU 校验拒绝渲染、
                    # `sidecar_fresh()` 却再也不要求重算（问题被掩盖）。保持旧文件原样，
                    # 签名仍旧 ⇒ 下次仍会尝试重建，识别恢复了就自动修好。
                    _abort_persist = True
                    return
            # B3-06（R6）：侧车顶层写术语表指纹（与正文侧车同源；只增字段，不动几何）
            _fill_terms_fields(settings, doc_id, out)
            write_sidecar(sidecar, out)
        except Exception:
            pass

    # ---- 阶段一：识别（不翻译）----
    # 第四十五轮 E6 下半：**逐区并发**；第四十八轮 P2-C 起**默认开（3）**。
    # 用户报"部分图内文字加载几十秒"：一页 3–6 个图区，每区一次 OCR，串行就是几十秒。
    # 并发度见 `_fig_concurrency()`（默认 3；上限 4；`ZJNOTE_FIG_CONCURRENCY=0` 关回串行），
    # **结果按 region_id 排序**保证落盘顺序稳定（与线程完成顺序无关）。
    _conc = _fig_concurrency()

    def _one(idx_reg):
        idx, reg = idx_reg
        if f"r{int(idx)}" in _have_regions:
            return idx, None, False
        if reg.get("text_opt_in") and not force:
            return idx, {"region_id": f"r{int(idx)}", "rect": reg,
                         "reason": reg.get("reason") or "figure",
                         "texts": [], "pending": True}, True
        _w = all_words
        if _w is None:
            _w = _words_in_region(settings, doc_id, page,
                                  {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0})
        return idx, _analyze_region(settings, llm, doc_id, page, idx, reg, target=target,
                                    words=_w, translate=False), False

    # 第四十八轮 P2-C：**串行/并发只有"算的时机"不同，回填顺序必须逐字一致**。
    # 旧实现（串行分支）按 `pairs` 的**几何顺序**（`_page_figure_rects` 按 y0,x0 排）回填，
    # 于是同一页在"并发开/关"下 regions 顺序会变（扩展 A/B 实测：
    # `ml.moe/2605.19945 p4` 串行 r1,r2,r0 vs 并发 r0,r1,r2）—— 侧车顺序跟着漂，
    # 前端 manifest 与 diff 都受影响。现在两条路径都走 `_parallel_map`（结果顺序 = 入参顺序，
    # 不依赖线程完成顺序），**统一按 region_id 升序回填**。
    if len(pairs) > 1 and all_words is None:
        # 词层只读一次（旧串行分支就是这么做的）；并发时若让每个线程各算一遍，
        # 5 个图区会白付 ~5×`_words_in_region`（9p 上实测 300–800 ms/页）。
        all_words = _words_in_region(settings, doc_id, page,
                                     {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0})
    # P6-3：`persist=False` 时 worker 里也要"只读"（线程本地标志传不进线程池）。
    _results = _parallel_map(_one, pairs, _conc, readonly=not persist)
    _res: dict[int, dict] = {}
    _pending: dict[int, dict] = {}
    for idx, item, _is_pending in _results:
        if item:
            (_pending if _is_pending else _res)[int(idx)] = item
    for idx in sorted({int(i) for i, _ in pairs}):
        if idx in _pending:
            out["regions"].append(_pending[idx])
        elif idx in _res:
            out["regions"].append(_res[idx])
    total_texts = sum(len(r.get("texts") or []) for r in out["regions"])
    _skipped_zh0 = sum(1 for r in out["regions"] for t in (r.get("texts") or [])
                       if t.get("skip_reason") == "zh")
    out["stats"] = {"regions": len(out["regions"]), "texts": total_texts,
                    "translated": 0, "untranslated": total_texts,
                    # v1.47.0（B3-05）：图内中文（identity，0 调用）计数（只增字段）
                    "skipped_zh": _skipped_zh0}
    _persist()                       # ★ 识别结果先落盘：后面翻译失败也不丢

    # ---- 阶段二：翻译（best-effort）----
    if translate and llm is not None:
        # 第四十八轮 P2-C：**按区并发**。旧实现逐区串行（一页 4 个图区 = 4 次翻译调用排队），
        # 这是 74.9 s 那页的另一半成本。每个图区只写自己的 `item`（互不共享可变状态），
        # 并发安全；聚合按 `out["regions"]` 原顺序做，结果与串行逐字一致。
        # B3-07（D9-b）：图内首现解释**一次算全页**（跨区去重靠它；逐区各算会重复解释）。
        # 只读，不写盘；术语表为空/正文已解释/图内已解释 → `{}`（提示词逐字节不变）。
        _fx_plan: dict = {}
        try:
            from labs_reading import docterms as _dt_fx
            _fx_plan = _dt_fx.figure_explain_plan(settings, doc_id, page,
                                                  out.get("regions") or [], target=target)
        except Exception:                                        # noqa: BLE001
            _fx_plan = {}

        def _translate_one(item: dict) -> tuple[int, int]:
            """翻一个图区，就地写 target/stage/untranslated；返回 (filled, missing)。"""
            tx = item.get("texts") or []
            if not tx:
                return 0, 0
            if str(item.get("stage")) == "translated" and all(
                    str(t.get("target") or "").strip() for t in tx):
                return len(tx), 0
            idx = _geom.region_idx(item.get("region_id"))    # P1-4：统一反解（非法 → None）
            if idx is None:
                # 无可信 idx ⇒ 不拿 0 号去查模型缓存（那会把别的图的译文/缓存混进来）。
                item["translation_error"] = "region_id 非法，跳过本次补译"
                item["stage"] = "recognized"
                return 0, len(tx)
            _lang = _tr_lang()
            _fx = _fx_plan.get(int(idx)) if idx is not None else None
            tmap, _cached, t_err = _translate_texts(
                settings, llm, doc_id, page, idx, [str(t.get("source") or "") for t in tx],
                target=target, force=force,
                explain_note=str((_fx or {}).get("instr") or ""))
            if t_err:
                # v1.52.0：拆批部分成功时，**已拿到的译文必须保留**（旧实现直接丢弃整区）。
                _filled0 = 0
                for _i, t in enumerate(tx):
                    src = str(t.get("source") or "")
                    v = str(tmap.get(_i) or "").strip()
                    if v:
                        t["target"] = v
                        _filled0 += 1
                    if _lang.is_zh_label(src):
                        t["target"] = src
                        t["skip_reason"] = "zh"
                        _filled0 += 1
                item["translation_error"] = t_err
                item["stage"] = "partial" if _filled0 else "recognized"
                item["untranslated"] = max(0, len(tx) - _filled0)
                return _filled0, max(0, len(tx) - _filled0)
            filled = 0
            # v1.47.0（B3-05 / MC06-H5）：中文标签 identity（`target`=原文）+ `skip_reason="zh"`；
            # 它们算"已填"（图上看得到中文，无需翻译），不进 `untranslated`。
            _zh_n = 0
            for i, t in enumerate(tx):
                v = str(tmap.get(i) or "").strip()
                if v:
                    t["target"] = v
                    filled += 1
                if _lang.is_zh_label(str(t.get("source") or "")):
                    t["target"] = str(t.get("source") or "")
                    t["skip_reason"] = "zh"
                    _zh_n += 1
            if _zh_n:
                item["skipped_zh"] = _zh_n
            # B3-07：把"这条标签承担了图内首现解释"记进侧车（`explain` 字段与正文块同名同义）。
            # 它同时是**其它页/其它图去重的依据**（`docterms.figure_claimed_terms`）。
            for _ti, _items in ((_fx or {}).get("texts") or {}).items():
                if 0 <= int(_ti) < len(tx):
                    tx[int(_ti)]["explain"] = [
                        {"term": _t, "zh": _z, "note": _n} for (_t, _z, _n) in _items]
            item["stage"] = "translated" if filled == len(tx) else "partial"
            item["untranslated"] = len(tx) - filled
            return filled, len(tx) - filled

        n_tr = n_un = 0
        _tr_conc = min(_fig_concurrency() or 1, max(1, len(out["regions"])))
        for _filled, _missing in _parallel_map(_translate_one, out["regions"], _tr_conc,
                                               readonly=not persist):
            n_tr += _filled
            n_un += _missing
        # v1.28.0（第六十一轮）：**页内术语统一**。
        # 同一个 source 在同一页出现多次、译文却不一致，是"每次调用互不知情"的直接后果
        # （实测 `Inference-induced DoD` 在一页里出现两种译法）。这里按多数派统一，
        # 并把改动记进 `terms_unified`，便于审计（不静默改）。
        try:
            _votes: dict[str, dict[str, int]] = {}
            for _it in out["regions"]:
                for _t in _it.get("texts") or []:
                    _s = str(_t.get("source") or "").strip()
                    _g = str(_t.get("target") or "").strip()
                    if _s and _g:
                        _votes.setdefault(_s, {})
                        _votes[_s][_g] = _votes[_s].get(_g, 0) + 1
            _canon = {_s: max(_v.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
                      for _s, _v in _votes.items() if len(_v) > 1}
            _fixed = 0
            for _it in out["regions"]:
                for _t in _it.get("texts") or []:
                    _s = str(_t.get("source") or "").strip()
                    if _s in _canon and str(_t.get("target") or "").strip() != _canon[_s]:
                        _t["target_alt"] = _t.get("target")
                        _t["target"] = _canon[_s]
                        _fixed += 1
            if _fixed:
                out.setdefault("stats", {})["terms_unified"] = _fixed
        except Exception:
            pass
        out["stats"]["translated"] = n_tr
        out["stats"]["untranslated"] = n_un
        # v1.47.0（B3-05）：图内中文标签（identity，0 调用）——整页/逐区都统计（只增字段）
        out["stats"]["skipped_zh"] = sum(
            1 for r in out["regions"] for t in (r.get("texts") or [])
            if t.get("skip_reason") == "zh")
        # v1.54.0：有 regions 但 0 texts / 0 译时不得写 translated（此前 `n_un == 0` 把
        # 空页标成 translated，full_regen 因此把 34 页 texts=0 记成成功）。
        _tot_tx = sum(len(r.get("texts") or []) for r in out["regions"])
        _recount()               # 按真实数据重算 stats/region.stage
        out["stage"] = sidecar_stage(len(out["regions"]), _tot_tx, _tot_tx - n_un)
        _persist()

    build_manifest(out, pairs, binding_missing=binding_missing)
    # v1.30.0（P2）：**"为什么没有图区"要写进响应**。旧实现只有一句"版面绑定缺失"，
    # 用户分不清"这页没图卡"和"有卡但没映射到图区"，只能反复点"重建这一页"。
    out["binding_missing"] = bool(binding_missing)
    out["binding_why"] = binding_why if binding_missing else ""
    _persist()          # manifest 一起落盘，便于离线体检/排障
    # v1.30.0（P0c）：三方一致性取证（只在 ZJNOTE_FIG_TRACE=1 时写盘）
    try:
        _figs_by_idx = {int(i): r for i, r in pairs}
        for _r in out.get("regions") or []:
            _i = _geom.region_idx(_r.get("region_id"))    # P1-4：统一反解（取证用，非法 → None）
            _fig = (_figs_by_idx.get(_i) or {}) if _i is not None else {}
            _cr = _r.get("crop_rect") or {}
            _fig_trace({"_data_dir": str(settings.data_dir), "doc": doc_id, "page": page,
                        "idx": _i, "force": bool(force), "translate": bool(translate),
                        "fig": {k: round(float(_fig.get(k) or 0), 4)
                                for k in ("x0", "y0", "x1", "y1")},
                        "crop_rect": {k: round(float(_cr.get(k) or 0), 4)
                                      for k in ("x0", "y0", "x1", "y1")},
                        "crop_sha": _r.get("crop_sha"), "reason": _r.get("reason"),
                        "stage": out.get("stage"),
                        "binding_missing": bool(binding_missing)})
    except Exception:
        pass
    return out


def renderable(t: dict) -> bool:
    """这条图内文字会不会被画成热区（**与前端同一口径**，v1.22.0 / v1.28.0 补齐）。

    前端 `rail.js` 的三条过滤，后端必须逐条照做，否则又会出现"卡片说 N 处、实际画 M 个"：

    ① 必须带拉丁字母（纯数字/刻度只留在数据里）；
    ② `box_page` 合法；
    ③ **`snap != "unlocated"`**（没定位到的条目不画，宁可不指）——v1.28.0 补；
    ④ **框宽 ≤0.15 页宽**（`_tooWide`：一行文字被 OCR 并成一个跨栏大框时前端会跳过）——v1.28.0 补。

    实测（QIEO p9）：manifest 说每张卡 25/24/23 可渲染，DOM 只有 16/14/17 ——
    差额全在"过宽框"（12/12/7 个）与"未定位"（各 1 个）上。
    那些过宽框本身是**真缺陷**（OCR 把标签和正文并进一个框），已记为下一轮要修的点；
    但"计数口径"必须先把两边对齐，否则门禁永远在拿两个不同的尺子量。
    """
    src = str(t.get("source") or "")
    # v1.37.0 续修：OCR 字母汤（模型原样退回、且全 token 不在库内语料里）不铺热区。
    # 判定与理由见 `looks_untranslatable_garbage`：全库只命中 13 条，且这 13 条都没有译文。
    if t.get("garbage") or str(t.get("kind") or "") == "garbage":
        return False
    if not any(ch.isascii() and ch.isalpha() for ch in src):
        return False
    if str(t.get("snap") or "") == "unlocated":
        return False
    bp = t.get("box_page") or []
    if not (len(bp) == 4 and float(bp[2]) > float(bp[0]) and float(bp[3]) > float(bp[1])):
        return False
    # **不再按"宽度 >0.15 页"砍**（第六十六轮实测：3.8% 的图内文字宽于 0.15 页，
    # 其中大量是**合法的长标签**，例如 `Host-RPC Overlap: Latency vs Host Delay`（0.211 页）、
    # `Throughput Doubles and Does Not Plateau`（0.218 页）——它们是子图标题，砍掉就是丢内容）。
    # 真正该跳过的是"OCR 把几个标签/标签+正文并进一个框"，其特征不是"宽"，而是**框内有很大的词间洞**
    # （后端按词框算出并标 `merged`）。宽度只留 0.28 页宽这条安全网，与前端同阈值。
    if t.get("merged"):
        return False
    # v1.29.0（P3）：**框底下没字的不铺**（`mark_empty_boxes` 按墨迹判，实测 6/754）。
    if t.get("box_empty"):
        return False
    # v1.29.0（P3）：**删掉"宽 >0.28 页宽就不铺"这条**。
    # 依据（三篇问题样本 + 跨栏样本实测）：宽 >0.15 页的条目共 105 条，其中 **96 条不是并框**，
    # 高度 p90 = 0.0197 页（单行标签/子图标题），例如
    # `Thin Wrapper Layer (Data-Type Translation)` 宽 0.282、`Data Structures: PopulationCls, …` 宽 0.424。
    # 按宽度砍就是丢掉**已经译好**的内容——QIEO p4 r0 因此少画 5 条、p9 r1 少画 8 条。
    # 真正的"并框"由 `merged`（框内词间洞 >2% 页宽）精确命中：实测 9 条并框全中，无一漏网。
    # 保留唯一的安全网：**又宽又高**（宽 >0.28 且高 >4.5% 页高）= 整块框，铺热区会盖住一片。
    # ⚠️ 不能只按高度砍：旋转轴标题（`Normalized Exec. Time\n(log scale)` 宽 0.012、高 0.057）
    # 是"高而窄"的单条文字，砍了就是丢坐标轴标签——库里这样的条目有 33 条。
    try:
        w = float(bp[2]) - float(bp[0])
        h = float(bp[3]) - float(bp[1])
        if w > 0.28 and h > 0.045:
            return False
    except Exception:
        return False
    return True


MERGED_GAP_PAGE = 0.020      # 框内出现 >2% 页宽的词间洞 ⇒ 这是"并起来的框"，不是一个标签


def _tight_words_box(words: list[dict], source: str):
    """把"框内全部词"收窄成"**真正消费掉 `source` 字符**的那些词的包围盒。

    为什么需要：`_snap_to_words()` 的 `seg = words[best_i:best_j+1]` 是**连续切片**，夹在
    中间的噪声词（`••••`、`𝑡`、`*-%`）也被算进包围盒，于是 `box_page` 比实际文字宽出几倍
    （实测本轮 216 条里 140 条 >1.3 倍、96 条 >2 倍、最大 27 倍）。而 `snap_ratio` 仍是 1.0
    —— 噪声词的 `_norm_text` 是空串，不贡献字符、不破坏文本匹配。

    判据必须是**真前缀匹配** `want.startswith(piece, k)`，不能按长度贪心：
    踩过的坑是 `Skyscraper 1: <mask:15>.` 被按长度"对齐"成了 `reasoning.`+`<mask:4>`+`to`。

    返回 `None` = 对齐不完整 / 没有可用词 ⇒ **调用方必须退回旧行为（标 `merged` 隐藏）**，
    不许拿半截框去画（"悬停 A 弹出 B"是这个项目反复踩过的坑）。
    """
    want = _norm_text(source)
    if not want or not words:
        return None
    # 词层数组顺序不保证是阅读顺序；先按"行底 + 列位置"排稳，再顺序消费。
    ordered = sorted(words, key=lambda w: (round(float(w["y1"]), 3), float(w["x0"])))
    k = 0
    used = []
    for w in ordered:
        piece = _norm_text(str(w.get("t") or w.get("text") or ""))
        if not piece:
            continue
        if want.startswith(piece, k):
            used.append(w)
            k += len(piece)
            if k >= len(want):
                break
    if k < len(want) or not used:
        return None
    return (min(float(w["x0"]) for w in used), min(float(w["y0"]) for w in used),
            max(float(w["x1"]) for w in used), max(float(w["y1"]) for w in used))


def mark_merged_texts(settings: Settings, doc_id: str, page: int, regions: list[dict]) -> int:
    """给"框内有巨大词间洞"的条目打 `merged` 标记（返回标记条数）。

    为什么需要（第六十六轮）：前端 `_tooWide` 用"宽 >0.15 页"当"OCR 把几段并成一个框"的替身，
    可实测 3.8% 的图内文字宽于 0.15 页，大量是**合法的长标签**（子图标题一句话就有 0.21 页宽）。
    按宽度砍 = 误杀真内容；按"框内有没有大洞"判 = 精确命中"并框"。
    判据：取框内所有词（按 x 排序），相邻词间隙 >2% 页宽 ⇒ 该框至少并了两段。

    v1.37.1（M1）：**已吸附到词层的条目（`snap=="words"`）不参与判定** —— 见循环内注释。
    这带来一个必须一起做的**性能前置检查**：词层要 `pdfplumber.open + extract_words`
    （9p 盘实测 200–800 ms/页），而绝大多数页的条目都已经吸附到词层。所以先扫一遍
    "有没有需要判定的条目"，一条都没有就直接返回，**不读词层**。旧实现在这种页上
    白花一次 PDF 解析。
    """
    # v1.37.1（M1）：**已吸附到词层的条目（`snap=="words"`）不再"整条隐藏"，改为"先收紧框"**。
    #
    # 背景（三段实测，别只看结论）：
    #  ① 旧判据把框内**所有**词层词排序看洞，会圈进不属于这条文字的邻居，于是算出假洞：
    #     `Scheduler` 被旁边一个 `/` 判成并框（洞 0.0226 > 0.02）、`Calib. Corpus` 被同框里的
    #     公式符号 `••••`/`𝑡` 判成并框（洞 0.0208）。这类是**检测错**，处置（整条不画）就更错
    #     —— 译文还在库里，用户永远看不到。全库"merged 且有译文" 222 条，其中 162 条是这种。
    #  ② 但也不能简单地"解除就完事"：`_snap_to_words()` 的 `seg = words[best_i:best_j+1]` 是
    #     **连续切片**，夹在中间的噪声词（`••••`、`𝑡`、`*-%`）也被算进包围盒，而 `snap_ratio`
    #     仍是 1.0（噪声词不贡献字符、不破坏匹配）。实测本轮解除的 216 条里 **140 条框/文字宽
    #     比 >1.3、96 条 >2.0（最大 27 倍）**，例如 `Skyscraper 1: <mask:15>.` 0.539→0.134、
    #     `Warp-specialized GEMM` 0.652→0.123。直接放出来就是"宽幅横带压住相邻标签"。
    #  ③ 所以正确处置是**收紧**：用 `_tight_words()` 只取"真正消费掉 source 字符"的词（真前缀
    #     匹配，见该函数注释），把 `box_page` 换成它们的包围盒 —— 框贴合了，洞自然消失，冲突没了。
    #
    # 安全阀：**收紧算不出来就退回旧行为（标 merged 隐藏）**。宁可不画，也不乱指
    # （"悬停 A 弹出 B"是本项目历史上反复踩过的坑）。
    #
    # 性能：`todo` 现在是"所有有合法框的条目"（snap=words 的也要读词层来收紧）。这对**新识别
    # 的页**没有额外成本 —— 一页图区有几十条文字，几乎总有 `snap!=words` 的条目，原本就要解析；
    # 只有"全页条目都已吸附"这种页才会从"不解析"变成"解析一次"。代价是一页一次词层，收益是不再
    # 放出错位的热区。
    todo: list[dict] = []
    for r in regions or []:
        for t in r.get("texts") or []:
            if len(t.get("box_page") or []) != 4:
                continue
            todo.append(t)
    if not todo:
        return 0
    try:
        from labs_reading import pdfsrc as _src
        ws = _src.words(_pdf_of(settings, doc_id), page)
    except Exception:
        return 0
    if not ws:
        return 0
    n = 0
    for t in todo:
        bp = t.get("box_page") or []
        try:
            x0, y0, x1, y1 = (float(bp[0]), float(bp[1]), float(bp[2]), float(bp[3]))
        except Exception:
            continue
        _in = []
        for w in ws:
            cx = (w["x0"] + w["x1"]) / 2
            cy = (w["y0"] + w["y1"]) / 2
            if x0 - 0.002 <= cx <= x1 + 0.002 and y0 - 0.002 <= cy <= y1 + 0.002:
                _in.append(w)
        if len(_in) < 2:
            continue
        # ① 横排：按 x 排序看**词间洞**
        _ix = sorted((w["x0"], w["x1"]) for w in _in)
        _gx = [_ix[i + 1][0] - _ix[i][1] for i in range(len(_ix) - 1)]
        if _gx and max(_gx) > MERGED_GAP_PAGE:
            # v1.37.1（M1）：框内有洞时，**先试收紧**（只对已吸附到词层的条目）。
            # 收紧成功 ⇒ 洞是"连续切片把噪声词并进包围盒"造成的，框本来就该更窄；
            # 直接换成紧框、**不标 merged**（框贴合了，前端铺出来也不会压住邻居）。
            # 收紧失败 ⇒ 落到下面的旧行为（标 merged 隐藏），宁可少画也不乱指。
            if str(t.get("snap") or "") == "words":
                tb = _tight_words_box(_in, str(t.get("source") or ""))
                if tb:
                    t["box_page"] = [round(v, 4) for v in tb]
                    t["box_tightened"] = True
                    # **收紧后必须复算**：框缩小了、但真词之间本来就隔着大洞的，
                    # 说明这条文字本身分散（不是被噪声词撑大的），仍然要隐藏 ——
                    # 否则就是把"宽横带"换成"窄横带"，冲突照旧。
                    _tw = [w for w in _in
                           if tb[0] - 0.002 <= (w["x0"] + w["x1"]) / 2 <= tb[2] + 0.002]
                    if len(_tw) >= 2:
                        _tx = sorted((w["x0"], w["x1"]) for w in _tw)
                        _tg = [_tx[i + 1][0] - _tx[i][1] for i in range(len(_tx) - 1)]
                        if _tg and max(_tg) > MERGED_GAP_PAGE:
                            t["merged"] = True
                            t["merged_axis"] = "x"
                            n += 1
                            continue
                    continue
            t["merged"] = True
            t["merged_axis"] = "x"
            n += 1
            continue
        # ② **竖排**（v1.29.1）：转 90° 的标签（轴标题、竖排图例）过去**完全没被检查** ——
        # 上面的判据只按 x 看词间洞，竖排文字的洞在 y 方向上。
        # 现场（PipeDRAM p6，视觉专员指出"红框是细条且错位"）：OCR 把
        # `copying subarray` 与 `computing subarray` 两条竖排标签并成一个
        # **0.011 × 0.111 页**的细高框（高 11% 页、宽 1%），译文成了"复制子阵列计算子阵列"。
        # 判据：框明显"高而窄"（h > 1.6 w）时，按 y 排序看纵向词间洞。
        # 竖排框在**位图**里没有词层（PipeDRAM p6 就是），只能看文本形状：
        # `copying subarray` + `computing subarray` 被 OCR 拼成 `copying subarraycomputing
        # subarray` —— 同一个长单词（≥6 字符）出现两次、且框明显高而窄 ⇒ 两条竖排标签被并了。
        _src = str(t.get("source") or "")
        if (y1 - y0) > 1.6 * max(1e-6, (x1 - x0)):
            import re as _re
            _toks = [w.lower() for w in _re.findall(r"[A-Za-z]{6,}", _src)]
            # ⚠️ 只认"同一个长词出现两次"这一条。曾经加过"高而窄 + 词数≥2 + 文本长"
            # 的辅助条件，实测把 **139 条合法的竖排轴标题**（`Geometric Mean Speedup`、
            # `Normalized Step Latency`、`Elapsed Time per Iteration (ms)` …）全判成了合并框
            # —— 那正是 P3 轮拼命保下来的内容。判据只留"重复长词"，宁可少抓。
            if len(_toks) != len(set(_toks)):
                t["merged"] = True
                t["merged_axis"] = "y"
                n += 1
                continue
            _iy = sorted((w["y0"], w["y1"]) for w in _in)
            _gy = [_iy[i + 1][0] - _iy[i][1] for i in range(len(_iy) - 1)]
            if _gy and max(_gy) > MERGED_GAP_PAGE:
                t["merged"] = True
                t["merged_axis"] = "y"
                n += 1
    return n


def _pdf_of(settings: Settings, doc_id: str) -> str:
    """取该文档的 PDF 路径（`figures` 层自用的小工具，避免到处 import figtruth）。"""
    try:
        from labs_reading import figtruth as _ft
        return _ft._page_pdf(settings, doc_id) or ""
    except Exception:
        return ""


EMPTY_BOX_INK = 0.005        # 框内墨迹 <0.5% ⇒ 这是个**空白热区框**（框里没字）


def mark_empty_boxes(settings: Settings, doc_id: str, page: int, regions: list[dict],
                     dpi: int = 150) -> int:
    """给"框底下根本没有字"的条目打 `box_empty`（返回标记条数）。

    为什么需要（第二十八轮 P3 视觉复核对上了）：视觉专员说 QIEO p9 每张小图左下有个
    "空白红小框，框内无可见文字"。当时 sidecar 里那三条（`y [m]`，`snap=vlm`）的
    `renderable` 全是 True —— 于是写了 `scripts/fig_box_quality.py` 去量，实测
    **754 个热区框里有 6 个框内墨迹 = 0.0**（`y [m]`×3、`DCC0`、`intersubarray`、`56.6s`），
    全部来自 `snap=vlm`（视觉模型给的框，没跟词层对过）。

    空白框的害处：用户在一个空位置悬停会弹出译文，指向感全无（"悬停 A 出 B"的轻症版）。
    判据用**墨迹**而不是来源：只要框底下真的没字，不管它是 vlm 还是 ocr，都不该铺。
    """
    if not regions:
        return 0
    try:
        import io
        import numpy as np
        from PIL import Image
        from labs_reading import render as _render
    except Exception:
        return 0
    n = 0
    for r in regions:
        rect = r.get("crop_rect") or r.get("rect")
        if not rect:
            continue
        try:
            png = _render.crop_png(settings, doc_id, page, rect, dpi=dpi)
            im = Image.open(io.BytesIO(png)).convert("L")
        except Exception:
            continue
        arr = np.asarray(im)
        H, W = arr.shape
        ink = arr < 200
        cr = rect
        cw = max(1e-6, float(cr["x1"]) - float(cr["x0"]))
        ch = max(1e-6, float(cr["y1"]) - float(cr["y0"]))
        for t in r.get("texts") or []:
            bp = t.get("box_page") or []
            if len(bp) != 4:
                continue
            try:
                x0 = int((float(bp[0]) - float(cr["x0"])) / cw * W)
                x1 = int((float(bp[2]) - float(cr["x0"])) / cw * W)
                y0 = int((float(bp[1]) - float(cr["y0"])) / ch * H)
                y1 = int((float(bp[3]) - float(cr["y0"])) / ch * H)
            except Exception:
                continue
            x0, x1 = max(0, x0), min(W, x1)
            y0, y1 = max(0, y0), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            # v1.29.1：**太小的框不做"空白"判断**。实测 `2609.30998` p4 的 `DCC0`
            # 框只有 0.012×0.005 页（150 dpi 下约 20×8 px、160 像素见方），
            # 0.5% 的墨迹阈值只相当于 **0.8 个像素** —— 抗锯齿抖动就能把它判成"框里没字"，
            # 于是这个真标签（同页 `DCC2`/`DCC3` 都在）被静默撤掉。全库 70 条 `box_empty`
            # 里有 32 条是这种小框，判不准就不判（宁可留一个可能空的框，也不撤真标签）。
            # v1.29.1（第 3 轮回滚）：**小框照判**。本轮一度以为 `DCC0` 是"误杀"，
            # 于是在这里放过 <12 px 的框；视觉复验证实那批小框**本来就指向空白**
            # （p4 上 8–12 个"空框观感"就是它们），说明"判空"是对的、错的是那些框的坐标。
            # 真正的"悬浮块不足"另有原因（≤2 字符的结构化标签被碎片过滤删掉，见 `_keep_frag`），
            # 已单独修好。这里恢复按墨迹判空，避免把空白框重新铺出来。
            if (x1 - x0) < 3 or (y1 - y0) < 3:      # 只有小到无法取样（<3px）才跳过
                continue
            sub = ink[y0:y1, x0:x1]
            ratio = float(sub.mean()) if sub.size else 0.0
            if ratio < EMPTY_BOX_INK:
                t["box_empty"] = True
                t["box_ink"] = round(ratio, 4)
                n += 1
            else:
                t.pop("box_empty", None)
    return n


def refresh_manifest_only(settings: Settings, doc_id: str, page: int, data: dict) -> bool:
    """只重算 **manifest 与计数**（不重跑 OCR/翻译），返回是否写盘。

    为什么需要（第六十五轮）：`renderable()` 的口径变了（补上前端的 `unlocated` / `过宽框`
    两条过滤）之后，已存 sidecar 里的 `texts_renderable` 就与"用户真正看到的数量"不一致 ——
    而重算整页 sidecar 要重跑 OCR（贵且会抖动）。manifest 本来就是**当前版面现算**的，
    所以这里只做"manifest + 计数"的轻量刷新：不联网、不改译文、不改热区框。
    """
    try:
        sig, pairs = page_sidecar_sig(settings, doc_id, page)
    except Exception:
        return False
    if not pairs:
        return False
    # ⚠️ `build_manifest(out, ...)` 会**原地写** `out["manifest"]/out["stats"]`，
    # 所以必须在调用**之前**把旧值快照下来，否则"有没有变化"永远比出"没变"（本轮实测踩到）。
    _old_man = list(data.get("manifest") or [])
    _old_stats = dict(data.get("stats") or {})
    try:
        man = build_manifest(data, pairs, binding_missing=bool(data.get("binding_missing")))
    except Exception:
        return False
    changed = (man != _old_man)
    try:
        st = data.setdefault("stats", {})
        tot = sum(len(r.get("texts") or []) for r in data.get("regions") or [])
        rend = sum(1 for r in data.get("regions") or []
                   for t in (r.get("texts") or []) if renderable(t))
        if int(st.get("texts") or -1) != tot or int(st.get("renderable") or -1) != rend:
            st["texts"] = tot
            st["renderable"] = rend
            changed = True
    except Exception:
        return False
    if changed:
        try:
            # P1-6（C-09）：只读区间一律不落盘（manifest 刷新同样属于"写用户侧车"）
            if _writes.readonly_active():
                return False
            side = _sidecar_path(settings, doc_id, page, str(data.get("target") or "zh"))
            # P1-11a/G-NOSILENT A-06：这里原来裸 `write_text`，与同文件其它侧车写（tmp+os.replace）
            # 不同源 —— 断电/并发会留半截 JSON（F-12 同族）。改为统一原子写，字节与旧实现一致
            # （indent=1、无末尾换行）。
            F.atomic_write_json(side, data, indent=1, newline=False)
        except Exception:
            return False
    return changed


def build_manifest(out: dict, pairs: list[tuple[int, dict]], *, binding_missing: bool) -> list[dict]:
    """**图卡 ↔ 图区**的显式映射（v1.22.0，R21-①）。

    为什么必须有：旧实现让前端用 `argmax IoU(region.rect, fig)` 猜"这张卡该用哪个图区"，
    三套区域真相（版面 fig rect / sidecar rect / 前端猜测）任何一处变化都会错配，
    症状在"未识别 / 点此重算 / 热区落到别的图上"之间随机漂移（用户反复撞到）。
    这里由服务端直接给出每个 `fig_idx` 对应的 `region_id`，前端**只查表、不猜**。
    """
    by_idx = {}
    for r in out.get("regions") or []:
        # P1-4：反解走单一实现；非法 region_id 直接跳过（旧实现静默落成 0 号，会与真 0 号互抢）
        _k = _geom.region_idx(r.get("region_id"))
        if _k is None:
            continue
        by_idx[_k] = r
    man: list[dict] = []
    for idx, rect in pairs:
        r = by_idx.get(int(idx))
        ent = {"fig_idx": int(idx), "region_id": (r or {}).get("region_id"),
               "rect": {k: round(float(rect.get(k) or 0), 4)
                        for k in ("x0", "y0", "x1", "y1")},
               "binding_missing": bool(binding_missing)}
        if r:
            ts = r.get("texts") or []
            ent.update({"texts_total": len(ts),
                        "texts_renderable": sum(1 for t in ts if renderable(t)),
                        "reason": r.get("reason") or "",
                        "error": r.get("error") or (r.get("snap_stats") or {}).get("error") or "",
                        "translation_error": r.get("translation_error") or ""})
            # P2（v1.29.0）：**口径拆分**。`已译` 只数有汉字的条目；`保留原文` 数那些
            # 本来就不该翻的类型；`待补译` 只数"散文句却没有中文的" —— 三者相加 = texts_total 中
            # 带拉丁字母的部分。前端状态行直接读这三个数，不再自己猜（`rail.js` 的 `nZh`）。
            ent.update({
                "texts_with_zh": sum(1 for t in ts if has_cjk(t.get("target"))),
                "texts_translatable": sum(1 for t in ts if t.get("kind") == "prose"),
                # 三段**互斥且完备**：已译（有中文）+ 无需翻译（非散文且没中文）+ 待补译（散文没中文）
                # = 带拉丁字母的条目总数。前端的四段式状态行就按这三个 number 拼，不再自己算。
                "texts_kept_as_is": sum(1 for t in ts
                                        if t.get("kind") not in (None, "prose")
                                        and not has_cjk(t.get("target"))),
                "texts_missing_zh": sum(1 for t in ts
                                        if t.get("kind") == "prose"
                                        and not has_cjk(t.get("target"))),
                # v1.35.0（第 34 轮·P2/M6）：**只做记账**的两个口径。用户拿 AgentSSL p9 fig5
                # 举例"11 个英文里 9 个是术语型缩写"，但旧 manifest 里它们是 `symbol` →
                # `texts_translatable: 0`，从数字上完全看不出"有 9 个缩写没本地化"。
                # 这两个数**不参与**渲染/可译判定（那两条链路保持原样，避免引入预期外变化）。
                "texts_acronym": sum(1 for t in ts if t.get("ext_kind") == "acronym"),
                "texts_axis_title": sum(1 for t in ts if t.get("ext_kind") == "axis_title"),
            })
        else:
            ent.update({"texts_total": 0, "texts_renderable": 0, "reason": "no_region",
                        "error": "", "translation_error": ""})
        man.append(ent)
    out["manifest"] = man
    out["binding_missing"] = bool(binding_missing)
    out["stats"] = {**(out.get("stats") or {}),
                    "renderable": sum(e.get("texts_renderable") or 0 for e in man)}
    return man


# ===========================================================================
# v1.54.0（LAY-05 · P1）：图内侧车完整性与状态语义（纯函数；不伪造数据）
# ===========================================================================
# 病灶：`full_regen_figures` 只看"进程没抛异常"就记 `ok=True`（2,108/2,108），
# 实际 32 页 `regions=0`（无侧车）、2 页有 regions 但 texts=0、5 个 empty target 被静默；
# 空页因 `stage = "translated" if n_un == 0` 被标成 translated。
# 这里提供**单一事实口径**：状态只从侧车真实数据推，不按脚本输出/指标反推。
def sidecar_stage(regions: int, texts: int, filled: int) -> str:
    """按真实计数给出侧车阶段：no_regions / no_texts / translated / partial / recognized。"""
    try:
        r, t, f = int(regions), int(texts), int(filled)
    except Exception:
        r = t = f = 0
    if r <= 0:
        return "no_regions"
    if t <= 0:
        return "no_texts"
    if f >= t:
        return "translated"
    if f <= 0:
        return "recognized"
    return "partial"


def figure_page_status(data, *, target: str = "zh") -> dict:
    """把一份图内文字侧车（或 analyze_page 返回值）分类为可对账的状态。

    返回 `{status, regions, texts, targets, empty_targets, stage, ok, partial, error}`：
      · `missing`     ：没有侧车 / 不是 dict；
      · `no_regions`  ：有侧车但 regions=0（无图区，不应当算成功）；
      · `no_texts`    ：有图区但 0 条图内文字；
      · `partial`     ：有文字但存在空 target / 未译 / stage!=translated；
      · `translated`  ：有文字、全部有 target 且 stage=translated；
      · `failed`      ：侧车/区域带 error。
    `ok` 仅在 `translated` 时为 True（`no_regions`/`partial` 不算成功）。
    """
    out = {"status": "missing", "regions": 0, "texts": 0, "targets": 0,
           "empty_targets": 0, "stage": "", "ok": False, "partial": False, "error": ""}
    if not isinstance(data, dict) or not data:
        return out
    regs = [r for r in (data.get("regions") or []) if isinstance(r, dict)]
    out["regions"] = len(regs)
    out["stage"] = str(data.get("stage") or "")
    texts = [t for r in regs for t in (r.get("texts") or []) if isinstance(t, dict)]
    out["texts"] = len(texts)
    filled = sum(1 for t in texts if str(t.get("target") or "").strip())
    out["targets"] = filled
    out["empty_targets"] = len(texts) - filled
    errs = [str(data.get("error") or "")]
    errs += [str(r.get("error") or "") for r in regs if r.get("error")]
    errs += [str(r.get("translation_error") or "") for r in regs if r.get("translation_error")]
    out["error"] = "; ".join(e for e in errs if e)
    if out["regions"] <= 0:
        out["status"] = "no_regions"
    elif out["texts"] <= 0:
        out["status"] = "no_texts"
    elif out["error"]:
        out["status"] = "failed"
    elif filled >= len(texts) and out["stage"] == "translated":
        out["status"] = "translated"
    else:
        out["status"] = "partial"
    out["ok"] = out["status"] == "translated"
    out["partial"] = out["status"] in ("partial", "no_texts", "failed")
    return out


def list_sidecar_pages(settings: Settings, *, target: str = "zh") -> list[tuple[str, int]]:
    """枚举磁盘上已有侧车的 (doc_id, page)（按路径排序；纯读）。"""
    base = Path(settings.data_dir) / "figures"
    out: list[tuple[str, int]] = []
    if not base.is_dir():
        return out
    suffix = f".{target}.json"
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        doc = d.name.replace("__", "/")
        for f in d.glob(f"p*{suffix}"):
            stem = f.name[len("p"):-len(suffix)]
            try:
                out.append((doc, int(stem)))
            except Exception:
                continue
    return sorted(set(out))


def reconcile_figure_sidecars(settings: Settings, target_pages, *, target: str = "zh",
                              no_regions_pages=None) -> dict:
    """**目标页 vs 有效侧车**完整性对账（v1.54.0 LAY-05，纯读、不写任何文件）。

    `target_pages`：`[(doc_id, page), ...]` 目标页清单；`no_regions_pages`：运行日志里
    已显式记为 `no_regions` 的页（这些页允许没有侧车，仍计入 no_regions 而非 missing）。
    返回计数 + 缺口清单；`unexplained` = missing + no_regions 中未被显式登记的页数。
    """
    targets = [(str(d), int(p)) for d, p in (target_pages or [])]
    expected_nr = {(str(d), int(p)) for d, p in (no_regions_pages or [])}
    res: dict = {
        "targets": len(targets), "sidecar_present": 0, "valid": 0,
        "translated": 0, "partial": 0, "no_regions": 0, "missing": 0,
        "empty_targets": 0, "unexplained": 0,
        "partial_pages": [], "no_regions_pages": [], "missing_pages": [],
        "empty_target_pages": [], "error_pages": [],
    }
    seen_nr: set = set()
    for doc, page in targets:
        path = _sidecar_path(settings, doc, page, target)
        data = None
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                data = None
        st = figure_page_status(data)
        if st["status"] == "missing":
            if (doc, page) in expected_nr:
                res["no_regions"] += 1
                res["no_regions_pages"].append(f"{doc}#p{page}")
                seen_nr.add((doc, page))
            else:
                res["missing"] += 1
                res["missing_pages"].append(f"{doc}#p{page}")
            continue
        res["sidecar_present"] += 1
        res["empty_targets"] += st["empty_targets"]
        if st["empty_targets"]:
            res["empty_target_pages"].append(
                {"page": f"{doc}#p{page}", "texts": st["texts"],
                 "targets": st["targets"], "empty_targets": st["empty_targets"]})
        if st["status"] == "translated":
            res["translated"] += 1
            res["valid"] += 1
        elif st["status"] in ("partial", "failed"):
            res["partial"] += 1
            res["valid"] += 1
            res["partial_pages"].append(f"{doc}#p{page}")
            if st["error"]:
                res["error_pages"].append(f"{doc}#p{page}")
        elif st["status"] == "no_regions":
            res["no_regions"] += 1
            res["no_regions_pages"].append(f"{doc}#p{page}")
            seen_nr.add((doc, page))
        elif st["status"] == "no_texts":
            res["partial"] += 1
            res["valid"] += 1
            res["partial_pages"].append(f"{doc}#p{page}")
        else:
            res["missing"] += 1
            res["missing_pages"].append(f"{doc}#p{page}")
    # 未解释缺口 = 无侧车且未登记 no_regions 的目标页 + 登记 no_regions 却实际有有效侧车的页
    res["unexplained"] = len(res["missing_pages"]) + len(expected_nr - seen_nr)
    return res


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def has_cjk(text) -> bool:
    """译文里有没有汉字。前端 `nZh` 用的就是这个判据（`rail.js` 的 `/[\u4e00-\u9fff]/`）。"""
    return bool(_CJK_RE.search(str(text or "")))


# ---------------------------------------------------------------- 图内文字的类型（P2，v1.29.0）
# **为什么要分类**：用户看到的 `图内文字 42 处 · 已译 11` 里，那 31 条"没译"的绝大多数
# **本来就不该翻**（`mat 0/1/2`、`SIMDRAM`、`y [m]`、`import numpy as np`）。
# 把"无需翻译"和"该翻未翻"混成一个数字，用户读到的就是"译文丢了 31 条"。
# 第二十八轮实测：3 篇 980 条里，真正"散文句该翻未翻"= 0 条。
# 分类**只影响显示与统计口径**：不改识别、不改翻译请求（翻译仍按原逻辑发全量）。
_KIND_MATH_RE = re.compile(r"\$[^$]{1,}\$|\\[A-Za-z]{2,}|[_^]\{")
_KIND_CODE_RES = (
    re.compile(r'["\'][A-Za-z_]\w*["\']\s*[:,]'),                 # 配置键 "numPopulation": 100 / , 100
    re.compile(r"\b\w+\.\w+\s*\("),                               # a.b(...)
    re.compile(r"\b\w+\([^)]*[,=_][^)]*\)"),                      # f(a, b) / f(x=1)
    re.compile(r"\b(?:import|def|return|struct|lambda|elif|print|export)\s+"),
    re.compile(r"^\s*\[[^\]]*,[^\]]*\]\s*$"),                     # [result, Fitness]
    re.compile(r"\b\w+_\d"),                                      # mat_3 / num_1
    re.compile(r"[;{}]"),                                         # 分号 / 花括号
    re.compile(r"@\w+"),                                          # 装饰器 / 句柄
    re.compile(r"\w+!?\("),                                       # 紧贴的调用 rastrigin(...) / func!()
    re.compile(r"(?:→|->).*(?:C\+\+|::|\bClass\b|_handle|callback)"),   # 类型映射
    # 伪代码箭头（`Sa ← Icurrent_slack - ...`）：算法伪代码里的赋值，不该翻。
    re.compile(r"←"),
    # SQL 片段（`FROM sequenced_signals`、`GROUP BY base_addr`）：图谱/表结构截图里常见。
    re.compile(r"^\s*(?:SELECT|FROM|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING|JOIN|CREATE|"
               r"INSERT|UPDATE|DELETE|AS)\b", re.I),
    # 单独一个标识符 + 逗号（`barrier_seq,`）：列名列表被 OCR 切成一条一条。
    re.compile(r"^\s*[A-Za-z_]\w*\s*,\s*$"),
    # 赋值/映射（`:key => v`、`fitness[i] = -acc`、`config = struct(`）。只在"等号右边像值"时才判，
    # 免得把 `Accuracy = 95%` 之外的真散文也吞进来——它本来就是该保留原样的标签。
    re.compile(r"(?:=>|:=|(?:\w|[\]\)])\s*=\s*[-+\w\"'{([\[])\s*"),
    # 行首 `#` 是注释（`# "cpu" / "openmp" / "gpu"`），不是句子。
    re.compile(r"^\s*#"),
)
# 产品/接口名的后缀：`Python API`、`Julia API`、`MATLAB API` 这类**应当保留原名**。
# 后缀必须**独立成词**（要有空白），否则 `SIMDRAM` 会因为它以 `RAM` 结尾被误判成产品名。
_KIND_TECH_SUFFIX_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9]*\s+(?:API|SDK|CLI|GUI|GPU|CPU|RAM|RPC|FPGA|DLL|ABI)\b")


def _is_proper_token(w: str) -> bool:
    """专名形态：全大写 / 含数字 / 驼峰（`PipeDRAM`、`PopulationCls`）/ 多首字母混写（`BOPHy`）。

    最后一种是第二十八轮审计逼出来的：`BOPHy (QIE0)`、`Optim\\nNelderMead`、`Optim\\nPSO`
    都被当成"散文待补译"，可它们是**算法/库名**，本来就不该翻。
    """
    if w.isupper() or any(c.isdigit() for c in w):
        return True
    if re.match(r"^[A-Z][a-z]+[A-Z]", w):
        return True
    ups = sum(1 for c in w if c.isupper())
    return ups >= 2 and any(c.islower() for c in w)


def classify_text_kind(source: str) -> str:
    """给一条图内文字定性：`prose` / `term` / `symbol` / `code` / `math`。

    - `prose`   = 真正的散文/短语，**应当翻译**（唯一计入"该翻未翻"的类型）
    - `term`    = 专名/型号（`SIMDRAM`、`MEX gateway` 这类即便有中文也常保留原名）
    - `symbol`  = 刻度、单位、编号、短缩写（`4`、`y [m]`、`128 b`、`mat 0`、`addr, data`）
    - `code`    = 代码行、配置项、类型映射（`import numpy as np`、`"k": 1,`、`X → Y`）
    - `math`    = LaTeX/公式（`$f(\\mathbf{z})=\\|X(...`）

    判据是**纯本地正则 + 词形**，可复算、零模型调用；每个分支都有单元测试
    （`tests/test_round28_kinds.py` 里全是本库里真实出现过的条目，不是编的例子）。
    """
    s = str(source or "").strip()
    if not s:
        return "symbol"
    if _KIND_MATH_RE.search(s):
        return "math"
    if _KIND_TECH_SUFFIX_RE.search(s):
        return "term"                         # `Python API` / `Julia API`：保留原名
    for pat in _KIND_CODE_RES:
        if pat.search(s):
            return "code"
    # 词形里**允许数字与连字符**：`deepseek-r1-temp-0.0`、`qwen3-30b-a3b-thinking-2507-temp-1.0`
    # 这类模型名/型号必须整条当一个 token，否则会被拆成 `deepseek-r` + `temp-` 两个"散文词"。
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-'_.]*", s)
    longer = [w for w in words if len(w) >= 3]
    if len(longer) < 2:
        return "symbol"                       # 单词/数字/单位：`B63`、`mat 0`、`y [m]`
    if all(len(w) <= 4 for w in longer):
        return "symbol"                       # 短词清单：`addr, data`、`2mm, 3mm, gmm, gs, cov`
    # 专名**过半**即判 term（原来的"全部都是专名"太严：`Optim\\nPSO` 里 `Optim` 不是专名，
    # 整条就被算成"该翻未翻"，实测正是这类把口径搞脏）。
    if sum(1 for w in longer if _is_proper_token(w)) * 2 >= len(longer):
        return "term"
    return "prose"


_EXT_ACR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\-]{1,11}$")
_EXT_AXIS_RE = re.compile(
    r"number\s+of|\bepochs?\b|\bsteps?\b|\biterations?\b|batch\s*size|"
    r"sequence\s*length|throughput|latency|accuracy|speedup|\btime\b|\bratio\b|"
    r"\btokens?\b|\bexamples?\b", re.I)


def ext_kind(text: str) -> str:
    """**只记账**的细分类型（v1.35.0·P2/M6）：`acronym` / `axis_title` / "" 。

    与 `classify_text_kind()` 的分工：那个决定"该不该翻"（prose/term/symbol/code/math），
    这个只用于 manifest 统计，**不改任何渲染或可译判定**。用户抱怨"9 个缩写一个没译出来"
    时，旧的 `symbol` 口径让数字上完全看不出来——于是先把它们数出来。
    """
    s = str(text or "").strip()
    if not s:
        return ""
    if " " not in s and _EXT_ACR_RE.match(s) and sum(ch.isupper() for ch in s) >= 2:
        return "acronym"
    if len(s.split()) >= 2 and _EXT_AXIS_RE.search(s):
        return "axis_title"
    return ""


def annotate_text_kinds(texts: list[dict]) -> dict[str, int]:
    """就地给每条打 `kind`，返回 {kind: 条数}。幂等：重复调用结果不变。"""
    counts: dict[str, int] = {}
    for t in texts or []:
        try:
            _ek = ext_kind(t.get("source") or "")
            if _ek:
                t["ext_kind"] = _ek
        except Exception:
            pass
        k = classify_text_kind(t.get("source"))
        t["kind"] = k
        counts[k] = counts.get(k, 0) + 1
    return counts


def _sanitize_regions(regions: list[dict]) -> list[dict]:
    """兜底：丢掉坐标越界/结构不全的文字条目（v1.19.0 第 9 轮）。

    为什么要兜底：`box_page` 必须是**页面归一化 0~1**。任何一种识别路径写错单位
    （像素/裁图归一化/页归一化混用），前端换算后就是一个远超图卡范围的框——用户看到
    "一个巨框盖住所有小字"，而且这种 sidecar 会被签名缓存长期复用。宁可少一条热区。
    """
    out = []
    for r in regions or []:
        keep = []
        for t in r.get("texts") or []:
            bp = t.get("box_page") or []
            if len(bp) != 4:
                continue
            try:
                vals = [float(v) for v in bp]
            except Exception:
                continue
            if any(v < -0.02 or v > 1.02 for v in vals):
                continue
            if vals[2] - vals[0] <= 0 or vals[3] - vals[1] <= 0:
                continue
            # v1.28.0（第六十二轮）：**给不可靠的 OCR 文本打标**（不删，删了就丢信息）。
            # 实测 QIEO p9 / PipeDRAM p14 各出现 2 条"符号汤"（如 `(.butbboTunututu. <= …`）——
            # 它们是 VLM 把小字/艺术字读坏的结果，翻译层会原样透传，用户看到一串乱码。
            # 这里标 `low_confidence`，前端可置灰/折叠；度量脚本也据此统计乱码率。
            try:
                _src = str(t.get("source") or "").strip()
                _low = False
                if len(_src) >= 6:
                    _letters = [ch for ch in _src if ch.isalpha()]
                    _weird = sum(1 for ch in _src
                                 if not (ch.isalnum() or ch in " \t.,;:()[]{}-/%+*'\"?!<>=~_&@#"))
                    if _letters and (sum(1 for ch in _letters if ch.lower() in "aeiou")
                                     / len(_letters)) < 0.15 and len(_letters) >= 8:
                        _low = True
                    if _src and _weird / len(_src) > 0.25:
                        _low = True
                if _low:
                    t["low_confidence"] = True
            except Exception:
                pass
            # 框必须**基本落在自己的图区内**（≥50% 面积）。实测 `net.collective/2610.07098` p6：
            # 4 字符标签 "NCCL" 被吸到图区外的一段词串上（框宽 0.40 页、左移 0.18），
            # 用户看到的就是"一个框跑到图外面去了"。保留文字、只去掉这个会误导的热区。
            rr = r.get("rect") or {}
            if all(k in rr for k in ("x0", "y0", "x1", "y1")):
                ix = max(0.0, min(vals[2], float(rr["x1"])) - max(vals[0], float(rr["x0"])))
                iy = max(0.0, min(vals[3], float(rr["y1"])) - max(vals[1], float(rr["y0"])))
                area = (vals[2] - vals[0]) * (vals[3] - vals[1])
                if area > 0 and (ix * iy) / area < 0.5:
                    t.pop("box_page", None)
                    t["box_dropped"] = "outside_region"
                    keep.append(t)
                    continue
            keep.append(t)
        # v1.20.0（R19-①）：**题注不进图内文字热区**。图区常把 caption 一起裁进来，
        # OCR 顺带识别出 `Figure 1: …` 整句 → 悬停弹一段题注、还常常没译文
        # （实测 ml.training/2609.03905 p11 有 4 条）。题注已经在正文里翻译过了。
        keep = [t for t in keep
                if not re.match(r"^\s*(?:Figure|Fig\.?|FIGURE|Table|TABLE)\s*\d+\s*[:.\-]",
                                str(t.get("source") or ""))]
        r["texts"] = keep
        # P2（v1.29.0）：给每条打 `kind`（prose/term/symbol/code/math）+ 区内分布。
        # 放在 sanitize 里而不是 OCR 里，是为了**旧侧车也能惰性补齐**（不重跑识别）。
        r["kind_counts"] = annotate_text_kinds(keep)
        r["untranslated"] = sum(1 for t in keep if not str(t.get("target") or "").strip())
        out.append(r)
    return out


def _fig_trace(rec: dict) -> None:
    """`ZJNOTE_FIG_TRACE=1` 时把"三方一致性"三元组逐条落盘（v1.30.0 / P0c）。

    为什么要它：用户报的"图区已更新·点此重算 → 两次比对都不一致 → 重启才恢复"是**偶现**的，
    没有现场数据就只能靠猜。这里在 `analyze_page` 返回前把**服务端自己看到的三方**
    （当前卡矩形 / 侧车 crop_rect / 两个指纹）写进 `data/diag/fig_trace.jsonl`，
    复现时直接看是哪一项对不上。默认关闭（零开销、不写盘）。
    """
    import os as _os
    if _os.environ.get("ZJNOTE_FIG_TRACE", "0").strip() not in {"1", "true", "True", "yes"}:
        return
    try:
        import time as _t
        p = rec.get("_data_dir")
        if not p:
            return
        from pathlib import Path as _P
        d = _P(p) / "diag"
        d.mkdir(parents=True, exist_ok=True)
        rec = {k: v for k, v in rec.items() if k != "_data_dir"}
        rec["ts"] = _t.strftime("%Y-%m-%dT%H:%M:%S")
        with (d / "fig_trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


_SIDECAR_WARNED = {"n": 0}


def write_sidecar(path: Path, data: dict) -> None:
    """**原子写**侧车（v1.29.0 / P12 尾随）。

    为什么必须原子：侧车会被**服务进程**（用户翻页时）和**度量/门禁脚本**同时读写。
    `Path.write_text` 先截断再写——中间的几毫秒里读到的是**空/半截文件**，
    度量就会报"这一页没有侧车 / 区域数变少 / stale"这类**假读数**
    （本轮实测：并发自愈期间 `pages_without_sidecar` 从 0 跳到 1）。
    做法：同目录写临时文件，再 `os.replace`（同一文件系统上原子替换）。
    """
    if _writes.readonly_active():
        return                       # P1-1 隔离：只读区间不落盘侧车
    import os as _os
    import threading as _th
    # v1.32.0（第 31 轮）：**临时文件名必须唯一**。
    # 旧实现用固定的 `<path>.tmp`：同一页被两个写者（用户翻页 + 门禁/度量）同时写时，
    # 一方 `os.replace` 先把 tmp 搬走，另一方随后 `os.replace` 就抛
    # `FileNotFoundError: ...p3.zh.json.tmp -> ...p3.zh.json`（实测 server 日志 6 条），
    # 侧车可能因此**没写成/丢内容** —— 用户看到的就是"图内文字全没了"。
    # 与 `settings_store.write_config` 在 v1.21 踩过的是同一个坑，那里已经改成 pid 唯一名。
    tmp = path.with_suffix(f"{path.suffix}.{_os.getpid()}.{_th.get_ident()}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=1)
    try:
        tmp.write_text(payload, encoding="utf-8")
        _os.replace(tmp, path)
        # v1.32.0：**写完就验**。在 `/mnt/e`（DrvFs/9p）上实测遇到过
        # "replace 成功、目录 mtime 也更新了，但文件随后不在" 的诡异情形
        # （`ml.hardware__2609.36111/p3.zh.json` 两次消失）。这里 stat 一次；
        # 没了就退回**直接写**（放弃原子性换确定性），再 stat 一次，并喊出来。
        if not path.is_file():
            print(f"[figures] 侧车写后消失，改用直接写重试：{path}", flush=True)
            path.write_text(payload, encoding="utf-8")
        mark_analyzed(path, data)          # v1.31.0：登记"这页写过侧车"，用于丢失检测/自动补偿
    except Exception as e:                                    # noqa: BLE001
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        # v1.31.0（第 30 轮）：**写失败要喊出来**。实测同一页出现过两次
        # "裁图更新了、`p3.zh.json` 却不在磁盘上"——调用方都是 `except: pass`，
        # 于是静默丢侧车（用户看到"图内文字全没了"，而我们没有任何日志）。
        if _SIDECAR_WARNED["n"] < 20:
            _SIDECAR_WARNED["n"] += 1
            print(f"[figures] 侧车写盘失败（{path}）：{type(e).__name__}: {e}", flush=True)
        raise


def refresh_manifest(settings: Settings, data: dict) -> bool:
    """把侧车里**存下来**的 `manifest[].rect` 刷成当前版面（v1.30.0 / 第 12 轮）。

    为什么要有这一步：`manifest` 是**派生值**（每次请求都会按当前版面现算），但历史实现把它
    连同 `crop_rect` 一起写进文件；一旦版面变过、又有别的写者（如
    `scripts/sync_sidecar_crops.py` 只更 `crop_rect/crop_sha`）动过文件，文件里就会出现
    "`crop_rect` = 今天版面、`manifest[].rect` = 旧版面"的半新半旧状态 ——
    `qa tasks` 的 W60 正是拿这两者比，于是报 desync 42 处（实测 2026-11-12：
    `layout-vs-crop 0.0`，`layout-vs-manifest 0.015~0.316`，也就是**版面是对的、manifest 是旧的**）。

    这里在**写侧车前**统一按当前版面重算 manifest，保证文件内部自洽。
    token 零成本：只读块缓存 + 纯几何，不调模型、不重裁图。
    """
    from labs_reading import layout as _lay
    doc_id = str(data.get("doc_id") or "")
    try:
        page = int(data.get("page") or 0)
    except Exception:
        return False
    if not doc_id or page <= 0 or not isinstance(data.get("manifest"), list):
        return False
    try:
        pairs = _page_figure_rects(settings, doc_id, page)
    except Exception:
        return False
    if not pairs:
        return False
    try:
        before = json.dumps(data.get("manifest") or [], sort_keys=True, ensure_ascii=False)
        build_manifest(data, list(pairs), binding_missing=bool(data.get("binding_missing")))
        after = json.dumps(data.get("manifest") or [], sort_keys=True, ensure_ascii=False)
        return before != after
    except Exception:
        return False


"""**"裁图有了、侧车没写"的自动补偿**（v1.31.0 / 第 30 轮补）。

## 为什么要专门做一层索引

侧车是**按需**写的（打开图卡 / 门禁分析时才写），而裁图 `p<page>_<idx>.png` 是**绑定期**就落盘的，
所以"有裁图没有侧车"在库里是**常态**（实测 508 页，都是还没被分析过）——不能拿它当故障。
真正的故障是**曾经写过、后来又丢了**（本轮实测同一页连丢两次：裁图在、`p3.zh.json` 不见了，
旧实现被调用方 `except: pass` 静默吞掉，用户看到"图内文字全没了"）。

判据只能来自"**以前写过**"的证据，所以这里维护一份极轻量的索引 `data/figures/<doc>/.analyzed.json`：
`{ "<page>": {"target": "zh", "at": "…", "mtime": 169…} }`，随每次侧车写入更新。
启动时比对"索引里有、文件没了" → 才判定为丢失，并做**有预算上限**的自动重算。
"""
_ANALYZED_INDEX = ".analyzed.json"
_INDEX_LOCK = None          # 懒创建（模块顶层 import threading 会影响启动耗时）


def _index_lock():
    global _INDEX_LOCK
    if _INDEX_LOCK is None:
        import threading as _th
        _INDEX_LOCK = _th.Lock()
    return _INDEX_LOCK


def _index_path(sidecar: Path) -> Path:
    return sidecar.parent / _ANALYZED_INDEX


def mark_analyzed(sidecar: Path, data: dict) -> None:
    """侧车写成功后登记到索引（写失败绝不登记 —— 否则下次会把"没写成"误判成"丢了"）。"""
    try:
        page = int(data.get("page") or 0)
        if page <= 0:
            return
        idx = _index_path(sidecar)
        # v1.32.0：索引是"读-改-写"，必须**串行**（并发下会丢更新），
        # 临时名也必须唯一（否则一方 replace 走 tmp，另一方 replace 就 FileNotFoundError —— 实测 3 条）。
        import os as _os2
        import threading as _th2
        with _index_lock():
            cur: dict = {}
            if idx.is_file():
                try:
                    cur = json.loads(idx.read_text(encoding="utf-8")) or {}
                except Exception:
                    cur = {}
            cur[str(page)] = {"target": str(data.get("target") or "zh"),
                              "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            tmp = idx.with_suffix(f".json.{_os2.getpid()}.{_th2.get_ident()}.tmp")
            tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
            _os2.replace(tmp, idx)
    except Exception as e:                                    # noqa: BLE001
        # 不许静默：这里挂了等于"自动补偿失明"（实测首版就是 `time` 未导入 →
        # NameError 被吞掉，索引一个都没写，用户看到的仍是"侧车没了、没人管"）。
        if _SIDECAR_WARNED.get("index", 0) < 3:
            _SIDECAR_WARNED["index"] = _SIDECAR_WARNED.get("index", 0) + 1
            print(f"[figures] 索引登记失败（{sidecar}）：{type(e).__name__}: {e}", flush=True)


def scan_missing_sidecars(settings: Settings) -> list[dict]:
    """索引里登记过、但侧车文件**不存在**的页（= 真丢失）。纯文件 stat，零模型调用。"""
    out: list[dict] = []
    root = Path(settings.data_dir) / "figures"
    if not root.is_dir():
        return out
    for idx in sorted(root.glob(f"*/{_ANALYZED_INDEX}")):
        d = idx.parent
        try:
            reg = json.loads(idx.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        doc_id = d.name.replace("__", "/")
        for page_s, info in reg.items():
            try:
                page = int(page_s)
            except Exception:
                continue
            target = str((info or {}).get("target") or "zh")
            if not (d / f"p{page}.{target}.json").is_file():
                out.append({"doc_id": doc_id, "page": page, "target": target,
                            "at": (info or {}).get("at")})
    return sorted(out, key=lambda x: (x["doc_id"], x["page"]))


def clean_half_crops(settings: Settings) -> dict:
    """清理"半套裁图"：只有 `.rect` 没有 `.png`（或反之）。纯文件操作，零风险。

    `.rect` 是裁图坐标戳，`.png` 是裁图本体 —— 缺一半时两者都用不了，
    留着只会让 `qa tails` 的 `stamps_no_crop` 一直挂红（实测 2 处）。
    """
    removed = {"rect": 0, "png": 0}
    root = Path(settings.data_dir) / "figures"
    if not root.is_dir():
        return removed
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        for png in list(d.glob("p*_*.png")):
            if not png.with_suffix(".rect").is_file():
                try:
                    png.unlink(); removed["png"] += 1
                except Exception:
                    pass
        for rect in list(d.glob("p*_*.rect")):
            if not rect.with_suffix(".png").is_file():
                try:
                    rect.unlink(); removed["rect"] += 1
                except Exception:
                    pass
    return removed


def finish_page_translation(settings: Settings, llm, doc_id: str, page: int, *,
                            target: str = "zh") -> dict:
    """**补齐一页里"该翻却没中文"的散文条目**（v1.31.0 第 30 轮补）。

    为什么需要：自动补偿走的是 `analyze_page(force=True, translate=True)`，它的翻译阶段是
    best-effort（部分条目会漏译，实测 DDR5 p3 重算后仍有 1 条 `ranks X channels` 没中文）。
    补偿的目标是"恢复到**完整**状态"，所以这里再扫一遍、只补那几条（走缓存，通常 1 次调用），
    然后重写侧车 + 重算 manifest + 重新登记索引。
    """
    from labs_reading import translate as _tr
    side = _sidecar_path(settings, doc_id, int(page), target)
    if not side.is_file():
        return {"ok": False, "error": "sidecar missing"}
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except Exception as e:                                      # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _cjk(x) -> bool:
        return any("\u4e00" <= c <= "\u9fff" for c in str(x or ""))

    todo = [t for r in data.get("regions") or [] for t in (r.get("texts") or [])
            if t.get("kind") == "prose" and not _cjk(t.get("target"))
            and str(t.get("source") or "").strip()]
    if not todo:
        return {"ok": True, "filled": 0}
    try:
        zh = _tr.translate_strings(settings, llm, [str(t["source"]) for t in todo])
    except Exception as e:                                      # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:80]}", "filled": 0}
    n = 0
    for t, z in zip(todo, zh):
        if z:
            t["target"] = z
            n += 1
    if n:
        data["stage"] = "translated"
        try:
            mark_merged_texts(settings, doc_id, int(page), data["regions"])
            mark_empty_boxes(settings, doc_id, int(page), data["regions"])
        except Exception:
            pass
        try:
            pairs = _page_figure_rects(settings, doc_id, int(page))
            build_manifest(data, list(pairs), binding_missing=bool(data.get("binding_missing")))
        except Exception:
            pass
        write_sidecar(side, data)
    return {"ok": True, "filled": n, "pending": len(todo) - n}


def repair_missing_sidecars(settings: Settings, llm, items: list[dict], *,
                            budget_pages: int = 5, should_stop=None,
                            on_page=None) -> dict:
    """**有预算上限**的自动重算（只处理"索引有、文件丢"的页）。

    - 每页跑一次 `analyze_page(force=True, translate=True)`（1 次 OCR + 该页翻译）；
    - `budget_pages` 封顶（默认 5 页），超出记 `deferred`，下一次启动继续；
    - `should_stop()` 为真时立刻停（任务可被撤销）。
    """
    done, failed, deferred = [], [], []
    for i, it in enumerate(items):
        try:
            if should_stop and should_stop():
                deferred.extend(items[i:])
                break
        except Exception:
            pass
        if i >= budget_pages:
            deferred.extend(items[i:])
            break
        try:
            out = analyze_page(settings, llm, it["doc_id"], int(it["page"]),
                               target=str(it.get("target") or "zh"), force=True,
                               translate=True)
            ok = bool(out.get("regions"))
            if ok:
                # 补偿必须**补到完整**：再扫一遍该翻未翻的散文条目
                try:
                    finish_page_translation(settings, llm, it["doc_id"], int(it["page"]),
                                            target=str(it.get("target") or "zh"))
                except Exception:
                    pass
            (done if ok else failed).append(it)
        except Exception as e:                                  # noqa: BLE001
            failed.append({**it, "error": f"{type(e).__name__}: {str(e)[:80]}"})
        if on_page:
            try:
                on_page(i + 1, min(len(items), budget_pages))
            except Exception:
                pass
    return {"repaired": done, "failed": failed, "deferred": deferred,
            "budget_pages": budget_pages}


def _sidecar_path(settings: Settings, doc_id: str, page: int, target: str) -> Path:
    safe = doc_id.replace("/", "__")
    return settings.data_dir / "figures" / safe / f"p{page}.{target}.json"



_ITEM_RE = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"box"\s*:\s*\[([^\]]*)\]')


def _salvage_items(text: str) -> list[dict]:
    """从**被截断/带废话**的 OCR 响应里把完整的 `{"text","box"}` 对象抠出来（v1.15.0，R13-②）。

    实测 Piper p5 的 Fig. 1 区域：43 条文字，响应在 2048 token 处被截断，
    `parse_json` 直接抛错 → 整个图卡**一条热区都没有**（用户报的"图里的字悬停没反应"）。
    截断只影响最后几条，前面每条都是完整 JSON 对象，正则抠出来即可。
    """
    out: list[dict] = []
    for m in _ITEM_RE.finditer(text or ""):
        try:
            txt = json.loads('"' + m.group(1) + '"')
        except Exception:
            txt = m.group(1)
        try:
            box = [float(x) for x in m.group(2).split(",") if x.strip() != ""]
        except Exception:
            continue
        if len(box) == 4 and str(txt).strip():
            out.append({"text": txt, "box": box})
    return out


def _vision_json_salvage(llm, task: str, prompt: str, images: list[bytes], **kw):
    """视觉 OCR 的**宽容解析**：先常规解，失败就从原文里抢救完整条目。"""
    from labs_llm.client import parse_json
    res = llm.vision(task, prompt, images, **kw)
    try:
        return parse_json(res.text), res
    except Exception:
        items = _salvage_items(res.text)
        if items:
            return items, res
        raise


_OCR_MAX_TOKENS = 8000          # 单次视觉识别的输出预算（v1.37.0 续修：6000 → 8000）
_OCR_TILE_OVERLAP = 0.07        # 纵向分片重叠（图内文字跨片时不至于两边都缺）


def _hit_output_cap(res, max_tokens: int) -> bool:
    """这次响应是否**撞到输出上限**（= JSON 一定被截断，尾部条目已经丢了）。

    为什么必须显式判：`_vision_json_salvage` 会从被截断的响应里"抢救"出完整对象，
    于是调用方看到的是一份**看起来正常**的列表 —— 少掉的永远是最后几条
    （= 图的下半部分）。实测《AgentSSL》p20 三个图区 `tokens_out` 全是 6000（正好等于上限），
    响应文本停在 `{"text": "8.0",` 半个对象上，而侧车只记了"识别到 190 处"，没人知道丢了。
    """
    try:
        return int(getattr(res, "tokens_out", 0) or 0) >= max(1, int(max_tokens)) - 8
    except Exception:
        return False


def _norm_vlm_items(data) -> list[dict]:
    items = data if isinstance(data, list) else (
        data.get("texts") if isinstance(data, dict) else [])
    out: list[dict] = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        txt = str(it.get("text") or "").strip()
        box = it.get("box")
        if not txt or not (isinstance(box, list) and len(box) == 4):
            continue
        try:
            b = [float(x) for x in box]
        except Exception:
            continue
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        # ⚠ 两个键都要有：下游 `_analyze_region` 读 `it["text"]`，分片/去重读 `source`。
        # 只给 `source` 会静默变成"VLM 一条也没识别"→ 走 OCR 兜底（限 120 条），
        # 修完后仍表现为"图内文字变少了"，是本次踩到的坑。
        out.append({"text": txt, "source": txt, "box": [round(v, 4) for v in b]})
    return out


def _tile_boxes(items: list[dict], *, reg: dict, tile: dict) -> list[dict]:
    """把"分片内归一化框"换算成"图区内归一化框"（`_to_page_coords` 的输入口径不变）。"""
    rw = max(1e-9, float(reg["x1"]) - float(reg["x0"]))
    rh = max(1e-9, float(reg["y1"]) - float(reg["y0"]))
    tw = float(tile["x1"]) - float(tile["x0"])
    th = float(tile["y1"]) - float(tile["y0"])
    out = []
    for it in items:
        b = it["box"]
        x0 = (float(tile["x0"]) + b[0] * tw - float(reg["x0"])) / rw
        y0 = (float(tile["y0"]) + b[1] * th - float(reg["y0"])) / rh
        x1 = (float(tile["x0"]) + b[2] * tw - float(reg["x0"])) / rw
        y1 = (float(tile["y0"]) + b[3] * th - float(reg["y0"])) / rh
        out.append({"text": it["source"], "source": it["source"],
                    "box": [round(max(0.0, min(1.0, v)), 4) for v in (x0, y0, x1, y1)]})
    return out


def _vlm_ocr_region(settings: Settings, llm, doc_id: str, page: int, idx: int,
                    reg: dict, png: bytes, *, prompt: str, prompt_version: str,
                    translate_target: str = "zh", max_tokens: int = _OCR_MAX_TOKENS,
                    timeout: int = 90, max_depth: int = 2):
    """识别一个图区的全部文字；**输出被截断时自动纵向分片重识别**（v1.37.0 续修）。

    ## 为什么必须这么做（实测证据，不是推测）

    `ml.agent/2611.17323`（AgentSSL）p19 的 fig8、p20 的 fig9 是密集图（4×6 子图网格 /
    6 块热力图）。p20 三个图区的 VLM 响应 `tokens_out` 全部**正好等于 6000**（上限），
    响应原文停在 `{"text": "8.0",` 这种半个对象上；`_vision_json_salvage` 把完整对象救回来，
    于是侧车写着"识别到 190 处"，而**图下半部分的标签根本没进列表** —— 用户看到的就是
    "下半侧的文字区域基本没抓出来"。这不是模型能力问题，是**我们没给够输出预算、
    也没在撞上限时补救**。

    ## 做法

    ① 先整区识别一次（预算 8000）；② 若 `tokens_out` 撞上限 ⇒ 把图区**纵向切成 2 片**
    （重叠 7%）分别识别；③ 每片仍撞上限就继续切（递归到 `max_depth`，最多 4 片）；
    ④ 合并时按"文字 + 中心点接近"去重（重叠带会重复识别）。

    `items` 一律换算回**整区归一化坐标**，下游 `_to_page_coords` / 吸附 / 热区逻辑不变。
    """
    cache_meta = {"doc": doc_id, "page": page, "region": idx}
    stats = {"vlm_calls": 0, "vlm_tiles": 1, "vlm_truncated": False, "vlm_max_depth": 0}

    def _call(img: bytes, sub: dict | None, suffix: str):
        meta = dict(cache_meta)
        if sub is not None:
            meta["tile"] = [round(float(sub[k]), 4) for k in ("y0", "y1")]
        # 第四十八轮 P2-C：**所有**图内文字 VLM 调用都过模块内 LLM 并发闸门
        # （图区并行后同时在飞的调用会被供应商按并发额度拒掉，见 `_llm_slot` 注释）。
        with _llm_slot():
            data, res = _vision_json_salvage(
                llm, "figure_ocr", prompt, [img],
                prompt_version=prompt_version + suffix,
                cache_meta=meta, max_tokens=max_tokens, timeout=timeout)
        stats["vlm_calls"] += 1
        stats["_cached"] = bool(stats.get("_cached")) and bool(getattr(res, "cached", False)) \
            if stats.get("vlm_calls", 1) > 1 else bool(getattr(res, "cached", False))
        return _norm_vlm_items(data), res

    def _recurse(img: bytes, sub: dict, depth: int):
        items, res = _call(img, sub if depth else None, "" if not depth else "|t%d" % depth)
        if not _hit_output_cap(res, max_tokens) or depth >= max_depth:
            stats["vlm_truncated"] = stats["vlm_truncated"] or _hit_output_cap(res, max_tokens)
            return items
        stats["vlm_truncated"] = True
        stats["vlm_max_depth"] = max(stats["vlm_max_depth"], depth + 1)
        # 整区那一次**已经拿到的条目要留着**：截断只丢尾部，前面那部分是有效识别结果；
        # 分片会把这些区域再读一遍 → 由后面的"同文 + 中心距"去重收敛。
        acc: list[dict] = list(items)
        for half in (0, 1):
            ty0 = float(sub["y0"]) + half * (float(sub["y1"]) - float(sub["y0"])) / 2.0
            ty1 = ty0 + (float(sub["y1"]) - float(sub["y0"])) / 2.0
            if half:
                ty0 -= _OCR_TILE_OVERLAP * (float(sub["y1"]) - float(sub["y0"])) / 2.0
            else:
                ty1 += _OCR_TILE_OVERLAP * (float(sub["y1"]) - float(sub["y0"])) / 2.0
            tile = {"x0": float(sub["x0"]), "y0": max(float(sub["y0"]), ty0),
                    "x1": float(sub["x1"]), "y1": min(float(sub["y1"]), ty1)}
            try:
                timg = render.crop_png(settings, doc_id, page, tile, dpi=200)
            except Exception:
                continue
            stats["vlm_tiles"] = max(stats["vlm_tiles"], 2 ** (depth + 1))
            part = _recurse(timg, tile, depth + 1)
            acc.extend(_tile_boxes(part, reg=sub, tile=tile))
        return acc

    whole = {"x0": float(reg["x0"]), "y0": float(reg["y0"]),
             "x1": float(reg["x1"]), "y1": float(reg["y1"])}
    items = _recurse(png, whole, 0)
    # 去重（分片重叠带 + 模型偶发重复）：同文 + 中心距离 <1.5% ⇒ 只留一条
    kept: list[dict] = []
    for it in items:
        c = ((it["box"][0] + it["box"][2]) / 2.0, (it["box"][1] + it["box"][3]) / 2.0)
        dup = False
        for k in kept:
            if k["source"] != it["source"]:
                continue
            kc = ((k["box"][0] + k["box"][2]) / 2.0, (k["box"][1] + k["box"][3]) / 2.0)
            if abs(kc[0] - c[0]) < 0.015 and abs(kc[1] - c[1]) < 0.015:
                dup = True
                break
        if not dup:
            kept.append(it)

    class _Res:                       # 兼容下游 `res.cached`
        pass

    res = _Res()
    res.cached = bool(stats.pop("_cached", False))
    stats["items"] = len(kept)
    return (kept, res, stats)


def is_garbage_item(t: dict, vocab=None) -> bool:
    """一条图内文字是否属于"**OCR 读坏、且模型拒绝翻译**"（v1.37.0 续修 · 唯一入口）。

    ⚠️ 视觉取证的结论必须写在这里，防止以后有人把它当成"图上读不出"：
    我们对 `2609.30914 p16` / `2610.20354 p2` / `m2k.7 p1` 三处做过 300dpi 裁图人工复核，
    结果是——**图上的内容本身是可读的**（分别是 Julia 代码、GPU 框图标签、机构 logo
    的 `INSTITUT DE PHYSIQUE DE NICE`），是**我们的 OCR 把它读成了字形不符的字母汤**
    （`(.butbboTunututu. <= butbotuoteauab:` / `CIGUATHREADENGINE MIOCONTROLY` /
    `IHSTITUT DEFHTSIQUDAMCA`）。

    所以这条规则的语义不是"这页没字"，而是"**我们在这个区域识别出来的东西不可用**"：
      · 交给用户看 = 让用户看到我们自己的错误（悬停弹一串无意义字母）；
      · 留给用户的正确信息是**图本身**（他可以直接看图）。
    条目仍保留在侧车里（`garbage: true` + `garbage_why`），随时可以重识别/审计。

    判据两条**同时**成立（见 `looks_untranslatable_garbage` 的实测依据）：
      ① `target == source`：翻译模型原样退回（它认得出这是无意义串）；
      ② 每个 ≥4 字母 token 都没在库内 PDF 正文出现过。
    """
    if not isinstance(t, dict):
        return False
    src = str(t.get("source") or "").strip()
    tgt = str(t.get("target") or "").strip()
    if not src or not tgt or tgt != src:
        return False
    return looks_untranslatable_garbage(src, vocab)


_VOCAB_CACHE = None
_VOCAB_PATH = Path(__file__).with_name("figure_vocab.bin")
_WORD_TOK = re.compile(r"[A-Za-z]{4,}")


def _kb_vocab():
    """库内 PDF 正文出现过的 token 指纹（**有序 crc32 数组**）。

    用 `array + bisect` 而不是 `set`：930 KB 的数组 `frombytes` 约 **5 ms**，
    而把它展开成 237k 元素的 set 要 **~190 ms**（实测）——那是每次进程首个图区都要付的成本。
    查表 O(log n) ≈ 18 次比较，单条 ~2 μs，对 71k 条图内文本毫无压力。
    """
    global _VOCAB_CACHE
    if _VOCAB_CACHE is not None:
        return _VOCAB_CACHE
    import array
    try:
        arr = array.array("I")
        arr.frombytes(_VOCAB_PATH.read_bytes())
        _VOCAB_CACHE = arr
    except Exception:
        _VOCAB_CACHE = array.array("I")
    return _VOCAB_CACHE


def looks_untranslatable_garbage(text: str, vocab=None) -> bool:
    """**是否"OCR 读坏的乱码、且模型拒绝翻译"**（v1.37.0 续修 · 图内文字最后一处缺陷）。

    ## 为什么需要（实测证据）

    `math.optimization/2609.30914 p16` 里有一条 `'(.butbboTunututu. <= butbotuoteauab:'`：
    OCR 把小字读成字母汤，翻译模型**原样退回**，前端仍把它铺成热区 → 悬停弹一串乱码，
    而且被 `classify_text_kind` 当成 prose、算进 `prose_missing`（基线里那条 0→1 就是它）。

    ## 为什么不能"看起来像乱码就删"（三次被数据推翻的尝试）

    在全库 **71 525 条**图内文本上试过：
      · 「含比较运算符 + 长 token 大小写混杂」→ 121 条，全是 `params.numPopulation = 200;` 这类**代码**；
      · 「≥10 字母 token 元音比 <0.3」→ 338 条，全是 `Transformer` / `Benchmarks` 这类**正常词**；
      · 「三元组重复 ≥3」→ 4 条，全是 `AttnAttnAttn` / `PodPodPodPod` 这类**合法图注**；
      · 「全 token 不在语料词表」→ 39 条，其中 **26 条有真正可用的译文**
        （例：`'matisolationtransistor&rowdecoderlatch'` → "矩阵隔离晶体管与行译码锁存器"）——
        按这条删就是丢掉 26 条好内容。

    ## 最终判据（两个信号**同时**成立才标记）

      ① `target == source`：模型**拒绝翻译**（它认得这是无意义串）；
      ② 文本里每个 ≥4 字母的 token 都**没在库内 PDF 正文出现过**（crc32 指纹查表），
         且不含下划线（`windtunnel_evap2d` 这类代码标识符不算）。
    两条一起用时全库只有 **13 条**命中，逐条看都是读坏的字母汤或公式碎片，**没有一条有译文**。
    指纹表用 crc32（4 字节 × 237k，929 KB），哈希碰撞的方向是"误认为出现过" ⇒ 只会**漏判**，
    不会误杀 —— 这正是我们要的方向。

    保守起见：`vocab` 为空（文件缺失）时**一律不标记**。
    """
    s = str(text or "").strip()
    if not s or "_" in s:
        return False
    toks = _WORD_TOK.findall(s)
    if len(toks) < 2:
        return False
    voc = vocab if vocab is not None else _kb_vocab()
    if not len(voc):
        return False
    import bisect
    for w in toks:
        if bisect.bisect_left(voc, zlib.crc32(w.lower().encode()) & 0xFFFFFFFF) < len(voc):
            h = zlib.crc32(w.lower().encode()) & 0xFFFFFFFF
            i = bisect.bisect_left(voc, h)
            if i < len(voc) and voc[i] == h:
                return False
    return True


_SNAP_RANK = {"words": 0, "pixels": 1, "ocr": 2, "ocr-zoom": 3, "vlm": 4}


def _dedupe_texts(regions: list[dict]) -> int:
    """同一图区内**同一段文字被识别两次**时只留一条（v1.37.1 · M2b）。

    现场（全库实测 8 对，全部是 `(words, ocr)` 组合）：同一条标签既被 `_snap_to_words`
    吸附到 PDF 词层、又保留了 OCR 原始条目，两条 `source`/`target` 完全相同、框
    IoU 0.61–0.90。前端两条都画 → **同一块译文出现两次**（悬停可能弹同一个中文两遍，
    热区也叠在一起），用户明确要求不要这种"多重翻译展示"。

    判据取"规范化 source+target 相同 **且** 框 IoU>0.5"：只靠文本相同会误删
    "同一个词在图里出现多次"的合法情形；只靠 IoU 会误删"同一位置两行不同的字"。
    保留优先级 `words` > `pixels` > `ocr` > `ocr-zoom` > `vlm`（词层吸附的坐标最精确）。

    只在**同一个 region 内**去重：不同图区的同名标签是两处真实内容。
    """
    dropped = 0
    for r in regions or []:
        ts = r.get("texts") or []
        if len(ts) < 2:
            continue
        boxes = []
        for t in ts:
            bp = t.get("box_page") or []
            boxes.append([float(v) for v in bp] if len(bp) == 4 else None)
        dead: set[int] = set()
        for i in range(len(ts)):
            if i in dead or boxes[i] is None:
                continue
            for j in range(i + 1, len(ts)):
                if j in dead or boxes[j] is None:
                    continue
                if _norm_text(str(ts[i].get("source") or "")) != \
                        _norm_text(str(ts[j].get("source") or "")):
                    continue
                if _norm_text(str(ts[i].get("target") or "")) != \
                        _norm_text(str(ts[j].get("target") or "")):
                    continue
                a, b = boxes[i], boxes[j]
                ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = ix * iy
                ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                if inter / max(1e-12, ua) <= 0.5:
                    continue
                ri = _SNAP_RANK.get(str(ts[i].get("snap") or ""), 9)
                rj = _SNAP_RANK.get(str(ts[j].get("snap") or ""), 9)
                dead.add(j if ri <= rj else i)
                if i in dead:
                    break
        if dead:
            r["texts"] = [t for k, t in enumerate(ts) if k not in dead]
            dropped += len(dead)
    return dropped


def _dedupe_regions(regions: list[dict], pairs: dict | None = None) -> int:
    """同一个 `region_id` 只保留**一份**（v1.37.0 续修，修 W60 的 6 处 desync）。

    症状（实测 5 页 / 6 个图区）：侧车里出现 **两个都叫 `r0`** 的图区，一份是旧版面的坐标、
    一份是当前的；门禁 W60 逐区比对 `crop_rect` 与当前图卡，旧那份必然对不上 →
    报"crop_rect 与当前版面图卡不一致"，而用 `force=true` 重建同一页**也不消失**
    （复用路径按 id 过滤但**没有去重**，两份都在 `pairs` 的 id 集合里，于是都被留下）。

    保留规则：谁的 `crop_rect` 与当前图卡 `pairs[idx]` 的 IoU 最大就留谁；没有 pairs 信息时留最后一份。
    返回丢弃的条数。
    """
    if not regions:
        return 0
    by_id: dict[str, list[dict]] = {}
    order: list[str] = []
    for r in regions:
        rid = str(r.get("region_id") or "")
        if rid not in by_id:
            by_id[rid] = []
            order.append(rid)
        by_id[rid].append(r)

    def _iou_or_invalid(a: dict, b: dict) -> float:
        """坏矩形返回 **-1.0**（保持"最差，别抢到 max"的旧语义；IoU 公式本身走 geom.iou）。"""
        try:
            return _geom.iou(a, b)
        except Exception:
            return -1.0

    dropped = 0
    for rid in order:
        group = by_id[rid]
        if len(group) == 1:
            continue
        keep = group[-1]
        if pairs:
            # P1-4：反解走单一实现；非法 rid → -1（旧实现 "r" 会变 0、"x5" 变 -1，这里统一为 -1）
            idx = _geom.region_idx(rid)
            fig = pairs.get(idx if idx is not None else -1) or {}
            if fig:
                keep = max(group, key=lambda r: _iou_or_invalid(r.get("crop_rect") or {}, fig))
        by_id[rid] = [keep]
        dropped += len(group) - 1
    if dropped:
        regions[:] = [by_id[rid][0] for rid in order]
    return dropped


_ACRO_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]{1,7}")


def _glossary_caps(settings: Settings, doc_id: str) -> set[str]:
    """该篇术语表里的**全大写缩写**（SSL/GPU/MNIST…）。"""
    try:
        from labs_core import store as _st
        conn = _st.connect(settings)
        try:
            row = conn.execute("SELECT domain FROM documents WHERE doc_id=?",
                               (doc_id,)).fetchone()
        except Exception:
            row = None
        finally:
            conn.close()
        dom = (row[0] if row else None) or None
        from labs_reading import translate as _tr
        terms = _tr.glossary(settings, dom, doc_id)
        return {str(k) for k in terms if str(k).isupper() and 2 <= len(str(k)) <= 8}
    except Exception:
        return set()


def _fix_acronym_case(texts: list[dict], caps: set[str]) -> int:
    """把 OCR 读坏大小写的缩写**改回术语表里的写法**（v1.37.0 续修 · ②）。

    只做**大小写归一**，不增删任何字符 —— 所以不存在"编造"风险：
    判定条件是"这个 token 忽略大小写后与术语表里的某个全大写缩写完全相同"。
    实测《AgentSSL》p1 图内把 `Semi-Supervised Learning (SSL)` 识别成 `(sSL)`，
    于是既对不上术语表、译出来也是"学习（sSL）"；`2609.30914 p6` 的 `MNisT` 同理。
    全库抽样（13 篇 / 2329 条图内文本）命中 2 条，属低频但**确定性可修**的错。
    """
    if not caps or not texts:
        return 0
    by_low = {c.lower(): c for c in caps}
    fixed = 0
    for t in texts:
        src = str(t.get("source") or "")
        if not src:
            continue

        def _sub(m):
            tok = m.group(0)
            if tok.isupper():
                return tok
            want = by_low.get(tok.lower())
            if want and want != tok:
                return want
            return tok
        new = _ACRO_TOKEN_RE.sub(_sub, src)
        if new != src:
            t["source_raw"] = src          # 留痕：原文什么样、改成了什么样
            t["source"] = new
            fixed += 1
        # 译文里的同形 token 也一起归正（OCR 兜底/补充条目常常**只**在译文里留下 `sSL`）
        tgt = str(t.get("target") or "")
        if tgt:
            newt = _ACRO_TOKEN_RE.sub(_sub, tgt)
            if newt != tgt:
                t["target_raw"] = tgt
                t["target"] = newt
                fixed += 1
    return fixed


def _ocr_only_items(png: bytes, reg: dict, *, limit: int = 120) -> list[dict]:
    """**纯本地 OCR** 识别（v1.19.0，R18-②）：不调任何模型，产出 (文本, 页坐标)。

    为什么必须有这条路：VLM 视觉抽取要联网。供应商抖动/断网时，旧实现直接返回空图区，
    用户看到"图内文字失败"。本地 rapidocr 离线可用——文本质量略差，但**热区照样能画**，
    且坐标就是检测框（比 VLM 估算更准）。
    """
    try:
        boxes = _labels.ocr_boxes(png)
    except Exception:
        return []
    wh = _png_size(png)
    if not wh:
        return []
    W, H = wh
    out: list[dict] = []
    for b in boxes[:limit]:
        txt = str(b.get("text") or "").strip()
        if len(txt) < 2:
            continue
        # ⚠️ `ocr_boxes` 给的是**裁图像素**；`_to_page_coords` 要的是**裁图内归一化**。
        # v1.19.0 第 9 轮实测：这里曾直接把像素喂进去，sidecar 里出现
        # `box_page=[8.17, 4.17, 340.46, 12.40]` 这种"页宽的 300 倍"的坐标——前端按页宽换算后
        # 就是一个铺满图卡的巨框，正好复现用户说的"大文本块盖住小字"。
        box = [float(b["x0"]) / W, float(b["y0"]) / H,
               float(b["x1"]) / W, float(b["y1"]) / H]
        box = [min(1.0, max(0.0, v)) for v in box]
        out.append({"source": txt, "box": [round(v, 4) for v in box],
                    "box_page": _to_page_coords(box, reg), "snap": "ocr",
                    "box_fit": "exact", "from_ocr_only": True})
    return out


def _png_size(png: bytes) -> tuple[int, int] | None:
    try:
        import io as _io

        from PIL import Image
        im = Image.open(_io.BytesIO(png))
        return int(im.width), int(im.height)
    except Exception:
        return None


_PAIR_RE = re.compile(r'\{\s*"i"\s*:\s*(\d+)\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}')


def _salvage_pairs(raw: str) -> dict[int, str]:
    """从被截断的翻译响应里抠出完整的 `{"i":n,"text":"…"}` 对。"""
    out: dict[int, str] = {}
    for m in _PAIR_RE.finditer(raw or ""):
        try:
            txt = json.loads('"' + m.group(2) + '"')
        except Exception:
            txt = m.group(2)
        out[int(m.group(1))] = txt
    return out


def _figure_glossary(settings: Settings, doc_id: str, sources: list[str],
                     *, explain_note: str = "") -> str:
    """图内翻译的**术语区**（唯一入口）。

    ## 允许影响什么

    只影响**术语的表达精度**：把"本批标签里真的出现过的术语"（领域表 ∪ 该篇文档级表）
    拼成 `FIGURE_TRANSLATE` 提示词里的 `{glossary}` 段。用户 2026-11-14 追加要求：
    "术语表可以应用到图内翻译（对图内术语的更精准化翻译），只允许影响图内翻译的术语表达精度，
    不允许对图内翻译其他功能产生任何影响"。

    ## 明确不影响什么（都在这一个函数之外）

    - **识别**：OCR / 词层吸附 / 像素判定一律不读术语表（本函数在翻译阶段才被调用）；
    - **几何**：图区 rect、热区、`crop_rect`、manifest 计数全部由识别与版面决定；
    - **可译判定**：`translatable` / `kept_as_is` / 数字符号过滤与术语表无关；
    - **侧车结构**：`regions/texts/snap/box/kind/stage` 的字段与数量不变，只有 `target` 字串可变；
    - **成本与缓存**：`FIGURE_TRANSLATE` 的 `prompt_version` **不含**术语哈希（见 `_translate_texts`），
      所以建/换术语表**不会**让旧译文失效、也**不会**多出任何一次调用。

    术语表为空 / 开关关闭（`translate.doc_terms=false`）时，返回与 v1.32.0 **逐字相同**的术语区
    （`glossary(settings, dom)`，即只带库级与领域表）。
    """
    if not sources:
        return ""
    _dom = None
    try:
        from labs_core import store as _st
        _conn = _st.connect(settings)
        try:
            _row = _conn.execute("SELECT domain FROM documents WHERE doc_id=?",
                                 (doc_id,)).fetchone()
        except Exception:
            _row = None
        _conn.close()
        _dom = (_row[0] if _row else None) if _row else None
    except Exception:
        _dom = None
    try:
        from labs_reading import translate as _tr
        _terms = _tr.glossary(settings, _dom, doc_id)
        # v1.38.0（F2）：图内改走**两级注入**（图上出现的排前 + 整篇术语表补齐）。
        # `glossary_for` 只认"术语原文出现在这段文本里"，而图内是短标签、几乎命不中 ——
        # 实测某文 38 条术语、p9 的 25 条图内文字只命中 20 字符，等于裸翻。
        # 正文翻译仍用 `glossary_for`（不改），这里只影响 `FIGURE_TRANSLATE` 的 `{glossary}` 段。
        # B3-07（D9-b）：图内首现短解释走 `__reviewer_note__` 通道（`glossary_for_figure`
        # 本来就无条件附加它）——**不改 FIGURE_TRANSLATE 模板**，所以"术语表未变 + 无需解释"
        # 时提示词逐字节不变（正优化）。
        if explain_note:
            _terms = dict(_terms)
            _terms["__reviewer_note__"] = str(explain_note)
        # R6 强化（2026-12-10）：模型可能用同义词/只留缩写（实测 `profiler`→「节点画像」、
        # `SSM Path`→「SSM 路径」）。在术语区开头加一句**硬约束**，把术语表从"建议"变成"必须"。
        _gl = _tr.glossary_for_figure(" ".join(sources), _terms)
        if _terms:
            _gl = ("【术语强制】图中出现下列术语时必须使用给定中文译名，不得改用同义词、"
                   "不得只保留英文缩写；未列出的词按常规翻译。\n" + _gl)
        return _gl
    except Exception:
        return ""


def _figure_abbrev(settings: Settings, doc_id: str, sources: list[str]) -> str:
    """图内**缩写表**（v1.35.0 / 第 34 轮 · P2/M4）：词典 ∪ 本文挖掘，只取"在标签里出现"的。

    为什么单独一段、而不是并进 `<术语表>`：术语表是**译名**（可替换同义），缩写表是
    **专名与标注**（`KITTI（自动驾驶场景数据集）` 这种要整条照抄），两者在提示词里的
    指令不同（"按表译"vs"整条照抄/表外原样"）。合成一段会让模型把专名也当普通术语意译。
    成本：纯本地查表，**零调用**；`prompt_version` 不含它的哈希，换词典不会让旧译文失效。
    """
    if not sources:
        return ""
    try:
        from labs_reading import abbrev as _ab
        return _ab.glossary_block(_ab.lookup(settings, doc_id, sources))
    except Exception:
        return ""



def _doc_glossary_terms(settings: Settings, doc_id: str) -> dict[str, dict]:
    """该篇文档级术语表（含领域/库级合并由 `translate.glossary` 负责）。"""
    try:
        from labs_core import store as _st
        _conn = _st.connect(settings)
        try:
            _row = _conn.execute("SELECT domain FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        finally:
            _conn.close()
        from labs_reading import translate as _tr
        return dict(_tr.glossary(settings, (_row[0] if _row else None), doc_id) or {})
    except Exception:                                            # noqa: BLE001
        return {}


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _enforce_glossary_terms(sources: list[str], tmap: dict[int, str],
                            terms: dict[str, dict]) -> int:
    """**术语译名强制回填**（R6 闭环的确定性兜底）。

    为什么需要：提示词里给了术语表，模型仍可能把缩写原样留下（实测真库 `SSM Path`→`SSM 路径`、
    `% gain over TP`→`相比未量化TP的增益百分比`），而 G-TERMS-FIG 要求图内出现该术语时必须用
    术语表给的译名。这里在图内译文落盘前做**确定性替换**：只改 target 字串，不动几何/识别/可译判定。

    规则（保守）：
      · 只对"该条 source 真的出现了术语写法（大小写不敏感）"的条目生效；
      · 只在译名含中文（CJK）且与术语本身不同时替换（`TPU→TPU` 这类不碰）；
      · 已包含译名 → 不重复插；替换为**整词/整短语**（ASCII 术语用词边界，中文术语按子串）。
    返回替换次数（供日志/审计）。
    """
    if not sources or not tmap or not terms:
        return 0
    try:
        from labs_reading.docterms import _variants as _tvar
    except Exception:                                            # noqa: BLE001
        _tvar = lambda t: [t]                                    # noqa: E731
    hits = 0
    for i, src in enumerate(sources):
        tgt = tmap.get(i)
        if not src or not tgt or tgt == src:
            continue                      # 空译 / 中文标签 identity：不改写
        low = str(src).lower()
        for term, meta in terms.items():
            if str(term).startswith("__"):
                continue
            # `translate.glossary()` 返回**扁平** term→zh（旧口径）；文档级表是 term→{zh,note}。
            # 两种形状都要吃（早期只处理 dict → 强制回填静默失效，实测 40 页没被修）。
            zh = str(meta if isinstance(meta, str) else ((meta or {}).get("zh") or ""))
            if not zh or zh == str(term) or not _CJK_RE.search(zh):
                continue
            # 术语的**写法变体**（缩写/复数/连字符）都要认：`Instance Metadata Service (IMDS)`
            # 在图内只出现 `IMDS`，只按 term 原串匹配会漏（实测 G-TERMS-FIG 因此残留假红）。
            _vars = [v for v in (_tvar(str(term)) or [str(term)]) if v]
            if not any(str(v).lower() in low for v in _vars):
                continue
            if zh in tgt:
                continue
            _hit_v = None
            for v in _vars:
                if str(v).lower() in low:
                    _hit_v = str(v)
                    break
            _v = _hit_v or str(term)
            if re.fullmatch(r"[A-Za-z0-9 ._/\-+&()]+", _v):
                pat = re.compile(r"(?<![A-Za-z0-9])" + re.escape(_v) + r"(?![A-Za-z0-9])", re.I)
            else:
                pat = re.compile(re.escape(_v), re.I)
            new = pat.sub(zh, tgt, count=1)
            if new != tgt:
                tgt = new
                tmap[i] = new
                hits += 1
    return hits


_CTRL_TOK_RE = re.compile(r"^\s*<[^>]{1,16}>\s*$|^\s*\[PAD\]\s*$|^\s*</?s>\s*$", re.I)


def _word_grid_rows(texts: list[dict]) -> list[list[int]] | None:
    """识别**词级注意力可视化**（很多单词排成若干行），按行返回文本下标。

    依据（与论文/页号无关）：≥24 条文本；≥60% 的条目是 ≤2 个词的短词；以 `box` 的 y 中心
    聚类成行（行内按 x 排序，行数 ≥3，且至少 60% 的词落在多词行里）。
    返回 None 表示不是词级网格（热力图轴标签/图例/普通图内标签不会命中）。
    """
    if not isinstance(texts, list) or len(texts) < 24:
        return None
    def _box(t):
        b = t.get("box") or t.get("box_page") or []
        try:
            return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        except Exception:
            return None
    _cand = []
    for i, t in enumerate(texts):
        s = str(t.get("source") or "").strip()
        b = _box(t)
        if not s or b is None or _CTRL_TOK_RE.match(s):
            continue
        if re.fullmatch(r"[\d\s.,%()/＋+\-–—:：]+", s):
            continue
        _cand.append((i, s, b))
    if len(_cand) < 18:
        return None
    short = sum(1 for _i, s, _b in _cand if len(s.split()) <= 2)
    if short / len(_cand) < 0.6:
        return None
    # 以 box 的 y 中心聚类（同一行的词 box y 相同；OCR 的 box_page 抖动用 box 更稳）
    rows: list[list[tuple[int, str, tuple]]] = []
    for item in sorted(_cand, key=lambda x: (x[2][1] + x[2][3]) / 2):
        yc = (item[2][1] + item[2][3]) / 2
        placed = False
        for r in rows:
            y0 = sum((q[2][1] + q[2][3]) / 2 for q in r) / len(r)
            if abs(yc - y0) <= 0.022:
                r.append(item); placed = True; break
        if not placed:
            rows.append([item])
    rows = [sorted(r, key=lambda x: x[2][0]) for r in rows if len(r) >= 2]
    if len(rows) < 3:
        return None
    in_rows = sum(len(r) for r in rows)
    if in_rows / len(_cand) < 0.6:
        return None
    return [[it[0] for it in r] for r in rows]


def _join_word_row(items: list[tuple[int, str, tuple]]) -> str:
    out = ""
    for _i, s, _b in items:
        if not out:
            out = s
        elif re.match(r"^[,.;:!?%)}\]]", s) or out.endswith(("(", "[", "{")):
            out += s
        else:
            out += " " + s
    return out


def regroup_word_grid(settings: Settings, llm, doc_id: str, page: int, *,
                      target: str = "zh", force: bool = True) -> dict:
    """v1.53.0（D2 / 用户确认）：**词级注意力可视化按行成句翻译**。

    现状：Attention p13–15 把每个单词单独送翻（It→正是、is→是、this→这种…），悬停是逐词乱译。
    本函数保持**原图 + 逐词热区**不变，但把同一行的词拼成句子整行翻译；行内每个词的悬停都显示
    该行中文；无句可成的行（控制符/碎片/纯标点）保留原文；控制符 `<EOS>/<pad>` 直接移除。
    只改 `target`、新增 `line_*` 字段与移除控制符；不改 box/region/geometry。
    """
    path = _sidecar_path(settings, doc_id, page, target)
    d = json.loads(path.read_text(encoding="utf-8"))
    changed = False; n_rows = 0; n_ctrl = 0
    for ridx, reg in enumerate(d.get("regions") or []):
        texts = [t for t in (reg.get("texts") or []) if isinstance(t, dict)]
        # 1) 移除控制符（</s>/<EOS>/<pad>…）：它们不是译文内容，也不该有热区
        keep = []
        for t in texts:
            if _CTRL_TOK_RE.match(str(t.get("source") or "")):
                n_ctrl += 1; changed = True
                continue
            keep.append(t)
        texts = keep
        rows = _word_grid_rows(texts)
        if not rows:
            reg["texts"] = texts
            continue
        row_src = []
        for r in rows:
            row_src.append(_join_word_row([(i, str(texts[i].get("source") or "").strip(),
                                           (0, 0, 0, 0)) for i in r]))
        # 行翻译（复用 zjnote 的翻译/缓存/术语链；每条是一整句）
        tmap, _cached, err = _translate_texts(
            settings, llm, doc_id, page, ridx, row_src, target=target, force=force)
        for k, r in enumerate(rows):
            tr = str(tmap.get(k) or "").strip()
            # 同一行至少 2 个词才算成句；翻译失败/空 ⇒ 保留原文（不逐词机翻）
            if len(r) < 2 or not tr:
                for i in r:
                    texts[i].setdefault("target", str(texts[i].get("source") or ""))
                    texts[i]["line_preserved"] = True
                continue
            for i in r:
                texts[i]["target"] = tr
                texts[i]["line_group"] = k
                texts[i]["line_source"] = row_src[k]
                texts[i]["line_target"] = tr
                texts[i]["line_hover"] = True
            n_rows += 1; changed = True
        # 未入行的零散词：保留原文（不逐词机翻）
        in_rows = {i for r in rows for i in r}
        for i, t in enumerate(texts):
            if i not in in_rows:
                if not str(t.get("target") or "").strip():
                    t["target"] = str(t.get("source") or "")
                    t["line_preserved"] = True
                changed = True
        reg["texts"] = texts
    if changed:
        _recount_fig_texts(d)
        # 按真实目标重算 stage（line-preserved 也算已有 target，不空转）
        regs = d.get("regions") or []
        tot = sum(len(r.get("texts") or []) for r in regs)
        fill = sum(1 for r in regs for t in (r.get("texts") or []) if str(t.get("target") or "").strip())
        d["stage"] = "translated" if tot and fill == tot else ("recognized" if fill == 0 else "partial")
        try:
            _fill_terms_fields(settings, doc_id, d)
        except Exception:
            pass
        write_sidecar(path, d)
    return {"page": page, "rows": n_rows, "removed_control": n_ctrl, "changed": changed}

def _translate_texts(settings: Settings, llm, doc_id: str, page: int, idx: int,
                     sources: list[str], *, target: str,
                     force: bool = False, explain_note: str = "") -> tuple[dict[int, str], bool, str]:
    """把一个图区里的**标签文本**批量翻成中文（v1.19.0，R18-② 抽出）。

    为什么要单独一步：识别（OCR/吸附）与翻译必须解耦——供应商抖动时，
    OCR 结果要能**独立落盘并返回**，否则用户看到的是"图内文字失败"而不是"已识别、暂无译文"。
    返回 (index→译文, 是否全命中缓存, 错误串)。

    v1.47.0（B3-05 / MC06-H5）：**图内中文标签不再送翻**——判据与正文同源（`translate.is_zh_label`，
    CJK 占比 ≥0.60），这些条目直接 `target=原文`（逐字节），只剩英文/混排标签进一次批量调用；
    整批都是中文时**0 次模型调用**。
    """
    if not sources:
        return {}, True, ""
    _lang = _tr_lang()
    # 中文为主的标签：原样作为"译文"（identity）——不得让模型改写中文
    _zh_map: dict[int, str] = {i: s for i, s in enumerate(sources)
                               if _lang.is_zh_label(s)}
    # v1.53.0（D70 同源）：**纯数字/轴刻度不进翻译**。它们不是自然语言，送模型只会拖慢批次、
    # 甚至让整批超时（DeepSeek p52 的 65 条里大半是 "1 2 3 … 50" 热力图刻度，导致整页 partial）。
    # 直接保留原文（identity），不调用模型；热区是否展示由 D70 的纯数字规则处理。
    import re as _re_num
    _num_re = _re_num.compile(r"^[\d\s.,%()/＋+\-–—:：]+$")
    for _i, _s in enumerate(sources):
        if _i in _zh_map:
            continue
        if _s and _num_re.match(_s.strip()):
            _zh_map[_i] = _s
    _todo = [(i, s) for i, s in enumerate(sources) if i not in _zh_map]
    if not _todo:
        return dict(_zh_map), True, ""
    # v1.52.0：大图区拆批翻译 + 超时自适应二分。
    # 实测 Qwen p59 154 条 / DeepSeek p1 52 条标签单次请求 >60s 超时，整页落成
    # stage=recognized（0 译文）——用户看到"已识别、暂无译文"。每批 ≤24 条，失败且
    # 多条时对半拆分再试；小图区（≤24）仍是单次、提示词逐字节不变。
    try:
        _chunk = int(os.environ.get("ZJNOTE_FIG_TRANSLATE_CHUNK", "24") or 24)
    except Exception:
        _chunk = 24
    _chunk = max(1, min(80, _chunk))
    try:
        _tt = float(os.environ.get("ZJNOTE_FIG_TRANSLATE_TIMEOUT", "90") or 90)
    except Exception:
        _tt = 90.0
    _tt = max(20.0, min(240.0, _tt))
    tmap: dict[int, str] = dict(_zh_map)

    def _run_batch(batch: list[tuple[int, str]], depth: int = 0) -> tuple[dict[int, str], bool, str]:
        _srcs = [t for _i, t in batch]
        payload = json.dumps([{"i": i, "text": t} for i, t in batch], ensure_ascii=False)
        _gl = _figure_glossary(settings, doc_id, _srcs, explain_note=explain_note)
        try:
            with _llm_slot():
                tdata, t_res = llm.chat_json(
                    "figure_ocr",
                    [{"role": "user", "content": prompts.get("FIGURE_TRANSLATE").format(
                        target_lang=(settings.translate.get("languages") or {}).get(target, target),
                        glossary=_gl,
                        abbrev=_figure_abbrev(settings, doc_id, _srcs),
                        payload=payload)}],
                    prompt_version=prompts.version_of("FIGURE_TRANSLATE") + "|" + target,
                    cache_meta={"doc": doc_id, "page": page, "region": idx,
                                "stage": "translate", "chunk": batch[0][0]},
                    use_cache=not force,
                    max_tokens=6000,
                    timeout=_tt,
                )
        except Exception as e:                               # noqa: BLE001
            salv = _salvage_pairs(str(e))
            if salv:
                _miss = [it for it in batch if it[0] not in salv]
                if not _miss:
                    return {**_zh_map, **salv}, False, ""
                if len(batch) > 1 and depth < 3:
                    # 只救回一部分：对未覆盖项继续二分，别把剩余标签直接丢掉。
                    _m_map, _m_c, _m_e = _run_batch(_miss, depth + 1)
                    return ({**_zh_map, **salv, **_m_map}, False, _m_e)
                return {**_zh_map, **salv}, False, ""
            if len(batch) > 1 and depth < 3:
                mid = max(1, len(batch) // 2)
                a_map, a_c, a_e = _run_batch(batch[:mid], depth + 1)
                b_map, b_c, b_e = _run_batch(batch[mid:], depth + 1)
                return ({**a_map, **b_map}, a_c and b_c,
                        "; ".join(x for x in (a_e, b_e) if x)[:240])
            return {}, False, f"{type(e).__name__}: {str(e)[:120]}"
        out_map: dict[int, str] = {}
        items = tdata if isinstance(tdata, list) else (
            (tdata.get("texts") if isinstance(tdata, dict) else []) or [])
        for it in items:
            if isinstance(it, dict) and str(it.get("i", "")).isdigit():
                out_map[int(it["i"])] = str(it.get("text") or "")
        return out_map, bool(getattr(t_res, "cached", False)), ""

    _errs: list[str] = []
    _all_cached = True
    for _off in range(0, len(_todo), _chunk):
        _batch = _todo[_off:_off + _chunk]
        _m, _c, _e = _run_batch(_batch)
        tmap.update(_m)
        _all_cached = _all_cached and _c
        if _e:
            _errs.append(_e)
    if _errs and len(tmap) <= len(_zh_map):
        return dict(_zh_map), False, "; ".join(_errs)[:240]
    if _errs:
        return tmap, False, "; ".join(_errs)[:240]
    if not tmap:
        return dict(_zh_map), _all_cached, ""
    # R6 兜底：术语译名强制回填（确定性、只改 target 字串）
    try:
        _tm = _doc_glossary_terms(settings, doc_id)
        if _tm:
            _hits = _enforce_glossary_terms(sources, tmap, _tm)
            if _hits:
                print(f"[figures] 术语回填 {doc_id} p{page} r{idx}: {_hits} 处", flush=True)
    except Exception:                                            # noqa: BLE001
        pass
    return tmap, bool(_all_cached), ""


def _analyze_region(settings: Settings, llm, doc_id: str, page: int, idx: int,
                    reg: dict, *, target: str, words: list[dict] | None = None,
                    translate: bool = True, force: bool = False,
                    fig_explain: dict | None = None) -> dict | None:
    # v1.23.0（R22-④）：渲染失败**重试一次**再放弃。
    # 旧实现一次异常就 `return None` → 这张卡在 sidecar 里直接消失（界面上"图内文字 0 处"），
    # 而真因可能只是 pypdfium2 在多线程重建时的偶发异常（实测 374 页图区数变少）。
    png = None
    for _attempt in range(2):
        try:
            png = render.crop_png(settings, doc_id, page, reg, dpi=200)
            break
        except Exception as _e:
            if _attempt == 1:
                print(f"[figures] 裁图失败 {doc_id} p{page} idx={idx}: {type(_e).__name__}: {_e}",
                      flush=True)
                return None
            import time as _t
            _t.sleep(0.3)
    if png is None:
        return None
    if len(png) < 2000:            # 空白图，跳过（省钱）
        return None

    base = {"region_id": f"r{idx}", "rect": reg, "reason": reg.get("reason"),
            "crop_meta": reg.get("crop_meta"),
            "texts": [], "error": None,
            # v1.14.0（P2）：**坐标契约**——把裁图用的 rect/dpi/图片 sha 一起写进 sidecar。
            # 前端拿它和版面里的 `b.fig` 比对（IoU≥0.95 才铺热区），不一致就提示"图区已更新，点此重算"。
            # 没有这三个字段时，一旦图区重排，热区就会整体错位到另一块图上（用户看到的"悬停 A 出 B"）。
            "crop_rect": {k: round(float(reg.get(k) or 0), 4) for k in ("x0", "y0", "x1", "y1")},
            "crop_dpi": 200,
            "crop_sha": hashlib.sha1(png).hexdigest()[:16]}
    if not settings.translate.get("figure_enabled", True):
        base["error"] = "图译已在配置中关闭"
        return base
    # v1.19.0（R18-②）：VLM 失败**不再直接返回空区**——记下原因后走本地 OCR 兜底
    # （断网/供应商挂住/预算受限都不该让用户看到"图内文字失败"）。
    data, ocr_res = None, None
    tiles_meta: dict = {}
    if llm is not None:
        try:
            budget.require(settings, llm.conn)
            # v1.29.1：**必须显式给输出预算**。旧调用没传 `max_tokens`，用的是客户端默认值，
            # 密集图（实测 PipeDRAM p4：一张图 60+ 个标签）的 JSON 会被**截断**，
            # `_salvage_items` 只能抢救回完整的对象 —— 于是"大片可见文字没被识别"。
            # 同一张图实测：默认预算下最终只留下 55 条文本；显式 `max_tokens=6000` 时
            # 一次返回 **130 条**（响应 7347 字符）且解析正常。
            # `|m6k` 后缀是**缓存破坏**：旧的截断结果仍带着旧 key，不加就永远复用不到新结果。
            data, ocr_res, tiles_meta = _vlm_ocr_region(
                settings, llm, doc_id, page, idx, reg, png,
                prompt=prompts.get("FIGURE_OCR"),
                prompt_version=prompts.version_of("FIGURE_OCR") + "|m8k|tile",
                translate_target=target)
        except budget.BudgetExceeded as e:
            base["vlm_error"] = f"预算限制：{e.reason}"
        except Exception as e:                                   # noqa: BLE001
            base["vlm_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    else:
        base["vlm_error"] = "未提供 LLM（离线/只识别模式）"
    # 识别过程的审计字段（**不许静默**：截断了多少、切了几片都写进侧车）
    base.update({k: v for k, v in (tiles_meta or {}).items() if k != "items"})
    _caps_cache: dict = {}

    items = data if isinstance(data, list) else (data.get("texts") if isinstance(data, dict) else [])
    cleaned = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        txt = str(it.get("text") or "").strip()
        box = it.get("box")
        if not txt or not (isinstance(box, list) and len(box) == 4):
            continue
        try:
            b = [float(x) for x in box]
        except Exception:
            continue
        cleaned.append({"source": txt, "box": [round(v, 4) for v in b]})
    # v1.37.0 续修（②）：缩写大小写归一（确定性、零编造风险），见 `_fix_acronym_case`。
    try:
        _nfix = _fix_acronym_case(cleaned, _glossary_caps(settings, doc_id))
        if _nfix:
            base["acronym_case_fixed"] = _nfix
    except Exception:
        pass
    if not cleaned:
        # v1.19.0（R18-②）：VLM 没给可用文本 → **本地 OCR 兜底**（不联网也要能画热区）
        base["cached"] = bool(getattr(ocr_res, "cached", False))
        ocr_items = _ocr_only_items(png, reg)
        if ocr_items:
            base["reason"] = (base.get("reason") or "figure") + "|ocr-only"
            base["source"] = "ocr-only"
            base["texts"] = [{"source": it["source"], "target": "", "box": it["box"],
                              "box_page": it["box_page"], "snap": "ocr",
                              "box_fit": "exact", "from_ocr_only": True}
                             for it in ocr_items]
            base["stage"] = "recognized"
            base["untranslated"] = len(base["texts"])
            return base
        return base

    # 翻译（一次调用翻一批，仍走缓存）；v1.19.0：**可以只识别不翻译**（translate=False），
    # 也可以翻译失败但保留识别结果（translation_error 与 error 分开，接口不再因此 500）。
    if translate and llm is not None:
        # B3-07（D9-b）：图内首现短解释（计划由 `docterms.figure_explain_plan` 给出；
        # 单卡重建时用 `by_src` 反查，标签顺序变了也不会把解释挂错条目）。
        tmap, t_cached, t_err = _translate_texts(
            settings, llm, doc_id, page, idx, [c["source"] for c in cleaned],
            target=target, force=force,
            explain_note=str((fig_explain or {}).get("instr") or ""))
        if t_err:
            base["translation_error"] = t_err
        base["cached"] = bool(ocr_res.cached and t_cached)
        base["stage"] = "translated" if not t_err else "recognized"
        base["untranslated"] = 0 if not t_err else len(cleaned)
    else:
        tmap = {}
        base["cached"] = bool(ocr_res.cached)
        base["stage"] = "recognized"
        base["untranslated"] = len(cleaned)

    _by_src = dict((fig_explain or {}).get("by_src") or {})
    for i, c in enumerate(cleaned):
        base["texts"].append({
            "source": c["source"],
            "target": tmap.get(i, ""),
            "box": c["box"],
            "box_page": _to_page_coords(c["box"], reg),
        })
        if c["source"] in _by_src:                  # 这条标签承担了图内首现解释（审计依据）
            base["texts"][-1]["explain"] = [
                {"term": _t, "zh": _z, "note": _n} for (_t, _z, _n) in _by_src[c["source"]]]
    # v1.47.0（B3-05 / MC06-H5）：**图内中文标签**——`target` 逐字节等于原文（identity），
    # 记 `skip_reason="zh"`（侧车字段只增），不调模型、不计入"未译"。
    _lang = _tr_lang()
    _zh_n = 0
    for _t in base["texts"]:
        _src = str(_t.get("source") or "")
        if _lang.is_zh_label(_src):
            _t["target"] = _src
            _t["skip_reason"] = "zh"
            _zh_n += 1
    if _zh_n:
        base["skipped_zh"] = _zh_n
    # v1.14.0（P2）：**吸附到 PDF 词框**——几何真值来自文本层，VLM 只负责"这是什么字"。
    try:
        inside = [w for w in (words or []) if w["x1"] >= reg["x0"] - 0.01
                  and w["x0"] <= reg["x1"] + 0.01 and w["y1"] >= reg["y0"] - 0.01
                  and w["y0"] <= reg["y1"] + 0.01]
        snapped = _snap_to_words(base["texts"], inside)
        # v1.16.0（R14-P2）：词层吸不到的（光栅图几乎全部），用**像素上的真框**兜底：
        # OCR 认得这些标签（离线 rapidocr），拿它的检测框就是精确坐标；OCR 不可用时退回
        # 形态学行带（pixels）。两级都失败才保留 VLM 估算框（前端虚线，明说"估算"）。
        rest = [t for t in base["texts"] if str(t.get("snap")) not in ("words",)]
        loc_stats = {}
        if rest:
            try:
                loc = _labels.locate(rest, png, reg)
                extras = loc.pop("extras", []) or []
                loc_stats = loc
                # v1.16.0（R14-P2b）：OCR 多出来的小标签也要有热区。
                # 译文复用"同文标签"的译文（同一张图里 "Multi-head Attention" 出现 20 次只译一次），
                # 没有可复用的就留空 → 前端只显示原文（总比没有框好，且不糊弄）。
                if extras:
                    by_txt: dict[str, str] = {}
                    srcs: list[str] = []
                    for t in base["texts"]:
                        k = _labels._norm(str(t.get("source") or ""))
                        v = str(t.get("target") or "").strip()
                        if k and v and k not in by_txt:
                            by_txt[k] = v
                        if k:
                            srcs.append(k)
                    seen: set[tuple] = set()
                    added = 0
                    for ex in extras:
                        k = _labels._norm(ex["source"])
                        key = (k, round(ex["box_page"][0], 3), round(ex["box_page"][1], 3))
                        if key in seen:
                            continue
                        seen.add(key)
                        ex["target"] = by_txt.get(k, "")
                        # v1.16.1（R15-②）：OCR 补充的标签常常差一个字母（`Al applications` vs
                        # `AI Applications`），"完全同文"复用会漏掉一大片（实测全库 19.7% 无译文）。
                        # 这里退一步按相似度复用（≥0.72），仍没有再交给后面的"批量补译"。
                        if not ex["target"]:
                            best, best_s = "", 0.0
                            for kk, vv in by_txt.items():
                                sc = _labels._similarity(k, kk)
                                if sc > best_s:
                                    best, best_s = vv, sc
                            if best and best_s >= 0.72:
                                ex["target"] = best
                                ex["reuse"] = round(best_s, 2)
                        base["texts"].append(ex)
                        added += 1
                        if added >= 80:
                            break
                    loc_stats["extra_added"] = added
            except Exception as _le:
                loc_stats = {"error": f"{type(_le).__name__}: {str(_le)[:80]}"}
        # v1.17.0（R16-①）：**同一段文字不要在同一个位置叠两个热区**。
        # 词层吸附与 OCR 检测常各出一条（`6 PSU + 6 BBU` 实测叠了两个），前端会画两个框，
        # 悬停命中谁取决于 DOM 顺序 —— 既浪费条目，也让"悬停→提示"不可预测。
        try:
            prio = {"words": 0, "ocr": 1, "ocr-zoom": 2, "pixels": 3}
            kept: list[dict] = []
            for t in sorted(base["texts"], key=lambda x: prio.get(str(x.get("snap")), 9)):
                bp = t.get("box_page") or []
                if len(bp) != 4:
                    kept.append(t)
                    continue
                dup = False
                for k in kept:
                    kb = k.get("box_page") or []
                    if len(kb) != 4:
                        continue
                    if _labels._norm(k.get("source") or "") != _labels._norm(t.get("source") or ""):
                        continue
                    if _geom.iou(bp, kb) > 0.3:      # P1-4：4 元组形态直接喂唯一实现
                        dup = True
                        break
                if not dup:
                    kept.append(t)
            if len(kept) != len(base["texts"]):
                loc_stats["deduped"] = len(base["texts"]) - len(kept)
                order = {id(t): i for i, t in enumerate(base["texts"])}
                kept.sort(key=lambda t: order.get(id(t), 0))
                base["texts"] = kept
        except Exception:
            pass

        # v1.20.0（R19-①）：**同线碎片合并 + 容器语义显式化**。
        # 用户原话："图片内一句长句会被拆分成多个短句/词…同一行的长句不能离谱拆分"。
        # 上一轮去重只处理"同文本同位置"，处理不了"整句 + 它的各个词"并存（实测 13 处）：
        # 悬停命中的是词（面积小、z-index 高），整句框压在底层几乎点不到 → 读起来断断续续。
        try:
            merged = _merge_line_fragments(base["texts"])
            if merged:
                loc_stats["line_merged"] = merged
        except Exception as _mge:
            loc_stats["line_merge_error"] = f"{type(_mge).__name__}: {str(_mge)[:60]}"
        try:
            _mark_container_sentence(base["texts"])
        except Exception:
            pass
        # v1.26.0（S8 全库 A/B + W35 抓到）：**丢弃"2 字符以内的估算碎片"**。
        # 实测 `ml.moe/switch-transformers… p19`：一长排密集坐标轴标签被 OCR 切成
        # `ry / ml / su / zh / bo / ms / …` 这种 2 字符碎片，又没匹配上任何词层词
        # （snap=vlm/vlm-far）→ 57 条里 37 条是噪声，W35 精确率 35%（<50%）判红。
        # 这类条目对用户没有意义（悬停只显示 "ry"），删掉是**减噪**而不是"少翻"。
        try:
            _before_n = len(base["texts"])
            # v1.29.1：**结构化的单字符标签不许当碎片丢掉**。
            # 上面那条"≤2 字符的 VLM 条目一律删"是给 `ry/ml/su/zh` 这类噪声写的，
            # 可它同时把**阵列图的编号标签**整批删掉了：实测 PipeDRAM p4 因此丢了 **20 条**
            # （`S₃…S₇`、`A₁…A₇`、`B₁…B₇`、`C₂…C₇`、`I1…I7`、`T1…T6`、`G0…G9` 这一整类），
            # 用户看到的正是"图内悬浮块数量不足"。
            # 判据：字母 + 一位数字（含下标 ₀-₉）视为**结构化标签**，保留；其余 ≤2 字符仍删。
            import re as _re1
            _STRUCT1 = _re1.compile(r"^[A-Za-z][0-9\u2080-\u2089]$")

            def _keep_frag(t: dict) -> bool:
                src1 = str(t.get("source") or "").strip()
                if len(src1) > 2 or not str(t.get("snap") or "").startswith("vlm"):
                    return True
                return bool(_STRUCT1.match(src1))

            base["texts"] = [t for t in base["texts"] if _keep_frag(t)]
            if len(base["texts"]) != _before_n:
                loc_stats["dropped_fragments"] = _before_n - len(base["texts"])
        except Exception:
            pass

        # v1.16.1（R15-②）：仍缺译文的标签**批量补译**（去重后一次调用；走长期缓存）。
        # 用户实测 Cnuas p6：51 条热区里 15 条无译文，悬停只出原文 —— 图很清楚，能力不该这么弱。
        try:
            need: list[dict] = []
            seen_txt: set[str] = set()
            for t in base["texts"]:
                src = str(t.get("source") or "").strip()
                if str(t.get("snap")) == "unlocated" or not src:
                    continue
                if str(t.get("target") or "").strip():
                    continue
                # v1.47.0（B3-05）：中文标签不补译（identity 已经填过；防御旧侧车/OCR 新增条目）
                if _lang.is_zh_label(src):
                    t["target"] = src
                    t["skip_reason"] = "zh"
                    continue
                k = _labels._norm(src)
                if not k or k in seen_txt:
                    continue
                seen_txt.add(k)
                need.append({"i": len(need), "text": src})
                if len(need) >= 60:
                    break
            if need and llm is not None:
                tmap: dict[str, str] = {}
                for _round in range(2):          # 最多两轮（模型偶尔只回一部分）
                    if not need:
                        break
                    payload = json.dumps(need, ensure_ascii=False)
                    # 与 `_translate_texts` **同一入口**（含领域表 + 文档表；旧实现这里漏了领域表）
                    _need_txt = [str(x.get("text") or "") for x in need]
                    _gl2 = _figure_glossary(settings, doc_id, _need_txt)
                    # 第四十八轮 P2-C：补译调用同样过模块内 LLM 并发闸门。
                    with _llm_slot():
                        tdata, _tres = llm.chat_json(
                            "figure_ocr",
                            [{"role": "user", "content": prompts.get("FIGURE_TRANSLATE").format(
                                target_lang=(settings.translate.get("languages") or {}).get(target, target),
                                glossary=_gl2,
                                # v1.35.0（P2/M5）：遗留补译也必须看到缩写表，否则补回来的
                                # 还是原样缩写（`KITTI` 这种），等于白花一次调用。
                                abbrev=_figure_abbrev(settings, doc_id, _need_txt),
                                payload=payload)}],
                            prompt_version=prompts.version_of("FIGURE_TRANSLATE") + "|" + target + "|extra",
                            cache_meta={"doc": doc_id, "page": page, "region": idx,
                                        "stage": "extra", "n": len(need)},
                        )
                    got = _collect_translations(tdata, need)
                    tmap.update(got)
                    need = [it for it in need if _labels._norm(it["text"]) not in tmap]
                for t in base["texts"]:
                    if str(t.get("target") or "").strip():
                        continue
                    k2 = _labels._norm(str(t.get("source") or ""))
                    if k2 and k2 in tmap:
                        t["target"] = tmap[k2]
                loc_stats["extra_translated"] = len(tmap)
                loc_stats["extra_left"] = len(need)
        except Exception as _te2:
            loc_stats["extra_translate_error"] = f"{type(_te2).__name__}: {str(_te2)[:70]}"
        precise = sum(1 for t in base["texts"] if str(t.get("snap")) in ("words", "ocr", "pixels", "ocr-zoom"))
        base["snap_stats"] = {"words": len(inside), "texts": len(base["texts"]),
                              "snapped": snapped, "precise": precise, **loc_stats}
    except Exception as e:
        base["snap_stats"] = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
    # v1.37.0 续修（② 收尾）：**缩写大小写归正必须在 OCR 兜底/补充条目之后再做一遍** ——
    # 那些条目是 `labels.locate()` 事后加的（`sSL` 就是 OCR 读出来的），
    # 只在 VLM 结果上跑一次会漏掉它们（实测《AgentSSL》p1 仍残留 "学习（sSL）"）。
    try:
        _caps2 = _caps_cache.get("caps") if isinstance(_caps_cache, dict) else None
        if _caps2 is None:
            _caps2 = _glossary_caps(settings, doc_id)
        if base["texts"]:
            _n2 = _fix_acronym_case(base["texts"], _caps2)
            if _n2:
                base["acronym_case_fixed"] = int(base.get("acronym_case_fixed") or 0) + _n2
    except Exception:
        pass
    return base


def _merge_line_fragments(texts: list[dict], *, min_words: int = 3) -> int:
    """把"整句 + 同线碎片"收敛成一条整句热区，返回被吞掉的碎片数（v1.20.0，R19-①）。

    判据（全部满足）：
      · 整句 L：规范化后 ≥14 字符、≥`min_words` 个词、`box_page` 合法；
      · 碎片 F：与 L **同一行**（中心 y 差 ≤0.006 页高）、F 规范化文本是 L 的**子串**、
        与 L 不是同一条；
      · 碎片合计长度 ≥ 整句长度的 40%（防把"图例里的同名单词"错吞）。
    """
    norm = _labels._norm
    keep: list[dict] = []
    dropped: set[int] = set()
    merged_cnt = 0
    for i, L in enumerate(texts):
        lb = L.get("box_page") or []
        if len(lb) != 4:
            continue
        lraw = str(L.get("source") or "")
        ltxt = norm(lraw)
        if len(ltxt) < 14 or len(lraw.split()) < min_words:
            continue
        ly = (lb[1] + lb[3]) / 2
        frags: list[int] = []
        flen = 0
        for j, F in enumerate(texts):
            if i == j or j in dropped:
                continue
            fb = F.get("box_page") or []
            if len(fb) != 4:
                continue
            if abs((fb[1] + fb[3]) / 2 - ly) > 0.006:
                continue
            ftxt = norm(str(F.get("source") or ""))
            if not ftxt or ftxt == ltxt or ftxt not in ltxt:
                continue
            frags.append(j)
            flen += len(ftxt)
        if len(frags) >= 2 and flen >= 0.4 * len(ltxt):
            for j in frags:
                dropped.add(j)
            L["merged_from"] = len(frags)
            merged_cnt += len(frags)

    # ② 同线**近似重复**合并：同一行、框重叠 ≥50%、文本相似 ≥0.6 的两条（典型是词层与 OCR
    #    各出一条，只差一个 `|`/`1` 之类的 OCR 噪声）→ 只留一条，优先"精确吸附 + 文本更长"的。
    prio = {"words": 0, "ocr-zoom": 1, "ocr": 2, "pixels": 3}
    for i, A in enumerate(texts):
        if i in dropped:
            continue
        ab = A.get("box_page") or []
        if len(ab) != 4:
            continue
        atxt = norm(str(A.get("source") or ""))
        for j in range(i + 1, len(texts)):
            if j in dropped:
                continue
            B = texts[j]
            bb = B.get("box_page") or []
            if len(bb) != 4:
                continue
            if abs((ab[1] + ab[3]) / 2 - (bb[1] + bb[3]) / 2) > 0.006:
                continue
            ix = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0]))
            iy = max(0.0, min(ab[3], bb[3]) - max(ab[1], bb[1]))
            small = max(1e-9, min((ab[2] - ab[0]) * (ab[3] - ab[1]),
                                 (bb[2] - bb[0]) * (bb[3] - bb[1])))
            if (ix * iy) / small < 0.5:
                continue
            btxt = norm(str(B.get("source") or ""))
            if not atxt or not btxt:
                continue
            sim = _labels._similarity(atxt, btxt)
            if sim < 0.6:
                continue
            # 选留哪一条：更精确的 snap 优先；同级看文本长度（长的那条信息更全）
            a_key = (prio.get(str(A.get("snap")), 9), -len(atxt))
            b_key = (prio.get(str(B.get("snap")), 9), -len(btxt))
            if b_key < a_key:
                A, ab, atxt = B, bb, btxt      # 换成更好的那条作为"留"
                dropped.add(i)
            else:
                dropped.add(j)
            merged_cnt += 1
            A["merged_from"] = int(A.get("merged_from") or 0) + 1
    for k, t in enumerate(texts):
        if k not in dropped:
            keep.append(t)
    if dropped:
        texts[:] = keep
    return merged_cnt


def _mark_container_sentence(texts: list[dict]) -> None:
    """给每条热区打 `container` / `sentence` 标记（前端据此决定是否降级为不可点容器）。

    规则（v1.20.0）：A 只有在"几何上包含 B（B 面积 ≥97% 落在 A 内）**且 B 的文本不是 A 的子串**"
    时才算容器——那才是真容器（比如图里一个绘图区框住了若干独立标签）。
    如果 B 是 A 的子串，那 A 就是**整句**，必须可悬停（旧规则会把它降级成 pointer-events:none，
    于是"长句框在最下层，看不到"）。
    """
    norm = _labels._norm
    boxes = [t.get("box_page") or [] for t in texts]
    for i, A in enumerate(texts):
        ab = boxes[i]
        if len(ab) != 4:
            continue
        araw = str(A.get("source") or "")
        atxt = norm(araw)
        aw, ah = ab[2] - ab[0], ab[3] - ab[1]
        A["sentence"] = len(araw.split()) >= 6
        A["container"] = False
        if aw <= 0 or ah <= 0:
            continue
        for j, B in enumerate(texts):
            if i == j:
                continue
            bb = boxes[j]
            if len(bb) != 4:
                continue
            ix = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0]))
            iy = max(0.0, min(ab[3], bb[3]) - max(ab[1], bb[1]))
            b_area = (bb[2] - bb[0]) * (bb[3] - bb[1])
            if b_area <= 0:
                continue
            if (ix * iy) / b_area < 0.97:
                continue
            btxt = norm(str(B.get("source") or ""))
            if btxt and btxt in atxt:      # B 是整句的一部分 → A 是整句，不是容器
                continue
            A["container"] = True
            A["sentence"] = False
            break


def _collect_translations(tdata, need: list[dict]) -> dict[str, str]:
    """解析补译响应（容忍三种常见形态，全部按**归一化原文**建索引）。

    实测坑（v1.16.1）：`FIGURE_TRANSLATE` 的约定是"每项保留原 box，`text` 换成译文"，
    而旧解析只认 `target/zh/text_zh` → 译文全丢（补译后仍有 83 条空，门禁 W39 立刻抓到）。
    """
    out: dict[str, str] = {}
    items = tdata if isinstance(tdata, list) else (
        (tdata or {}).get("texts") if isinstance(tdata, dict) else [])
    for pos, it in enumerate(items or []):
        if not isinstance(it, dict):
            continue
        tr = str(it.get("target") or it.get("zh") or it.get("text_zh") or "").strip()
        if not tr:
            v = str(it.get("text") or "").strip()
            src0 = str(it.get("source") or "").strip()
            if v and (not src0 or _norm_key(v) != _norm_key(src0)):
                tr = v                      # 该 prompt 把译文放在 `text` 里
        if not tr:
            continue
        key = None
        i = it.get("i")
        if isinstance(i, int) or (isinstance(i, str) and str(i).isdigit()):
            k = int(i)
            if 0 <= k < len(need):
                key = _norm_key(need[k]["text"])
        if key is None and it.get("source"):
            key = _norm_key(str(it["source"]))
        if key is None and it.get("box") and len(need) == len(items):
            key = _norm_key(need[pos]["text"])
        if key is None and pos < len(need):
            key = _norm_key(need[pos]["text"])
        if key:
            out[key] = tr
    return out


def _norm_key(t: str) -> str:
    """补译结果的索引键（与 labels 的归一化口径一致：去标点、小写、去空白）。"""
    import re as _re
    return _re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (t or "").lower())


def _norm_text(t: str) -> str:
    import re as _re
    t = (t or "").lower()
    t = _re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", t)
    return t


def _words_in_region(settings: Settings, doc_id: str, page: int,
                     rect: dict) -> list[dict]:
    """取图区内、**页面归一化坐标**的词框（pdfplumber 词级真值）。"""
    from labs_core import files as F
    pdf = F.pdf_path(settings, *F.split_doc_id(doc_id))
    if not pdf:
        return []
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf)) as doc:
            pg = doc.pages[page - 1]
            W, H = float(pg.width), float(pg.height)
            pad = 0.01
            out = []
            for w in pg.extract_words(keep_blank_chars=False, use_text_flow=False,
                                      x_tolerance=1.5, y_tolerance=2):
                x0, x1 = float(w["x0"]) / W, float(w["x1"]) / W
                y0, y1 = float(w["top"]) / H, float(w["bottom"]) / H
                if (x1 < rect["x0"] - pad or x0 > rect["x1"] + pad
                        or y1 < rect["y0"] - pad or y0 > rect["y1"] + pad):
                    continue
                out.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "text": str(w["text"])})
            out.sort(key=lambda w: (round(w["y0"], 3), w["x0"]))
            return out
    except Exception:
        return []


def _snap_to_words(texts: list[dict], words: list[dict]) -> int:
    """把每条 VLM 文字**按文本匹配**吸附到连续词串上（v1.14.0，P2 根因修复）。

    为什么这么做：VLM 给的是"大致框"（实测中位偏移 48px/1200px 页宽），而图里的标签本来
    就在 PDF 文本层里、坐标是**精确**的。用文本把它对到真实词框上，热区就能像素级贴合，
    且**不依赖 VLM 的定位精度**（VLM 只负责"这段是什么字"）。
    返回吸附成功的条数。

    v1.15.0（R13-②）：**吸附必须就近**。用户报过"悬停 A 弹出 B"——实测 2609.36111 p3
    的标签 `1`（VLM 框只有 3% 页宽）被吸到 21% 页宽的一串词上（`snap_ratio` 还是 1.0），
    因为单字符 target 能"匹配"到图里任何位置。现在加三道闸：
      · 吸附后的中心必须离 VLM 框中心不远（≤12% 页宽 / 16% 页高）；
      · 吸附后的宽度不得比原框宽 4 倍以上（且 ≥1 字符的 target 最多放宽到 14% 页宽）；
      · 单字符/双字符 target（`1`、`a`、`(b)`）只允许落在**单个词**上、且离原框 ≤5%。
    """
    import difflib
    if not words or not texts:
        return 0
    n = 0
    used: set[int] = set()
    for t in texts:
        target = _norm_text(str(t.get("source") or ""))
        if not target:
            continue
        ob = t.get("box_page") or []
        ocx = (float(ob[0]) + float(ob[2])) / 2 if len(ob) == 4 else None
        ocy = (float(ob[1]) + float(ob[3])) / 2 if len(ob) == 4 else None
        ow = (float(ob[2]) - float(ob[0])) if len(ob) == 4 else 0.0
        short = len(target) <= 2
        best, best_i, best_j, best_r = None, -1, -1, 0.0
        for i in range(len(words)):
            acc = ""
            for j in range(i, min(i + 8, len(words))):
                acc += _norm_text(words[j]["text"])
                if not acc:
                    continue
                if acc == target:
                    ratio = 1.0
                elif acc.startswith(target) or target.startswith(acc):
                    ratio = 0.95
                else:
                    ratio = difflib.SequenceMatcher(None, acc, target).ratio()
                if ratio > best_r:
                    best_r, best_i, best_j = ratio, i, j
                if len(acc) > len(target) + 6:
                    break
        if best_r >= 0.82 and best_i >= 0 and any(k not in used for k in range(best_i, best_j + 1)):
            seg = words[best_i:best_j + 1]
            box = [round(min(w["x0"] for w in seg), 4), round(min(w["y0"] for w in seg), 4),
                   round(max(w["x1"] for w in seg), 4), round(max(w["y1"] for w in seg), 4)]
            ok = True
            if ocx is not None:
                bw = box[2] - box[0]
                pad = 0.04                      # VLM 框中位偏 4% 页宽，膨胀后再看是否相交
                near = (box[0] <= float(ob[2]) + pad and box[2] >= float(ob[0]) - pad
                        and box[1] <= float(ob[3]) + pad and box[3] >= float(ob[1]) - pad)
                if short:                       # `1`/`a`/`(b)`：单个词、且落在原框附近
                    ok = bool(near and len(seg) == 1)
                else:
                    ok = bool(near and bw <= max(0.10, ow * 4.0))
            if not ok:
                t["snap"] = "vlm-far"          # 吸到的词太远/太大 ⇒ 保留 VLM 框，别乱指
                continue
            t["box_page"] = box
            t["snap"] = "words"
            t["snap_ratio"] = round(best_r, 2)
            used.update(range(best_i, best_j + 1))
            n += 1
        else:
            t["snap"] = "vlm"
    return n


def _to_page_coords(box: list[float], reg: dict) -> list[float]:
    """裁剪内坐标 → 页面归一化坐标（前端热区定位用）。

    第四十八轮 P1-4（扫描 B1）：**出口必须 clamp**。
    旧实现只做 `round(reg.x0 + box[0]*w, 4)`，不查范围：VLM/OCR 的 box 越界（实测侧车里
    `box` 最大到 1.8）时就会产出 >1 或 <0 的 `box_page` 落进 sidecar；前端只接受
    `[-0.01,1.01]`（`index.js:1334`）⇒ 这类热区在页面上**静默消失**，而后端还以为数据合法。

    公式与钳制唯一实现在 `geom.page_from_reg_box`；对**落在 [0,1] 内的输出逐位不变**
    （真实侧车 386559 个在域坐标对拍 max|Δ|=0），只有越界坐标被收到边界。
    """
    return _geom.page_from_reg_box(box, reg, clamp=True, ndigits=4)


# ---------------------------------------------------------------------------
# F2（v1.12.0）：图区裁剪图**入库**（持久文件，不是 cache）
# ---------------------------------------------------------------------------

_RO_TMP_ROOT: Path | None = None


def _ro_tmp_root() -> Path:
    """只读区间的裁图暂存根（P1-1b，第四十八轮）。

    语义：`write=False` 的调用链**照算不照写** —— 需要"当前矩形对应的裁图字节"时渲到
    这里，绝不碰真库 `data/figures`。约束：
      · **有界**：每进程只有一个根目录（旧实现每次 `mkdtemp` 漏一个，无上限）；
      · **自清**：`atexit` 删根；创建时再顺手清掉本前缀下的残留目录：
        pid 已死 ⇒ 立刻删（`kill -9` 时 atexit 不跑，靠这一条兜住）；
        名字里没有 pid 的旧格式（修复前的 `zjnote-ro-<随机>`）⇒ 只删超 2 小时的。
    """
    global _RO_TMP_ROOT
    if _RO_TMP_ROOT is not None:
        return _RO_TMP_ROOT
    import atexit
    import shutil as _sh
    import tempfile as _tmp
    import time as _t
    root = Path(_tmp.mkdtemp(prefix=f"zjnote-ro-{os.getpid()}-"))
    _RO_TMP_ROOT = root
    try:                                     # 清残留（只认本前缀，且绝不碰活着的进程）
        _now = _t.time()
        for _p in Path(_tmp.gettempdir()).glob("zjnote-ro-*"):
            try:
                if not _p.is_dir() or _p == root:
                    continue
                _old = _now - _p.stat().st_mtime > 7200
                try:
                    _pid = int(_p.name.split("-")[2].split("_")[0])
                except (ValueError, IndexError):
                    _pid = None
                if _pid is not None:
                    if _pid == os.getpid() or Path(f"/proc/{_pid}").exists():
                        continue             # 那个进程还在跑，别动它的暂存
                elif not _old:
                    continue                 # 旧格式无名 pid：只在超时后清
                _sh.rmtree(_p, ignore_errors=True)
            except OSError:
                # r48-silent-ok: 只读暂存目录清理（尽力而为；目录名含 pid，进程结束 atexit 再兜底）
                continue
    except Exception:
        # r48-silent-ok: 只读暂存的旧目录清扫失败不影响本次只读计算；atexit 会兜底删 root
        pass
    atexit.register(lambda: _sh.rmtree(root, ignore_errors=True))
    return root


def crop_region(settings: Settings, doc_id: str, page: int, idx: int, rect: dict,
                *, dpi: int = 180, write: bool = True) -> Path:
    """把图区裁成 PNG 落到 `data/figures/<doc>/p<page>_<idx>.png` 并返回路径。

    为什么入库而不是每次请求现裁：图卡是**阅读内容**的一部分，需要稳定 URL
    （可缓存、可离线、可校验 sha）；cache 目录会被环境清理，且文件名里带 rect 哈希，
    rect 微调就换 URL，浏览器缓存全失效。
    幂等：文件存在即复用（同一 doc/page/idx/rect 不重复渲染）。

    `write=False`（P1-1 隔离）：**不落盘**。文件已存在且矩形一致 → 原样复用；
    否则内存渲染后写到一个 `/tmp` 同名文件（保证调用方 `read_bytes`/`stat`/`name` 仍可用），
    绝不写真库 `data/figures` 与 `data/render`。
    """
    safe = doc_id.replace("/", "__")
    out = settings.data_dir / "figures" / safe / f"p{page}_{idx}.png"
    stamp = out.with_suffix(".rect")
    sig = json.dumps({k: rect.get(k) for k in ("x0", "y0", "x1", "y1")}, sort_keys=True)
    if out.exists() and stamp.exists():
        try:
            if stamp.read_text(encoding="utf-8").strip() == sig:
                return out
        except OSError:
            pass
    _effective = write and not _writes.readonly_active()
    png = render.crop_png(settings, doc_id, page, rect, dpi=dpi, write=_effective)
    if not _effective:
        # P1-1b（第四十八轮）：只读区间渲到**进程级有界暂存目录**。
        # 旧实现每次 `tempfile.mkdtemp(prefix="zjnote-ro-")` 漏一个新目录（只读回归/度量
        # 每渲染一张卡就多一个，无上限）。现在整进程共用一个根，退出时 atexit 清理；
        # 叶子名仍是 `<safe>/p{page}_{idx}.png` —— 调用方会把 `Path.name` 写进 `fig.img`，
        # 名字必须与写模式**逐字节一致**。
        _tmpout = _ro_tmp_root() / safe / out.name
        _tmpout.parent.mkdir(parents=True, exist_ok=True)
        _tmpout.write_bytes(png)
        return _tmpout
    out.parent.mkdir(parents=True, exist_ok=True)
    # v1.30.0（P0d）：**原子写**。卡图会被原地重渲（同名新内容），而读它的人有两个：
    # ① 前端 `<img src=...&v=img_sha>`；② `/api/v1/doc/figure_img` 与度量脚本。
    # `write_bytes` 先截断再写，中间的毫秒里读到的是**半截 PNG** → 前端拿到坏图、
    # `img_sha` 与实际字节不一致（"旧图配新题注"/"图区与版面两次比对都不一致"的典型现场）。
    # 侧车写盘在 v1.29.1 已改成"临时文件 + os.replace"，这里把卡图也对齐。
    import os as _os
    tmp = out.with_suffix(".png.tmp")
    try:
        tmp.write_bytes(png)
        _os.replace(tmp, out)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        out.write_bytes(png)             # 极端情况下退回直写（不因原子化失败而丢图）
    try:
        stamp.write_text(sig, encoding="utf-8")
    except OSError:
        pass
    return out


def looks_like_figure(png_path: Path, *, min_ink: float = 0.004,
                      max_ink: float = 0.75) -> tuple[bool, dict]:
    """裁图"像不像一张图"的硬检查（v1.12.0 视觉复核 FAIL 修复）。

    为什么需要：几何门槛只能拦住"太扁"，拦不住"裁到一片空白/一条分隔线"——
    2609.30914 p4 那条 3.4% 页高的横带裁出来是一张 2.5KB 的纯白细条，
    却被当成"跨栏大图"渲染，视觉专员判阻断。这里直接看像素：
      - 墨迹率（灰度 <200 的占比）落在 [min_ink, max_ink]：太低=空白，太高=黑块；
      - 长宽比不得 >6（横幅式的分隔线/页眉切条一律不要）。
    返回 (ok, 量测字典)；量测进 `fig.check` 便于门禁/排查。
    """
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(png_path).convert("L")
        a = np.asarray(im)
        h, w = a.shape[:2]
        ink = float((a < 200).mean())
        ratio = (w / h) if h else 999.0
        ok = (ink >= min_ink) and (ink <= max_ink) and ratio <= 6.0 and w >= 80 and h >= 60
        return ok, {"ink": round(ink, 4), "w": int(w), "h": int(h),
                    "aspect": round(ratio, 2), "ok": ok}
    except Exception as e:                       # 量不了就放行（不让量测故障阻断阅读）
        return True, {"error": f"{type(e).__name__}: {str(e)[:60]}"}


def img_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# ---------------------------------------------------------------------------
# B3-06（R6）：图内 **stale 判定 + 只重译 texts 的自动补译**
# ---------------------------------------------------------------------------
#
# 真库现场（MC-06 H1/H3）：119 篇同时有术语表与图内译文，其中 8 篇图内 `target` 全部
# 早于术语表（= 当年裸翻）+ 10 篇部分裸翻；术语表建/换之后**没有任何路径**会补。
# B3-04/B3-03 给正文补了 `docterms.retranslate_stale`；图内这条（B3-06）与它同纪律：
#   · 判据只读侧车 + 术语表指纹（毫秒级，不读版面、不 OCR）；
#   · 补译**只改 `texts[].target`/`explain`**，几何（rect/box/crop_rect/manifest）一字不动；
#   · 预算（`budget_pages`）、可撤销（`should_stop`）、失败逐页可见（`errors`/`failed`）、
#     审计可落盘（`audit_dir`，先开文件再动数据）；
#   · 读路径（`/doc/figures`）只**投递后台 jobs 任务**（不阻塞、不落盘语义不变），
#     预览路径（`persist=False`）不投递；只读区间不派。

def _fig_sidecar_iter(settings: Settings, doc_id: str, *, target: str = "zh"):
    """按页序产出 `(page, data, path)`（只读；坏文件跳过——损坏自愈由 `repair_missing_sidecars` 管）。"""
    root = Path(settings.data_dir) / "figures" / doc_id.replace("/", "__")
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
        except (TypeError, ValueError):                          # r48-silent-ok: 页码坏 ⇒ 这一页不判 stale（不是数据丢失）
            continue
        if page > 0:
            yield page, d, f


def stale_figure_pages(settings: Settings, doc_id: str, *, limit: int = 0,
                       target: str = "zh") -> list[dict]:
    """**术语表建/换后应补译**的图页（毫秒级、只读、不读版面、不 OCR）。

    一页命中任一即列入（`reasons` 给出全部命中项）：
      ① `terms_sig` 与当前文档术语表指纹不同 —— 按旧版/无术语表翻的（真库 8/119 裸翻就是它）；
      ② `glossary_ver` 与当前术语模型版本不同 —— 术语表重建（note/译名规则可能变）。
    前提：**当前文档有术语表**（`sig != ""`）；没有表时返回 `[]`（此时该做的是先建表，
    而不是在裸翻页上反复重译）。单页自动补译最多 `FIG_STALE_MAX_ATTEMPTS` 次；术语表
    再次变化（sig 变）后允许新一轮重试（`stale_sig` 记录上次补译时的指纹）。
    """
    cur = _terms_sig(settings, doc_id)
    if not cur:
        return []
    gv = _glossary_ver(settings, doc_id)
    out: list[dict] = []
    for page, d, path in _fig_sidecar_iter(settings, doc_id, target=target):
        regions = d.get("regions") or []
        has_text = any(str(t.get("source") or "").strip()
                       for r in regions for t in (r.get("texts") or []))
        if not has_text:
            continue          # 这一页没有任何图内文字：没有术语可补
        reasons: list[str] = []
        if str(d.get("terms_sig") or "") != cur:
            reasons.append("terms_sig")
        if gv and str(d.get("glossary_ver") or "") != gv:
            reasons.append("glossary_ver")
        if not reasons:
            continue
        attempts = int(d.get("retranslate_attempts") or 0)
        if attempts >= FIG_STALE_MAX_ATTEMPTS and str(d.get("stale_sig") or "") == cur:
            continue          # 补到上限仍 stale，且术语表没再变：不再重复烧钱（仍可见于图鉴/报告）
        out.append({"doc_id": doc_id, "page": page, "reasons": reasons,
                    "terms_sig": str(d.get("terms_sig") or ""),
                    "glossary_ver": str(d.get("glossary_ver") or ""),
                    "attempts": attempts, "file": str(path)})
        if limit and len(out) >= int(limit):
            break
    return out


def _recount_fig_texts(data: dict) -> None:
    """补译后按**真实数据**重算 stats/stage（只碰文本层，不动几何/manifest）。"""
    try:
        texts = [t for r in data.get("regions") or [] for t in (r.get("texts") or [])]
        tot = len(texts)
        fill = sum(1 for t in texts if str(t.get("target") or "").strip())
        st = data.setdefault("stats", {})
        st["texts"] = tot
        st["translated"] = fill
        st["untranslated"] = tot - fill
        prose = [t for t in texts if t.get("kind") == "prose"
                 and str(t.get("source") or "").strip()]
        miss = [t for t in prose if not str(t.get("target") or "").strip()]
        data["prose_total"] = len(prose)
        data["prose_missing"] = len(miss)
        for r in data.get("regions") or []:
            rt = r.get("texts") or []
            if not rt:
                continue
            rf = sum(1 for t in rt if str(t.get("target") or "").strip())
            r["untranslated"] = len(rt) - rf
            r["stage"] = ("translated" if rf == len(rt)
                          else ("recognized" if rf == 0 else "partial"))
        data["stage"] = ("translated" if tot and fill == tot
                         else ("recognized" if fill == 0 else "partial"))
    except Exception:                                            # noqa: BLE001
        pass


def retranslate_stale_figures(settings: Settings, llm, doc_id: str, *,
                              budget_pages: int = 0, target: str = "zh",
                              should_stop=None, progress=None,
                              audit_dir: Path | str | None = None) -> dict:
    """把**应补译的图页**按当前术语表重译（**只重译图内 texts，不动几何**）。

    返回 `{doc_id, stale, retranslated, failed, stale_left, errors, cancelled, audit, ok}`。
    纪律（与 `docterms.retranslate_stale` 同）：
      · **预算内**：`budget_pages` 限页数（0=全部）；
      · **可撤销**：`should_stop()` 为真即停（页边界），已补的页保留；
      · **失败可见**：逐页 `errors`，并在侧车上记 `stale_error`/`retranslate_attempts`；
      · **审计可落盘**：`audit_dir` 给定时**先开审计文件再动数据**（打不开 ⇒ 中止，一页都不写）。
    """
    say = progress or (lambda *_a, **_k: None)
    todo = stale_figure_pages(settings, doc_id, limit=budget_pages, target=target)
    out = {"doc_id": doc_id, "stale": len(todo), "retranslated": 0, "failed": 0,
           "stale_left": 0, "errors": [], "cancelled": False, "audit": "", "ok": True,
           "pages": []}
    if not todo:
        return out
    if _writes.readonly_active():
        out["ok"] = False
        out["error"] = "只读区间不补译（隔离/试算不写用户数据）"
        return out
    audit_path: Path | None = None
    fh = None
    if audit_dir is not None:
        adir = Path(audit_dir) / "audit"
        try:
            adir.mkdir(parents=True, exist_ok=True)
            audit_path = adir / f"figterms-stale-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            fh = open(audit_path, "a", encoding="utf-8")
        except Exception as e:                                   # noqa: BLE001
            out["ok"] = False
            out["error"] = (f"审计文件不可写（已中止，未改任何图内译文）："
                            f"{type(e).__name__}: {e}")
            return out
    cur = _terms_sig(settings, doc_id)
    gv = _glossary_ver(settings, doc_id)
    try:
        for item in todo:
            if should_stop and should_stop():
                out["cancelled"] = True
                break
            page = int(item["page"])
            path = Path(item["file"])
            attempts0 = int(item.get("attempts") or 0)
            try:
                data = json.loads(path.read_text(encoding="utf-8")) or {}
                if not isinstance(data, dict):
                    raise ValueError("侧车不是 JSON 对象")
                regions = data.get("regions") or []
                # 图内首现解释的计划：跨区/跨页去重都在 docterms 里（正文/sidecar 单一来源）
                _dt = _docterms()
                plan = _dt.figure_explain_plan(settings, doc_id, page, regions, target=target)
                n_fill = 0
                for ridx, reg in enumerate(regions):
                    texts = reg.get("texts") or []
                    sources = [str(t.get("source") or "") for t in texts]
                    if not any(sources):
                        continue
                    _ri = _geom.region_idx(reg.get("region_id"))
                    slot = plan.get(int(ridx) if _ri is None else int(_ri)) or {}
                    tmap, _cached, t_err = _translate_texts(
                        settings, llm, doc_id, page,
                        int(ridx) if _ri is None else int(_ri), sources,
                        target=target, force=True,
                        explain_note=str(slot.get("instr") or ""))
                    if t_err:
                        raise RuntimeError(f"r{ridx} 翻译失败：{t_err}")
                    for ti, t in enumerate(texts):
                        v = str(tmap.get(ti) or "").strip()
                        if v:
                            t["target"] = v
                            n_fill += 1
                    for ti, items in (slot.get("texts") or {}).items():
                        if 0 <= int(ti) < len(texts):
                            texts[int(ti)]["explain"] = [
                                {"term": _t, "zh": _z, "note": _n} for (_t, _z, _n) in items]
                _recount_fig_texts(data)
                # 侧车只**新增/覆盖**术语与补译审计字段；regions/texts/box/crop_rect/manifest 不动
                data["terms_sig"] = cur
                data["glossary_ver"] = gv
                data["terms_pending"] = False
                data["fig_terms_ver"] = FIG_TERMS_VER
                data["retranslate_attempts"] = attempts0 + 1
                data["stale_retried_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                data["stale_reasons"] = list(item["reasons"])
                data["stale_sig"] = cur
                data.pop("stale_error", None)
                write_sidecar(path, data)
                out["retranslated"] += 1
                out["pages"].append(page)
                if fh is not None:
                    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "figterms",
                           "doc_id": doc_id, "page": page,
                           "reasons": list(item["reasons"]),
                           "before": {"terms_sig": item.get("terms_sig"),
                                      "glossary_ver": item.get("glossary_ver"),
                                      "retranslate_attempts": attempts0},
                           "after": {"terms_sig": cur, "glossary_ver": gv,
                                     "retranslate_attempts": attempts0 + 1,
                                     "filled": n_fill}}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                say(f"补译图内文字 {doc_id} p{page}（{'+'.join(item['reasons'])}）")
            except Exception as e:                               # noqa: BLE001
                out["failed"] += 1
                msg = f"{doc_id} p{page}: {type(e).__name__}: {str(e)[:120]}"
                out["errors"].append(msg)
                # 失败也留痕并计数（否则每次读路径都会重复烧同一页的钱）
                try:
                    d2 = json.loads(path.read_text(encoding="utf-8")) or {}
                    if isinstance(d2, dict):
                        d2["retranslate_attempts"] = attempts0 + 1
                        d2["stale_retried_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        d2["stale_sig"] = cur
                        d2["stale_error"] = msg[:300]
                        write_sidecar(path, d2)
                except Exception:                                # noqa: BLE001
                    pass
                say(f"补译图内文字失败 {msg}")
        out["stale_left"] = len(stale_figure_pages(settings, doc_id, target=target))
        out["ok"] = out["failed"] == 0 and not out["cancelled"]
        out["audit"] = str(audit_path) if fh is not None else ""
    finally:
        if fh is not None:
            try:
                fh.flush()
                os.fsync(fh.fileno())
                fh.close()
            except Exception:                                    # noqa: BLE001  r48-silent-ok: 审计句柄关闭失败不影响已 flush 的行
                pass
    return out


# v1.47.0（B2 收口）：**读层不得 import API 层**（labs-reading 独立发布红线）。
# 后台任务投递由 API 层在启动时注入（`set_jobs_backend`），本模块只调用已注册的钩子。
_JOBS_BACKEND: dict = {}


def set_jobs_backend(*, submit_dedup=None, should_stop=None, progress=None) -> None:
    """由 API 层注入 jobs 钩子（figures 不 import zjnote.api，保持分层干净）。"""
    if submit_dedup is not None:
        _JOBS_BACKEND["submit_dedup"] = submit_dedup
    if should_stop is not None:
        _JOBS_BACKEND["should_stop"] = should_stop
    if progress is not None:
        _JOBS_BACKEND["progress"] = progress


def maybe_retranslate_stale(settings: Settings, doc_id: str, *, target: str = "zh",
                            budget_pages: int = 6) -> dict:
    """**读路径**触发图内 stale 补译（B3-06）：只投递后台 jobs 任务，不阻塞请求。

    返回 `{job_id} | {skipped} | {error}`。纪律：
      · 本次请求**不落盘**（投递任务 ≠ 写侧车；任务自己在任务线程里写，可撤销、失败可见）；
      · 预览路径（`persist=False`）**不要调用**（本函数只被 `translate=true` 的读路径调）；
      · 只读区间 / 文档术语表关闭 / 没有术语表 / 没有 stale 页 → `skipped`（零成本）；
      · 同篇 180 s 内幂等（`jobs.submit_dedup`）——翻页/预取不会重复烧钱；
      · 任务可 `jobs.request_cancel(job_id)` 撤销（页边界停）。
    """
    try:
        if _writes.readonly_active():
            return {"skipped": "只读区间不派后台补译"}
        _dt = _docterms()
        if not _dt.enabled(settings):
            return {"skipped": "文档术语表关闭"}
        if not _terms_sig(settings, doc_id):
            return {"skipped": "没有文档术语表"}
        if not stale_figure_pages(settings, doc_id, limit=1, target=target):
            return {"skipped": "没有 stale 图页"}
        _submit = _JOBS_BACKEND.get("submit_dedup")
        _should_stop = _JOBS_BACKEND.get("should_stop") or (lambda: False)
        _progress = _JOBS_BACKEND.get("progress") or (lambda *a, **k: None)
        if _submit is None:
            return {"skipped": "未注入 jobs 后端（API 层未启动）"}

        def _run() -> dict:
            llm = None
            try:
                from labs_llm.client import LLM
                llm = LLM(settings)
                return retranslate_stale_figures(
                    settings, llm, doc_id, budget_pages=budget_pages, target=target,
                    should_stop=_should_stop,
                    progress=lambda msg="", **_kw: _progress(msg=str(msg or "")))
            finally:
                try:
                    if llm is not None and hasattr(llm, "close"):
                        llm.close()
                except Exception:                                # noqa: BLE001  r48-silent-ok: 关闭失败不影响任务结果
                    pass

        jid, deduped = _submit(
            f"figterms:{doc_id}", _run,
            dedup_key=f"figterms:{doc_id}", dedup_ttl_s=180.0,
            job_key=f"figterms:{doc_id}")
        return {"job_id": jid, "deduped": bool(deduped)}
    except Exception as e:                                       # noqa: BLE001
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}
