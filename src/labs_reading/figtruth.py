"""图区真值层（v1.28.0，P2-R1'）：**从 PDF 元数据直接取"图在哪"，不靠文字空隙反推**。

## 为什么必须新增这一层

v1.27.0 的图区来源全部建立在"文字/块角色"这个代理上（`figures.detect_regions` 的
image / band / vector 三路 + `figfind` 的像素与图元提议）。一旦**图内没有文字层**
（栅格截图）或**图内标签被误判成正文**（矢量图），真图就整块丢失，题注只能绑到相邻正文块，
于是"正文被当成图"。用户 2026-11-09 报的两页就是这两类：

* `math.optimization/2609.30914` p6：Fig.2 是一张 **embedded image**，
  PyMuPDF 明确给出 `image xref=167 rect=(0.080,0.187)-(0.490,0.399)`；
  但我们的块表里那一带**一个块都没有**（左栏 y0.17–0.41 文字词数 = 0）→ 图区漏检 → 卡落到正文上。
* `ml.efficiency/2609.30998` p6：Fig.5 的墨迹是 **1450 条矢量路径，集中在 y0.55–0.77**，
  题注在 y0.741–0.764；卡却绑到了题注**下方** y0.77–1.0（标题+正文+页码）。

`zjnote/reading/` 全层此前 **0 处** `fitz.get_images / get_image_rects / get_drawings`
（只有 `qa/` 用 fitz）——这就是根因：**放着权威元数据不用，去猜**。

## 本模块给什么

`page_truth(settings, doc_id, page)` → 一组**归一化**真值区域：

| 字段 | 含义 |
|---|---|
| `x0 y0 x1 y1` | 归一化坐标（0–1，与 `figures._norm_rect` 同口径） |
| `kind` | `raster`（embedded image）/ `vector`（图元聚类） |
| `n_img` / `n_path` | 该区域内的位图数量 / 矢量路径条数 |
| `grid_like` | 是否像表格网格（大量水平+垂直长直段），供上层区分"图/表" |
| `area` | 归一化面积 |

设计原则（对应"泛化"红线的第 1、2 条）：
1. **只用 PDF 自身的事实**（位图 xref 的渲染矩形、矢量路径的绘制矩形），不依赖本项目的块角色，
   也不含任何按论文/页号的特例；
2. 参数（聚类间距、最小面积、线宽阈值）全部是**版面几何量**，与具体论文无关；
3. 允许"多块拼一张图"（一页 8 张小位图 / 一张大图被拆成 4 个位图块都能聚成一个区域）。

⚠️ 本模块只产出"真值"，**不做取舍**：一张图认不认、绑不绑题注，仍由 `figbind`/`figscore` 决定。
"""
from __future__ import annotations

import re

import math
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F

# ---- 几何参数（版面量，与论文无关）-----------------------------------------
MERGE_GAP_PT = 14.0        # 图元聚类的间隙（pt）：同一次排版里的小间距合并
# v1.28.0（第五轮，P2-R1''）：**结构墨迹 / 小字形**的分界（pt）。
# 事故：PipeDRAM p3 图上方的正文行里，圈号字形（ⓑ/③，约 7.8×7.8pt）本身就是矢量绘制，
# 与图顶同处一个 y 带 → 被聚类进真值 bbox → 真值上沿一开始就含正文行，
# 之后无论怎么留/不留呼吸边都改不掉（连判 3 次视觉都 FAIL）。
# 处理：**真值边界只由"结构墨迹"决定**（盒子/连线/填充块：max(w,h) ≥ 12pt），
# 小字形（< 12pt）不参与定界——它们要么落在结构框内（图内标签，天然被覆盖），
# 要么在框外（正文的圈号/数学符号）。纯几何规则，与论文、字体、语言都无关。
STRUCT_MIN_PT = 12.0
MIN_AREA = 0.008           # 归一化面积下限：小于 0.8% 页面积的"墨迹"不算图（噪点/装饰线）
MAX_AREA = 0.85            # 超过 85% 页面积 = 页面背景/整页边框，不算图
THIN_PT = 2.5              # 单条直段厚度 < 2.5pt 视作"线"（下划线/表格线/页眉线）
GRID_MIN_SEGS = 6          # 水平+垂直长直段 ≥ 6 条 → 疑表格
# v1.28.0（第六十九轮）：**图元 bbox 越出页框多少就判为不可信**（按页长/页宽的比例）。
# 现场（用户口径"正文入侵 ≥2 行即失败"的直接反例）：`ml.serving/2609.35569` p7 有 24 个
# 填充矩形，宽仅 6pt、高 **16243pt = 20.5 个页高**（柱状图的数据柱，高度被生产端写坏）。
# 它们在渲染里只是一条细缝，但 bbox 一旦进聚类，就把"上方图 + 整栏正文"连成一个
# 面积 0.53 页、y0=0.249→y1=1.000 的"图区"；兜底卡（`cards_without_caption`）于是把
# **整页正文当成一张图**（实测卡内 60+ 行正文）。
# 规则与论文无关：**越界 > 25% 页长/页宽 ⇒ bbox 不可信，丢弃**；其余按页框裁剪。
# 正常出血（bleed）最多几十 pt，远不到 25%；而"20 个页高"只可能是坏数据。
PAGE_OVERFLOW = 0.25


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY（输出与旧版逐字一致）。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.figtruth", "_ROWS_CACHE", "版面真值行缓存（整页行+词数组）"),
    ("zjnote.reading.figtruth", "_INK_CACHE", "墨迹缓存"),
    ("zjnote.reading.figtruth", "_DRAWS_CACHE", "矢量图元缓存"),
]


def _clip_ink_box(b: tuple, W: float, H: float) -> tuple | None:
    """把图元的原始 bbox（pt）裁进页框；**越界过多判为不可信，返回 `None`**。

    两个消费者（`ink_rects` 与 `page_truth`）必须用**同一把尺子**，否则
    "真值层丢掉的坏图元"会在卡片层的墨迹否决里复活（第五十九轮 `panels` 的教训）。
    """
    try:
        x0, y0, x1, y1 = (float(v) for v in b[:4])
    except Exception:
        return None
    if not all(abs(v) < 1e9 for v in (x0, y0, x1, y1)):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    over = max(0.0, -x0, -y0, x1 - W, y1 - H)
    if over > PAGE_OVERFLOW * max(W, H):
        # **越界太多 ⇒ 不丢弃，而是"修好再用"**（第六十一轮）。
        # 前一版整类丢弃，代价是"图元全是坏柱子的图"彻底消失（`2511.15684` p12 的 Figure 9、
        # `2609.35569` p7 的 Figure 6 都因此没有卡）。但丢弃本来也只是为了不让它**桥接**到别的簇；
        # 只要把幅度收住就不会桥接。做法：保留 x 与 y0（柱子的起点是对的），
        # 把高度**截到 3% 页**（≈ 一根柱子/一条线的正常高度）——渲染上本来就只露出起点附近那一小段。
        _cap = 0.03 * H
        if not (0 <= y0 < H):
            return None
        return (max(0.0, min(x0, W)), max(0.0, min(y0, H)),
                max(0.0, min(x1, W)), max(0.0, min(y0 + _cap, H)))
    return (max(0.0, min(x0, W)), max(0.0, min(y0, H)),
            max(0.0, min(x1, W)), max(0.0, min(y1, H)))


def _page_pdf(settings: Settings, doc_id: str) -> Path | None:
    try:
        domain, pid = F.split_doc_id(doc_id)
        pdir = F.paper_dir(settings, domain, pid)
        meta = F.load_json(pdir / "meta.json", {}) or {}
        p = F.pdf_path(settings, domain, pid, meta)
        return Path(p) if p else None
    except Exception:
        return None


def _norm(x0: float, y0: float, x1: float, y1: float, w: float, h: float) -> dict:
    return {"x0": round(max(0.0, x0 / w), 4), "y0": round(max(0.0, y0 / h), 4),
            "x1": round(min(1.0, x1 / w), 4), "y1": round(min(1.0, y1 / h), 4)}


def _area(r: dict) -> float:
    return max(0.0, (r["x1"] - r["x0"])) * max(0.0, (r["y1"] - r["y0"]))


def _inter(a: dict, b: dict) -> float:
    return (max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
            * max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])))


def _iou(a: dict, b: dict) -> float:
    i = _inter(a, b)
    if i <= 0:
        return 0.0
    return i / max(1e-9, _area(a) + _area(b) - i)


def _union(a: dict, b: dict) -> dict:
    return {"x0": min(a["x0"], b["x0"]), "y0": min(a["y0"], b["y0"]),
            "x1": max(a["x1"], b["x1"]), "y1": max(a["y1"], b["y1"])}


def _cluster_pt(boxes: list[tuple[float, float, float, float]],
                gap: float) -> list[tuple[float, float, float, float]]:
    """把 pt 坐标的矩形聚成若干块（迭代到稳定）。

    v1.28.0 标定：合并条件必须是**真相邻**，否则会把并排的两张图并成一张
    （实测 `2609.30914` p6：Fig.2 与 Fig.3 左右并排、栏间空隙 12.2pt，
    按"间距 ≤14pt 就合并"会把它们并成一个跨栏大区，两张图从此不可分）。
    现在只认两种相邻：
      · 横向间隙 ≤ gap 且**竖向重叠 ≥50%**（同一行里被拆开的子块，如 2×2 拼图）；
      · 竖向间隙 ≤ gap 且**横向重叠 ≥50%**（上下叠放的多面板/一张图被拆成上下块）。
    """
    def _ov(a0: float, a1: float, b0: float, b1: float) -> float:
        return max(0.0, min(a1, b1) - max(a0, b0))

    def _join(a, b) -> bool:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        hx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
        vy = max(0.0, max(ay0, by0) - min(ay1, by1))
        vov = _ov(ay0, ay1, by0, by1) / max(1e-6, min(ay1 - ay0, by1 - by0))
        hov = _ov(ax0, ax1, bx0, bx1) / max(1e-6, min(ax1 - ax0, bx1 - bx0))
        if hx <= gap and vov >= 0.5:
            return True
        if vy <= gap and hov >= 0.5:
            return True
        return False

    cur = [tuple(b) for b in boxes]
    changed = True
    while changed and len(cur) > 1:
        changed = False
        out: list[tuple[float, float, float, float]] = []
        used = [False] * len(cur)
        for i, a in enumerate(cur):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = a
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = cur[j]
                if _join((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1)):
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    used[j] = True
                    changed = True
            out.append((ax0, ay0, ax1, ay1))
        cur = out
    return cur


def _text_mask(blocks: list[dict] | None) -> list[dict]:
    """把"文字块"的矩形收集起来（用于剔除"矢量描边正文"）。

    v1.28.0 标定（视觉专员第三轮 FAIL 的直接原因）：PipeDRAM p3 的**正文行是用矢量字形画的**
    （Type3/描边字体），`get_drawings()` 会把那一行字当成"图元"。结果真值框把图上方那行正文
    一起圈进去，卡无论怎么吸附都会带一行正文（视觉专员两轮都判"A/B 混入正文"）。
    处理：**只用来做排除**——若某条矢量绘制有 ≥90% 落在"文字块"内，它就不是图的墨迹。
    注意这仍然不是"用块角色发现图"，而是"用文字块排除文字"，方向与旧实现相反。
    """
    out: list[dict] = []
    for b in blocks or []:
        if str(b.get("role") or "") not in ("body", "heading", "caption", "reference",
                                            "affiliation", "junk"):
            continue
        r = b.get("rect") or {}
        try:
            out.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    return out


GLYPH_JOIN_PT = 60.0   # 图→题注之间最多并入 60pt（≈4 行）；超过视为中间夹了正文，不并       # 结构框外多少 pt 内的"标签行"仍算这张图（约一行正文的高度）
GLYPH_ROW_MIN = 3          # 一行标签至少这么多个字形（单个圈号/数学符号不算一行）


def _word_boxes(pg, W: float, H: float) -> list[dict]:
    """文本层词框（归一化）。用于**排除正文行**——正文的字形落在词框里，图内标签的字形不在。

    为什么用词框而不是"版面块角色"：第 3 轮试过块角色，图内标签本身就被判成 body，
    一排除就把整张图删空（实测 DDR5 p3 真值清零）。词框来自 PDF 文本层，与块角色无关。
    """
    out: list[dict] = []
    try:
        for w in pg.get_text("words") or []:
            x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
            out.append({"x0": x0 / W, "y0": y0 / H, "x1": x1 / W, "y1": y1 / H,
                        "t": str(w[4]) if len(w) > 4 else ""})
    except Exception as e:
        report_failure("word_boxes", e)
        return []
    return out


def _point_in(boxes: list[dict], x: float, y: float) -> bool:
    for b in boxes:
        if b["x0"] <= x <= b["x1"] and b["y0"] <= y <= b["y1"]:
            return True
    return False


_ROWS_CACHE: dict[tuple[str, int], list[dict]] = {}
# **必须有上限**（v1.39.0 第三十九轮 P1）：`word_rows()` 每冷算一页就往这里存**整页行数组**
# （实测 ~65 KB/页），而全库 15,625 页 —— 若整库跑过一遍就是 ~1 GB 常驻，且**永不释放**。
# 同文件的 `_INK_CACHE` / `_DRAWS_CACHE` 早已加上限（注释里记着"预热 1,250 页 RSS 1.5 GB
# 且仍在涨"），唯独行缓存漏了。策略与它们**完全同款**：满额整表清空。
# 为什么整表清空而不是 LRU：阅读器一次只看一篇（局部性极强），清空的代价是"下一篇的首屏
# 多算一页行"（毫秒级），换来实现简单、可预测、没有抖动。
_ROWS_CACHE_MAX = 256


def _rows_put(key: tuple[str, int], rows: list[dict]) -> None:
    """写入行缓存并维持上限（**唯一写入口**，避免再出现"某个分支忘了判上限"）。"""
    if len(_ROWS_CACHE) >= _ROWS_CACHE_MAX and key not in _ROWS_CACHE:
        _ROWS_CACHE.clear()
    _ROWS_CACHE[key] = rows


# 行聚类的垂直容差（页高比例）：0.006×792 ≈ 4.8pt，小于一行行距（9–10pt），不会把两行并成一行。
_ROW_MERGE_DY = 0.006

# ---- "散文行 vs 图内标签行" 判据（第六十一轮，按用户澄清的口径标定）----
# 用户裁决："允许卡内 1 行以内的正文；**没有正文是最优**；但不能因此把要求收缩到太低。"
# 因此"这一行到底是正文还是图内标签"必须能**量测**，不能靠肉眼，也不能靠版面块角色。
# 标定数据（4 页实测，单位为页宽比例）：
#   正文行：  词距中位数 0.0041–0.0083，最大词距 ≤0.029，词数 ≥7
#   图内标签：最大词距 0.043–0.256（刻度数字/分散标注）或词数 ≤4
_PROSE_MIN_WORDS = 5        # 正文一行至少这么多个词（"system reset" 这种标注只有 2 个）
_PROSE_MAX_GAP = 0.035      # 行内最大词距（大洞 = 几个分开的标注，不是一句话）
_PROSE_MAX_MED_GAP = 0.012  # 词距中位数（正文是紧排的）
_PROSE_RUN_DX = 0.012       # 段落行：与相邻行左边缘对齐（±1.2% 页宽）
_PROSE_RUN_DY = 0.022       # 段落行：行距 ≤ 2.2% 页高（≈17pt）


def prose_rows(rows: list[dict]) -> list[bool]:
    """标出哪些行是**正文（散文）行**（True），哪些是图内标签行/刻度行（False）。

    三条判据同时成立才算正文，全部可量测、与论文无关：

    1. **成段**：与相邻行左边缘对齐（±`_PROSE_RUN_DX`）且行距 ≤`_PROSE_RUN_DY`
       —— 排成"一段文字"才有这个规律；图里的标注是散落的，不会对齐成段。
    2. **紧排**：行内最大词距 ≤`_PROSE_MAX_GAP`、词距中位数 ≤`_PROSE_MAX_MED_GAP`
       —— 正文的词紧挨着；刻度 `5 6 7 8 9` 与分散标注之间有大洞（实测 0.043–0.256）。
    3. **够长**：词数 ≥`_PROSE_MIN_WORDS` —— "PPO"/"system reset" 是标签，不是句子。

    为什么不用"版面块角色"：图内标注本身常被判成 body，用它当判据会把整张图删空
    （第 3 轮 DDR5 p3 真值清零那次）。词距来自 PDF 文本层本身，与块角色无关。
    """
    n = len(rows)
    if n and all("prose" in r for r in rows):
        return [bool(r.get("prose")) for r in rows]
    out = [False] * n
    for i, r in enumerate(rows):
        if int(r.get("n") or 0) < _PROSE_MIN_WORDS:
            continue
        # **必须是"词"而不只是"记号"**：图里的密集标签行（如 `4 B07:4 B03:0 B577:4 …` 这种
        # 存储体编号网格）词数多、词距小，会被误判成正文（实测 PipeDRAM p3 右栏那张图，
        # 卡顶因此被切掉 3.6% 页高）。正文行的英文字母词（≥3 字母）至少 4 个。
        # 只数"真正的英文词"：≥3 字符、且**字母占比 ≥80%**。
        # `B07:4`/`B577:4` 这类编号不算 —— 它们开头是字母但多半是数字与标点，
        # 正是 PipeDRAM p3 右栏那张图的标签行（实测因此被误判成正文，卡顶被切 3.6% 页高）。
        _aw = 0
        for _t in str(r.get("text") or "").split():
            _c = [ch for ch in _t if ch.isalnum()]
            if len(_t) >= 3 and _c and sum(1 for ch in _c if ch.isalpha()) / len(_c) >= 0.8:
                _aw += 1
        if _aw < 4:
            continue
        if float(r.get("max_gap") or 0.0) > _PROSE_MAX_GAP:
            continue
        if float(r.get("med_gap") or 0.0) > _PROSE_MAX_MED_GAP:
            continue
        run = False
        for j in range(n):
            if j == i:
                continue
            o = rows[j]
            # "成段"判据：与邻行**横向有重叠**（不再要求左边缘严格对齐）。
            # 改成重叠是有实测依据的：正文行会被"大词距"切成两三段（QIEO p6 的
            # `scheduling overhead…` 被切成 n=2 与 n=8 两段），左边缘对齐就判不出来；
            # 而"重叠 + 行距紧"对图里的密集标签行仍然安全 —— 那些行会先被"≥4 个英文字母词"
            # 这条判据挡掉（如 PipeDRAM p3 的 `4 B07:4 B03:0 …`）。
            _ox = max(0.0, min(float(o["x1"]), float(r["x1"]))
                      - max(float(o["x0"]), float(r["x0"])))
            if _ox <= 0.02:
                continue
            # 只看"是否另有一行与它左对齐、行距像行距"——不能只看紧邻的两行：
            # 两栏排版里同一 y 的两栏行会交替出现，紧邻行常常是另一栏的（第六十一轮实测）。
            pitch = (float(rows[max(i, j)]["y0"]) - float(rows[min(i, j)]["y1"]))
            if -0.004 <= pitch <= _PROSE_RUN_DY:
                run = True
                break
        if run:
            out[i] = True
    return out


def paragraph_rows(rows: list[dict]) -> list[bool]:
    """标出属于**成段正文**的行（True）——比 `prose_rows` 更严的第二把尺子。

    为什么还要第二把：`prose_rows` 判的是"这一行像不像句子"（词数/词距/有邻行），
    它会把**图内的句子式标注**也判成正文 —— 实测 DDR5 p3 的流程图里
    `training flags, impedance, clock frequency`、`seed file with unique name (PID / seed hash)`
    等 6 行全部命中，拿它当"图区止于正文"的界会把**一张图切成两半**
    （卡的 x0 从 0.512 缩到 0.782，即用户口径里的"图被截断"）。

    本函数判的是"这一行是不是**段落里的一行**"，只要求两条（纯几何、都与论文无关）：
      ① **左缘对齐**：相邻行 |Δx0| ≤ 0.012，且相对首行漂移 ≤ 0.012
         （正文段落左右缘由排版强制对齐；图内标注是围绕图形手工摆的，不会对齐）；
      ② **行距像行距**：相邻行 y0 间距 ∈ [0.008, 0.030]；
      ③ **不许断在"段末短行"上**：只要求下一行宽度 ≥ 上一行的一半
         （段落最后一行常常只有半行宽；用"宽度差 ≤0.02"这种严格条件会把段落截断，
         实测 p37 的附录正文因此只剩最后 5 行被认成段落）；
      ④ **≥3 行连续**才算一段。

    DDR5 那 6 行标注：x0 在 0.531–0.571 之间抖动（首尾差 0.040 > 0.012）、
    行距从 0.009 跳到 0.038（出 [0.008,0.030]）⇒ 不成段，不会被误当正文界。
    """
    n = len(rows)
    if n < 3:
        return [False] * n
    out = [False] * n
    order = sorted(range(n), key=lambda i: float(rows[i].get("y0") or 0.0))

    def _f(r: dict, k: str) -> float:
        try:
            return float(r.get(k) or 0.0)
        except Exception:
            return 0.0

    i = 0
    while i < n:
        x0_0 = _f(rows[order[i]], "x0")
        run = [order[i]]
        j = i + 1
        while j < n:
            a, b = rows[order[j - 1]], rows[order[j]]
            wa = _f(a, "x1") - _f(a, "x0")
            wb = _f(b, "x1") - _f(b, "x0")
            pitch = _f(b, "y0") - _f(a, "y0")
            if abs(_f(b, "x0") - _f(a, "x0")) > 0.012:
                break
            if abs(_f(b, "x0") - x0_0) > 0.012:
                break
            if wb < 0.5 * wa:                     # 段末短行允许，但不能再短一半以下
                break
            if not (0.008 <= pitch <= 0.030):
                break
            run.append(order[j])
            j += 1
        # ≥3 行成段；**两行也算**，但两行必须是"通栏宽行"（≥35% 页宽）。
        # 为什么：用户口径是"卡内 ≥2 行正文即失败"，而两行一段的短段落真实存在
        # （实测 p37 附录 y0.477/0.489 就是 2 行段落，漏掉它卡里就留下 2 行正文）；
        # 图内标注普遍很窄（DDR5 p3 那 6 行宽 0.15–0.19 页），不会被两行规则误伤。
        _wide2 = (len(run) == 2
                  and all((_f(rows[k], "x1") - _f(rows[k], "x0")) >= 0.35 for k in run))
        if len(run) >= 3 or _wide2:
            for k in run:
                out[k] = True
            i = j
            continue
        i += 1
    return out


_CAPTION_HEAD = re.compile(
    r"^\s*(fig\.?|figure|tab\.?|table|algorithm)\s*[0-9ivxlcdm]+\s*[:.\u2014-]", re.I)
# **表格/算法题注**（`Table 1:` / `Tab. 2.` / `Algorithm 1:`）——它们不是图。
# 第六十九轮实测：`ml.hardware/2609.12299` p6 的 `Table 1. Evaluation overview.` 是**纯文字表格**，
# 视觉专员："本页 0 张图"；但 `cards_from_regions` 拿它当图题注，给表格出了一张"图卡"。
# 表格有它自己的渲染路径（`tables.py`），不该再从图卡这条路出现。
# 分隔符除了 `:`/`.`/`—`/`-`，**还有一大类"编号后直接空格的 IEEE 风格"**：
#   `TABLE II COMPARISON OF AUTOREGRESSIVE …`、`Table 1 Computational time for …`
# （实测 W72 报的 6 张表题注卡全是这种形态，旧正则要求标点分隔 ⇒ 全部漏掉 ⇒ 图/表分离失效）。
# 用"编号后空格 + **大写字母开头**"当第二判据：`Table 1 shows the …`（小写 shows，是正文引用）
# 不会被误判，而 `Table 1 Computational …` 会被正确认成题注。
# ⚠️ 两个坑都要避：（1）**长选项必须放前面** —— `tab\.?` 在前面时 "TABLE II" 会先匹配到 "TABL"
#     （`L` 属于 `[ivxlcdm]`）；（2）编号后面要有 `\b`，否则 "Tableau" 这种词会被 `tab`+`l` 命中。
_TABLE_HEAD = re.compile(r"^\s*(algorithm|table|tab\.?)\s*[0-9ivxlcdm]+\b", re.I)
_FIG_HEAD = re.compile(r"^\s*(figure|fig\.?)\s*[0-9ivxlcdm]+\b", re.I)


def _head_match(pat, text: str) -> bool:
    """`Figure N` / `Table N` 之后必须**要么标点分隔、要么空格 + 大写开头**。

    为什么不用一条正则搞定：`re.I` 会把 `(?=[A-Z])` 也变成大小写不敏感 ——
    实测这样 `Table 1 shows the results`（正文引用）会被误判成表题注。所以拆成两步判。
    """
    t = str(text or "").strip()[:60]
    m = pat.match(t)
    if not m:
        return False
    rest = t[m.end():]
    if not rest:
        return False
    if rest[0] in ":.\u2014-":
        return True                                  # `Table 2:` / `Fig. 3.` / `TABLE II —`
    s = rest.lstrip()
    return bool(s) and rest[0].isspace() and s[:1].isupper()   # `TABLE II COMPARISON` / `Table 1 Computational`


def is_table_caption(text: str) -> bool:
    """这段文字是不是**表格/算法题注**（形态判据，与论文、版式无关）。

    除标点分隔外，还认 **IEEE 风格"编号后直接空格 + 大写标题"**：
    `TABLE II COMPARISON OF AUTOREGRESSIVE …`、`Table 1 Computational time for …`
    —— 实测 W72 报的 6 张"表题注卡"全是这种形态，旧判据要求标点分隔 ⇒ 全部漏掉 ⇒ 图/表分离失效。
    """
    return _head_match(_TABLE_HEAD, text)


def is_figure_caption(text: str) -> bool:
    """这段文字是不是**图题注**（`Figure N:` / `Fig. 3.` / `FIGURE 2 Overview`）。"""
    return _head_match(_FIG_HEAD, text)


def caption_rows(settings: "Settings", doc_id: str, page: int) -> list[bool]:
    """标出**形态上就是题注**的行（`Figure 7:` / `Fig. 3.` / `Table 2:` / `Algorithm 1:`）。

    为什么不用 `role=="caption"`：版面的角色分类会错，而且错得很隐蔽 ——
    实测 `ml.serving/2402.16363` p9 的 `Figure 10: Timeline of Quantization …`
    被版面判成**表格**（卡因此是 `caption_anchor:table`），于是"题注不许进卡"这条不变量
    （只扫 `role=="caption"`）整条失效，卡底把题注第一行吃了进去（视觉专员："题注 y≈24%"，
    而卡到 0.246）。文字形态比块角色可靠：题注永远以 `Figure/Fig./Table/Tab./Algorithm + 编号
    + 分隔符` 开头。这条规则与论文、版式、栏数都无关。
    """
    out: list[bool] = []
    for r in word_rows(settings, doc_id, page):
        t = str(r.get("text") or "").strip()
        out.append(bool(_CAPTION_HEAD.match(t)) or bool(_CAPTION_HEAD.match(t[:40])))
    return out


def word_rows(settings: "Settings", doc_id: str, page: int) -> list[dict]:
    """把该页文本层的词框按 y 聚成**行**（归一化 rect + 字数 + 文本片段）。

    为什么"行"必须是一个**共用口径**（第六十一轮新增）：

    * 真值层的规则「边界不许横穿一整行文字」需要行；
    * 卡片层的规则「吸附到墨迹时不许切掉卡内已有的整行文字」也需要行。

    上一轮这两条规则各自用词框凑（`_word_boxes`），只要有一处口径不同，就会出现
    "一个认、一个不认"的老问题（第五十九轮 `panels` 就是这么白改一轮的）。
    所以行的切分只在这里做一次，两个消费者都从这里取。
    """
    key = (doc_id, int(page))
    if key in _ROWS_CACHE:
        return _ROWS_CACHE[key]
    rows: list[dict] = []
    try:
        # v1.42.1（第四十二轮 D22）：AGPL 边界收进 `reading/pdfsrc.py`（唯一 import fitz 的地方）
        from labs_reading import pdfsrc as _ps
        pdf = _page_pdf(settings, doc_id)
        if not pdf or not Path(pdf).is_file():
            _rows_put(key, rows)
            return rows
        doc = _ps.fitz_open(pdf)
    except Exception as _e:                                   # noqa: BLE001
        report_failure("figtruth/word_rows", _e)
        _rows_put(key, rows)
        return rows
    try:
        if page < 1 or page > doc.page_count:
            return rows
        pg = doc[page - 1]
        W = float(pg.rect.width) or 1.0
        H = float(pg.rect.height) or 1.0
        # ⚠️ 必须走 `rows_from_word_boxes`（含**按横向大洞切段**）：
        # 第一版这里自己写了一套聚类，忘了分段 —— 于是两栏的行又被并成一条，
        # "这一行有多少落在卡里"和"这一行是什么"双双失真（PipeDRAM p12 实测：
        # 分段后卡内正文 4→真实可数，未分段时度量报 0 行、视觉报 4 行）。
        rows = rows_from_word_boxes(_word_boxes(pg, W, H))
    finally:
        try:
            doc.close()
        except Exception:
            pass
    _rows_put(key, rows)
    return rows


_ROW_SEG_SPLIT = 0.015      # 一条 y 带里"横向洞"大于 1.5% 页宽 ⇒ 切成两段（栏间距/分散标注）


def _seg_stats(pairs: list[tuple]) -> dict:
    """一段（同一栏内连续词）的几何、词距与文字统计。"""
    gaps = [round(pairs[k + 1][0] - pairs[k][1], 4) for k in range(len(pairs) - 1)]
    gaps = [g for g in gaps if g > 0]
    txt = " ".join(str(x[2]) for x in pairs if len(x) > 2)[:200]
    return {"x0": pairs[0][0], "x1": pairs[-1][1], "n": len(pairs), "text": txt,
            "max_gap": max(gaps) if gaps else 0.0,
            "med_gap": (round(sorted(gaps)[len(gaps) // 2], 4) if gaps else 0.0)}


def rows_from_word_boxes(wboxes: list[dict]) -> list[dict]:
    """由词框聚合出**行**（归一化 rect + 字数 + 词距统计）。`word_rows` 与真值层共用。

    单独抽出来是为了让 `page_truth` 不必重复打开 PDF：它本来就在 `pg` 上有词框，
    直接走同一个行构造 + 同一个 `prose_rows` 判据，保证"真值层"与"度量层"看到同样的行。
    """
    ws = []
    for wb in wboxes or []:
        try:
            ws.append((float(wb["y0"]), float(wb["x0"]), float(wb["y1"]),
                       float(wb["x1"]), str(wb.get("t") or "")))
        except Exception:
            continue
    ws.sort()
    rows: list[dict] = []
    occ: dict[int, list[tuple[float, float]]] = {}
    for y0, x0, y1, x1, _t in ws:
        if rows and abs(rows[-1]["y0"] - y0) < _ROW_MERGE_DY:
            r = rows[-1]
            r["y0"] = min(r["y0"], y0)
            r["y1"] = max(r["y1"], y1)
            r["x0"] = min(r["x0"], x0)
            r["x1"] = max(r["x1"], x1)
            r["n"] += 1
            if len(r["text"]) < 200:
                r["text"] = (r["text"] + " " + _t).strip()
            occ.setdefault(len(rows) - 1, []).append((x0, x1, _t))
            continue
        rows.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "n": 1, "text": _t})
        occ.setdefault(len(rows) - 1, []).append((x0, x1, _t))
    # ① **先算"整行"的词距统计**：正文判定要用整行的口径（下面分段会改变词数与词距）。
    for i, r in enumerate(rows):
        pairs = sorted(occ.get(i) or [])
        gaps = [round(pairs[k + 1][0] - pairs[k][1], 4) for k in range(len(pairs) - 1)]
        gaps = [g for g in gaps if g > 0]
        r["max_gap"] = max(gaps) if gaps else 0.0
        r["med_gap"] = (round(sorted(gaps)[len(gaps) // 2], 4) if gaps else 0.0)

    # ② **按横向大洞切段**：同一条 y 带里的两栏文字是"两段"，图里分散的标注是"很多短段"。
    # 不切段会出两类错（第六十一轮双双实测）：
    #   · 度量上：整行横跨两栏 ⇒ 包围盒面积大 ⇒ "这一行有多少落在卡里"被算错
    #     （PipeDRAM p12 因此虚报 12 行正文，实际是右栏正文被算进左栏的图卡）；
    #   · 几何上：卡边"横穿整行"的判定会把另一栏的行也算进来。
    seg: list[dict] = []
    owner: list[int] = []           # 每一段来自哪一条整行（用于继承正文判定）
    for i, r in enumerate(rows):
        pairs = sorted(occ.get(i) or [])
        if not pairs:
            owner.append(i)
            seg.append({**r, "max_gap": r["max_gap"], "med_gap": r["med_gap"]})
            continue
        cur = [pairs[0]]
        for k in range(1, len(pairs)):
            if pairs[k][0] - pairs[k - 1][1] > _ROW_SEG_SPLIT:
                owner.append(i)
                seg.append({**r, **_seg_stats(cur)})
                cur = []
            cur.append(pairs[k])
        if cur:
            owner.append(i)
            seg.append({**r, **_seg_stats(cur)})

    # ③ **分类按"整行"判、几何按"段"用**。
    # 分段之后每段的词数/词距不再代表"这一行"：实测 QIEO p6 的 `scheduling overhead…`
    # 被切成 2 段后 n=2 / n=8，两条都不再满足"≥5 词"，正文行因此漏判。
    # 反过来把整行结论继承给段也不会把刻度行误判成正文（p11 刻度整行 max_gap=0.074 > 0.035
    # ⇒ 整行不是正文 ⇒ 各段都不是）。
    _segflag = prose_rows(seg)
    for _k in range(len(seg)):
        seg[_k]["prose"] = bool(_segflag[_k]) if _k < len(_segflag) else False
    return seg


_INK_CACHE: dict[tuple[str, int], list[dict]] = {}
# **必须有上限**（第九十三轮实测）：`_INK_CACHE` 原来无限增长，长跑进程（守护进程整天开页、
# 批量预热 3,600 页）内存会一路涨 —— 实测预热到 1,250 页时 RSS 已 1.5 GB 且仍在涨。
# `_DRAWS_CACHE` 早就有 `_DRAWS_CACHE_MAX=32`，墨迹缓存却没跟上。这里对齐：
# 满 64 条整表清空（简单、可预测，比 LRU 便宜；墨迹矩形重算是毫秒级）。
_INK_CACHE_MAX = 64

# v1.38.0：**`get_drawings` 的进程内缓存**（纯数据，不含 PyMuPDF 对象）。
#
# 为什么必须有：`page_truth` 原来每次调用都重新 `pg.get_drawings()`，而它只依赖
# **doc/page**、与 `blocks` 无关。实测 `optics.silicon-photonics/w1e.3` 单次 **1170 ms**
# （1269 个图元），而 `page_blocks` 一次里这个函数被触发 **4 次** ⇒ 光解析矢量绘图就 ~8.5 s
# （cProfile 实测 8.487 s / 4 calls）。这是"改一行 layout 就要全库重算、每页要几秒"的
# 主要来源，也是一切 layout 层优化（段落切分、页眉过滤）的共同门槛。
# 缓存只存 `get_drawings()` 返回的纯 dict/Rect（`doc.close()` 之后仍可访问，已实测），
# 上限 32 页后整体清空（不引入 LRU 复杂度，也不需要跨页命中率）。
_DRAWS_CACHE: dict[tuple[str, int], list] = {}
_DRAWS_CACHE_MAX = 32


def _page_drawings(pdf: str, page: int, pg) -> list:
    key = (str(pdf), int(page))
    hit = _DRAWS_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        out = pg.get_drawings() or []
    except Exception as _e:                       # noqa: BLE001
        report_failure("figtruth/drawings", _e)
        out = []
    if len(_DRAWS_CACHE) >= _DRAWS_CACHE_MAX:
        _DRAWS_CACHE.clear()
    _DRAWS_CACHE[key] = out
    return out


# 第六十九/七十轮**已试并撤回**：`pixel_ink()`（渲染整页 → 二值化 → 投影切块）作为"第三类墨迹"
# 救回"元数据坏掉、真值层一个图元不剩"的图。**实测代价大于收益，整段撤回**：
#   · 目标页（`2609.35569` p7 的 Figure 6、`2511.15684` p12 的 Figure 9）**一张都没救回来**；
#   · 反而在 4 页造出假卡（PipeDRAM p5/p12、SCORAS p4/p11），QIEO p4 多出两张正文卡（3 行 / 8 行）；
#   · 根因：**像素密度无法区分"正文"与"图"**（整栏正文也是稠密的非白像素块），
#     而成段正文判据在两栏排版上失效（行在左右栏之间交替，凑不出"左缘对齐的一串"）。
# 结论记录在这里，避免下一轮再走一遍：要救这类图，得靠**元数据层的修复**（把越界 bbox 修对），
# 或者引入**版面模型的"段落 vs 图"分类**；仅靠像素密度不够。


def ink_rects(settings: "Settings", doc_id: str, page: int,
              *, include_plates: bool = False) -> list[dict]:
    """该页**墨迹**矩形（归一化）：位图渲染框 + 矢量图元框（白填充背景板剔除）。

    用途：卡片层判断"能不能把这一段从卡里切掉"——如果那段里没有墨迹，切掉它不会伤到图；
    有墨迹就必须保留（那是图的一部分）。这是"切掉正文行"这个动作的安全阀。
    """
    key = (doc_id, int(page), bool(include_plates))
    if key in _INK_CACHE:
        return _INK_CACHE[key]
    if len(_INK_CACHE) >= _INK_CACHE_MAX:
        _INK_CACHE.clear()
    out: list[dict] = []
    try:
        from labs_reading import pdfsrc as _ps
        pdf = _page_pdf(settings, doc_id)
        if not pdf or not Path(pdf).is_file():
            _INK_CACHE[key] = out
            return out
        doc = _ps.fitz_open(pdf)
    except Exception as _e:                                   # noqa: BLE001
        report_failure("figtruth/ink_rects", _e)
        _INK_CACHE[key] = out
        return out
    try:
        if page < 1 or page > doc.page_count:
            return out
        pg = doc[page - 1]
        W = float(pg.rect.width) or 1.0
        H = float(pg.rect.height) or 1.0
        try:
            # 第四十四轮性能根治（用户侧冷启动）：**一次取全页位图矩形**。
            # 旧实现对每个 xref 调一次 `get_image_rects()`；实测 `moe-hub p5` 26 张图
            # ⇒ 26 次调用、单次 ~0.22 s、合计 **5.8 s**（MuPDF 在 9p 上每次都要重新解析对象）。
            # `get_image_info()` 是 MuPDF 的批量接口，返回同样的 bbox 列表，一次调用拿全。
            for info in (pg.get_image_info() or []):
                _bb = info.get("bbox") or ()
                if len(_bb) != 4:
                    continue
                _cb = _clip_ink_box((float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])), W, H)
                if _cb is None:
                    continue
                out.append({"x0": _cb[0] / W, "y0": _cb[1] / H,
                            "x1": _cb[2] / W, "y1": _cb[3] / H})
        except Exception:
            pass
        for d in (pg.get_drawings() or []):
            r = d.get("rect")
            if r is None:
                continue
            _fl = d.get("fill")
            if (not include_plates) and d.get("color") is None \
                    and isinstance(_fl, (list, tuple)) and len(_fl) >= 3:
                try:
                    if all(float(c) >= 0.97 for c in _fl[:3]):
                        continue
                except Exception:
                    pass
            try:
                if (r.x1 - r.x0) < 1.0 and (r.y1 - r.y0) < 1.0:
                    continue
                _cb = _clip_ink_box((r.x0, r.y0, r.x1, r.y1), W, H)
                if _cb is None:
                    continue
                out.append({"x0": _cb[0] / W, "y0": _cb[1] / H,
                            "x1": _cb[2] / W, "y1": _cb[3] / H})
            except Exception:
                continue
    finally:
        try:
            doc.close()
        except Exception:
            pass
    _INK_CACHE[key] = out
    return out


def clear_rows_cache() -> None:
    """测试/调参用：丢掉行/墨迹缓存（否则同一进程内改了阈值看不到效果）。"""
    _ROWS_CACHE.clear()
    _INK_CACHE.clear()


def classify_rows(settings: "Settings", doc_id: str, page: int,
                  blocks: list[dict] | None = None,
                  truth: list[dict] | None = None) -> list[dict]:
    """给该页每一行打上 `kind`：`caption` / `label` / `body`（**唯一口径**）。

    判据的层级（这也是"图内文字 vs 正文"这条死结的最终解法）：

    1. 行的中心落在某个 `role=="caption"` 块里 ⇒ **caption**（题注永远不是图内容）。
    2. 行**落在某个真值图区里**（竖向覆盖率 ≥60%）⇒ **label**。
       理由：真值区是"图占的版面"，落在里面的文字就是图的一部分（坐标轴、图例、
       框图内的标注）。这条把"图内标注被版面误判成 body"整类问题一次消掉
       （实测 DDR5 p3：图里的 `predictor per rank / channel`、`system reset` 都被判成 body 块）。
    3. 其余行按 `prose_rows()` 的词距/成段判据分 **body** / **label**。

    三个消费者必须用这一份口径：真值边界（不许横穿整行）、卡片吸附（不许切掉卡内整行）、
    度量脚本（卡内正文行数）。第五十九轮的教训就是两个消费者各写一份、结果改了不生效。
    """
    rows = word_rows(settings, doc_id, page)
    if not rows:
        return []
    if truth is None:
        try:
            truth = page_truth(settings, doc_id, page, blocks=blocks)
        except Exception as _e:                               # noqa: BLE001
            report_failure("figtruth/classify_rows", _e)
            truth = []
    caps, prose_flag = [], prose_rows(rows)
    # **题注的"行跨度"**（第六十五轮）：题注块自己知道它有几行（`line_from..line_to`），
    # 而块的 `rect` 常常只覆盖第一行 —— 于是题注的**续行**会被判成 `body`，
    # 下游（兜底卡的正文否决、卡的终态不变量）就会把整张图按"卡内 ≥2 行正文"撤掉。
    # 实测 QIEO `2609.30914` p9：`Fig. 8.` 题注两行，第二行
    # `population 25, 80 generations, …` 被算成正文 ⇒ 该页第三张卡（Fig.8）一直出不来。
    # 做法：题注块按行数**向下延伸**到它自己的行跨度（不按固定窗口外推，避免吞进正文）。
    cap_rows_extra: dict[int, float] = {}
    for b in blocks or []:
        if str(b.get("role") or "") != "caption":
            continue
        r = b.get("rect") or {}
        try:
            cr0 = {k: float(r[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        caps.append(cr0)
        try:
            n_lines = int(b.get("line_to") or 0) - int(b.get("line_from") or 0) + 1
        except Exception:
            n_lines = 1
        if n_lines <= 1:
            continue
        # 找到该题注的第一行（中心落在块矩形里、且 y 最靠上的那一行），再取后续 n_lines-1 行
        _cand = [(i, rw) for i, rw in enumerate(rows)
                 if cr0["y0"] - 0.004 <= (rw["y0"] + rw["y1"]) / 2 <= cr0["y1"] + 0.004]
        if not _cand:
            continue
        _i0 = min(_cand, key=lambda x: x[1]["y0"])[0]
        for _k in range(_i0 + 1, min(len(rows), _i0 + n_lines)):
            _rw = rows[_k]
            # 续行必须与题注行**横向重叠 ≥50%**、且与上一行相邻（间距 ≤3% 页）
            _ox = max(0.0, min(_rw["x1"], cr0["x1"]) - max(_rw["x0"], cr0["x0"]))
            _wmin = max(1e-9, min(_rw["x1"] - _rw["x0"], cr0["x1"] - cr0["x0"]))
            if _ox / _wmin < 0.5:
                break
            if _rw["y0"] - rows[_k - 1]["y1"] > 0.03:
                break
            cap_rows_extra[_k] = 1.0
    out = []
    for i, r in enumerate(rows):
        cx = (r["x0"] + r["x1"]) / 2
        cy = (r["y0"] + r["y1"]) / 2
        kind = "label"
        if i in cap_rows_extra:
            out.append({**r, "kind": "caption"})
            continue
        for c in caps:
            if c["x0"] - 0.005 <= cx <= c["x1"] + 0.005 and c["y0"] <= cy <= c["y1"]:
                kind = "caption"
                break
        if kind != "caption":
            # "这一行落在图区里"必须按**面积**判（不能只看纵向覆盖）：
            # 两栏排版里的一行常常横跨两栏，只看纵向会把"左栏在卡内、右栏在卡外"的行
            # 误算成整行在图内（第六十一轮实测 PipeDRAM p12 就因此被量出 12 行正文）。
            ra = max(1e-12, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
            in_truth = False
            for t in truth:
                ix = max(0.0, min(r["x1"], t["x1"]) - max(r["x0"], t["x0"]))
                iy = max(0.0, min(r["y1"], t["y1"]) - max(r["y0"], t["y0"]))
                if ix * iy / ra >= 0.60:
                    in_truth = True
                    break
            if not in_truth and prose_flag[i]:
                kind = "body"
        out.append({**r, "kind": kind})
    return out


def report_failure(where: str, exc: BaseException) -> None:
    """把 `page_truth` 的异常**打到 stderr**，而不是让调用方的 `except: pass` 静默吞掉。

    为什么必须有它（本轮教训）：cache 91/93/94 三次"已 PASS 的页突然退回旧行为"，
    真因是 `page_truth` 内部 `UnboundLocalError`（引用了面积过滤之后才赋值的 `n_in`），
    被调用方的 `except Exception: pass` 吞了 → 整页真值静默变空 → 管线静默走旧兜底。
    以后凡是这条路失败，日志里一定有痕迹。
    """
    import sys as _sys
    print(f"[figtruth] FAILED in {where}: {type(exc).__name__}: {exc}", file=_sys.stderr, flush=True)


def _dbg(msg: str) -> None:
    import os as _os
    if str(_os.environ.get("ZJ_DEBUG_FIGTRUTH", "0")).strip() not in ("0", "false", "False", ""):
        print(f"[figtruth] {msg}", flush=True)


def page_truth(settings: Settings, doc_id: str, page: int,
               *, with_drawings: bool = True,
               blocks: list[dict] | None = None,
               gutter: float | None = None) -> list[dict]:
    """返回该页的**图区真值**（归一化 rect 列表，按面积降序）。失败返回 []。

    `blocks`（可选）：当前页的版面块。给了就用它**排除矢量描边正文**（见 `_text_mask`）；
    不给则只按 PDF 元数据算（度量脚本会给，管线里必须给）。
    """
    pdf = _page_pdf(settings, doc_id)
    if not pdf or not Path(pdf).is_file():
        return []
    from labs_reading import pdfsrc as _ps
    if not _ps.fitz_available():
        return []
    try:
        doc = _ps.fitz_open(pdf)
    except Exception:
        return []
    try:
        if page < 1 or page > doc.page_count:
            return []
        pg = doc[page - 1]
        W, H = float(pg.rect.width), float(pg.rect.height)
        if W <= 0 or H <= 0:
            return []
        out: list[dict] = []

        # ---- A. 位图（embedded image）：PDF 元数据里就是权威矩形 ----
        raster: list[tuple[float, float, float, float]] = []
        n_img = 0
        try:
            # 同上：批量接口一次拿全页位图矩形（旧实现逐 xref 调用，图多页 5–6 s）
            for info in (pg.get_image_info() or []):
                _bb = info.get("bbox") or ()
                if len(_bb) != 4:
                    continue
                _cb = _clip_ink_box((float(_bb[0]), float(_bb[1]), float(_bb[2]), float(_bb[3])), W, H)
                if _cb is None:              # 越界过多的位图同样不可信（第六十九轮）
                    continue
                raster.append(_cb)
                n_img += 1
        except Exception as e:
            report_failure("image_info", e)
        if raster:
            for b in _cluster_pt(raster, MERGE_GAP_PT):
                rect = _norm(*b, W, H)
                if MIN_AREA <= _area(rect) <= MAX_AREA:
                    inside = sum(1 for q in raster
                                 if _inter(rect, _norm(*q, W, H)) > 0.5 * _area(_norm(*q, W, H)))
                    out.append({**rect, "kind": "raster", "n_img": inside,
                                "n_path": 0, "grid_like": False, "area": round(_area(rect), 4)})

        # ---- B. 矢量图元（drawings）：先去掉"线"与"描边正文"，再聚类 ----
        if with_drawings:
            segs_h = segs_v = 0
            _tmask = _text_mask(blocks)
            _wboxes = _word_boxes(pg, W, H)
            _prowh = rows_from_word_boxes(_wboxes)     # 供"文字底纹"判据数行数
            _pprose = prose_rows(_prowh)               # 同一份正文/标签分类
            _ppara = paragraph_rows(_prowh)             # **成段正文**（比 prose 更严，见函数说明）

            def _detect_gutter() -> tuple | None:
                """两栏排版的**栏间空带**（x 区间）。没有则返回 None。

                为什么需要它：横向扩展靠"带内有内容"判断连通性，而栏间空带只有约 16pt，
                词框包围盒一碰边就算"有内容" ⇒ 扩展会吃掉邻栏正文（实测 PipeDRAM p12）。
                这里用词框的 x 覆盖直方图找中间区域最宽的零覆盖带，作为扩展的硬边界。
                """
                occ = [0] * 100
                for _wb in _wboxes:
                    _a = int(max(0, min(99, round(_wb["x0"] * 100))))
                    _b = int(max(0, min(99, round(_wb["x1"] * 100))))
                    for _i in range(_a, _b + 1):
                        occ[_i] += 1
                _best = None
                _i = 30
                while _i < 70:
                    if occ[_i] == 0:
                        _j = _i
                        while _j < 100 and occ[_j] == 0:
                            _j += 1
                        if (_j - _i) >= 2 and (_best is None or (_j - _i) > (_best[1] - _best[0]) * 100):
                            _best = (_i / 100.0, (_j + 1) / 100.0)
                        _i = _j
                    else:
                        _i += 1
                return _best

            # 栏间线优先用**版面层算出来的**（`layout.infer_columns`）；拿不到才自己从词框猜。
            # 实测 PipeDRAM p12：词框里有一两个跨栏的宽词，自动检测找不到"全空带" ⇒ 返回 None，
            # 于是横向扩展照样吃到右栏正文。所以这里接受外部传入的 gutter。
            try:
                _gutter = (round(float(gutter), 4), round(float(gutter), 4)) if gutter else None
            except Exception:
                _gutter = None
            if _gutter is None:
                _gutter = _detect_gutter()
            # 行 + "正文/标签"分类：题注侧并入与边界处理都要用它（第六十一轮）。
            # 由词框聚合出"文字行带"：同一 y 带（±0.006）内词的水平跨度 ≥45% 页宽 → 整行文字
            _text_bands: list[tuple[float, float]] = []
            try:
                _rows: dict[int, list[dict]] = {}
                for _wb in _wboxes:
                    _rows.setdefault(int(round(((_wb["y0"] + _wb["y1"]) / 2) / 0.006)), []).append(_wb)
                for _k, _ws in _rows.items():
                    _x0 = min(w["x0"] for w in _ws)
                    _x1 = max(w["x1"] for w in _ws)
                    if (_x1 - _x0) >= 0.45 and len(_ws) >= 4:
                        _text_bands.append((min(w["y0"] for w in _ws) - 0.004,
                                            max(w["y1"] for w in _ws) + 0.004))
            except Exception:
                _text_bands = []
            glyphs: list[dict] = []
            _small_clusters: list[dict] = []
            _pale_plates: list[dict] = []          # 整页级"无描边浅底"（候选背景板）
            ink: list[tuple[float, float, float, float]] = []
            _draws = _page_drawings(pdf, page, pg)
            try:
                for dr in _draws:
                    r = dr.get("rect")
                    if r is None:
                        continue
                    # v1.28.0（第六十九轮）：**越界图元的 bbox 不可信**（见 `_clip_ink_box`）。
                    # 实测 `2609.35569` p7 的 24 根"20.5 页高的柱"会把这栏正文并进图区，
                    # 兜底卡再把整页正文当成一张图。裁进页框后仍越界过多的一律丢弃。
                    _cb = _clip_ink_box((r.x0, r.y0, r.x1, r.y1), W, H)
                    if _cb is None:
                        continue
                    r = _ps.fitz_rect(*_cb)
                    _is_text = False
                    # v1.28.0 标定：**纯白填充且无描边 = 背景板**，不是墨迹。
                    # 实测 `2609.30998` p6 有一块 320×427pt 的 `fill=(1,1,1), color=None`
                    # 大矩形（覆盖图区并延伸到页底），它会把图区、题注、正文并成一个 0.28 页面积
                    # 的巨型区域 —— 上一版就是这样把 Fig.5 的卡算到 y0.77–1.0 的。
                    # 这条规则与论文无关：白色填充在 PDF 语义里就是"覆盖/背景"。
                    _fill = dr.get("fill")
                    _stroke = dr.get("color")
                    # v1.28.0（第三十五轮）：**排除"文字高亮块"**。
                    # 实测 PipeDRAM p12：真值顶部那一带 14 个"彩色填充矩形"全是 35×70pt 的
                    # 柔黄色块（#f8db6f / #e9bc94 / #a6c680），**形如一行文字的高亮底纹**，
                    # 不是图元；它们把一段正文圈进了图区，视觉专员因此看到"顶部 4 行正文"。
                    # 判据（纯图形属性，与文字无关）：填充**淡色** + 高度 ≤6% 页高 + 宽度 ≥10% 页宽。
                    # v1.28.0（第六十一轮，**已回退**）：试过"填充块罩住 ≥2 行文字 / 罩住正文行
                    # ⇒ 当作文底纹删掉"。它确实把 PipeDRAM p12 卡里 5 行正文降到 1 行，
                    # 但同一个判据也删掉了 DDR5 p3 右侧图里合法的填充框 —— 那张卡的矩形从
                    # (0.512,0.037,0.931,0.250) 缩成 (0.529,0.052,0.923,0.248)，
                    # 而它上一轮刚视觉判 PASS（顶部灰框刚补全）。**收益不抵代价，整段回退**；
                    # p12 的正文问题改从卡片层（按正文行数收敛）解决，动真值层的代价太大。
                    _f0 = dr.get("fill")
                    if isinstance(_f0, (list, tuple)) and len(_f0) >= 3:
                        try:
                            _c = [float(x) for x in _f0[:3]]
                            _pale = min(_c) >= 0.55 and max(_c) >= 0.83
                            if (_pale and r.height <= 0.06 * H and r.width >= 0.10 * W):
                                continue          # 文字高亮底纹，不是图元
                        except Exception:
                            pass
                    if _stroke is None and isinstance(_fill, (list, tuple)) and len(_fill) >= 3:
                        try:
                            # v1.28.0（第六十九轮）：**无描边 + 极浅 + 大块 = 背景板**。
                            # 实测 `2609.13585` p1（标题页）整页只有一个图元：一块
                            # `fill=(1.0,0.98,0.94)`、无描边、470×340pt（**0.28 页面积**）的
                            # 摘要底色块，它独自构成一个 0.33 页的"图区"，兜底卡于是把
                            # 标题/作者/摘要当图裁了出来。白底阈值 0.97 抓不到它（min=0.94）。
                            # ⚠️ 先试过"只看浅（≥0.90）"，**代价太大**：DDR5 p3 的浅蓝面板
                            # (0.918,0.945,0.973) 与 PipeDRAM p8 的几百个 3.3pt 浅灰散点
                            # 都会被当成背景删掉（卡的 x0 从 0.512 缩到 0.521、p8 卡四边内缩）。
                            # 所以必须同时要求**面积大**：只有"整页级浅底"才是背景，
                            # 图里的浅色小图元（散点/色块/浅底框）一律保留。
                            # ⚠️ 不在**这里**删：同样的浅底也可能是图里的合法面板/散点
                            # （DDR5 p3 浅蓝面板、PipeDRAM p8 数百个 3.3pt 浅灰点）。
                            # 这里只把"整页级浅底"记下来，等聚类完成后再判"这一簇除它
                            # 之外是否什么都没有"（见下方 `_pale_plates` 的用法）。
                            if all(float(c) >= 0.97 for c in _fill[:3]):
                                continue          # 纯白无描边 = 覆盖/背景板（原规则）
                            _nr0 = _norm(r.x0, r.y0, r.x1, r.y1, W, H)
                            if all(float(c) >= 0.94 for c in _fill[:3]) \
                                    and _area(_nr0) >= 0.10:
                                _pale_plates.append(_nr0)
                        except Exception:
                            pass
                    w = float(r.width)
                    h = float(r.height)
                    if w <= 0.2 and h <= 0.2:
                        continue
                    # 矢量描边正文：≥90% 落在文字块里 → 不是图元
                    # v1.28.0（第五十轮）：**停用"文字块排除"**（`_tmask`）。
                    # 实测 DDR5 p3：图里的方框 (0.217,0.086)-(0.344,0.116) 内有 8 个词，
                    # 该块被判成 body 且覆盖方框 ≥90% ⇒ 方框被当"描边正文"整块删掉
                    # → 聚类只剩 y0=0.129 的下半张图 → 视觉专员判"缺步骤①、上部被裁"。
                    # 这条规则的初衷（PipeDRAM p3 顶部描边正文）已由 `STRUCT_MIN_PT` 定界 +
                    # "只朝题注并入"两条覆盖；再用块角色删图元，代价大于收益（本轮已是第二次栽在它手上）。
                    if False and _tmask:
                        # 判据用"绘制矩形 ≥90% 落在文字块里"。
                        # ⚠️ 试过"中心点落在文字块里"，**不可用**：图内标签块本身就被版面判成
                        # body，中心法会把图自己的标签全删掉 —— 实测 DDR5 p3 的真值直接清零、
                        # PipeDRAM p3 只剩一条小带（比不修还糟）。保留面积法（保守、几乎只删
                        # 真正被文字块完整包住的绘制），并把它记为"本轮未能解决"的遗留：
                        # 矢量描边正文与图元在 PDF 层没有可靠区分特征，需要下一轮换手段
                        # （例如按"同一 y 带内多个矮宽绘制"识别正文行，再修剪真值上沿）。
                        _rr = _norm(r.x0, r.y0, r.x1, r.y1, W, H)
                        _ra = max(1e-9, _area(_rr))
                        for _tb in _tmask:
                            _ix = max(0.0, min(_rr["x1"], _tb["x1"]) - max(_rr["x0"], _tb["x0"]))
                            _iy = max(0.0, min(_rr["y1"], _tb["y1"]) - max(_rr["y0"], _tb["y0"]))
                            if (_ix * _iy) / _ra >= 0.90:
                                _is_text = True
                                break
                        if _is_text:
                            continue
                    # v1.28.0（第二十六轮）：**细长线必须参与定界**。
                    # 上一版把"横线/竖线"当噪声整类丢弃，可是**坐标轴线、绘图边框、柱边界
                    # 恰恰都是细长线**——某半张图若全由这类线构成（散点/曲线图极常见），
                    # 那半张图在真值里就不存在，卡必然只剩半张（p5 视觉两次判"上子图被切"即此）。
                    # 现在：细线进聚类（参与 bbox），但不额外抬面积（MIN/MAX_AREA 用外接框面积）。
                    # 只丢"贯穿整页的版式线"（页眉/页脚横线、跨栏分隔线），它们会把整页并成一块。
                    if h < THIN_PT and w > 30:
                        segs_h += 1
                        if w >= 0.95 * W:
                            continue
                        ink.append((r.x0, r.y0, r.x1, r.y1))
                        continue
                    if w < THIN_PT and h > 30:
                        segs_v += 1
                        if h >= 0.95 * H:
                            continue
                        ink.append((r.x0, r.y0, r.x1, r.y1))
                        continue
                    # 小字形不参与"定界"（见 STRUCT_MIN_PT 注释），但先收着：
                    # 结构框定界之后，把**贴着框的标签行**并回来（否则子图标签会被切掉——
                    # 视觉专员第五轮对 PipeDRAM p3 的判定正是"四个子图只确认了 (a)"）。
                    _nr = _norm(r.x0, r.y0, r.x1, r.y1, W, H)
                    if max(w, h) < STRUCT_MIN_PT:
                        _gcx = (_nr["x0"] + _nr["x1"]) / 2
                        _gcy = (_nr["y0"] + _nr["y1"]) / 2
                        if not _point_in(_wboxes, _gcx, _gcy):
                            glyphs.append(_nr)      # 不在词框里 ⇒ 不是正文行
                        continue
                    ink.append((r.x0, r.y0, r.x1, r.y1))
            except Exception:
                ink = []
            # v1.28.0（第六十七轮）：**只删"孤立在正文带里的文字底纹"**（既不误伤图元，也不再让
            # 正文被并进真值区）。判据三条同时成立才删该墨迹：
            #   ① 高度 ≤6% 页高（一行字高的背景条，不是图元）；
            #   ② 与 ≥2 条"正文行"有大面积重叠（底纹的特征）；
            #   ③ 与**任何"高块"墨迹都不相交**（高块 = 高度 >6% 页高的图元；
            #      图里的合法填充框旁边必然有高块，底纹所在的正文带里没有）。
            # 这一条是在"删（p12 正文被并入）"与"不删（DDR5 p3 图例框被误删）"之间找到的分界线。
            try:
                _tall = [q for q in ink if (_norm(*q, W, H)["y1"] - _norm(*q, W, H)["y0"]) > 0.06]
                _drop = []
                for q in ink:
                    _qn = _norm(*q, W, H)
                    if (_qn["y1"] - _qn["y0"]) > 0.06:
                        continue
                    _hit = 0
                    for _k, _rw in enumerate(_prowh):
                        if not (_k < len(_pprose) and _pprose[_k]):
                            continue
                        _ix = max(0.0, min(_qn["x1"], _rw["x1"]) - max(_qn["x0"], _rw["x0"]))
                        _iy = max(0.0, min(_qn["y1"], _rw["y1"]) - max(_qn["y0"], _rw["y0"]))
                        if _ix > 0 and _iy > 0:
                            _hit += 1
                    if _hit < 2:
                        continue
                    _near_tall = False
                    for _t2 in _tall:
                        _tn = _norm(*_t2, W, H)
                        _ix = max(0.0, min(_qn["x1"], _tn["x1"]) - max(_qn["x0"], _tn["x0"]))
                        _iy = max(0.0, min(_qn["y1"], _tn["y1"]) - max(_qn["y0"], _tn["y0"]))
                        if _ix > 0 and _iy > 0:
                            _near_tall = True
                            break
                    if not _near_tall:
                        _drop.append(q)
                if _drop:
                    _dropped = {id(x) for x in _drop}
                    ink = [q for q in ink if id(q) not in _dropped]
            except Exception as _e2:                          # noqa: BLE001
                report_failure("figtruth/textbg", _e2)

            # 诊断（`ZJ_DEBUG_FIGTRUTH=1`）：报出进入聚类的墨迹数量与纵向分布。
            # 第六十九轮加：排查"图区整块消失"时，必须先分清是**没进 ink** 还是**聚类后丢**。
            try:
                _ys = sorted(_norm(*q, W, H)["y0"] for q in ink)
                _hist = {}
                for _yv in _ys:
                    _hist[int(_yv * 10)] = _hist.get(int(_yv * 10), 0) + 1
                _dbg(f"p{page} ink={len(ink)} glyphs={len(glyphs)} "
                     f"small={len(_small_clusters)} y-hist(0.1)= {sorted(_hist.items())}")
            except Exception:
                pass

            # **多尺度聚类**（第五十八轮）：稀疏图（散点/热力图/点数很少的坐标图）的图元之间
            # 间隙大于 `MERGE_GAP_PT=14pt`，一次聚类会得到"一堆孤立小块"，每个都小于 `MIN_AREA`
            # ⇒ 整张图在真值层消失。实测 `ml.serving/2609.35569` p7 的 Figure 6（热力图）：
            # 该带内 33 个图元两两间隙 >14pt，聚类结果为空，于是这一页只认出上面的 Figure 5。
            # 规则：**一次聚不出来就放大间隙再试**（14→28→42pt），只在"一个区都没有"时启用，
            # 且要求墨迹数 ≥8（低于此数说明页面本来就没什么图，放大只会造噪声）。
            _boxes = _cluster_pt(ink, MERGE_GAP_PT)
            # ②（旧）**小簇聚合**：试过（把 <MIN_AREA 的小簇按 ≤6% 页间隙单链接合并），
            # 对 `2609.35569` p7 的 Figure 6 有效（能合成 0.099 面积的区），
            # **但 11 页几何基线 4/11 不一致**（DDR5 p3 两张卡被并成一张跨整页的卡、
            # SCORAS p11 多出一张页顶假卡、QIEO p6 的 Fig.2 被削）。
            # ⇒ **整段撤回**：聚合间隙 6% 页对"两图之间"和"一张图的多个面板之间"没有区分力。
            # 下一轮要用"面板间距自适应"（按页面已有图区的最小间距标定），不是拍一个固定值。
            for b in _boxes:
                rect = _norm(*b, W, H)
                _ra = _area(rect)
                if _ra > MAX_AREA:
                    continue
                if not (MIN_AREA <= _ra <= MAX_AREA):
                    if _ra <= MAX_AREA:
                        # 只存几何（`n_in`/`grid_like` 在面积过滤之后才赋值，引用会炸）
                        _small_clusters.append(dict(rect))
                    continue
                    continue
                n_in = sum(1 for q in ink
                           if _inter(rect, _norm(*q, W, H)) > 0.5 * _area(_norm(*q, W, H)))
                # v1.28.0（第六十九轮）：**"整页级浅底"独自成一簇 ⇒ 那是背景板，不是图**。
                # 实测 `2609.13585` p1（标题页）：整页只有一个图元（470×340pt 的摘要底色块，
                # 无描边、fill=(1.0,0.98,0.94)），它独自成为一个 0.33 页的"图区"，
                # 兜底卡因此把标题/作者/摘要整体裁成了一张"图"（视觉判定："本页无图"）。
                # 判据收紧到只打这一类：**簇里只有 1 个图元** 且 该图元就是那块浅底。
                # 图里的浅色面板/散点（DDR5 p3、PipeDRAM p8）簇内有大量其它图元，不受影响。
                if n_in <= 1 and _pale_plates:
                    if any(_inter(rect, _pp) >= 0.95 * _area(_pp) for _pp in _pale_plates):
                        _dbg(f"p{page} 丢弃整页浅底区: ({rect['x0']:.3f},{rect['y0']:.3f})-"
                             f"({rect['x1']:.3f},{rect['y1']:.3f})")
                        continue
                # 表格判定：区域内含大量横竖长直段（网格）且这些段在区域内的比例高
                grid_like = (segs_h + segs_v) >= GRID_MIN_SEGS
                # 已经被位图区域覆盖的矢量（位图外框/阴影）不重复记
                if any(_inter(rect, o) > 0.7 * _area(rect) for o in out):
                    continue
                # **朝题注一侧**把"图与题注之间的标签带"并进来（绝不朝背离题注的一侧扩）。
                # 依据（视觉专员第五轮）：结构墨迹定界会把"图下方的子图标签行"（(c)/(d)）切掉，
                # 而图上方的正文行必须排除——两者的区别不在"是不是文字"（都是文字），
                # 而在**方位**：图与它的题注之间的文字是标签，题注另一侧的文字是正文。
                # 这是一条版面语义规则：任何论文、任何版式都成立。
                _cap = None
                for _b in blocks or []:
                    if str(_b.get("role") or "") != "caption":
                        continue
                    _cr = _b.get("rect") or {}
                    try:
                        _c = {k: float(_cr[k]) for k in ("x0", "y0", "x1", "y1")}
                    except Exception:
                        continue
                    # 同栏（横向重叠 ≥ 较窄者 50%），否则不是这张图的题注
                    _ox = max(0.0, min(rect["x1"], _c["x1"]) - max(rect["x0"], _c["x0"]))
                    _wmin = max(1e-9, min(rect["x1"] - rect["x0"], _c["x1"] - _c["x0"]))
                    if _ox / _wmin < 0.5:
                        continue
                    if _c["y0"] >= rect["y1"]:
                        _gap = _c["y0"] - rect["y1"]
                        if _gap <= 0.06 and (_cap is None or _gap < _cap[0]):
                            _cap = (_gap, "below", _c)
                    elif _c["y1"] <= rect["y0"]:
                        _gap = rect["y0"] - _c["y1"]
                        if _gap <= 0.06 and (_cap is None or _gap < _cap[0]):
                            _cap = (_gap, "above", _c)
                if _cap is not None and _cap[1] == "below":
                    # 朝题注一侧并入，上限 26pt（约两行）。**只按方位判断，不再看文字层**：
                    # 图例行/横轴标题本身就躺在文本层里，任何"带内有词就不并"的守卫都会把它们挡回去
                    # （第 12 轮实测：p8 不变、p12 与 p10 反而更短）。方位才是判据——
                    # 图与它自己的题注之间是标签，题注另一侧才是正文（第 6 轮已用它修好 p3 顶部）。
                    _y1 = min(_cap[2]["y0"] - 0.004, rect["y1"] + GLYPH_JOIN_PT / H)
                    if _y1 > rect["y1"]:
                        rect = {**rect, "y1": round(_y1, 4)}
                elif _cap is not None and _cap[1] == "above":
                    _y0 = max(_cap[2]["y1"] + 0.004, rect["y0"] - GLYPH_JOIN_PT / H)
                    if _y0 < rect["y0"]:
                        rect = {**rect, "y0": round(_y0, 4)}
                # v1.28.0（第三十一轮）：**图例行并入（图形证据，不碰文字层）**。
                # 依据：SCORAS p10 的四条曲线没有图例——图例那一行在卡的顶边之上被切掉。
                # 判据刻意用**矢量证据**而非文字：向上 ≤20pt 的带内若有 **≥2 个非白填充的小色块**
                # （图例色标就是这种形状），且该带内**没有横跨整栏的词行**（正文行的特征），就并入。
                # 这绕开了"图内文字 vs 正文"的死结（那条四次失败），因为图例色标是图元不是文字。
                _up = 20.0 / H
                _b0 = max(0.0, rect["y0"] - _up)
                _band = {"x0": rect["x0"], "y0": _b0, "x1": rect["x1"], "y1": rect["y0"]}
                _patches = 0
                for _dr in _draws:
                    _r = _dr.get("rect")
                    if _r is None:
                        continue
                    _f = _dr.get("fill")
                    if not (isinstance(_f, (list, tuple)) and len(_f) >= 3):
                        continue
                    try:
                        if all(float(c) >= 0.97 for c in _f[:3]):
                            continue          # 白填充=背景
                    except Exception:
                        continue
                    _n = _norm(_r.x0, _r.y0, _r.x1, _r.y1, W, H)
                    _ca = max(1e-9, _area(_n))
                    if _ca > 0.004:           # 太大就不是图例色标
                        continue
                    if (_inter(_band, _n) / _ca) >= 0.8:
                        _patches += 1
                # "正文行"的判据必须是**铺满整栏**的字行（≥4 个词、横向跨度 ≥图宽的 60%），
                # 不能是"带内有任意词"——图例的文字本身就是词，用"任意词"会把图例挡回去
                # （第三十一轮实测：p10 的图例就是这么漏掉的）。
                _ws_in = [_wb for _wb in _wboxes
                          if _wb["y1"] >= _band["y0"] and _wb["y0"] <= _band["y1"]]
                _has_row = False
                if len(_ws_in) >= 4:
                    _sp = (max(w["x1"] for w in _ws_in) - min(w["x0"] for w in _ws_in))
                    if _sp >= 0.6 * max(1e-6, rect["x1"] - rect["x0"]):
                        _has_row = True
                if _patches >= 2 and not _has_row and _b0 < rect["y0"]:
                    rect = {**rect, "y0": round(_b0, 4)}

                # v1.28.0（第二十九轮）：**横向扩展**（左右各 ≤40pt，遇 4pt 空白带即停）。
                # 依据（第 28 轮整页指认）：Fig.4 真实左边界 0.570，我们的真值 0.625 —— 差的 34pt
                # 正是 **y 轴标签/刻度**；它们与图同处一个横向连通带，只是被"只朝题注并"排除了。
                # 判据是**几何连通性**（空白带 >4pt 即视为分离），不涉及"是不是文字"。
                # 纵向仍然只朝题注一侧并（图上方是正文段落，这条第 6 轮已验证）。
                def _content_y(band) -> bool:
                    for _wb in _wboxes:
                        if (min(band["x1"], _wb["x1"]) > max(band["x0"], _wb["x0"])
                                and min(band["y1"], _wb["y1"]) > max(band["y0"], _wb["y0"])):
                            return True
                    for _g in glyphs:
                        if (min(band["x1"], _g["x1"]) > max(band["x0"], _g["x0"])
                                and min(band["y1"], _g["y1"]) > max(band["y0"], _g["y0"])):
                            return True
                    for _r in ink:
                        _n = _norm(*_r, W, H)
                        if (min(band["x1"], _n["x1"]) > max(band["x0"], _n["x0"])
                                and min(band["y1"], _n["y1"]) > max(band["y0"], _n["y0"])):
                            return True
                    return False

                # v1.28.0（第四十三轮）：**横向扩展不得超过"与相邻区域间隙的一半"**。
                # 根因实测（DDR5 p3）：同一张右栏图被聚成 (0.52–0.821) 与 (0.73–0.923) 两簇，
                # 因为两簇各自向对方方向扩了 0.065 页宽 → 扩完互相重叠，看起来像"两个重复区"。
                # 规则：扩展的目标是"够到自己的坐标轴标签"，不是"吞并邻居"，因此以邻居间隙的一半为硬上限。
                _gap_to_neighbour = []
                for _other in out:
                    if all(abs(_other[k] - rect[k]) < 1e-9 for k in ("x0", "y0", "x1", "y1")):
                        continue
                    if _other["x1"] <= rect["x0"]:
                        _gap_to_neighbour.append(rect["x0"] - _other["x1"])
                    elif _other["x0"] >= rect["x1"]:
                        _gap_to_neighbour.append(_other["x0"] - rect["x1"])
                _cap = 40.0
                if _gap_to_neighbour:
                    _cap = min(_cap, max(0.0, min(_gap_to_neighbour)) * W / 2.0)
                _lim = _cap
                _step = 4.0
                rect_owner = rect
                for _side in ("left", "right"):
                    _cur = rect["x0"] if _side == "left" else rect["x1"]
                    _moved = 0.0
                    while _moved < _lim:
                        _nx = _cur - _step / W if _side == "left" else _cur + _step / W
                        # v1.28.0（第六十一轮）：**横向扩展不许跨栏**。
                        # 实测 PipeDRAM p12：图在左栏，扩展靠"带内有词"判断连通性 —— 而栏间
                        # 只有 16pt，词框包围盒一碰边就算"有内容"，于是扩展一路吃到右栏的正文，
                        # 卡右缘因此切出一条"他栏正文残条"（视觉专员判 FAIL）。"
                        # 规则：若页面存在栏间空带（gutter），扩展不得越过它；除非墨迹本来就跨栏。
                        if _gutter is not None:
                            if _side == "right" and rect["x1"] <= _gutter[0] + 0.004 \
                                    and _nx > _gutter[1]:
                                break
                            if _side == "left" and rect["x0"] >= _gutter[1] - 0.004 \
                                    and _nx < _gutter[0]:
                                break
                        if _nx < 0.0 or _nx > 1.0:
                            break
                        _b = {"x0": min(_cur, _nx), "y0": rect["y0"],
                              "x1": max(_cur, _nx), "y1": rect["y1"]}
                        if not _content_y(_b):
                            break
                        _cur = _nx
                        _moved += _step
                    if _moved >= _step:
                        if _side == "left":
                            rect = {**rect, "x0": round(_cur, 4)}
                        else:
                            rect = {**rect, "x1": round(_cur, 4)}
                _dbg(f"p{page} 聚类后 vector 区: ({rect['x0']:.3f},{rect['y0']:.3f})-"
                     f"({rect['x1']:.3f},{rect['y1']:.3f}) area={_area(rect):.3f}")
                # v1.28.0（第六十九轮）：**"图区在正文行处截止"这条规则已撤回**。
                # 试过两版（`prose_rows` 逐行、`paragraph_rows` 成段），都会把**图内文字**
                # 当正文界：QIEO p4 的 Fig.1 内部有成排的宽标签（User Applications / Python
                # scripts / …），成段判据照样命中 ⇒ 卡底被砍到 0.482（该卡正是用户点名
                # "只能显示部分图"的那张，上一轮刚视觉 PASS 到 0.595）。
                # 结论：**"图区该到哪"不能靠文字行来判**，只能靠墨迹；"卡里不许有正文"
                # 由卡片层负责（`enforce_card_edges_off_rows` 的成段排除 +
                # `cards_without_caption` 的段落否决）。少一把尺子，结果反而稳。
                out.append({**rect, "kind": "vector", "n_img": 0,
                            "n_path": n_in, "grid_like": bool(grid_like),
                            "area": round(_area(rect), 4)})
        # v1.28.0（第十轮定性、第十一轮实现）：**合并"同一张图被切成的相邻两块"**。
        # 证据：120 页抽样里 4 个"一卡覆盖 ≥2 真值区"的实例，每张卡都是**几乎完整盖住一个区
        # （0.97 / 0.58）顺带压到相邻另一个（0.32–0.39）** —— 那是聚类把一张整图沿面板间距切开了，
        # 不是卡片跨图。判据（纯几何）：两区「竖向间距 ≤ 较小者高度的 50%」且「横向重叠 ≥ 较窄者 50%」。
        def _a(r: dict) -> float:
            return max(1e-9, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))

        def _ix(a: dict, b: dict) -> float:
            return max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))

        merged = True
        while merged and len(out) > 1:
            merged = False
            for i in range(len(out)):
                for j in range(i + 1, len(out)):
                    a, b = out[i], out[j]
                    ha, hb = a["y1"] - a["y0"], b["y1"] - b["y0"]
                    vgap = max(0.0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
                    ox = _ix(a, b)
                    wmin = max(1e-9, min(a["x1"] - a["x0"], b["x1"] - b["x0"]))
                    if vgap <= 0.5 * min(ha, hb) and ox / wmin >= 0.5:
                        u = {"x0": min(a["x0"], b["x0"]), "y0": min(a["y0"], b["y0"]),
                             "x1": max(a["x1"], b["x1"]), "y1": max(a["y1"], b["y1"])}
                        out[i] = {**a, **u, "n_img": a["n_img"] + b["n_img"],
                                  "n_path": a["n_path"] + b["n_path"],
                                  "grid_like": bool(a["grid_like"] or b["grid_like"]),
                                  "area": round(_a(u), 4), "merged_from": 2}
                        out.pop(j)
                        merged = True
                        break
                if merged:
                    break

        # v1.28.0（第三十九轮）：**区域内按"行墨迹密度"切掉稀疏的头部**。
        # 证据：PipeDRAM p12 的真值 (0.051,0.476)-(0.576,0.737) 顶部 4 行正文与图的色块同处一个 y 区间，
        # 视觉专员因此看到"顶部含 4 行正文"。纯图形判据：自顶向下按 1% 页高扫描，
        # 一旦遇到"该带内墨迹横向覆盖 ≥ 区域宽度的 25%"的行就停 —— 正文行只有零散墨迹，图形行才有密集覆盖。
        def _row_cov(y: float) -> float:
            hit = 0.0
            for _r in ink:
                _n = _norm(*_r, W, H)
                if _n["y0"] <= y + 0.005 and _n["y1"] >= y:
                    hit += min(_n["x1"], 1.0) - max(_n["x0"], 0.0)
            return hit / max(1e-9, min(1.0, 1.0))

        _trimmed = []
        for _r in out:
            # 只对**矢量**区域做密度裁头；位图区域（raster）没有 drawings，绝不裁
            # （第四十轮实测：不加这条会把 QIEO p6 的 Fig.2 顶部白裁掉 8%）。
            if str(_r.get("kind")) != "vector":
                _trimmed.append(_r)
                continue
            _inside = [k for k in ink
                       if (_norm(*k, W, H)["y0"] >= _r["y0"] - 0.01
                           and _norm(*k, W, H)["y1"] <= _r["y1"] + 0.01)]
            if not _inside:
                _trimmed.append(_r)
                continue
            _w = max(1e-6, _r["x1"] - _r["x0"])
            _y = _r["y0"]
            _limit = min(_r["y1"] - 0.05, _r["y0"] + 0.08)      # 最多裁掉 8% 页高
            while _y < _limit:
                _cov = 0.0
                for _k in ink:
                    _n = _norm(*_k, W, H)
                    if _n["y0"] <= _y + 0.010 and _n["y1"] >= _y:
                        _cov += max(0.0, min(_n["x1"], _r["x1"]) - max(_n["x0"], _r["x0"]))
                if _cov / _w >= 0.25:
                    break
                _y += 0.01
            if _y > _r["y0"] + 0.005:
                _r = {**_r, "y0": round(_y, 4)}
                _r["area"] = round(_area(_r), 4)
            _trimmed.append(_r)
        out = _trimmed

        # 跨栏区切分：试过（在 `_gutter` 处把跨栏的区域切成左右两半），
        # 但 `2607.06202` p10 上**没有检测到栏间空带**（该页正文与图在横向上交叠，
        # 词框 x 覆盖直方图没有零覆盖带）⇒ 规则不触发，Figure 9/10 仍无卡。
        # ⇒ 整段撤回（不留不生效的代码）。下一轮改用"按图元的 x 分布找界"，
        # 或用视觉给出的裁剪窗口做**版面模型**级别的判定。

        # v1.28.0（第三十八轮）：**题注不可能落在图区内部 ⇒ 用题注把区域切开**。
        # 证据：SCORAS p11 整页指认确认是 **2 张图（各三联）+ 1 张表**，
        # 而真值给出 3 条"从 0.428 一直到 0.814"的竖条——把 Fig.3 与 Fig.4 上下并成了一条。
        # 判据（排版事实）：一个题注块若落在某区域的 y 区间内部（且横向有重叠），
        # 该区域必然包含了两张图；在题注处切成上下两段即可。
        _caps = []
        # **题注的两个来源取并集**（第六十二轮）：① 块角色 `role=="caption"`；
        # ② **文字形态**（`Figure N:` / `Fig. N.` 开头的行）。角色会错 —— 实测
        # `2607.06202` p10 的 `Figure 8:` 被判成 `junk`，于是"按题注切区"整条失效，
        # 四张图（Fig.7/8/9/10）只切出一张。形态判据与 `caption_rows()` 同一把尺子。
        try:
            for _rw in _prowh:
                _t = str(_rw.get("text") or "").strip()
                if _t and _CAPTION_HEAD.match(_t):
                    _caps.append({"x0": float(_rw["x0"]), "y0": float(_rw["y0"]),
                                  "x1": float(_rw["x1"]), "y1": float(_rw["y1"])})
        except Exception:
            pass
        for _b in blocks or []:
            if str(_b.get("role") or "") != "caption":
                continue
            _r = _b.get("rect") or {}
            _got = None
            try:
                _got = {k: float(_r[k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                _got = None
            if _got is None or (_got["x1"] - _got["x0"]) <= 0:
                # **题注块的 `rect` 可能是空的**（这些块是"存根"，真实坐标只在行数据/`fig` 里）。
                # 实测 `2607.06202` p10：`Figure 8:` 题注 rect 全是 0 ⇒ 下面"按题注切区"整条失效，
                # 于是"图 7 / 图 8 / 图 9 / 图 10"四张图的那一页只切出两半、只出一张卡。
                # 回落到 `fig` 的矩形（若有）。
                _fr = _b.get("fig") or {}
                try:
                    _got = {k: float(_fr[k]) for k in ("x0", "y0", "x1", "y1")}
                except Exception:
                    _got = None
            if _got is None or (_got["x1"] - _got["x0"]) <= 0:
                # 再退一步：**按题注文字在行数据里定位**（与 `caption_rows` 同一把尺子）。
                _t = str(_b.get("text") or "").strip()
                if _t:
                    _pref = _t[:24]
                    _hit = [r for r in _prowh
                            if str(r.get("text") or "").strip().startswith(_pref[:16])]
                    if _hit:
                        _got = {"x0": min(x["x0"] for x in _hit), "y0": min(x["y0"] for x in _hit),
                                "x1": max(x["x1"] for x in _hit), "y1": max(x["y1"] for x in _hit)}
            if _got is not None and (_got["x1"] - _got["x0"]) > 0:
                _caps.append(_got)
        _dbg(f"p{page} 题注切区：题注 {len(_caps)} 条 {[round(c['y0'],3) for c in _caps]}")
        if _caps:
            _new = []
            for _r in out:
                _parts = [( _r["y0"], _r["y1"])]
                for _c in _caps:
                    _next = []
                    for (a0, a1) in _parts:
                        inside = (_c["y0"] > a0 + 0.01) and (_c["y1"] < a1 - 0.01)
                        ox = max(0.0, min(_r["x1"], _c["x1"]) - max(_r["x0"], _c["x0"]))
                        if inside and ox > 0:
                            _next.append((a0, round(_c["y0"] - 0.003, 4)))
                            _next.append((round(_c["y1"] + 0.003, 4), a1))
                        else:
                            _next.append((a0, a1))
                    _parts = [p for p in _next if p[1] - p[0] >= 0.03]
                for (a0, a1) in _parts:
                    _rr = {**_r, "y0": round(a0, 4), "y1": round(a1, 4)}
                    _rr["area"] = round(_area(_rr), 4)
                    if _area(_rr) >= MIN_AREA:
                        _new.append(_rr)
            out = _new

        # v1.28.0（第五十一轮）：**把紧贴上沿的小字形收进来**（≤10pt，且该 y 带里字形数 ≤3）。
        # 实测 DDR5 p3：图顶的编号圈"①"只有约 10pt，低于 STRUCT_MIN_PT 阈值 ⇒ 没参与定界，
        # 于是卡的上沿把圆圈切掉一半（视觉专员："① 的编号圈上缘被切"）。
        # 判据刻意收得很紧：只在"紧邻(≤10pt)、横向在图内、且这一带只有零星几个字形"时才并入——
        # 成行的正文一行会有十几个字形，不会被并进来。
        _ext = []
        for _r in out:
            if str(_r.get("kind")) != "vector":
                _ext.append(_r)
                continue
            _y0 = _r["y0"]
            _lim = _y0 - 10.0 / H
            _best = _y0
            _bands = {}
            for _g in glyphs:
                gcx = (_g["x0"] + _g["x1"]) / 2
                if not (_r["x0"] <= gcx <= _r["x1"]):
                    continue
                if _lim <= _g["y1"] <= _y0 + 0.002:
                    _bands.setdefault(round(_g["y0"], 2), []).append(_g)
            for _k, _gl in _bands.items():
                if len(_gl) <= 3:
                    _best = min(_best, min(g["y0"] for g in _gl))
            if _best < _y0:
                _r = {**_r, "y0": round(_best, 4), "area": round(_area({**_r, "y0": _best}), 4)}
            _ext.append(_r)
        out = _ext

        # v1.28.0（第五十九轮）：**小面板挂到包含它的区域上（不单独成区、不全局合并）**。
        # 为什么不能全局合并（前四次失败教训）：全局规则会把相邻的两张图缝在一起
        # （DDR5 p3 被并成 0.015–0.933）、还会造出重复卡（PipeDRAM p8）。
        # 现在只做一件事：若小聚类**横向落在某个区域内（±0.02）且纵向间隙 ≤0.06**，
        # 就记到该区域的 `panels` 里；要不要用它，由卡片层（cards_from_regions）决定。
        # 这样"是否并入"始终依附于"某个已经成立的图区"，不会跨图。
        # ② **孤立小簇聚合**（第五十九轮，第三版）：
        # 前两版失败的原因很具体 —— 把**紧贴已有图区**的小簇也拿去聚合，等于把"图的面板"
        # 和"相邻的另一张图"混为一谈（DDR5 p3 两张卡被并成一张跨整页卡、SCORAS p11 多出假卡）。
        # 这一版只聚合**远离任何已有区（双向间隙 >2% 页）**的小簇 —— 它们不属于任何已成立的图，
        # 只能是"某张稀疏图自己被拆碎"的碎片。聚合间隙用 5%（= 失败那版 6% 的一半略多），且**只对孤立碎片**生效。
        try:
            if _small_clusters and out:
                _iso = []
                for _sc in _small_clusters:
                    _far = True
                    for _o in out:
                        _hx = max(0.0, max(_sc["x0"], _o["x0"]) - min(_sc["x1"], _o["x1"]))
                        _vy = max(0.0, max(_sc["y0"], _o["y0"]) - min(_sc["y1"], _o["y1"]))
                        if _hx <= 0.02 and _vy <= 0.02:
                            _far = False
                            break
                    if _far:
                        _iso.append(_sc)
                if len(_iso) >= 2:
                    _grp2 = []
                    for _sc in _iso:
                        _hit = None
                        for _g in _grp2:
                            for _q in _g:
                                # 同一 y 带内的并排面板：纵向重叠 ≥50% 且横向间隙 ≤12% 页。
                                # （**不跨 y 方向合并** —— DDR5 p3 那次失败正是纵向并出了跨整页的卡。）
                                _hov = max(0.0, min(_sc["y1"], _q["y1"]) - max(_sc["y0"], _q["y0"]))
                                _hmin = max(1e-9, min(_sc["y1"] - _sc["y0"], _q["y1"] - _q["y0"]))
                                _xgap = max(0.0, max(_sc["x0"], _q["x0"]) - min(_sc["x1"], _q["x1"]))
                                if _hov / _hmin >= 0.5 and _xgap <= 0.12:
                                    _hit = _g
                                    break
                            if _hit is not None:
                                break
                        if _hit is None:
                            _grp2.append([_sc])
                        else:
                            _hit.append(_sc)
                    for _g in _grp2:
                        _u2 = {"x0": min(q["x0"] for q in _g), "y0": min(q["y0"] for q in _g),
                               "x1": max(q["x1"] for q in _g), "y1": max(q["y1"] for q in _g)}
                        if MIN_AREA <= _area(_u2) <= MAX_AREA:
                            out.append({**_u2, "kind": "vector", "n_img": 0,
                                        "n_path": len(_g), "grid_like": False,
                                        "area": round(_area(_u2), 4), "from_small": len(_g)})
                            _dbg(f"p{page} 孤立小簇聚合：{len(_g)} 个 → "
                                 f"({_u2['x0']:.3f},{_u2['y0']:.3f})-({_u2['x1']:.3f},{_u2['y1']:.3f})")
        except Exception:
            pass
        if _small_clusters:
            for _sc in _small_clusters:
                _best = None
                for _o in out:
                    # v1.28.0（第六十七轮）：**允许"左右紧邻"的面板**（不再要求被包含）。
                    # 实测 DDR5 `2609.36111 p3`：Fig.1 左半（`Memory Controller DUT/PYH` 与
                    # `Unified MR API` 两个小框，x 0.085–0.193）自成一个小聚类（面积 0.0035 < MIN_AREA），
                    # 它与主区（x 0.210–0.478）**左右相邻、同一 y 带**，但不被主区包含 ⇒ 旧规则挂不上，
                    # 于是卡从 0.189 起，**图左侧被切**（用户实测："page3 的 fig1，左侧被截断了"）。
                    # 判据：横向间隙 ≤0.02 页（≈12pt，远小于栏间距）+ 纵向重叠 ≥50%。
                    _cont = not (_sc["x0"] < _o["x0"] - 0.02 or _sc["x1"] > _o["x1"] + 0.02)
                    if not _cont:
                        _hgap = max(0.0, max(_sc["x0"], _o["x0"]) - min(_sc["x1"], _o["x1"]))
                        _hov = max(0.0, min(_sc["y1"], _o["y1"]) - max(_sc["y0"], _o["y0"]))
                        _hmin = max(1e-9, min(_sc["y1"] - _sc["y0"], _o["y1"] - _o["y0"]))
                        if _hgap > 0.02 or _hov / _hmin < 0.5:
                            continue
                    _vg = max(0.0, max(_sc["y0"], _o["y0"]) - min(_sc["y1"], _o["y1"]))
                    if _vg > 0.06:
                        continue
                    if _best is None or _vg < _best[0]:
                        _best = (_vg, _o)
                if _best is not None:
                    _best[1].setdefault("panels", []).append(
                        {k: round(_sc[k], 4) for k in ("x0", "y0", "x1", "y1")})

        # v1.28.0（第五十三轮，按用户裁决）：**边界不许横穿一整行文字**。
        # 用户裁决（原话）："允许仅用于'否决整行正文'地使用文本层"；
        # 且验收口径为"图能完整呈现 + 图内文字全量翻译"，**允许卡内存在少许正文**。
        # 因此这里只用文本层做一件事：若某条区域的上下边界正好切在**一行文字中间**，
        # 就把边界挪到该行的外侧（把整行完整纳入，而不是切半行）——切半行比多带一行更难看，
        # 也更可能让翻译/热区错位。判据仅"整行否决"，不用于挑选图内标签。
        if _wboxes:
            _adj = []
            for _r in out:
                _y0, _y1 = _r["y0"], _r["y1"]
                for _wb in _wboxes:
                    ox = max(0.0, min(_r["x1"], _wb["x1"]) - max(_r["x0"], _wb["x0"]))
                    if ox / max(1e-9, _wb["x1"] - _wb["x0"]) < 0.30:
                        continue
                    if _wb["y0"] < _y0 < _wb["y1"]:            # 切穿顶边
                        _y0 = min(_y0, max(0.0, _wb["y0"] - 0.002))
                    if _wb["y0"] < _y1 < _wb["y1"]:            # 切穿底边
                        _y1 = max(_y1, min(1.0, _wb["y1"] + 0.002))
                if (_y0, _y1) != (_r["y0"], _r["y1"]):
                    _nr = {**_r, "y0": round(_y0, 4), "y1": round(_y1, 4)}
                    _nr["area"] = round(_area(_nr), 4)
                    _adj.append(_nr)
                else:
                    _adj.append(_r)
            out = _adj

        # v1.53.0：**密集小图元簇（热力图/散点/矩阵色块）兜底**。
        # 现场：DeepSeek p28/p49–53 的专家负载热力图由数百~数千个 2–3pt 的着色小格组成，
        # 每个都低于 `STRUCT_MIN_PT`，因此全部落进 `glyphs`、`ink` 仅剩 1 条页眉线 →
        # 真值层整页 0 区域，图卡与图内文字全部丢失。规则（与论文无关）：
        # ① 仅在结构墨迹没有产出任何区域时启用（不改变已有图区）；
        # ② 小图元按 24pt 间隙聚类（热力图行距约 23pt；更大队列会吞并邻图，只在无结果时放大到 36pt）；
        # ③ 簇必须够大（宽≥25% 页、高≥4.5% 页、面积≥2% 页）且含 ≥48 个小图元；
        # ④ 必须由题注锚定，或紧邻 `(a)/(b)…` 子图标签（续页图），避免把公式/装饰小图元误当图。
        # 说明：这不是页号特例；任何由小图元构成且带题注/子图标签的图都适用。
        if not out and len(glyphs) >= 48:
            try:
                _gpt = [(g["x0"] * W, g["y0"] * H, g["x1"] * W, g["y1"] * H) for g in glyphs]
                _has_fig_cap = any(
                    str(b.get("role") or "") == "caption"
                    and re.match(r"^\s*(?:Fig(?:ure)?\.?|图|TABLE|Table|Scheme|Chart)\s*[0-9IVXivx]+",
                                 str(b.get("text") or ""), re.I)
                    for b in (blocks or []))
                _sub_labels = []
                for b in (blocks or []):
                    _t = str(b.get("text") or "").strip()
                    if len(_t) <= 140 and re.search(r"\([a-z]\)", _t, re.I):
                        _rr = b.get("rect") or {}
                        try:
                            _sub_labels.append({k: float(_rr[k]) for k in ("x0", "y0", "x1", "y1")})
                        except Exception:
                            pass
                for _gap_pt in (24.0, 36.0):
                    _cands = []
                    for _b in _cluster_pt(_gpt, _gap_pt):
                        _r = _norm(*_b, W, H)
                        _ra = _area(_r)
                        if _ra < 0.02 or _ra > 0.60:
                            continue
                        if (_r["x1"] - _r["x0"]) < 0.25 or (_r["y1"] - _r["y0"]) < 0.045:
                            continue
                        _nin = sum(1 for g in glyphs
                                   if _r["x0"] - 0.002 <= (g["x0"] + g["x1"]) / 2 <= _r["x1"] + 0.002
                                   and _r["y0"] - 0.002 <= (g["y0"] + g["y1"]) / 2 <= _r["y1"] + 0.002)
                        if _nin < 48:
                            continue
                        _anchored = _has_fig_cap
                        if not _anchored:
                            for _lr in _sub_labels:
                                _ox = max(0.0, min(_r["x1"], _lr["x1"]) - max(_r["x0"], _lr["x0"]))
                                _wmin = max(1e-9, min(_r["x1"] - _r["x0"], _lr["x1"] - _lr["x0"]))
                                if _ox / _wmin >= 0.4 and _lr["y0"] >= _r["y0"] - 0.02 and _lr["y0"] <= _r["y1"] + 0.14:
                                    _anchored = True
                                    break
                        if not _anchored:
                            continue
                        _cands.append({**_r, "kind": "vector", "n_img": 0,
                                       "n_path": _nin, "grid_like": False,
                                       "area": round(_ra, 4), "from_glyphs": _nin})
                    if _cands:
                        out.extend(_cands)
                        _dbg(f"p{page} 小图元簇兜底：gap={_gap_pt} → {len(_cands)} 区")
                        break
            except Exception as _e:
                report_failure("figtruth/glyph_clusters", _e)

        out.sort(key=lambda r: -r["area"])
        out.sort(key=lambda r: -r["area"])
        return out
    finally:
        try:
            doc.close()
        except Exception:
            pass


def captions(settings: Settings, doc_id: str, page: int) -> list[dict]:
    """该页所有"题注样"文本块（用于"真值 ↔ 题注"配对率统计）。

    这里直接读版面块表（`layout.page_blocks`）里的 caption 块，不做新的文本判断——
    题注识别本身是另一套逻辑（`tables._is_figure_caption`），不在本模块重复实现。
    """
    try:
        from labs_reading import layout as L
        pb = L.page_blocks(settings, doc_id, page) or {}
    except Exception:
        return []
    out = []
    for b in pb.get("blocks") or []:
        if str(b.get("role")) != "caption":
            continue
        r = b.get("rect") or {}
        try:
            out.append({"text": str(b.get("text") or "")[:120],
                        "rect": {k: float(r.get(k) or 0) for k in ("x0", "y0", "x1", "y1")}})
        except Exception:
            continue
    return out


def distance(rect_a: dict, rect_b: dict) -> float:
    """两归一化矩形之间的**竖向**间隙（负值=重叠），与 `tables.bind_figure_units` 同口径。"""
    if rect_a["y1"] <= rect_b["y0"]:
        return rect_b["y0"] - rect_a["y1"]
    if rect_b["y1"] <= rect_a["y0"]:
        return rect_a["y0"] - rect_b["y1"]
    return -min(rect_a["y1"], rect_b["y1"]) + max(rect_a["y0"], rect_b["y0"])


def bench(settings: Settings, doc_id: str, page: int) -> dict:
    """单页诊断：真值区域 + 题注 + 归属方向（供 `scripts/fig_recall.py` 与排障用）。"""
    truth = page_truth(settings, doc_id, page)
    caps = captions(settings, doc_id, page)
    pairs = []
    for c in caps:
        best, bestd = None, 9.0
        for t in truth:
            d = distance(t, c["rect"])
            if d < bestd:
                best, bestd = t, d
        pairs.append({"caption": c["text"],
                      "nearest_truth": ({"area": best["area"], "kind": best["kind"],
                                         "grid_like": best["grid_like"]} if best else None),
                      "gap": round(bestd, 3) if best else None,
                      "direction": ("above" if best and best["y1"] <= c["rect"]["y0"]
                                    else "below" if best and best["y0"] >= c["rect"]["y1"]
                                    else "overlap") if best else None})
    return {"doc_id": doc_id, "page": page, "truth": truth, "captions": caps, "pairs": pairs}
