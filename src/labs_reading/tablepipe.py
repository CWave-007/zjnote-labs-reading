"""v1.53.1：表格整表重建 + 表内 cell 隔离（机制层，纯函数；不按页号特例）。

问题（v1.53.0 验收 P0-01/03/04）：表格页的单元格行常被切成 body/formula/junk 碎片，或整表
被拆成十几张数字墙/残表；表内 cell 又二次成卡，公式分类器把模型名/指标/数值标成“公式（不译）”。
根因不在某几页，而在：**表内 cell 没有被当成“表的子结构”隔离，整表也没有从页级行几何重建**。

机制：
1. 页级 `lines`（每格一行，带 x/y）按 y 聚成行、按 x 聚成列；只在有 `Table N` 题注（或已有
   table 块）附近成带，正文行（长句）与图卡区域不参与；
2. 对每个表带**从行几何重建整表**（`tbl.rows/cols/header`），写成一个 `role=table` 卡；
3. 表带内的 body/formula/junk/affiliation/contact/table 块全部移除（cell 隔离），题注/图卡保留；
4. 结构校验失败（行/列/非空 cell 不足）→ **整表原样卡**（`noTable`，仍是一张卡，不输出残表/数字墙）；
5. 题注在表上方或下方都可（按距离归带）；题注仍独立成卡；
6. 未被重建带覆盖的已有 table 块：只做表内 cell 隔离（不重建，保留原结构）。

调用点：`layout.page_blocks` 收尾（有 `lines` 的计算路径；缓存路径命中旧块）；需 bump
`_BLOCKS_CACHE_VERSION`。表内 cell 不再进入段落/公式/数字卡管线；真公式在表外保留。
"""
from __future__ import annotations
import re, statistics

_NUM_RE = re.compile(r"^[+\-−]?\(?\d+(?:[.,]\d+)?%?\)?$|^[+\-−]?\d+(?:\.\d+)?[BMKT]?$|^[-–—]$")
_HEADER_WORDS = {"model", "models", "params", "param", "method", "methods", "dataset", "datasets",
                 "benchmark", "benchmarks", "task", "tasks", "accuracy", "acc", "score", "scores",
                 "avg", "average", "size", "sizes", "layers", "layer", "heads", "head", "learning",
                 "rate", "batch", "tokens", "training", "human", "eval", "evaluation", "type",
                 "domain", "language", "languages", "setting", "settings", "results", "performance",
                 "model", "response", "responses", "question", "questions", "answer", "answers",
                 "baseline", "baselines", "win", "rate", "loss", "cost", "method", "metric"}
_CAP_RE = re.compile(r"^\s*(?:table|TABLE|表)\s*[0-9IVX]+", re.I)


def _rect(b):
    r = b.get("rect") or {}
    try:
        return (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
    except Exception:
        return None


def _lr(l):
    try:
        return (float(l["x0"]), float(l["y0"]), float(l["x1"]), float(l["y1"]))
    except Exception:
        return None


def _nums(t):
    return [w for w in t.split() if _NUM_RE.match(w.strip(".,;:()[]"))]


def _prose(t: str) -> bool:
    toks = t.split()
    if len(toks) >= 7 and len(_nums(t)) <= 1:
        return True
    if len(toks) >= 5 and len(_nums(t)) == 0 and re.search(r"[.!?。！？]$", t.strip()):
        return True
    return False


def _header_like(t: str) -> bool:
    low = t.lower()
    return any(w in low for w in _HEADER_WORDS)


def _overlap(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def _inside(rect, band, cover=0.55):
    r = _rect(rect)
    if not r:
        return False
    area = max(1e-9, (r[2] - r[0]) * (r[3] - r[1]))
    ov = _overlap(r, band)
    cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
    center = band[0] - 0.005 <= cx <= band[2] + 0.005 and band[1] - 0.005 <= cy <= band[3] + 0.005
    return center or ov / area >= cover


def _cluster_rows(lines, figs, *, allow_long=False):
    """Return cell-lines grouped by y into rows; exclude fig/caption areas.

    `allow_long=True` 仅用于“响应/问答表”（表头含 Response/Question/Answer/Example 且已有 table
    锚点）：这类表的单元格是成句回答，行宽远小于正文行；允许它们进入表带，最终走整表 raw 降级，
    而不是把回答行散落成正文/数字卡。
    """
    cand = []
    for l in lines or []:
        r = _lr(l)
        if not r:
            continue
        t = str(l.get("t") or "").strip()
        if not t or _CAP_RE.match(t):
            continue
        if _prose(t):
            if not allow_long:
                continue
            # 只收“窄列长文本”（响应列）；整幅正文行仍排除
            if (r[2] - r[0]) > 0.52:
                continue
            if re.match(r"^(?:In this section|We report|In addition|Furthermore|Specifically|Table \d)", t):
                continue
        if any(_inside({"rect": {"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3]}}, f, 0.6) for f in figs):
            continue
        toks = t.split()
        if len(toks) > 7 and len(_nums(t)) <= 1 and not (allow_long and (r[2] - r[0]) <= 0.52):
            continue
        if re.search(r"https?://|doi\.org|arXiv:\s*\d", t):
            continue
        cand.append((r, t))
    cand.sort(key=lambda x: ((x[0][1] + x[0][3]) / 2, x[0][0]))
    rows = []
    for r, t in cand:
        yc = (r[1] + r[3]) / 2
        if rows and abs(yc - rows[-1]["yc"]) <= 0.010:
            rows[-1]["cells"].append((r, t))
            rows[-1]["ids"].append(l.get("n"))
            n = len(rows[-1]["cells"])
            rows[-1]["yc"] = sum((c[0][1] + c[0][3]) / 2 for c in rows[-1]["cells"]) / n
        else:
            rows.append({"yc": yc, "cells": [(r, t)], "ids": [l.get("n")]})
    out = []
    for row in rows:
        cells = sorted(row["cells"], key=lambda c: c[0][0])
        widths = [c[0][2] - c[0][0] for c in cells]
        if max(widths) > 0.62 and len(cells) <= 2 and len(cells[0][1].split()) > 5:
            continue
        # 单格行不入结构化表（没有列可对齐）；否则会把行标签/组名并成 1 列小 raw 表或把列数打乱。
        if len(cells) < 2:
            continue
        out.append({"yc": row["yc"], "cells": cells, "ids": [i for i in row["ids"] if i is not None],
                    "single": False,
                    "y0": min(c[0][1] for c in cells), "y1": max(c[0][3] for c in cells),
                    "x0": min(c[0][0] for c in cells), "x1": max(c[0][2] for c in cells)})
    return out


def _bands(rows, captions, existing_tables):
    """Group rows into table bands; attach to nearest Table caption."""
    bands = []
    cur = []
    for r in rows:
        if cur and r["y0"] - cur[-1]["y1"] > 0.045:
            bands.append(cur); cur = []
        cur.append(r)
    if cur:
        bands.append(cur)
    out = []
    for b in bands:
        if len(b) < 2:
            continue
        rect = (min(r["x0"] for r in b), min(r["y0"] for r in b),
                max(r["x1"] for r in b), max(r["y1"] for r in b))
        ncell = sum(len(r["cells"]) for r in b)
        nnum = sum(len(_nums(t)) for r in b for _r, t in r["cells"])
        ratio = nnum / max(1, ncell)
        hdr = any(_header_like(t) for r in b for _r, t in r["cells"])
        # caption distance (above or below)
        best = None
        for ci, cr in enumerate(captions):
            if cr[3] <= rect[1] + 0.03:
                d = rect[1] - cr[3]
            elif cr[1] >= rect[3] - 0.03:
                d = cr[1] - rect[3]
            else:
                d = 0.0
            if best is None or d < best[0]:
                best = (d, ci)
        dcap = best[0] if best else 9.0
        overlap_existing = any(_overlap(rect, er) > 0.3 * max(1e-9, (rect[2]-rect[0])*(rect[3]-rect[1])) for er in existing_tables)
        if dcap > 0.35 and not overlap_existing:
            continue
        if ratio < 0.22 and not hdr and not overlap_existing and len(b) < 3:
            continue
        out.append({"rows": b, "rect": rect, "cells": ncell, "numeric": nnum,
                    "ratio": ratio, "header": hdr, "caption": best[1] if best else None,
                    "dcap": dcap})
    return out


def _build_tbl(rows):
    """Cluster x into columns; build rows x cols; fill-down first column labels."""
    xs = []
    for r in rows:
        for rr, t in r["cells"]:
            xs.append((rr[0] + rr[2]) / 2)
    xs.sort()
    cols = []
    for x in xs:
        if not cols or x - cols[-1][-1] > 0.035:
            cols.append([x])
        else:
            cols[-1].append(x)
    centers = [sum(c) / len(c) for c in cols]
    if len(centers) < 2:
        return None
    matrix = []
    for r in rows:
        cells = [""] * len(centers)
        for rr, t in r["cells"]:
            xc = (rr[0] + rr[2]) / 2
            j = min(range(len(centers)), key=lambda k: abs(centers[k] - xc))
            cells[j] = (cells[j] + " " + t).strip() if cells[j] else t
        matrix.append(cells)
    # header rows: leading rows with no numeric cell or header keywords
    hdr = 0
    for i, row in enumerate(matrix[:3]):
        nonempty = [c for c in row if c]
        nums = sum(1 for c in nonempty if _nums(c))
        if nums == 0 or any(_header_like(c) for c in nonempty):
            hdr = i + 1
        else:
            break
    if hdr == 0 and matrix and sum(1 for c in matrix[0] if c) >= 2 and not any(_nums(c) for c in matrix[0] if c):
        hdr = 1
    # 空列剔除（DS p13 实测多 1 列全空）：空列会让列数/表头错位
    keep_idx = [j for j in range(len(centers)) if any(row[j] for row in matrix)]
    if len(keep_idx) < len(centers):
        matrix = [[row[j] for j in keep_idx] for row in matrix]
        centers = [centers[j] for j in keep_idx]
        if len(centers) < 2:
            return None
    # fill down first column label (rowspan) when blank
    for i in range(1, len(matrix)):
        if not matrix[i][0] and matrix[i - 1][0] and any(matrix[i][k] for k in range(1, len(matrix[i]))):
            matrix[i][0] = matrix[i - 1][0]
    nonempty = sum(1 for row in matrix for c in row if c)
    nums = sum(1 for row in matrix for c in row if c and _nums(c))
    # ⚠ rail.js 约定：`tbl.header` 是**数组**（表头单元格），不是行数；`tbl.rows` 第 0 行是表头行
    # （body 渲染时 `rows.slice(1)`）；多行表头合并成一行文本，并令 rows 从最后一行表头起，
    # 这样 `rows.slice(1)` 正好是数据行。无真实表头时用首行作 header（前端 headerLooksLikeData
    # 会识别数据行并跳过 thead）。
    if hdr:
        header = [" ".join(matrix[r][c] for r in range(hdr) if matrix[r][c]).strip()
                  for c in range(len(centers))]
        out_rows = matrix[hdr - 1:]
    else:
        header = list(matrix[0]) if matrix else []
        out_rows = matrix
    return {"rows": out_rows, "header": header, "cols": len(centers), "header_n": hdr or 1,
            "header_rows": hdr, "data_rows": max(0, len(out_rows) - (1 if hdr else 0)),
            "source": "table_rebuild", "numeric": nums, "cells": nonempty}



def _validate_table(tbl: dict, rows: list[dict]) -> tuple[bool, str]:
    """结构校验（失败 => 整表降级 raw；绝不输出残表/数字墙）。"""
    if not isinstance(tbl, dict):
        return False, "no_tbl"
    rows_m = tbl.get("rows") or []
    hdr = tbl.get("header") or []
    _nh = len([c for c in hdr if str(c or "").strip()]) if isinstance(hdr, list) else 0
    if not isinstance(hdr, list) or _nh < 2:
        return False, "bad_header"
    # 表头必须覆盖列数（合并表头已按列合并）：否则列名/数据会错位（Att p9 表头丢失、DS p34 表9 缺列头）
    if _nh < int(tbl.get("cols") or 0):
        return False, "header_incomplete"
    if not (2 <= tbl.get("cols", 0) <= 16):
        return False, "cols_out_of_range"
    if len(rows_m) < 2:
        return False, "rows_too_few"
    if len(rows_m) > 80:
        return False, "rows_too_many"
    nonempty = sum(1 for r in rows_m for c in r if str(c or "").strip())
    if nonempty < 4:
        return False, "cells_too_few"
    # 首列行名覆盖（无行名可能是跨栏半表/正文误判）
    first = [str(r[0] or "").strip() for r in rows_m if r]
    if first and sum(1 for c in first if c) / len(first) < 0.35:
        return False, "first_col_sparse"
    # 数字密度：表行应有数值（Q&A/纯文本响应表可能低 → 交给 raw 降级）
    nnum = sum(1 for r in rows_m for c in r if str(c or "").strip() and _nums(str(c)))
    if nnum / max(1, nonempty) < 0.12:
        return False, "numeric_ratio_low"
    # 长响应表/正文误判：cell 中位长度/极长比例
    lens = sorted(len(str(c)) for r in rows_m for c in r if str(c or "").strip())
    if lens:
        med = lens[len(lens) // 2]
        if med > 26:
            return False, "cells_too_long"
        if sum(1 for x in lens if x > 90) / len(lens) > 0.12:
            return False, "cells_with_long_prose"
    # 行内平均 cell 数稳定（不能一行 2 格、一行 10 格）
    counts = [sum(1 for c in r if str(c or "").strip()) for r in rows_m]
    if counts and (max(counts) - min(counts) > max(4, int(tbl.get("cols", 1) * 0.7))):
        return False, "row_width_unstable"
    # 列压缩（合并单元格/多行表头/跨段半表）：一个格子里塞了 ≥2 个数值、或每行 token 数远大于列数。
    # Qwen p8 9 列压 3 列、p38 7 列压 3 列、p14 多值并格都属此类；错表比 raw 更有害 → 整表 raw。
    multi = 0
    for r in rows_m:
        for c in r:
            if len(_nums(str(c or ""))) >= 2:
                multi += 1
    if nonempty and multi / nonempty >= 0.12 and int(tbl.get("cols", 0)) <= 6:
        return False, "cells_multi_numeric"
    toksum = [sum(len(str(c or "").split()) for c in r) for r in rows_m]
    if toksum and int(tbl.get("cols", 0)) <= 5 and statistics.median(toksum) > int(tbl.get("cols", 0)) * 2:
        return False, "tokens_per_row_exceed_cols"
    return True, ""


def _group_lines_rows(lns, *, tol: float = 0.009):
    """把页面行按 y 聚成行、行内按 x 排序；返回每行文本列表（保持全部行/列，不丢单格行）。"""
    items = sorted(lns, key=lambda x: ((x[0][1] + x[0][3]) / 2, x[0][0]))
    rows = []
    for r, t in items:
        yc = (r[1] + r[3]) / 2
        if rows and abs(yc - rows[-1][0][1]) <= tol:
            rows[-1][1].append((r, t))
            n = len(rows[-1][1])
            rows[-1][0] = (sum((c[0][1] + c[0][3]) / 2 for c in rows[-1][1]) / n, yc)
        else:
            rows.append([(yc, yc), [(r, t)]])
    out = []
    for _yc, cells in rows:
        cells = sorted(cells, key=lambda c: c[0][0])
        out.append([t for _r, t in cells])
    return out



_RAW_HEADER_WORDS = {"model", "models", "params", "param", "method", "methods", "dataset", "datasets",
                     "benchmark", "benchmarks", "task", "tasks", "accuracy", "acc", "score", "scores",
                     "avg", "average", "size", "sizes", "layers", "layer", "heads", "head", "learning",
                     "rate", "batch", "tokens", "training", "human", "eval", "evaluation", "type",
                     "domain", "language", "languages", "setting", "settings", "results", "performance",
                     "response", "responses", "question", "questions", "answer", "answers", "baseline",
                     "win", "loss", "cost", "metric", "ppl", "bleu", "pdrop", "steps", "train", "dev",
                     "params", "flops", "time", "speed", "memory", "category", "model", "method"}


def _raw_line_ok(t: str) -> bool:
    """整表 raw 的文本真值行过滤：排除题注续行/正文句，保留表头/分组/数据/单格行。

    判据（与页号无关）：① 以句末标点结尾且不像数字行 → 题注/正文；② 长句（≥9 tokens）且
    数值 token ≤2 且 header 词 <2 → 正文；③ 其余接受（含 N d_model… / Pdrop… / DeepSeek
    DeepSeek Qwen2.5… 这类无句末标点的表头行）。
    """
    toks = t.split()
    if not toks or len(toks) > 40:
        return False
    nums = len(_nums(t))
    low = t.lower()
    hw = sum(1 for w in set(_RAW_HEADER_WORDS) if re.search(r"\b" + re.escape(w) + r"\b", low))
    # 题注续行/残句（"of WSJ)"、"per-word perplexities."、"datasets."）：小写开头 + 句末标点/右括号 + 短
    if len(toks) <= 5 and t[:1].islower() and t.rstrip().endswith((")", ".", ",", ";", ":")):
        return False
    if re.search(r"[.!?。！？]\s*$", t):
        # 数字行（如 “1.8B” 不在此；以句点结尾的短表头很少见）排除题注/正文
        if not (nums >= 2 and len(toks) <= 5):
            return False
    if len(toks) >= 9 and nums <= 2 and hw < 2:
        return False
    return True



def _group_raw_rows(lns, band_x0: float):
    """整表 raw 的行重建：按 y0 聚行（不链式并合相邻行）+ 跨行首列组标签回填。

    为什么不能按中心距链式聚类：fitz 单元格行 y0 常差 0.012，而跨行标签（MPT / LLAMA 2-CHAT /
    InternLM / (A)…）的 bbox 中心落在两行之间；中心距聚类会把两行链式并成一行（Qwen p8/p14/p38、
    DS p25、Att p9 值错位）。这里按 y0 差 ≤0.004 分行，再把与行 y 区间重叠的**首列非数值标签**
    回填到该行（标签只出现一次/行），从而 raw 行=“Model 7B 30.8 …”“Model 30B 47.9 …”。
    """
    items = sorted(lns, key=lambda x: (x[0][1], x[0][0]))
    rows = []
    for r, t in items:
        if rows and abs(r[1] - rows[-1]["y0"]) <= 0.004:
            rows[-1]["cells"].append((r, t)); rows[-1]["y1"] = max(rows[-1]["y1"], r[3])
        else:
            rows.append({"y0": r[1], "y1": r[3], "cells": [(r, t)]})
    label_lim = band_x0 + 0.12

    def _is_label(r, t):
        return (r[0] <= label_lim and not _nums(t) and len(t.split()) <= 4
                and not _header_like(t))

    # 跨行标签行（MPT / LLAMA 2-CHAT / InternLM / (A)…）：单独成行时不应作为独立数据行输出；
    # 若与其它数据行 y 重叠 → 从行列表移除并作为标签回填（值不再交错/重复）。
    labels = []
    kept_rows = []
    for row in rows:
        cells = sorted(row["cells"], key=lambda c: c[0][0])
        if len(cells) == 1 and _is_label(cells[0][0], cells[0][1]):
            r, t = cells[0]
            others = [x for x in rows if x is not row
                      and min(row["y1"], x["y1"]) - max(row["y0"], x["y0"]) > 0.0015]
            if others:
                labels.append((r, t))
                continue
        kept_rows.append(row)
    rows = kept_rows
    out = []
    for row in rows:
        cells = sorted(row["cells"], key=lambda c: c[0][0])
        # 行内若已有首列标签（如 header 的 Model、或行自带 MPT 7B），不再回填
        has_label = any(c[0][0] <= label_lim and not _nums(c[1]) for c in cells)
        pre = None
        if not has_label:
            best = None
            for r, t in labels:
                ov = min(row["y1"], r[3]) - max(row["y0"], r[1])
                if ov <= 0:
                    continue
                if ov >= 0.35 * min(row["y1"] - row["y0"], r[3] - r[1]):
                    if best is None or len(t) > len(best[1]):
                        best = (r, t)
            if best is not None:
                pre = best[1]
        texts = ([pre] if pre else []) + [t for _r, t in cells]
        out.append(texts)
    return out



def _pipe_rows(lns, band_x0: float):
    """整表 raw 的**按列对齐**重建（fitz 行 → 列聚类 → 行标签回填 → 多行表头按列合并）。

    输出 `["a | b | c", ...]`：第一行是合并后的表头（多行表头同列拼接，如
    `DeepSeek-V2 Base` / `Qwen2.5 72B Base` / `MMLU 5-shot`），数据行带跨行组标签
    （`MPT | 7B | 30.8 …`、`LLAMA 2-CHAT | 13B | 50.0 …`）。这样 raw 列可归属、
    值不再交错；比按 y 扁平拼接更适合合并表头/rowspan 表（v1.53.2 P0-14 复验）。
    """
    items = sorted([(r, t) for r, t in lns if t], key=lambda x: (x[0][1], x[0][0]))
    if not items:
        return [], []
    rows = []
    for r, t in items:
        if rows and abs(r[1] - rows[-1]["y0"]) <= 0.004:
            rows[-1]["cells"].append((r, t)); rows[-1]["y1"] = max(rows[-1]["y1"], r[3])
        else:
            rows.append({"y0": r[1], "y1": r[3], "cells": [(r, t)]})

    def _is_label(r, t):
        # 允许含字母的数字标签（LLAMA 2、GPT-4、QWEN-1.8B? 否——1.8B 是值），只排除纯数值/测量；
        # x 限放宽到 band_x0+0.18：Baichuan2/QWEN 等标签 x≈.22（band_x0=.10）此前被漏掉 → 错挂上一组。
        return (r[0] <= band_x0 + 0.14 and len(t.split()) <= 4
                and not _header_like(t) and not re.match(r"^[A-Za-z]$", t.strip())
                and not (_nums(t) and not re.search(r"[A-Za-z]", t))
                and not re.match(r"^[+\-−]?\d+(?:\.\d+)?[BMKT]?$", t.strip()))

    # 跨行组标签行保留为独立行（不猜测回填）：避免把下一组首行错挂上一组（q8/q14/q38/p25/q9）。
    # raw 用列对齐 + 独立组标签行表达分组；值不改归属；组标签语义留 v1.53.5 结构化表。
    labels = []
    rows = rows

    # 列中心：取“多数值行”的全部 cell x 中心聚类；补首列（标签列）中心。
    centers = []
    for row in rows:
        cells = sorted(row["cells"], key=lambda c: c[0][0])
        if sum(1 for _r, t in cells if _nums(t)) >= 2:
            centers += [((c[0][0] + c[0][2]) / 2) for c in cells]
    centers.sort()
    clusters = []
    for c in centers:
        if clusters and c - clusters[-1][-1] <= 0.022:
            clusters[-1].append(c)
        else:
            clusters.append([c])
    col_centers = [sum(cl) / len(cl) for cl in clusters]
    if not col_centers:
        # 没有“多数值行”（如 Att p6 表1 全是 O(n) 符号/公式 cell）→ 用全部多格行的 cell 中心
        for row in rows:
            cs = sorted(row["cells"], key=lambda c: c[0][0])
            if len(cs) >= 2:
                centers += [((c[0][0] + c[0][2]) / 2) for c in cs]
        centers.sort()
        clusters = []
        for c in centers:
            if clusters and c - clusters[-1][-1] <= 0.022:
                clusters[-1].append(c)
            else:
                clusters.append([c])
        col_centers = [sum(cl) / len(cl) for cl in clusters]
    if len(col_centers) < 2:
        return [], []
    # 标签列：有跨行/首列标签时取标签 x 中位数；没有标签就不硬加空列（DS p25 曾出现首列空列）。
    if labels:
        lab_c = sorted((r[0] + r[2]) / 2 for r, _t in labels)[len(labels) // 2]
        if not col_centers or lab_c < col_centers[0] - 0.02:
            col_centers = [lab_c] + col_centers
    ded = []
    for c in sorted(col_centers):
        if not ded or c - ded[-1] > 0.018:
            ded.append(c)
    col_centers = ded
    ncol = len(col_centers)
    if ncol < 2:
        return [], []

    def map_row(row, header=False):
        cell = [""] * ncol
        cs = sorted(row["cells"], key=lambda c: c[0][0])
        # 合并表头：fitz 把同一基线的多个模型名并成一条长行（DS p31 的 7 个前缀、V2.5/72B 行）；
        # 按 bbox 均匀分 token 到列，再与下一行同列拼接（DeepSeek + V2-0506 → DeepSeek V2-0506）。
        if header:
            expanded = []
            for r, t in cs:
                toks = t.split()
                if (r[2] - r[0]) > 0.20 and len(toks) > 1:
                    x0, x1 = r[0], r[2]
                    for i, tok in enumerate(toks):
                        xc = x0 + (i + 0.5) / len(toks) * (x1 - x0)
                        expanded.append(((xc, r[1], xc, r[3]), tok))
                else:
                    expanded.append((r, t))
            cs = expanded
        for r, t in cs:
            ci = min(range(ncol), key=lambda i: abs((r[0] + r[2]) / 2 - col_centers[i]))
            cell[ci] = (cell[ci] + " " + t).strip() if cell[ci] else t
        return cell

    # 行首标签回填：取“起点不晚于本行（+0.012）”的最近组标签（rowspan/分组语义），
    # 避免标签框与相邻行轻微错位时挂到上一组（DS p25 Math/Code、Att p9 (C)/(B)）。
    def pick_label(row, row_i):
        return ""

    # 表头行：起始连续行中“无数值且首列空/表头词”的行；遇首个数据行/非表头首列停止
    def _header_cell_ok(t):
        for w in t.split():
            if _NUM_RE.match(w.strip(".,;:()[]")):
                if re.search(r"(?:Base|Inst\.?|shot)", t, re.I) or re.match(r"^(?:V\d|\d{4})$", w):
                    continue
                if re.match(r"^\d+(?:\.\d+)?[BKM]$", w):
                    continue
                return False
        return True

    def _is_header_row(row):
        cells = sorted(row["cells"], key=lambda c: c[0][0])
        if any(not _header_cell_ok(t) for _r, t in cells):
            return False
        if cells and _is_label(cells[0][0], cells[0][1]):
            return False
        if cells and cells[0][0][0] <= band_x0 + 0.08 and not _header_like(cells[0][1]):
            # 单字符/符号表头（p9 的 N、dmodel…）仍算表头；“Architecture”这类数据首列词才算数据。
            if not re.match(r"^[A-Za-z]$", cells[0][1].strip()):
                return False
        return True

    hdr_n = 0
    for row in rows:
        if hdr_n >= 4 or not _is_header_row(row):
            break
        hdr_n += 1
    out = []
    if hdr_n:
        hcells = [map_row(r, header=True) for r in rows[:hdr_n]]
        merged = []
        for i in range(ncol):
            parts = [hc[i] for hc in hcells if hc[i]]
            merged.append(" ".join(parts))
        out.append(" | ".join(merged).rstrip(" |"))
    else:
        out.append("")
    for i, row in enumerate(rows[hdr_n:]):
        cell = map_row(row)
        if not cell[0].strip():
            lab = pick_label(row, i)
            if lab:
                cell[0] = lab
        out.append(" | ".join(cell).rstrip(" |"))
    return [x for x in out if x.strip()], col_centers


def _all_band_lines(lines, rect, figs, *, y0: float, x0: float, x1: float):
    """取表带内**全部行**（含表头/分组/单格行/多行标签），供 raw 完整降级；排除题注与图卡。"""
    out = []
    for l in lines or []:
        r = _lr(l)
        if not r:
            continue
        t = str(l.get("t") or "").strip()
        if not t or _CAP_RE.match(t):
            continue
        # 排除题注续行/正文句（保留表头/分组/数据/单格行；含 Att p9 N/d_model、DS p31 前缀行）
        if not _raw_line_ok(t):
            continue
        yc = (r[1] + r[3]) / 2
        if not (y0 - 0.004 <= yc <= rect[3] + 0.004):
            continue
        if not (x0 <= (r[0] + r[2]) / 2 <= x1):
            continue
        if any(_inside({"rect": {"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3]}}, f, 0.6) for f in figs):
            continue
        out.append((r, t))
    return out


def rebuild_tables(blocks, lines, *, extra_lines=None, debug=False):
    """Return new blocks list with rebuilt table units and isolated cells."""
    blocks = [dict(b) for b in blocks]
    figs = []
    for b in blocks:
        f = b.get("fig")
        if isinstance(f, dict):
            try:
                figs.append((float(f["x0"]), float(f["y0"]), float(f["x1"]), float(f["y1"])))
            except Exception:
                pass
    caps = []
    cap_blocks = []
    for b in blocks:
        # 表题注可能被版面层误标成 affiliation/body（Qwen p15 的 "Table 9: ..." 即 affiliation）；
        # 只要是 `Table N` 开头且不是图卡，就作为表带锚点（题注块自身保留，不吞）。
        r = _rect(b)
        if r and not b.get("fig") and _CAP_RE.match(str(b.get("text") or "")):
            caps.append(r); cap_blocks.append(b)
    # 只把**有真实结构**的 table 块当锚点/隔离对象：`role=table` 但无 tbl 的块可能是版面层
    # 误判的大块（实测 AgentSSL p1 的作者带/问答行被标 table）；对它们做 cell 隔离会吞正文。
    existing = []
    for b in blocks:
        if str(b.get("role") or "") != "table" or not _rect(b):
            continue
        _t = b.get("tbl")
        if not isinstance(_t, dict) or len(_t.get("rows") or []) < 2 or int(_t.get("cols") or 0) < 2:
            continue
        _r = _rect(b)
        _hdr = " ".join(str(c) for rr in (_t.get("rows") or [])[:1] for c in (rr or []))
        _hl = any(w in (_hdr + " " + str(b.get("text") or "")).lower() for w in _HEADER_WORDS)
        # 大面积且表头无表头词的“表”多为作者带/正文伪表（AgentSSL p1 作者带 5 列×3 行、y .22-.75）；
        # 对它做 cell 隔离会吞 Abstract/正文 → 不作为锚点/隔离对象。
        if (_r[3] - _r[1]) > 0.50 and not _hl:
            continue
        existing.append(b)
    # 响应/问答表锚点：表头出现 response/question/answer/example 等列名 → 允许长回答行入带（最终 raw 降级）
    _long_ok = False
    for b in existing:
        _t = str(b.get("text") or "") + " " + " ".join(
            str(c) for r in ((b.get("tbl") or {}).get("rows") or [])[:2] for c in r)
        if re.search(r"\b(?:response|responses|question|questions|answer|answers|example|examples)\b", _t, re.I):
            _long_ok = True
            break
    rows = _cluster_rows(lines, figs, allow_long=_long_ok)
    # 表格 raw 的文本真值来源：优先 fitz 单页行（完整），否则 page_layout 行。
    raw_src = extra_lines if extra_lines else lines
    drop = set(); newtabs = []
    # 响应/问答表：不逐行成格（回答是长句/多行），整表 raw 降级；吸收表内所有回答/模型/Elo 块。
    resp_rects = []
    handled_existing = set()
    for eb in existing:
        _et = str(eb.get("text") or "") + " " + " ".join(
            str(c) for r in ((eb.get("tbl") or {}).get("rows") or [])[:2] for c in r)
        if not re.search(r"\b(?:response|responses|question|questions|answer|answers|example|examples)\b", _et, re.I):
            continue
        er = _rect(eb)
        if not er:
            continue
        # 结束边界：下一个 heading/title/contact/reference（或页底）
        end_y = 0.99
        for b in blocks:
            r = _rect(b)
            if not r or r[1] <= er[1] + 0.02:
                continue
            if str(b.get("role") or "") in ("heading", "title", "contact", "reference") and r[1] > er[3] - 0.01:
                end_y = min(end_y, r[1] - 0.012)
        y0 = max(0.0, er[1] - 0.012); y1 = min(0.995, end_y)
        lns = []
        for l in raw_src or []:
            r = _lr(l)
            if not r:
                continue
            t = str(l.get("t") or "").strip()
            if not t or _CAP_RE.match(t):
                continue
            if y0 <= (r[1] + r[3]) / 2 <= y1 and not any(_inside({"rect": {"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3]}}, f, 0.6) for f in figs):
                lns.append((r, t))
        if len(lns) < 2:
            continue
        rows_l = _group_lines_rows(lns)
        raw_t = "\n".join(" ".join(c for c in row if c) for row in rows_l)
        rect = (min(r[0] for r, _ in lns), min(r[1] for r, _ in lns),
                max(r[2] for r, _ in lns), max(r[3] for r, _ in lns))
        for b in blocks:
            if b is eb or b.get("fig") or str(b.get("role") or "") in ("caption", "figure_text", "title"):
                continue
            if _inside(b, rect) or _inside(b, (rect[0], y0, rect[2], y1)):
                drop.add(id(b))
        drop.add(id(eb))
        handled_existing.add(id(eb))
        resp_rects.append(rect)
        newtabs.append({"role": "table", "junk": False, "text": raw_t[:12000], "raw": raw_t[:12000],
                        "rect": {"x0": rect[0], "y0": y0, "x1": rect[2], "y1": y1},
                        "tbl": {"rows": rows_l, "header": list(rows_l[0]) if rows_l else [], "cols": max((len(r) for r in rows_l), default=1), "header_n": 0,
                                "header_rows": 0, "data_rows": len(rows_l), "degrade": "raw",
                                "reason": "response_table", "noTable": True, "source": "table_rebuild_raw"},
                        "sentences": [], "col": -1, "_table_rebuilt": True, "line_ids": [],
                        "block_id": "tr0", "order": -1, "size": 10.0})
    _existing2 = [b for b in existing if id(b) not in handled_existing]
    bands = _bands(rows, caps, [_rect(b) for b in _existing2])
    bands = [bd for bd in bands if not any(_overlap(bd["rect"], rr) > 0.3 * max(1e-9, (bd["rect"][2]-bd["rect"][0])*(bd["rect"][3]-bd["rect"][1])) for rr in resp_rects)]
    existing = _existing2
    if debug:
        print("rows", len(rows), "bands", [(round(b["rect"][1],2), round(b["rect"][3],2), len(b["rows"]), round(b["ratio"],2), b["caption"]) for b in bands])

    for bi, band in enumerate(bands):
        tbl = _build_tbl(band["rows"])
        rect = band["rect"]
        # v1.53.2（P0-14）：raw/降级必须覆盖**表带内全部行**（表头/分组/单格行/多行标签），
        # 不能只拿“多格行”。表头可能紧贴题注且高于首个数据行（Att p9 的 N/d_model 行），
        # 当题注与行带间隙 ≤0.08 时把 y0 上提到题注底边；x 略外扩。
        _cap_r = caps[band["caption"]] if band.get("caption") is not None and band["caption"] < len(caps) else None
        _y0 = rect[1]
        if _cap_r is not None and 0 < rect[1] - _cap_r[3] <= 0.08:
            _y0 = max(0.0, _cap_r[3] + 0.006)
        # 左边界放宽到 0.10：多列表的左栏组标签（English/Code/Math…，DS p25）在 x≈.12，
        # 比表体 x0=.18 更左；把它们纳入表带，否则 raw 丢分组。
        _x0 = max(0.0, min(band["rect"][0] - 0.04, 0.10)); _x1 = min(1.0, max(band["rect"][2] + 0.04, 0.90))
        # 多行表头：首行模型前缀可能略高于首个数据行（DS p31 的 “DeepSeek DeepSeek Qwen2.5…” 在
        # y=.312，数据从 .325 起；Att p9 的 N/d_model 行同理）。把带上方 0.06 内、与表同 x 的
        # 非正文/非题注行纳入表带（header 词/数字/短标签），避免无题注近邻时丢表头前缀。
        for l in raw_src or []:
            r = _lr(l)
            if not r:
                continue
            t = str(l.get("t") or "").strip()
            if not t or _CAP_RE.match(t):
                continue
            yc = (r[1] + r[3]) / 2
            if not (rect[1] - 0.034 <= yc < rect[1] - 0.002):
                continue
            if not (_x0 <= (r[0] + r[2]) / 2 <= _x1):
                continue
            if any(_inside({"rect": {"x0": r[0], "y0": r[1], "x1": r[2], "y1": r[3]}}, f, 0.6) for f in figs):
                continue
            if not _raw_line_ok(t):
                continue
            _y0 = min(_y0, max(0.0, r[1] - 0.002))
        _lns = _all_band_lines(raw_src, band["rect"], figs, y0=_y0, x0=_x0, x1=_x1)
        _pipe, _pcols = _pipe_rows(_lns, band["rect"][0]) if _lns else ([], [])
        # 列聚类不可信（列数远少于行内最多 cell 数，如 DS p31 表头多层+7 列）→ 回退到按行完整 raw
        _maxcells = max((len(r["cells"]) for r in band["rows"]), default=0)
        _rowmax = 0
        for _r0, _t0 in _lns:
            _cnt = sum(1 for _r1, _t1 in _lns if abs(_r1[1] - _r0[1]) <= 0.004)
            if _cnt > _rowmax:
                _rowmax = _cnt
        _num_cells = sum(1 for _r0, _t0 in _lns if _nums(_t0))
        if _pipe and (max(_maxcells, _rowmax) >= 4 and len(_pcols) < max(_maxcells, _rowmax) - 2 or _num_cells < 6):
            _pipe = []
        if _pipe:
            _rows_all = [[x] for x in _pipe]
            raw = "\n".join(_pipe)
        else:
            _rows_all = _group_lines_rows(_lns) if _lns else [[t for _r, t in r["cells"]] for r in band["rows"]]
            raw = "\n".join(" ".join(c for c in row if c) for row in _rows_all) if _rows_all else ""
        raw_rect = (min([rect[0]] + [r[0] for r, _ in _lns]), _y0,
                    max([rect[2]] + [r[2] for r, _ in _lns]), rect[3])
        _band_ids = {i for r in band["rows"] for i in (r.get("ids") or [])} | {int(l.get("n")) for l in lines or [] if l.get("n") is not None and any(l is x for x, _ in _lns)}
        # choose existing clean table if it covers band
        # 同一带上已有的 table 块一律由重建结果替代（完整行优先；残表不保留）
        for eb in existing:
            er = _rect(eb)
            if er and _overlap(er, rect) >= 0.45 * max(1e-9, (rect[2]-rect[0])*(rect[3]-rect[1])):
                drop.add(id(eb))
        # rebuild: remove all cell-ish blocks inside band（含无 fig 的 figure 角色表行；按行集合 ≥50% 也吸收）
        for b in blocks:
            if b.get("fig") or str(b.get("role") or "") in ("caption", "figure_text", "title"):
                continue
            # 表题注锚点块（即使被误标 affiliation/body）不能随表带 drop（Qwen p15 表9 题注丢失）
            if any(b is cb for cb in cap_blocks):
                continue
            _lids = {int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()}
            _hit = len(_lids & _band_ids) / len(_lids) if _lids else 0.0
            if _inside(b, raw_rect) or _inside(b, rect) or _hit >= 0.5:
                drop.add(id(b))
        _ok, _why = _validate_table(tbl or {}, band["rows"])
        if not _ok:
            # fallback: one raw table block (no fake structure); header 仍为数组以兼容 rail.js；
            # rows/raw 使用**全部行**（_rows_all），不再丢表头/分组/单格行（P0-14）。
            _rows = _rows_all or [[t for _r, t in r["cells"]] for r in band["rows"]]
            tbl = {"rows": _rows, "header": list(_rows[0]) if _rows else [],
                   "cols": max((len(r) for r in _rows), default=1),
                   "header_n": 1, "header_rows": 0, "data_rows": len(_rows),
                   "source": "table_rebuild_raw", "degrade": "raw", "reason": _why,
                   "noTable": True}
        newtabs.append({"role": "table", "junk": False, "text": raw[:16000], "raw": raw[:16000],
                        "rect": {"x0": raw_rect[0], "y0": raw_rect[1], "x1": raw_rect[2], "y1": raw_rect[3]},
                        "tbl": tbl, "sentences": [], "col": -1, "_table_rebuilt": True,
                        "line_ids": [], "block_id": f"t{bi}", "order": -1, "size": 10.0})
    # 未被重建带覆盖的已有 table：只做表内 cell 隔离（保留原结构；不丢内容）
    band_rects = [b["rect"] for b in bands]
    for eb in existing:
        if id(eb) in drop:
            continue
        er = _rect(eb)
        if not er:
            continue
        if any(_overlap(er, br) >= 0.3 * max(1e-9, (er[2]-er[0])*(er[3]-er[1])) for br in band_rects):
            continue
        for b in blocks:
            if b is eb or b.get("fig") or str(b.get("role") or "") in ("caption", "figure", "figure_text", "title"):
                continue
            if str(b.get("role") or "") == "table":
                continue
            if _inside(b, er):
                drop.add(id(b))
    if not newtabs and not drop:
        return blocks, {"rebuilt": 0, "isolated": 0}
    # insert new tables at their y; drop
    kept = [b for b in blocks if id(b) not in drop]
    for nt in newtabs:
        y0 = nt["rect"]["y0"]
        ins = 0
        for i, b in enumerate(kept):
            r = _rect(b)
            if r and r[1] < y0:
                ins = i + 1
        kept.insert(ins, nt)
    for i, b in enumerate(kept):
        b["order"] = i
    n_rebuilt = len(newtabs)
    return kept, {"rebuilt": n_rebuilt, "isolated": len(drop)}


# ===========================================================================
# v1.54.0（A3 · P1）：表行被切碎成 heading/body 数字行的**保守 post-pass**
# ===========================================================================
# 病灶（`ml.agent/2611.17320 p17` Table 8）：
#   表头被识别成 `role=table`（tbl 有 9 行），但块 rect 只覆盖表头行（y=.186-.198）、
#   `text/raw` 只有表头；8 行数据被切成 heading（`20.7 0.616 37.6 × 2.8 …`）/body，
#   左栏行名（Generator/verifier、GSM8K verifier…）另成 body → 右栏串行 + 机器式中文。
# 为什么不在重建主逻辑里改：这张表的题注被并进页眉 body 块（无 Table 题注锚点）、
#   且左右两栏被 `split_gutter` 切开；主重建的 `_bands()` 找不到表带 —— 重写锚点判定
#   会波及全库表格页。这里只做**强证据**的保守兜底：
#     ① role=table 且 tbl.rows ≥4；
#     ② 该块 text/raw 覆盖 <50% 表行（表头单独成块）；
#     ③ 表格下方 0.30 页高内还有 ≥2 个可见数字数据行块。
#   命中后：优先用 **fitz 真值行**（含 pdfplumber 漏掉的 HumanEval/MBPP 分组行与逐格文本）
#   按 y 聚行、单元格用 ` | ` 连接，重建"整表原样"（noTable/degrade=raw），写回原 table 块；
#   同表带内的碎行块隐藏（保留原文可回源）。不写死文档/页号；表带外正文/题注不动。
def _numeric_data_row(t: str) -> bool:
    ws = str(t or "").split()
    if len(ws) < 4:
        return False
    num = sum(1 for w in ws if _NUM_RE.match(w.strip(".,;:()[]")))
    return num >= 4 and num / len(ws) >= 0.45


def _row_cells(lns, *, tol: float = 0.007):
    """把 (rect,text) 行按 y 聚成视觉行；行内按 x 排序返回文本列表。"""
    items = sorted([(r, t) for r, t in lns if t], key=lambda x: ((x[0][1] + x[0][3]) / 2, x[0][0]))
    rows = []
    for r, t in items:
        yc = (r[1] + r[3]) / 2
        if rows and abs(yc - rows[-1][0]) <= tol:
            rows[-1][1].append((r, t))
            n = len(rows[-1][1])
            rows[-1][0] = sum((c[0][1] + c[0][3]) / 2 for c in rows[-1][1]) / n
        else:
            rows.append([yc, [(r, t)]])
    out = []
    for _yc, cells in rows:
        cells.sort(key=lambda c: c[0][0])
        out.append([t for _r, t in cells])
    return out


def consolidate_fragmented_table_bands(blocks, lines=None, *, extra_lines=None) -> int:
    """表行碎成 heading/body 的**保守兜底**：整表原样 raw 卡 + 隐藏表带碎行（v1.54.0 A3）。

    返回处理的表数（0 = 未触发）。每个候选都需同时满足：role=table 且 tbl.rows≥4、
    text/raw 只覆盖 <50% 表行、下方 0.30 页高内 ≥2 个可见数字数据行块。
    """
    try:
        if not blocks:
            return 0
        cands = []
        for tb in blocks:
            if str(tb.get("role") or "") != "table" or not isinstance(tb.get("tbl"), dict):
                continue
            rows_m = tb["tbl"].get("rows") or []
            if len(rows_m) < 4:
                continue
            tr = _rect(tb)
            if not tr:
                continue
            raw = str(tb.get("raw") or tb.get("text") or "")
            raw_n = len([x for x in raw.splitlines() if x.strip()])
            if raw_n * 2 >= len(rows_m):
                continue                      # 原样/结构化已覆盖≥一半行：不是"表头单独成块"
            near = []
            for b in blocks:
                if b is tb or b.get("fig") or b.get("junk") or b.get("_hidden_inside_figure"):
                    continue
                if str(b.get("role") or "") in ("caption", "figure", "figure_text", "table", "reference"):
                    continue
                br = _rect(b)
                if not br:
                    continue
                if not (tr[1] - 0.02 <= br[1] <= tr[1] + 0.30):
                    continue
                if not _numeric_data_row(str(b.get("text") or "")):
                    continue
                near.append((b, br))
            if len(near) < 2:
                continue
            cands.append((tb, tr, rows_m, near))
        if not cands:
            return 0
        src = extra_lines if extra_lines else (lines or [])
        made = 0
        for tb, tr, rows_m, near in cands:
            # 题注底边（上方 Table N 块或 lines 里的题注行，含续行）
            cap_y1 = None
            for b in blocks:
                if b is tb or b.get("fig"):
                    continue
                if str(b.get("role") or "") != "caption":
                    continue
                if not re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+", str(b.get("text") or "").strip()):
                    continue
                br = _rect(b)
                if br and br[3] <= tr[1] + 0.02 and tr[1] - br[3] <= 0.16:
                    cap_y1 = br[3] if cap_y1 is None else max(cap_y1, br[3])
            cap_line_y1 = None
            for l in (lines or []):
                t = str(l.get("t") or "").strip()
                if not re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+", t):
                    continue
                try:
                    ly1 = float(l.get("y1") or 0)
                except Exception:
                    continue
                if ly1 <= tr[1] + 0.02 and tr[1] - ly1 <= 0.16:
                    cap_line_y1 = ly1 if cap_line_y1 is None else max(cap_line_y1, ly1)
            if cap_line_y1 is not None:
                for l in (lines or []):
                    t = str(l.get("t") or "").strip()
                    if not t or re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+", t):
                        continue
                    try:
                        ly0, ly1 = float(l.get("y0") or 0), float(l.get("y1") or 0)
                    except Exception:
                        continue
                    if cap_line_y1 - 0.012 <= ly0 <= cap_line_y1 + 0.025:
                        cap_line_y1 = max(cap_line_y1, ly1)
            # 表带 y：上界含分组表头（如 HumanEval/MBPP，略高于子表头），下界到末行
            near_y1 = max(br[3] for _b, br in near)
            band_y0 = tr[1] - 0.035
            if cap_y1 is not None:
                band_y0 = max(band_y0, cap_y1 + 0.004)
            if cap_line_y1 is not None:
                band_y0 = max(band_y0, cap_line_y1 + 0.004)
            band_y1 = max(tr[3], near_y1) + 0.008
            for b in blocks:
                if b is tb or b.get("fig") or b.get("junk") or b.get("_hidden_inside_figure"):
                    continue
                if str(b.get("role") or "") not in ("body", "heading", "affiliation", "reference"):
                    continue
                br = _rect(b)
                if not br or br[1] < tr[1] + 0.01:
                    continue
                t = str(b.get("text") or "").strip()
                if _numeric_data_row(t):
                    continue
                if br[1] > band_y1 - 0.05 and br[1] - band_y1 < 0.14:
                    band_y1 = min(band_y1, br[1] - 0.006)
            # 表带 x：从**表带内全部行**取并集（含左栏行名/分组表头 —— 只看 table/数字行
            # 会把左栏 `Generator / verifier`、`HumanEval` 漏在带外，raw 就缺列）
            _xs = []
            for l in src:
                r = _lr(l)
                if not r:
                    continue
                t = str(l.get("t") or "").strip()
                if not t or re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+", t):
                    continue
                yc0 = (r[1] + r[3]) / 2
                if not (band_y0 - 0.004 <= yc0 <= band_y1 + 0.004):
                    continue
                if not _raw_line_ok(t):
                    continue
                _xs.extend([r[0], r[2]])
            if _xs:
                band_x0 = max(0.0, min(_xs) - 0.005)
                band_x1 = min(1.0, max(_xs) + 0.005)
            else:
                xs = [tr[0], tr[2]] + [br[0] for _b, br in near] + [br[2] for _b, br in near]
                band_x0 = max(0.0, min(xs) - 0.005)
                band_x1 = min(1.0, max(xs) + 0.005)
            if band_y1 - band_y0 < 0.05 or band_x1 - band_x0 < 0.3:
                continue
            # 收集表带内行（优先 fitz 真值行）；排除题注/正文长句
            lns = []
            for l in src:
                r = _lr(l)
                if not r:
                    continue
                t = str(l.get("t") or "").strip()
                if not t:
                    continue
                yc = (r[1] + r[3]) / 2
                xc = (r[0] + r[2]) / 2
                if not (band_y0 - 0.004 <= yc <= band_y1 + 0.004):
                    continue
                if not (band_x0 <= xc <= band_x1):
                    continue
                if re.match(r"^(?:Table|TABLE|表)\s*[0-9IVX]+", t):
                    continue
                if len(t.split()) >= 9 and not _nums(t) and not _header_like(t):
                    continue
                if not _raw_line_ok(t):
                    continue
                lns.append((r, t))
            rows = [r for r in _row_cells(lns) if r]
            if len(rows) < 4:
                continue
            if sum(1 for r in rows if any(_nums(c) for c in r)) < 2:
                continue
            raw_text = "\n".join(" | ".join(r) for r in rows)
            # 写回原 table 块：整表原样 raw（noTable/degrade=raw）
            tb["rect"] = {"x0": round(band_x0, 4), "y0": round(band_y0, 4),
                          "x1": round(band_x1, 4), "y1": round(band_y1, 4)}
            tb["raw"] = raw_text[:16000]
            tb["text"] = raw_text[:16000]
            tbl = dict(tb.get("tbl") or {})
            tbl.update({"rows": rows, "header": list(rows[0]) if rows else [],
                        "cols": max((len(r) for r in rows), default=1),
                        "noTable": True, "degrade": "raw",
                        "reason": "fragmented_table_band", "source": "table_band_raw",
                        "data_rows": len(rows), "header_rows": 0, "simple": False})
            tb["tbl"] = tbl
            tb["sentences"] = []
            tb["_table_band_consolidated"] = True
            tb["_table_band_ev"] = f"rows={len(rows)};near={len(near)}"
            # 隐藏同表带内的可见碎行块（保留原文/line_ids 可回源；题注/图卡不动）
            for b in blocks:
                if b is tb or b.get("fig"):
                    continue
                if str(b.get("role") or "") in ("caption", "title", "reference"):
                    continue
                br = _rect(b)
                if not br:
                    continue
                cx, cy = (br[0] + br[2]) / 2, (br[1] + br[3]) / 2
                if not (band_y0 - 0.004 <= cy <= band_y1 + 0.004
                        and band_x0 - 0.01 <= cx <= band_x1 + 0.01):
                    continue
                b["_hidden_inside_figure"] = True
                b["_table_absorbed"] = True
                b["role"] = "figure_text"
                b["junk"] = False
                b["sentences"] = []
                try:
                    tb.setdefault("line_ids", [])
                    tb["line_ids"] = list(tb.get("line_ids") or []) + [
                        int(x) for x in (b.get("line_ids") or []) if str(x).isdigit()]
                except Exception:
                    pass
            made += 1
        if made:
            for i, b in enumerate(blocks):
                b["order"] = i
        return made
    except Exception:
        return 0
