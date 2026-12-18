"""图/表判定（v1.30.0 / P1）——**一个函数、三处同源**。

## 为什么需要它

用户原话："**fig 能放，table 别放进来**"，要"底层逻辑"而不是补丁。现场三类：

| 现场 | 现象 |
|---|---|
| `ml.efficiency/2609.30998` p8 | `Algorithm 1: PipeDRAM Static Instruction Scheduler` 被当成图卡（题注是 Algorithm 形态） |
| `math.optimization/2609.30914` p6 | TABLE VI 与 Fig.2 被并进同一张卡（"图里带了一张表"） |
| SCORUS p11 | fig3 里混入 TABLE II，图内文字全跑到表格区块上 |

## 三条证据（全部复用已有算据，不新增模型）

| 证据 | 判据 | 来源 |
|---|---|---|
| `caption` | 绑定到这张卡的题注是 `Table N` / `Algorithm N` 形态 | `figtruth.is_table_caption`（已有） |
| `overlap` | 与 `role=table` 块的重叠 ≥ 0.5 卡面积 | `page_blocks`（已有） |
| `structure` | 卡内文本行 ≥3，且存在 ≥2 组"同一 y 带、x 分段对齐"的短串（表格行列特征） | `figtruth.word_rows`（已有） |

**从严**（用户拍板）：三条证据**任一**命中即判表——但加一条白名单：
若题注是 `Figure N:` 形态，则**必须**结构证据也成立才判表（避免把"带表格样式的图"误杀）。

## 边界（明确不做）

* 不做"卡里既有图又有表 ⇒ 切开"——那属于跨栏/并集几何（P10 类），本轮明确不做；
  这类只记为 `has_table=True` 供前端提示"此框含表格，可能不准"。
* 不改 `figtruth` 的聚类参数。
"""
from __future__ import annotations

from typing import Iterable

# 表格/算法形态的题注（与 `figtruth.is_table_caption` 同一口径，此处只做兜底）
_TAB_HEAD = ("table", "tab.", "algorithm", "alg.")
_FIG_HEAD = ("figure", "fig.", "fig ")


def _norm(s: str) -> str:
    return str(s or "").strip().lower()


def caption_kind(text: str) -> str:
    """题注形态：`table` / `figure` / ``。"""
    t = _norm(text)
    if not t:
        return ""
    for h in _TAB_HEAD:
        if t.startswith(h):
            return "table"
    for h in _FIG_HEAD:
        if t.startswith(h):
            return "figure"
    return ""


def overlap_with_tables(region: dict, table_rects: Iterable[dict]) -> float:
    """卡区域与所有 `role=table` 块的最大重叠比（相对卡面积）。"""
    try:
        a = (float(region["x1"]) - float(region["x0"])) * (float(region["y1"]) - float(region["y0"]))
    except Exception:
        return 0.0
    if a <= 0:
        return 0.0
    best = 0.0
    for r in table_rects or []:
        try:
            ix = max(0.0, min(float(region["x1"]), float(r["x1"]))
                     - max(float(region["x0"]), float(r["x0"])))
            iy = max(0.0, min(float(region["y1"]), float(r["y1"]))
                     - max(float(region["y0"]), float(r["y0"])))
            best = max(best, (ix * iy) / a)
        except Exception:
            continue
    return best


# ⚠️ **"行对齐结构"判据已实测删除**（v1.30.0 第 3 轮，留结论防止后人再走一遍）：
# 设想是用"≥N 行、每行 ≥M 个对齐短串、以数字为主"识别表格。实测**不可用**：
#   · 第一版（≥3 行 × ≥2 列）在点名 4 篇的 16 张卡上判出 **11 张**表，
#     连 `Figure 1: DRAM organization`、`Figure 5: PipeDRAM subarray organization` 都被判成表；
#   · 收紧到（≥4 行 × ≥3 列 + 数字占比 ≥50%）后仍有 **6 张**误杀，
#     全是**位图/位阵列示意图**（`Figure 2/3/7`）——它们的标签天然是"网格状短数字串"，
#     与表格在结构上**不可区分**。
# ⇒ 结构判据无法在"位阵列图"与"表格"之间划线，已整段删除（不留死代码）。
# 真正要解决"图里带了一张表"（QIEO p6 的 TABLE VI）只能靠**几何切分**（P10 类），不是分类。


def looks_table(region: dict, *, caption: str = "", table_rects: Iterable[dict] = (),
                rows: list[dict] | None = None) -> tuple[bool, dict]:
    """返回 `(is_table, evidence)`。从严 + `Figure N:` 白名单（用户 2026-11-12 拍板）。"""
    ev = {"caption": caption_kind(caption),
          "overlap": round(overlap_with_tables(region, table_rects), 3)}
    hits = [k for k, v in (("caption", ev["caption"] == "table"),
                           ("overlap", ev["overlap"] >= 0.5)) if v]
    ev["hits"] = hits
    if not hits:
        return False, ev
    # 白名单（用户拍板）：题注明确是 `Figure N:` ⇒ **不判表**（结构证据已因不可靠被删除，
    # 所以这条白名单现在是硬规则：只要题注说是图，就当图）。
    if ev["caption"] == "figure":
        ev["whitelisted"] = True
        return False, ev
    return True, ev
