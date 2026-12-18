"""图区似然评分（v1.25.0，S2）：把"这像不像一张图"从散落的硬阈值收敛成一个可解释的分。

v1.24.0 的判定分散在四处、彼此不知道对方的存在：
  `figures.MIN_AREA=3%`、`tables._graphic_like`、`tables._text_cov`、
  `bind_units_by_caption` 的 `gap≤6%`、`looks_like_figure` 的 `aspect≤6/ink≤0.75`。
于是同一个缺陷（比如"图太扁"）在不同路径里被不同阈值拦，改一处不动另一处。

本模块的做法：**特征 → 各特征"像不像图"的好感度（0–1）→ 加权平均 → 0–1 总分**，
每个特征都能单独解释（`parts`），阈值 θ 由 `scripts/figscore_calib.py` 在标注集上校准。
不含学习模型、零依赖、可复现；权重变更必须同时更新 `SCORE_VERSION`（门禁 W64 校验 hash）。
"""
from __future__ import annotations

import hashlib
import json

SCORE_VERSION = 6

# 权重：解释性优先（谁在"有没有图"这件事上更可信，就给它更大权重）
WEIGHTS: dict[str, float] = {
    "area": 1.2,        # 太小/太大都不像单张图
    "aspect": 1.0,      # 太扁（细横条）不像图
    "ink": 1.1,         # 图必有墨；纯白/整片黑都不是
    "fill": 0.7,        # 图有"留白 + 图形"的结构
    "text": 1.8,        # 正文覆盖是最强的"这是正文不是图"信号
    # v1.41.0（B5）：原来这里和下面各有一个 "edge" 键 —— Python 后写覆盖前写，
    # Sobel 结构边（0.6）**从未参与打分**；而且它的映射 `_ramp(edge, 0.004, 0.020)`
    # 在实际取值（正例 p50=0.169 / 负例 p50=0.631）上**恒等于 1**，是个常数特征。
    # 在冻结样本（pos70/neg228）上实测：把映射**反向**并放宽到 (0.15, 0.65)、权重 1.0，
    # AUC 从 0.9694 升到 **0.9799**。所以这里不是"改个名"，是"这维本来有效、被写坏了"。
    "edge_struct": 1.0,   # 结构边（Sobel）：**越低越像图**（图内是大块留白/线条，正文是密集笔画）
    "sat": 0.3,         # 彩色只作弱证据
    "gap": 1.0,         # 与题注的距离
    "col": 0.5,         # 与题注同栏
    "edge_ink": 1.3,      # 边框墨迹：被切断的碎片某一侧顶满（v1.25.0 新增，见 figfind.features）
    "tink": 1.5,        # 候选内墨迹来自"正文段落"的比例（正文带/代码块会很高）
    "ncomp": 1.0,       # 连通元素个数：图由多个元素组成，文字带只有 1–2 个
}

# 局部阈值（校准脚本会覆写，写入 data/qa/figscore/calib.json）
THETA_CAP = 0.67        # 有题注锚定时的准入分（v1.25.0 校准：precision 0.965 / recall 0.940）
THETA_FREE = 0.75       # 无题注（纯提议）时的准入分：更高，防垃圾卡（校准曲线 0.75 处 precision 0.964）


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _ramp(x: float, lo: float, hi: float) -> float:
    """x 从 lo→hi 线性 0→1（lo>hi 时反向）。"""
    if lo == hi:
        return 1.0 if x >= hi else 0.0
    return _clamp((x - lo) / (hi - lo))


def _trap(x: float, a: float, b: float, c: float, d: float) -> float:
    """梯形好感度：<a 或 >d 为 0，[b,c] 为 1。"""
    if x < a or x > d:
        return 0.0
    if x < b:
        return _ramp(x, a, b)
    if x > c:
        return 1.0 - _ramp(x, c, d)
    return 1.0


def goodness(feat: dict) -> dict[str, float]:
    """每个特征的"像图程度"（0–1），全部单调可解释。"""
    g: dict[str, float] = {}
    g["area"] = _trap(float(feat.get("area") or 0.0), 0.008, 0.020, 0.28, 0.45)
    g["aspect"] = _trap(float(feat.get("aspect") or 0.0), 0.55, 1.10, 4.60, 9.0)
    g["ink"] = _trap(float(feat.get("ink") or 0.0), 0.006, 0.020, 0.62, 0.95)
    g["fill"] = _trap(float(feat.get("fill") or 0.0), 0.04, 0.10, 0.93, 0.995)
    # 正文覆盖：≤0.15 满分；0.15→0.55 线性掉到 0
    g["text"] = 1.0 - _ramp(float(feat.get("text_cov") or 0.0), 0.15, 0.55)
    # 反向：结构边密度**低**才是图（原实现方向反了，且区间 (0.004,0.020) 会饱和成常数）
    g["edge_struct"] = 1.0 - _ramp(float(feat.get("edge") or 0.0), 0.15, 0.65)
    g["sat"] = 0.45 + 0.55 * _ramp(float(feat.get("sat") or 0.0), 0.0, 0.15)
    # 与题注的距离：≤8% 满分，8%→38% 线性掉到 0（无题注时给 1，由 THETA_FREE 把关）
    gap = feat.get("cap_gap")
    g["gap"] = 1.0 if gap is None else 1.0 - _ramp(float(gap), 0.08, 0.38)
    ov = feat.get("cap_ov")
    g["col"] = 1.0 if ov is None else _ramp(float(ov), 0.0, 0.35)
    # v1.25.0：边框墨迹（完整图四周留白 → 值小；被页边/栏缝切断的碎片 → 某一侧顶满）
    g["edge_ink"] = 1.0 - _ramp(float(feat.get("edge_ink") if feat.get("edge_ink") is not None else 0.0),
                                0.05, 0.35)
    # 候选内墨迹里"正文段落"的占比（正文带/代码块很高）
    g["tink"] = 1.0 - _ramp(float(feat.get("text_ratio") or 0.0), 0.25, 0.75)
    # 连通元素个数（文字带 1–2 个；图 ≥6 个）
    g["ncomp"] = _ramp(float(feat.get("n_comp") or 0.0), 1.5, 6.0)
    return g


def score(feat: dict) -> tuple[float, dict]:
    """返回 (总分 0–1, 分项 {特征: {g, w, 贡献}})。"""
    g = goodness(feat)
    total_w = sum(WEIGHTS[k] for k in g)
    s = 0.0
    parts: dict[str, dict] = {}
    for k, gv in g.items():
        w = WEIGHTS[k]
        contrib = w * gv / total_w
        s += contrib
        parts[k] = {"g": round(gv, 4), "w": w, "c": round(contrib, 4)}
    return round(_clamp(s), 4), parts


def explain(feat: dict, s: float, parts: dict) -> str:
    """一行为一行：分数 + 最弱三项（排障/报告用）。"""
    weak = sorted(parts.items(), key=lambda kv: kv[1]["g"])[:3]
    ws = " · ".join(f"{k}={v['g']:.2f}" for k, v in weak)
    return f"score={s:.3f} 弱项[{ws}] area={feat.get('area')} ink={feat.get('ink')} " \
           f"text={feat.get('text_cov')} gap={feat.get('cap_gap')}"


def weights_hash() -> str:
    """权重 + 阈值 + 版本的指纹（门禁 W64 断言"代码里的权重 == 校准产物"）。"""
    payload = json.dumps({"w": WEIGHTS, "cap": THETA_CAP, "free": THETA_FREE,
                          "ver": SCORE_VERSION}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]
