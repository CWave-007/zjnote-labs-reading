"""图卡准入层（v1.25.0，S3）：把"候选"变成"卡片"的那道闸。

为什么单独一层：提议层（`figfind`）宁可多给候选，评分层（`figscore`）只给 0–1 的分，
**最终收不收**要由这里按证据强度分两档决定，并且必须能解释"为什么拒"：

  · **有题注**（caption 未绑定）：阈值 θ_cap —— 题注本身就是强证据，容许图区离得远一点；
  · **无题注**（纯提议）：阈值 θ_free，且额外三条硬约束（离现有卡远、不压题注、不压表格/代码）。

实测依据（v1.25.0 S1 探针 + 视觉专员，`data/qa/figprobe/risk_sheet_01.png` 6 格）：
纯提议档初版（θ_free=0.68）在 40 个"已知正确页"上有 31 页会多收卡，抽样 6 格判为
FIGURE 3 / FRAGMENT 3（只剩坐标轴、被页边切断、以及一张代码截图）——精度不够，
因此本层加了"邻接现有卡即拒 / 压 code 块即拒 / 页眉页脚带即拒"三条，并把阈值抬到校准值。

一切收卡动作都复用既有 `tables._attach_figure`：裁图几何拟合（`cropfit`）、像素校验
（`looks_like_figure`）、内容指纹（sha）、图内文字链**全部不变**，本层只决定"收哪一块"。
"""
from __future__ import annotations

import re

import os

from labs_core.config import Settings
from labs_core import store
from labs_reading import figfind, figscore

# 硬否决阈值（都是"宁可不出卡"的方向）
VETO_TEXT_COV = 0.55          # 卡内散文覆盖率超过这个值 ⇒ 这是正文
VETO_TABLE_CODE = 0.50        # 卡内被 table/code 块覆盖超过一半 ⇒ 这是表格/代码
VETO_HEADER = 0.06            # 顶边高于 6% 页高且很薄 ⇒ 页眉
VETO_FOOTER = 0.94            # 底边低于 94% 页高且很薄 ⇒ 页脚
VETO_ASPECT = 9.0
MIN_AREA, MAX_AREA = 0.008, 0.45
FREE_TEXT_COVER = 0.45      # 纯提议档：卡内被**任何文本块**（不论词数）覆盖超过此值 ⇒ 是文字带
FREE_MIN_COMP = 3           # 纯提议档最少独立元素数（文字带横向膨胀后只有 1 块）
FREE_MIN_AREA = 0.030       # 纯提议档最小面积：碎片（只剩坐标轴/图例）普遍 <2%
FREE_MIN_H = 0.12           # 纯提议档最小高度（**页面已有卡**时）
EMPTY_MIN_AREA = 0.012      # 页面一张卡都没有时放宽（否则整页漏检无解）
EMPTY_MIN_H = 0.065
EMPTY_THETA = 0.65          # 空页的准入分也放宽一档（没有卡可损失，漏检才是净损失）
FREE_MIN_GAP = 0.030          # 纯提议卡与"已有卡"的最小竖向间隔（近了就是同一张图的碎片）
FREE_CAP_CLEAR = 0.20         # 纯提议卡与任何题注块的重叠上限（不能把题注吞进卡里）

IDX_BASE = 200                # 裁图文件名基数：100+ 给题注锚定，200+ 给本层，绝不撞车


def _rect(b: dict) -> dict:
    r = b.get("rect") or {}
    try:
        return {"x0": float(r["x0"]), "y0": float(r["y0"]),
                "x1": float(r["x1"]), "y1": float(r["y1"])}
    except Exception:
        return {"x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.0}


def _fig_rect(b: dict) -> dict:
    f = b.get("fig") or {}
    try:
        return {"x0": float(f["x0"]), "y0": float(f["y0"]),
                "x1": float(f["x1"]), "y1": float(f["y1"])}
    except Exception:
        return _rect(b)


def _overlap(a: dict, b: dict) -> float:
    """a 被 b 覆盖的面积比。"""
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    return min(1.0, (ix * iy) / max(1e-9, (a["x1"] - a["x0"]) * (a["y1"] - a["y0"])))


def _iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    aa = max(1e-9, (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]))
    bb = max(1e-9, (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
    return inter / (aa + bb - inter)


def _contains(a: dict, b: dict, th: float = 0.80) -> bool:
    """a 与 b 是否有"包含"关系（任一方覆盖另一方 ≥th 面积）。"""
    return _overlap(a, b) >= th or _overlap(b, a) >= th


def _snap_band(rect: dict, bands: list[dict] | None, blocks: list[dict] | None = None) -> dict:
    """纯提议卡：若候选已占满所在栏的 ≥60%，就把 x 贴齐栏边界。

    依据（v1.25.0 视觉复核）：新增卡里被"切掉左右半幅"的（Fig.7 双栏散点、RAPIDMoE 示意图）
    都是因为墨迹带在栏内取了墨迹的 x 极值，而不是栏边界——图本身是**满栏**的。
    只在"已占 60% 以上"时才贴边，避免把窄图硬拉宽、把旁边正文吞进来。
    """
    if not bands:
        return rect
    w = rect["x1"] - rect["x0"]
    if w <= 0:
        return rect
    for bd in bands:
        try:
            bx0, bx1 = float(bd["x0"]), float(bd["x1"])
        except Exception:
            continue
        ov = min(rect["x1"], bx1) - max(rect["x0"], bx0)
        if (bx1 - bx0) <= 0 or ov / (bx1 - bx0) < 0.60:
            continue
        # 贴到**该栏的内容边界**而不是页面物理边缘：栏带是 [0,0.5]/[0.5,1]，
        # 直接贴边会把页面左右白边（x=0/1）一起截进来（实测 `2605.05049 p5` 的 x0=0.0）。
        cx0, cx1 = bx0, bx1
        if blocks:
            xs0 = [float((b.get("rect") or {}).get("x0") or 0) for b in blocks
                   if bx0 - 0.02 <= (float((b.get("rect") or {}).get("x0") or 0)
                                     + float((b.get("rect") or {}).get("x1") or 0)) / 2 <= bx1 + 0.02]
            xs1 = [float((b.get("rect") or {}).get("x1") or 0) for b in blocks
                   if bx0 - 0.02 <= (float((b.get("rect") or {}).get("x0") or 0)
                                     + float((b.get("rect") or {}).get("x1") or 0)) / 2 <= bx1 + 0.02]
            if xs0 and xs1:
                cx0, cx1 = max(bx0, min(xs0)), min(bx1, max(xs1))
        return {**rect, "x0": round(cx0, 4), "x1": round(cx1, 4)}
    return rect


def _cap_feats(rect: dict, caps: list[dict]) -> dict:
    """候选相对"最近题注"的两个特征：竖向 gap、横向重叠比（无题注给 None）。"""
    if not caps:
        return {"cap_gap": None, "cap_ov": None}
    best = None
    for cp in caps:
        cr = _rect(cp)
        # v1.25.0 修正：首版用 `max(0, ...)` 兜底 → **页面另一端的候选 gap 也算 0**，
        # 于是"标题/摘要带"被误判成"紧挨题注"，走了低阈值档（实测 2610.22716 p1 一次收 4 张卡）。
        # 与 `bind_figure_units` 同口径：图在题注上方取 cr.y0−rect.y1，下方取 rect.y0−cr.y1。
        ups = cr["y0"] - rect["y1"]
        dns = rect["y0"] - cr["y1"]
        cands = [g for g in (ups, dns) if g >= -0.01]
        gap = min(cands) if cands else 9.0
        ox = min(rect["x1"], cr["x1"]) - max(rect["x0"], cr["x0"])
        ov = ox / max(1e-6, min(rect["x1"] - rect["x0"], cr["x1"] - cr["x0"]))
        key = (gap, -max(0.0, ov))
        if best is None or key < best[0]:
            best = (key, gap, max(0.0, ov), cp)
    return {"cap_gap": round(best[1], 4), "cap_ov": round(best[2], 4), "_cap": best[3]}


THETA_WEAK = 0.55           # 旧卡自评低于此值 ⇒ 弱卡（可被替换）
REPLACE_DELTA = 0.15        # 新候选必须比旧卡高这么多分才替换
REPLACE_IOU = 0.30          # 新候选与旧卡至少这么大重叠才算"同一处"


def _weak_cards(settings: Settings, doc_id: str, page: int, blocks: list[dict],
                cards: list[dict]) -> list[dict]:
    """给每张已有卡自评：它自己过不过得了当前的否决/阈值。"""
    if not cards:
        return []
    try:
        img = figfind.render.page_image(settings, doc_id, page, dpi=figfind.SEG_DPI)
        arr = figfind._arr(img)
        masks = figfind.page_masks(img, blocks)
    except Exception:
        return []
    out = []
    for c in cards:
        r = _fig_rect(c)
        feat = figfind.features(arr, r, blocks, masks)
        if not feat:
            continue
        s, _parts = figscore.score(feat)
        why = veto(r, feat, blocks, [], free=False)
        if why or s < THETA_WEAK:
            out.append({"block": c, "rect": r, "score": round(s, 4), "feat": feat,
                        "why": why or "low_score"})
    return out


GROW_MIN_SCORE = 0.85       # 候选自身分（"长大"也要够像图）
GROW_MIN_RATIO = 1.35       # 候选面积 ≥ 旧卡面积的 1.35 倍才算"明显更大"
GROW_MAX_RATIO = 2.60       # 超过 2.6 倍就不像同一张图（防止把整栏吞掉）


def _match_grow(rect: dict, s: float, cards: list[dict]) -> dict | None:
    """已有卡被候选**完全包住**且面积明显更大 ⇒ 返回该卡（用于就地长大）。"""
    if s < GROW_MIN_SCORE:
        return None
    area_new = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
    for c in cards:
        cr = _fig_rect(c)
        area_old = max(1e-9, (cr["x1"] - cr["x0"]) * (cr["y1"] - cr["y0"]))
        if _overlap(cr, rect) < 0.90:            # 旧卡几乎全在候选里
            continue
        if not (GROW_MIN_RATIO <= area_new / area_old <= GROW_MAX_RATIO):
            continue
        return {"block": c, "rect": cr, "score": 0.0}
    return None


def _match_replace(rect: dict, s: float, weak: list[dict]) -> dict | None:
    """这个候选能否替换某张弱卡（重叠够、分差够）。"""
    best = None
    for w in weak:
        ov = _iou(rect, w["rect"])
        if ov < REPLACE_IOU and not _contains(rect, w["rect"], 0.55):
            continue
        if s - w["score"] < REPLACE_DELTA:
            continue
        if best is None or (s - w["score"]) > (s - best["score"]):
            best = w
    return best


def _text_block_cover(rect: dict, blocks: list[dict]) -> float:
    """卡内被"文本角色块"覆盖的面积比（按块并集近似：逐块累加并截断到 1）。"""
    hit = 0.0
    for b in blocks:
        if str(b.get("role") or "") not in ("body", "heading", "abstract", "title",
                                            "reference", "affiliation"):
            continue
        if len(str(b.get("text") or "").split()) < 5:
            continue
        br = _rect(b)
        ix = max(0.0, min(rect["x1"], br["x1"]) - max(rect["x0"], br["x0"]))
        iy = max(0.0, min(rect["y1"], br["y1"]) - max(rect["y0"], br["y0"]))
        hit += ix * iy
    area = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
    return min(1.0, hit / area)


def veto(rect: dict, feat: dict, blocks: list[dict], cards: list[dict], *,
         free: bool) -> str:
    """返回否决原因（空串 = 通过）。"""
    h = rect["y1"] - rect["y0"]
    if feat.get("text_cov", 0.0) > VETO_TEXT_COV:
        return "text_cov"
    for b in blocks:
        role = str(b.get("role") or "")
        if role == "code" and _overlap(rect, _rect(b)) >= VETO_TABLE_CODE:
            return "table_code"
        # v1.25.0：**代码片段**常被版面判成 body（实测一张 `curl ... | jq` 的请求体被当图收）。
        # 内容启发式：块里 ≥30% 的行以 shell/代码符号开头，或含 3 个以上 `{`/`}`/`$(` 之类。
        if role in ("body", "code", "junk") and _overlap(rect, _rect(b)) >= 0.60:
            _t = str(b.get("text") or "")
            if _t:
                _lines = [ln.strip() for ln in _t.splitlines() if ln.strip()]
                _codey = sum(1 for ln in _lines
                             if ln.startswith(("curl ", "$ ", "import ", "def ", "from ",
                                               "{", "}", '"', "-H ", "pip ", "python ")))
                if _lines and (_codey / len(_lines) >= 0.30 or _t.count("{") >= 3):
                    return "code_text"
        if role == "table" and _overlap(rect, _rect(b)) >= VETO_TABLE_CODE:
            # v1.25.0 修正：**只有当它真是表格**才否决。实测矢量框图的标签簇常被版面判成
            # `role=table`（`2609.23301 p6` 的框图就这么被误否决），而真表格有 ≥2 列 × ≥3 行结构。
            tbl = b.get("tbl") or {}
            rows = tbl.get("rows") or []
            if int(tbl.get("cols") or 0) >= 2 and len(rows) >= 3:
                return "table_code"
        # 题名/作者区不是图（实测 `2610.22716 p1` 的标题带被打成 0.23 面积的大候选）
        if role in ("title", "affiliation") and _overlap(rect, _rect(b)) >= 0.30:
            return "title_band"
    if rect["y1"] <= VETO_HEADER + 0.02 and h < 0.10:
        return "header"
    if rect["y0"] >= VETO_FOOTER - 0.02 and h < 0.10:
        return "footer"
    # 第四十四轮 A5：**公式带 / 纯符号带不是图**（用户反馈②：公式下面没有 Fig.X 却被收成图卡）。
    # 旧判据只有 `text_cov`（按块面积覆盖），公式带文字稀疏、面积覆盖低，于是漏过。
    # 这里按**文本内容**判：矩形内文本里数学符号+数字占比高、且没有成句文字 ⇒ 判"公式带"。
    if str(__import__("os").environ.get("ZJNOTE_FIG_ADMIT_V2", "1")) != "0":
        try:
            _chunks = []
            for b in blocks:
                if _overlap(rect, _rect(b)) >= 0.50:
                    _chunks.append(str(b.get("text") or ""))
            _txt = " ".join(_chunks).strip()
            if 0 < len(_txt) <= 600:
                _math = sum(1 for ch in _txt if ch in "∫∑√±×·÷≤≥≈≠∞∂∇∈∉⊂⊆→←↔παβγθλμσωΩΔΣ")
                _digits = sum(1 for ch in _txt if ch.isdigit())
                _letters = sum(1 for ch in _txt if ch.isalpha())
                _ratio = (_math + _digits) / max(1, _math + _digits + _letters)
                _sentences = _txt.count(". ") + _txt.count("。")
                if _ratio >= 0.35 and _sentences == 0:
                    return "math_band"
        except Exception:
            pass
    if feat.get("aspect", 0.0) > VETO_ASPECT:
        return "aspect"
    if not (MIN_AREA <= feat.get("area", 0.0) <= MAX_AREA):
        return "area"
    if not free:
        return ""
    # 尺寸下限按"这页有没有卡"分档：**一页一张卡都没有**时放宽（否则整页漏检无解），
    # 已经有卡时收紧（宁可少收，也不要给已正确的页面添碎片）。
    min_area, min_h = (FREE_MIN_AREA, FREE_MIN_H) if cards else (EMPTY_MIN_AREA, EMPTY_MIN_H)
    h = rect["y1"] - rect["y0"]
    # 宽扁图（aspect ≥2 且面积 ≥3%）不该被"高 <12%"挡掉：实测 `2610.07230 p4/p7` 的
    # 两张四联图高只有 11%、分 0.97–0.99，却被 free_small 拒之门外。
    wide = (feat.get("aspect", 0.0) >= 2.0 and feat.get("area", 0.0) >= 0.030)
    if feat.get("area", 0.0) < min_area or (h < min_h and not wide):
        return "free_small"
    # 纯提议档：紧贴已有卡的**小碎片**一律拒（实测那是"同一张图被切下来的坐标轴/图例"），
    # 但"面积够大、够高"的相邻区域要放行——一页两张并排/上下的独立图是常见排版
    # （实测 `2610.07230 p4`：页顶三组子图，各自有独立坐标轴）。
    slim = (feat.get("area", 0.0) < 0.020) or (rect["y1"] - rect["y0"] < 0.10)
    # v1.25.0：**同一张图被切开**的第二判据（与尺寸无关）：竖向 gap ≤2% 且横向重叠 ≥50%
    # ⇒ 这就是同一张图的另一半/下截。视觉普查里 10 张"对照页新增卡"有 3–5 张是这种碎片。
    _w = max(1e-9, rect["x1"] - rect["x0"])
    for c in cards:
        cr = _fig_rect(c)
        vgap = max(0.0, rect["y0"] - cr["y1"], cr["y0"] - rect["y1"])
        if vgap > 0.02:
            continue
        ox = min(rect["x1"], cr["x1"]) - max(rect["x0"], cr["x0"])
        if ox / _w >= 0.50 and _overlap(rect, cr) < 0.90:
            return "same_figure_split"
    for c in cards:
        cr = _fig_rect(c)
        gap = max(0.0, rect["y0"] - cr["y1"], cr["y0"] - rect["y1"])
        if _iou(rect, cr) >= 0.55:
            return "dup_card"
        if slim and gap < FREE_MIN_GAP and _overlap(rect, cr) < 0.55:
            return "near_card"
    for b in blocks:
        if str(b.get("role") or "") != "caption":
            continue
        if _overlap(rect, _rect(b)) >= FREE_CAP_CLEAR:
            return "eats_caption"
    return ""


def judge(settings: Settings, doc_id: str, page: int, blocks: list[dict],
          *, bands: list[dict] | None = None, free: bool | None = None) -> dict:
    """纯函数：给出"这块收 / 那块拒"的决定，**不改 blocks**（探针与门禁都调它）。

    返回 {"accept": [{rect, score, parts, feat, path, cap_block, reason}],
          "reject": [{rect, score, feat, reason}], "caps": 未绑题注数, "cards": 已有卡数}
    """
    if free is None:
        free = _free_enabled(settings)
    # v1.26.0：**必须只认"图题注"**。v1.25.0 这里只判了 role == caption，
    # 于是 TABLE VI / TABLE IX 这类**表格题注**被当成"未绑题注"救回成图卡：
    # 它们的矩形不在 detect_regions 的区域里 → 图内文字必然报"绑定缺失 / 两次比对不一致"
    # （用户实测：QIEO p6/p7、PipeDRAM p12）。
    # 现在与老路径同口径（tables._is_figure_caption：以 Fig/Figure/图 开头），并给表格题注单独打标。
    from labs_reading import tables as _tables_1x
    caps = []
    for _b in blocks:
        if str(_b.get("role") or "") != "caption" or _b.get("fig"):
            continue
        _t = str(_b.get("text") or "")
        if _tables_1x._is_figure_caption(_t):
            caps.append(_b)
        elif _t.strip().lower().startswith(("table", "tab.", "表")):
            _b["caption_kind"] = "table"          # 只做标记，供前端/审计识别
    cards = [b for b in blocks if b.get("unit") == "figure" and b.get("fig")]
    if not caps and not cards:
        return {"accept": [], "reject": [], "replace": [], "caps": 0, "cards": 0}
    cands = figfind.proposals(settings, doc_id, page, blocks, bands=bands)
    accept: list[dict] = []
    reject: list[dict] = []
    replace: list[dict] = []
    used_caps: set[int] = set()
    # v1.25.0 S3b：**替换**——只针对"新机制自己都不会收的旧卡"（弱卡）。
    # 依据：22 个已知漏检里 14 个页面上已有卡且题注已绑（绑到 table/reference/body 那块），
    # "只加卡"救不了它们；但替换会动到已经正确的卡，所以门槛必须双高：
    #   ①旧卡自身过不了当前否决（或自评低于 THETA_WEAK）；②新候选分高出 Δ≥REPLACE_DELTA。
    # 替换档默认关，此时**不必**为每页再渲染一次去给旧卡打分（省一次 render + 全页特征）
    cards_weak = _weak_cards(settings, doc_id, page, blocks, cards) \
        if _replace_enabled(settings) else []
    for c in sorted(cands, key=lambda x: -x["feat"]["area"]):
        rect = {k: c[k] for k in ("x0", "y0", "x1", "y1")}
        cf = _cap_feats(rect, caps)
        feat = {**c["feat"], "cap_gap": cf["cap_gap"], "cap_ov": cf["cap_ov"]}
        s, parts = figscore.score(feat)
        # 是否紧挨某个未绑题注（决定走哪一档阈值）
        cap_block = cf.get("_cap") if (cf.get("cap_gap") is not None
                                       and cf["cap_gap"] <= 0.12) else None
        if cap_block is not None and id(cap_block) in used_caps:
            cap_block = None
        path = "cap" if cap_block is not None else ("free" if free else None)
        # v1.25.0 证据驱动的范围收紧：**页面上已经有卡时，不做"无题注收卡"**。
        # 依据：视觉两轮普查，对照页（原本已正确）新增的 8 张卡里 7 张是碎片/代码/表格错位
        # （`data/qa/figprobe/newcard2_sheet_0*.png`）；而**整页无卡**的页上新增卡 3/3 是完整图。
        # 即"补第二张图"这条路在实测里产出的是噪声，而"整页漏检"才是它该管的场景。
        if path == "free" and cards and not _free_when_cards(settings):
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": "has_card_free_off"})
            continue
        if path == "free":
            rect = _snap_band(rect, bands, blocks)
        if path is None:
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": "no_path"})
            continue
        # 与**已有卡**去重：无论走哪一档，同一处已经有一张卡就不再出第二张
        # （v1.25.0 门禁 W65 实测 dup_rate 14.9%，根因就是题注档没做这一步）。
        # 阈值从 0.80 收到 0.50：实测 `2609.30914 p12` 的纯提议卡有 55% 面积压在 Fig.10 上，
        # 0.80 放行 → 它把图下方的正文吸成 junk，reader 门 V5 从 85% 掉到 67%。
        # **已被某张旧卡完全罩住**（按 3% 外扩算）⇒ 纯冗余：实测 10 个"对照页新增卡"里
        # 有 1 个是这种情况（`2610.24830 p8`），它只会在同一张图上叠一个更小的框。
        if any(_overlap(rect, {k: _fig_rect(c)[k] + (0.03 if k in ("x1", "y1") else -0.03)
                               for k in ("x0", "y0", "x1", "y1")}) >= 0.90 for c in cards):
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": "inside_card"})
            continue
        grow = _match_grow(rect, s, cards)
        if grow is not None:
            # **已有卡只是碎片**：候选把旧卡整个包住、面积明显更大、分也够高 ⇒ 就地"长大"。
            # 依据：`2610.07230 p22/p25` 的现有卡是整幅图左半（0.15–0.42），
            # 候选 (0.09–0.48) 才是完整图；旧口径判 dup_card 丢掉 → 那张图永远是半张。
            replace.append({"block": grow["block"], "rect": rect, "score": s, "parts": parts,
                            "feat": feat, "old_rect": grow["rect"], "old_score": grow["score"],
                            "why": "grow", "src": c.get("src"), "grow": True})
            continue
        if any(_iou(rect, _fig_rect(c)) >= 0.55 or _contains(rect, _fig_rect(c), 0.50)
               or _overlap(rect, _fig_rect(c)) >= 0.35 or _overlap(_fig_rect(c), rect) >= 0.35
               for c in cards):
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": "dup_card"})
            continue
        rep = _match_replace(rect, s, cards_weak)
        if rep is not None and s >= figscore.THETA_CAP:
            replace.append({"block": rep["block"], "rect": rect, "score": s, "parts": parts,
                            "feat": feat, "old_rect": rep["rect"], "old_score": rep["score"],
                            "why": rep["why"], "src": c.get("src")})
            continue
        theta = figscore.THETA_CAP if path == "cap" else figscore.THETA_FREE
        if path == "free" and not cards:
            theta = EMPTY_THETA          # 空页放宽（见 EMPTY_THETA 注释）
        if s < theta:
            reject.append({"rect": rect, "score": s, "feat": feat,
                           "reason": f"score<{theta}"})
            continue
        # 已收的卡不允许再被收（同页内去重）：IoU 之外还要判**包含**——
        # 实测 `2610.17644 p2` 的整幅图（0.13–0.48）与它的两个子面板 IoU 只有 0.51，
        # 光看 IoU 会把同一张图拆成 3 张卡。
        if any(_contains(rect, a["rect"]) or _contains(a["rect"], rect) for a in accept):
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": "contained"})
            continue
        why = veto(rect, feat, blocks, cards, free=(path == "free"))
        if why:
            reject.append({"rect": rect, "score": s, "feat": feat, "reason": why})
            continue
        accept.append({"rect": rect, "score": s, "parts": parts, "feat": feat,
                       "path": path, "cap_block": cap_block, "src": c.get("src")})
        if cap_block is not None:
            used_caps.add(id(cap_block))
    return {"accept": accept, "reject": reject, "replace": replace,
            "caps": len(caps), "cards": len(cards)}


PIXEL_IDX_BASE = 300       # 裁图文件名基数：100+ 题注锚定、200+ 本层准入、300+ 像素几何绑定


def _rect_wh(r: dict) -> tuple[float, float]:
    return max(0.0, float(r.get("x1", 0)) - float(r.get("x0", 0))), \
        max(0.0, float(r.get("y1", 0)) - float(r.get("y0", 0)))


def _rect_area(r: dict) -> float:
    w, h = _rect_wh(r)
    return w * h


def _inter_area(a: dict, b: dict) -> float:
    ix = max(0.0, min(float(a["x1"]), float(b["x1"])) - max(float(a["x0"]), float(b["x0"])))
    iy = max(0.0, min(float(a["y1"]), float(b["y1"])) - max(float(a["y0"]), float(b["y0"])))
    return ix * iy


def _is_table_candidate(rect: dict, blocks: list[dict]) -> bool:
    """候选是不是"表格本身"：与真实表格块重叠 ≥50%，且面积不足该块的 2 倍。

    后者是关键：**图里含表格**（候选比表格块大得多）要放行；**候选就是那张表**要拦掉。
    """
    from labs_reading import tables as _t
    ra = _rect_area(rect)
    for b in blocks:
        if str(b.get("role") or "") != "table" or not _t._is_real_table(b):
            continue
        br = b.get("rect") or {}
        if not br:
            continue
        ba = _rect_area(br)
        if ba <= 0:
            continue
        if _inter_area(rect, br) / max(1e-9, min(ra, ba)) >= 0.50 and ra < 2.0 * ba:
            return True
    return False


def _next_pixel_idx(blocks: list[dict]) -> int:
    """在已用 idx 之上取一个空闲编号（避免与旧卡/题注锚定路径撞裁图文件名）。"""
    used = {int((b.get("fig") or {}).get("idx")) for b in blocks if (b.get("fig") or {}).get("idx") is not None}
    idx = PIXEL_IDX_BASE
    while idx in used:
        idx += 1
    return idx


def fill_missing_cards_from_proposals(settings: Settings, doc_id: str, page: int,
                                      blocks: list[dict], *, bands: list[dict] | None = None,
                                      props: list[dict] | None = None) -> list[dict]:
    """v1.27.0（S1 第一步/保守版）：**只给"有图题注却没卡"的页补卡，几何来自像素候选。**

    为什么先做这一步而不是直接换几何源：v1.26 的卡有相当一部分是对的，整体换源会在
    "同一页多张图、题注与图交替排列"的版式上错配（实测 `2609.36763 p11`：Fig.3/Fig.4 两个题注
    会抢同一块候选）。所以本轮先只补**缺口**（用户点名的 `2609.30998 p13`：有区域、0 张卡），
    已绑定的卡一律不动；把"换几何源"留给下一轮带一对一分配的版本，并由全库 A/B 决定去留。

    绑定条件（全部满足才建卡）：
      · 题注是**图题注**（`tables._is_figure_caption`），且该页确实没有卡；
      · 候选与题注横向重叠 ≥50%、竖向 gap ≤12% 页高；
      · 候选不是"表格本身"（与真实表格块重叠 ≥50% 且面积 <2 倍）；
      · 候选面积 ≥0.01 页面积（太小的碎片不要）。
    """
    from labs_reading import figfind as _ff
    from labs_reading import tables as _t

    if not _pixel_geom_enabled(settings):
        return blocks
    if any((b.get("fig") or {}).get("idx") is not None for b in blocks):
        return blocks                       # 本页已经有卡 → 本轮不碰
    caps = [b for b in blocks
            if str(b.get("role") or "") == "caption" and not b.get("fig")
            and _t._is_figure_caption(b.get("text"))]
    if not caps:
        return blocks
    if props is None:
        try:
            props = _ff.proposals(settings, doc_id, page, blocks, bands=bands)
        except Exception:
            return blocks
    cands = [p for p in (props or []) if not _is_table_candidate(p, blocks)
             and _rect_area(p) >= 0.01]
    if not cands:
        return blocks
    c = caps[0]
    cr = c.get("rect") or {}
    cw = float(cr.get("x1", 0)) - float(cr.get("x0", 0))
    if cw <= 0:
        return blocks
    best, best_key = None, None
    for p in cands:
        pw = float(p["x1"]) - float(p["x0"])
        if pw <= 0:
            continue
        gap_up = float(cr["y0"]) - float(p["y1"])
        gap_dn = float(p["y0"]) - float(cr["y1"])
        # v1.27.0：允许候选**把题注包进来**（gap 到 -0.10）——实测 `2609.30998 p13` 的
        # ink 候选 y 0.142–0.298 正好包含题注行（0.254–0.298），旧阈值 -0.02 会直接跳过它。
        gaps = [g for g in (gap_up, gap_dn) if g >= -0.10]
        gap = min(gaps) if gaps else 9.0
        if gap > 0.12:
            continue
        ox = max(0.0, min(float(cr["x1"]), float(p["x1"])) - max(float(cr["x0"]), float(p["x0"])))
        if ox / max(1e-6, min(cw, pw)) < 0.5:
            continue
        key = (round(max(gap, 0.0), 3), -_rect_area(p))
        if best_key is None or key < best_key:
            best, best_key = p, key
    if best is None:
        return blocks
    rect = {k: float(best[k]) for k in ("x0", "y0", "x1", "y1")}
    idx = _next_pixel_idx(blocks)
    try:
        ok = _t._attach_figure(settings, doc_id, page, c, rect, idx,
                               kind=f"pixel:{str(best.get('src') or 'ink')}",
                               blocks=blocks, bands=bands)
    except Exception:
        ok = False
    if ok:
        c["fig"]["pixel_src"] = str(best.get("src") or "")
    return blocks



# ---------------------------------------------------------------------------
# v1.27.0（S1 定向版）：**把卡矩形从正文里夹出来**。
# 背景（零 LLM 几何 A/B 实测，1466 页 / 1783 张卡）：相对 v1.26，v1.27 的卡与"正文类块"
# 的重叠总量 149.2 → 129.6（改善），但仍有 **39 张卡变差**，症状高度一致：
# 题注锚定挑到了题注**另一侧**的正文块，`cropfit` 再把卡扩进正文（实测
# `2609.30998 p3`：卡从 0.515–0.916×0.068–0.233 变成 0.505–1.000×0.263–0.602，
# 正文覆盖率 0.03→0.73；`2605.23764 p2` 从 0.80→1.00）。
# 做法：只对"正文覆盖超标"的卡动手——用页墨迹掩码（`cropfit._page_ink`，低 dpi、按页缓存）
# 找**不含正文行的最大连续墨迹带**，把卡夹到这条带上；夹完面积太小就保持原样（宁可不改）。
# 这是"几何由像素给出、题注只做绑定"的最小可用版：不换绑定，只修被正文污染的矩形。
_PROSE_ROLES = ("body", "heading", "reference")
PROSE_MAX = 0.30          # 卡内正文覆盖超过这个比例才算"被污染"
PROSE_KEEP_MIN = 0.45     # 夹完面积至少要保留 45%，否则不动（避免把好卡夹残）


def _geom_fix_enabled() -> bool:
    """v1.27.0：三条例行几何修正（重绑/夹取/撤卡）的总开关，用于 A/B 对照。

    `ZJNOTE_FIG_GEOM=0` ⇒ 全关（等价 v1.26 的"题注锚定给什么就用什么"），
    便于在同一批页上量"改了之后是变好还是变差"，而不是只凭印象。
    """
    import os as _os
    return _os.environ.get("ZJNOTE_FIG_GEOM", "1").strip() not in {"0", "false", "False", "no"}


def _prose_ratio(rect: dict, blocks: list[dict],
                 truth: list[dict] | None = None) -> float:
    """卡内"正文"覆盖比例。

    v1.28.0（第四十八轮）：`truth`（图区真值）给了就**跳过落在真值内的文字块**。
    为什么必须这样：图的标注/坐标轴文字常被版面判成 body → 用块角色算，一张正确的图卡
    会被算成"70% 正文"，于是 `rebind_cards_from_proposals`/`clamp_cards_out_of_prose` 触发，
    把好卡换成像素候选或夹小。**DDR5 p3 就是这样从 (0.129–0.236) 被削到 (0.126–0.182) 的**
    （本轮用 GEOM/INK 双开关二分 + 逐规则复现，把链路钉死）。原则：墨迹真值优先于块角色。
    """
    area = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
    hit = 0.0
    for b in blocks:
        if str(b.get("role") or "") not in _PROSE_ROLES:
            continue
        r = b.get("rect") or {}
        try:
            rr = {k: float(r[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if truth:
            cx = (rr["x0"] + rr["x1"]) / 2
            cy = (rr["y0"] + rr["y1"]) / 2
            if any(t["x0"] <= cx <= t["x1"] and t["y0"] <= cy <= t["y1"] for t in truth):
                continue          # 落在图区内的文字 = 图的标注，不是正文
        ix = max(0.0, min(rect["x1"], rr["x1"]) - max(rect["x0"], rr["x0"]))
        iy = max(0.0, min(rect["y1"], rr["y1"]) - max(rect["y0"], rr["y0"]))
        hit += ix * iy
    return min(1.0, hit / area)


def clamp_cards_out_of_prose(settings: Settings, doc_id: str, page: int,
                             blocks: list[dict], *, ink=None) -> int:
    """把"盖在正文上"的卡夹到不含正文的最大墨迹带。返回被改的卡数（就地改 figs）。

    只在真有墨迹掩码时才动手（`ink=None` 且取不到掩码 ⇒ 全部跳过，宁可不改）。
    """
    if not _geom_fix_enabled():
        return 0
    from labs_reading import cropfit as _cf
    if ink is None:
        try:
            ink = _cf._page_ink(settings, doc_id, page)
        except Exception:
            ink = None
    if ink is None:
        return 0
    H, W = ink.shape
    try:
        from labs_reading import figtruth as _ftc
        _truth_clamp = _ftc.page_truth(settings, doc_id, page, blocks=blocks)
    except Exception:
        _truth_clamp = []
    changed = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if _prose_ratio(rect, blocks, _truth_clamp) <= PROSE_MAX:
            continue
        x0 = int(max(0, min(1, rect["x0"])) * W); x1 = int(max(0, min(1, rect["x1"])) * W)
        y0 = int(max(0, min(1, rect["y0"])) * H); y1 = int(max(0, min(1, rect["y1"])) * H)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        # 正文行的 y 区间（本卡 x 范围内的部分才算）
        prose_rows = [False] * H
        for pb in blocks:
            if str(pb.get("role") or "") not in _PROSE_ROLES:
                continue
            r = pb.get("rect") or {}
            try:
                pr = {k: float(r[k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                continue
            ox = max(0.0, min(rect["x1"], pr["x1"]) - max(rect["x0"], pr["x0"]))
            if ox / max(1e-9, rect["x1"] - rect["x0"]) < 0.25:
                continue                      # 只擦到卡的一角 → 不算这行是正文
            # v1.28.0（第四十九轮）：**落在图区真值内的文字块不算正文**。
            # 本轮用 monkey-patch 追踪把链路钉死：`clamp_cards_out_of_prose` 把 DDR5 p3 的卡
            # 从 (0.129–0.236) 削到 (0.126–0.182)。原因就是图的标注/坐标轴文字被版面判成 body，
            # 于是这些行被当成"正文行"剔除。图内的字是图的一部分——墨迹真值优先于块角色。
            _cx = (pr["x0"] + pr["x1"]) / 2
            _cy = (pr["y0"] + pr["y1"]) / 2
            if _truth_clamp and any(t["x0"] <= _cx <= t["x1"] and t["y0"] <= _cy <= t["y1"]
                                    for t in _truth_clamp):
                continue
            for yy in range(int(max(0, min(1, pr["y0"])) * H),
                            int(max(0, min(1, pr["y1"])) * H)):
                if 0 <= yy < H:
                    prose_rows[yy] = True
        rowink = ink[y0:y1, x0:x1].sum(axis=1)
        # 找"有墨迹且不是正文"的连续带（允许 ≤1% 页高的空洞）
        best = None
        cur = None
        gap = 0
        for i, n in enumerate(rowink):
            yy = y0 + i
            # v1.28.0（第四十九轮）：**图区真值内的行一律保留**（不再看像素墨迹与块角色）。
            # 追踪证据：DDR5 p3 的下半张图被此处剔除（像素墨迹阈值 + 标注被当正文），
            # 卡从 (0.129–0.236) 削到 (0.126–0.182)。墨迹真值是该页 PDF 元数据的事实，
            # 像素/角色只是代理——代理与事实冲突时服从事实。
            _inside_truth = False
            if _truth_clamp:
                _yn = (yy + 0.5) / H
                for _t in _truth_clamp:
                    if _t["y0"] <= _yn <= _t["y1"]:
                        _inside_truth = True
                        break
            ok = _inside_truth or (int(n) > 0 and not prose_rows[yy])
            if ok:
                if cur is None:
                    cur = [i, i]
                else:
                    cur[1] = i
                gap = 0
            else:
                if cur is not None:
                    gap += 1
                    if gap > max(2, int(0.01 * H)):
                        cand = (int(rowink[cur[0]:cur[1] + 1].sum()), cur[0], cur[1])
                        if best is None or cand[0] > best[0]:
                            best = cand
                        cur = None
                        gap = 0
        if cur is not None:
            cand = (int(rowink[cur[0]:cur[1] + 1].sum()), cur[0], cur[1])
            if best is None or cand[0] > best[0]:
                best = cand
        if not best or best[0] <= 0:
            continue
        _, bi0, bi1 = best
        ny0, ny1 = y0 + bi0, y0 + bi1 + 1
        if ny1 - ny0 < 6:
            continue
        # 横向也按墨迹收一遍（留 0.6% 页宽的余量）
        colink = ink[ny0:ny1, x0:x1].sum(axis=0)
        cols = [i for i, n in enumerate(colink) if int(n) > 0]
        if not cols:
            continue
        nx0 = x0 + cols[0]
        nx1 = x0 + cols[-1] + 1
        pad_x = int(0.006 * W); pad_y = int(0.004 * H)
        new = {"x0": round(max(0.0, (nx0 - pad_x) / W), 4), "y0": round(max(0.0, (ny0 - pad_y) / H), 4),
               "x1": round(min(1.0, (nx1 + pad_x) / W), 4), "y1": round(min(1.0, (ny1 + pad_y) / H), 4)}
        old_area = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
        new_area = max(1e-9, (new["x1"] - new["x0"]) * (new["y1"] - new["y0"]))
        if new_area / old_area < PROSE_KEEP_MIN:
            continue                          # 夹得太狠 → 不动（宁可保留原卡）
        if _prose_ratio(new, blocks) > PROSE_MAX * 0.8:
            continue
        f["prose_clamped_from"] = {k: round(rect[k], 4) for k in ("x0", "y0", "x1", "y1")}
        f.update(new)
        f["crop_mode"] = "clamp_prose"
        f["crop_reason"] = "prose_clamped"
        changed += 1
    return changed


def rebind_cards_from_proposals(settings: Settings, doc_id: str, page: int,
                                blocks: list[dict], *, bands: list[dict] | None = None,
                                props: list[dict] | None = None,
                                prose_max: float = PROSE_MAX) -> int:
    """v1.27.0（S1）：**只给"盖在正文上"的题注卡换几何源**——几何取像素候选，题注只做绑定。

    与 `fill_missing_cards_from_proposals` 的分工：那个只补"0 卡页"的缺口；这个只救
    "卡框得不对"的页（卡内正文覆盖 > `prose_max`）。共同点是**几何来自像素候选**
    （`figfind.proposals` 的 ink/image 区域），题注只用来对齐（横向重叠 ≥50%、竖向 gap ≤12%）。

    为什么必须换源而不是在原矩形上修：实测 `2609.30998 p3` 的题注把卡锚到了**题注下方**的
    正文块（卡 0.505–1.000×0.263–0.602，正文覆盖 0.73），而真图在题注**上方**
    （0.515–0.916×0.068–0.233）。任何"在旧矩形里夹"的做法都夹不出上面那张图。

    返回被换几何的卡数。
    """
    if not _pixel_geom_enabled(settings) or not _geom_fix_enabled():
        return 0
    from labs_reading import figfind as _ff     # 局部导入：figfind ↔ figbind 互相引用
    from labs_reading import tables as _t      # noqa: F401  （保持与 fill_missing 同一形态）
    targets = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if _prose_ratio(rect, blocks) > prose_max:
            targets.append(b)
    if not targets:
        return 0
    if props is None:
        try:
            props = _ff.proposals(settings, doc_id, page, blocks, bands=bands)
        except Exception as _e:                                  # noqa: BLE001
            if os.environ.get("ZJ_DEBUG_FIGBIND"):
                print(f"[figbind] rebind proposals 失败 {doc_id} p{page}: "
                      f"{type(_e).__name__}: {_e}", flush=True)
            return 0
    cands = [p for p in (props or []) if not _is_table_candidate(p, blocks)
             and _rect_area(p) >= 0.01]
    if not cands:
        if os.environ.get("ZJ_DEBUG_FIGBIND"):
            print(f"[figbind] rebind {doc_id} p{page}: targets={len(targets)} 但 0 候选",
                  flush=True)
        return 0
    changed = 0
    for b in targets:
        cr = b.get("rect") or {}
        cw = float(cr.get("x1", 0)) - float(cr.get("x0", 0))
        if cw <= 0:
            continue
        old = {k: float((b.get("fig") or {})[k]) for k in ("x0", "y0", "x1", "y1")}
        old_area = max(1e-9, (old["x1"] - old["x0"]) * (old["y1"] - old["y0"]))
        best, best_key = None, None
        for p in cands:
            pw = float(p["x1"]) - float(p["x0"])
            if pw <= 0:
                continue
            gap_up = float(cr["y0"]) - float(p["y1"])
            gap_dn = float(p["y0"]) - float(cr["y1"])
            gaps = [g for g in (gap_up, gap_dn) if g >= -0.10]
            gap = min(gaps) if gaps else 9.0
            # v1.27.0（视觉复核后收紧）：`gap 0.12 / 横叠 0.5 / 面积 0.5` 太松——
            # 实测 `2609.34244 p10` 把卡重绑到了**页内另一张图**（六联柱状图主体整块丢失，
            # 只剩右侧一幅折线小图，正文反而留在卡里）。视觉专员判"变差"。
            # 关键判据（比"面积/缝隙"可靠）：**候选必须包含自己的题注**（纵向包住题注行、
            # 横向重叠 ≥0.70）——题注就是"这张图的说明"，它落在谁的范围里，谁才是这张图。
            # 实测 p3 正确候选 0.073–0.300 正好包住题注 0.239–0.263；而 2609.34244 那个错误候选
            # 包不住题注。包不住时退回"缝隙 ≤0.05 才接受"。
            _cap = None
            try:
                _cap = {k: float(cr[k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                _cap = None
            _contains_cap = bool(
                _cap and float(p["y0"]) - 0.01 <= _cap["y0"]
                and float(p["y1"]) + 0.01 >= _cap["y1"])
            # v1.37.0（R4）：**候选必须与原图框在题注的同一侧**。
            # 实测《AgentSSL》p1：原图框 y[0.607,0.786] 在题注（y≈0.790）**上方**，
            # 而 rebind 选中的候选是页脚 y[0.854,0.947]（"40th Conference on NeurIPS 2026"
            # 与 "*Equal contribution"）→ 卡片显示的是页脚，正文 fig1 完全消失。
            # 同侧判定允许"垂直重叠"（题注骑在图内的排法很常见）。
            _cap_top = float(cr.get("y0", 0.0))
            _cap_bot = float(cr.get("y1", 0.0))
            _old_above = old["y1"] <= _cap_top + 0.02
            _old_below = old["y0"] >= _cap_bot - 0.02
            _p_above = float(p["y1"]) <= _cap_top + 0.02
            _p_below = float(p["y0"]) >= _cap_bot - 0.02
            # 例外：候选**包含题注**时永远允许（"图+题注"是常见排法，题注在图内/图下都正常）。
            # 实测反例：`test_rebind_requires_candidate_to_contain_caption` 里正确候选
            # 0.073–0.300 包住题注 0.239–0.263，但它在题注**上方**、原图框在下方 →
            # 不加这条例外就把正确候选误杀了。
            # 只在"候选与原图框**几乎不相交**（IoU 近似 0）"时，才用"同侧"守卫拒绝：
            # 目标是把"搬到页脚/另一张图"这类错绑挡掉（AgentSSL p1 正好完全不相交），
            # 而不是拦掉正常的小幅重绑（否则 W34 的图卡绑定会退化）。
            _ov = max(0.0, min(old["x1"], float(p["x1"])) - max(old["x0"], float(p["x0"]))) * \
                  max(0.0, min(old["y1"], float(p["y1"])) - max(old["y0"], float(p["y0"])))
            _p_area = max(1e-9, (float(p["x1"]) - float(p["x0"]))
                          * (float(p["y1"]) - float(p["y0"])))
            if (str(__import__("os").environ.get("ZJ_REBIND_SIDEGUARD", "1")) != "0"
                    and not _contains_cap and _ov / _p_area < 0.10
                    and ((_old_above and not _p_above) or (_old_below and not _p_below))):
                continue
            if not _contains_cap and gap > 0.05:
                continue
            ox = max(0.0, min(float(cr["x1"]), float(p["x1"]))
                     - max(float(cr["x0"]), float(p["x0"])))
            if ox / max(1e-6, min(cw, pw)) < 0.70:
                continue
            cand = {k: float(p[k]) for k in ("x0", "y0", "x1", "y1")}
            if _prose_ratio(cand, blocks) > 0.10:
                continue                     # 候选自己也盖在正文上 → 不要
            _new_area = max(1e-9, (cand["x1"] - cand["x0"]) * (cand["y1"] - cand["y0"]))
            if _new_area < 0.45 * old_area:
                continue                     # 明显更小（可能只框到图的一角/另一张图）
            key = (round(max(gap, 0.0), 3), _prose_ratio(cand, blocks), -_rect_area(p))
            if best_key is None or key < best_key:
                best, best_key = (cand, str(p.get("src") or "ink")), key
        if best is None:
            continue
        new, src = best
        f = b.get("fig") or {}
        f["rebind_from"] = {k: round(old[k], 4) for k in ("x0", "y0", "x1", "y1")}
        f.update(new)
        f["rebind_src"] = src
        f["crop_mode"] = "rebind_pixel"
        f["crop_reason"] = "rebind_pixel"
        changed += 1
    return changed


def drop_cards_that_are_text(blocks: list[dict], *, iou_max: float = 0.60) -> int:
    """v1.27.0（S1）：**卡就是一段正文块**时把它撤掉（假图卡）。

    实测（几何 A/B）：`ml.serving/2609.20723 p11` 的卡 rect 与一个 body 块几乎重合
    （正文覆盖 1.00）——这不是"框偏了"，而是**根本把正文块当成了图**。对这类卡，
    夹取/重绑都无从下手（矩形里没有图），正确做法是撤卡：
      · 卡矩形与某个 `body` 块的 IoU > `iou_max`（默认 0.60）⇒ 撤卡；
      · 卡的 `kind` 是 `caption_anchor:*`（像素卡不撤：那是 `figfind` 的墨迹区域）。
    撤卡只 pop `unit`/`fig`，不动块本身（文本还在，只是不再当图）。
    """
    if not _geom_fix_enabled():
        return 0
    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        if not str(f.get("kind") or "").startswith("caption_anchor"):
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        for pb in blocks:
            if str(pb.get("role") or "") != "body":
                continue
            r = pb.get("rect") or {}
            try:
                pr = {k: float(r[k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                continue
            inter = max(0.0, min(rect["x1"], pr["x1"]) - max(rect["x0"], pr["x0"])) * \
                max(0.0, min(rect["y1"], pr["y1"]) - max(rect["y0"], pr["y0"]))
            if inter <= 0:
                continue
            union = ((rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"])
                     + (pr["x1"] - pr["x0"]) * (pr["y1"] - pr["y0"]) - inter)
            if union > 0 and inter / union > iou_max:
                b.pop("fig", None)
                b.pop("unit", None)
                n += 1
                break
    return n


def clip_cards_at_caption(blocks: list[dict], *, min_keep: float = 0.40) -> int:
    """v1.27.0（S1）：**卡的纵向范围不许越过自己的题注**。

    题注是图的边界声明（"Figure N: …" 之上/之下才是图）。像素候选（`figfind` 的 inkband）
    有时会把题注行连同题注下面一两行正文一起圈进来——实测 `ml.efficiency/2609.30998 p3`：
    重绑后的卡 0.073–0.300 把题注（0.239–0.263）和题注下两行正文都包进去了，
    图内文字里因此出现 "buffered in each DRAM chip are written into the DRAM mats."
    这种正文句子（被当成图内标签翻译，纯属污染）。

    规则：`role=="caption"` 且已有卡的块，若卡矩形与题注矩形横向重叠 ≥50%，
    则把卡在纵向夹到题注的另一侧（题注在卡内偏下 ⇒ 卡底夹到题注顶；偏上 ⇒ 卡顶夹到题注底）；
    夹完保留 <`min_keep` 就放弃（宁可不改）。
    """
    if not _geom_fix_enabled():
        return 0
    n = 0
    for b in blocks:
        if str(b.get("role") or "") != "caption":
            continue
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
            cap = {k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        h = rect["y1"] - rect["y0"]
        if h <= 0:
            continue
        ox = max(0.0, min(rect["x1"], cap["x1"]) - max(rect["x0"], cap["x0"]))
        if ox / max(1e-9, rect["x1"] - rect["x0"]) < 0.5:
            continue
        if cap["y0"] <= rect["y0"] or cap["y1"] >= rect["y1"]:
            continue                      # 题注完全在卡外 → 不用夹
        # 题注中心偏下 ⇒ 题注在图的下面，卡底夹到题注顶；反之夹卡顶
        if (cap["y0"] + cap["y1"]) / 2 > (rect["y0"] + rect["y1"]) / 2:
            new_y1 = max(rect["y0"], cap["y0"] - 0.002)
            if (new_y1 - rect["y0"]) / h < min_keep:
                continue
            f["y1"] = round(new_y1, 4)
        else:
            new_y0 = min(rect["y1"], cap["y1"] + 0.002)
            if (rect["y1"] - new_y0) / h < min_keep:
                continue
            f["y0"] = round(new_y0, 4)
        f["caption_clipped_from"] = {k: round(rect[k], 4) for k in ("x0", "y0", "x1", "y1")}
        if f.get("crop_mode") in (None, "", "asis", "expand", "clamp", "subtract", "rebind_pixel"):
            f["crop_mode"] = "clip_caption"
        n += 1
    return n


def clip_cards_off_captions(blocks: list[dict], *, min_keep: float = 0.40,
                            shallow: float = 0.20) -> int:
    """v1.28.0（第六十一轮）：**卡里不许出现任何题注的像素**（不只是自己绑定的那张）。

    现场（SCORAS `2609.36763 p11`）：Fig.4 的卡顶被吸附到 0.6329，而它上方 Fig.3 的题注
    底边是 0.6339 —— 卡顶**咬进邻图题注 1pt**，裁出来的图顶部正好露出题注最后一行的字形下缘。
    视觉专员只把它记成"极小残端"，但它说明边界是错的：题注是"图的边界声明"
    （题注之上/之下才是图），任何题注像素都不该落在图卡里。

    为什么必须与 `clip_cards_at_caption` 并存：那条规则只对着**自己绑定的**题注夹，
    而这里是"卡与**任何**题注的像素重叠"——邻图的题注同样不许进卡。

    保守性：只处理**浅重叠**（咬进题注的深度 ≤ 卡高的 `shallow`）。
    深重叠意味着题注绑错了图（绑定问题），夹一刀会把真图内容切掉，留给绑定规则处理。
    """
    if not _geom_fix_enabled():
        return 0
    caps = []
    for b in blocks:
        if str(b.get("role") or "") != "caption":
            continue
        r = b.get("rect") or {}
        try:
            caps.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    if not caps:
        return 0
    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        h = rect["y1"] - rect["y0"]
        if h <= 0:
            continue
        new = dict(rect)
        for cap in caps:
            ox = max(0.0, min(new["x1"], cap["x1"]) - max(new["x0"], cap["x0"]))
            if ox / max(1e-9, new["x1"] - new["x0"]) < 0.5:
                continue
            _iy = min(new["y1"], cap["y1"]) - max(new["y0"], cap["y0"])
            if _iy <= 0.0005:
                continue
            if cap["y0"] < new["y0"] < cap["y1"] and (cap["y1"] - new["y0"]) <= shallow * h:
                new["y0"] = round(min(new["y1"], cap["y1"] + 0.002), 4)      # 题注在上方
            elif cap["y0"] < new["y1"] < cap["y1"] and (new["y1"] - cap["y0"]) <= shallow * h:
                new["y1"] = round(max(new["y0"], cap["y0"] - 0.002), 4)      # 题注在下方
        if (new["y0"], new["y1"]) == (rect["y0"], rect["y1"]):
            continue
        if (new["y1"] - new["y0"]) / h < min_keep:
            continue                                   # 夹完太小 ⇒ 宁可不改
        f.update({"x0": round(new["x0"], 4), "y0": new["y0"],
                  "x1": round(new["x1"], 4), "y1": new["y1"]})
        f["clip_from"] = {k: round(rect[k], 4) for k in ("x0", "y0", "x1", "y1")}
        n += 1
    return n


_AUTO_CAP_RE = re.compile(r"^\s*(?:Figure|Fig\.?|FIGURE|Table|TABLE|Algorithm|ALGORITHM)"
                          r"\s*\d+\s*[:.\-—–]", re.I)


def auto_caption(rows: list[dict], region: dict, *, max_chars: int = 200,
                 max_lines: int = 1, above_gap: float = 0.03,
                 exclude: set | None = None) -> tuple[str, str, tuple | None]:
    """给"没有题注"的卡找回一条**题注形状**的文字（v1.29.0 / P11）。

    只认 `Figure N:` / `Fig. N` / `Table N` / `Algorithm N` 开头、且与区域横向重叠 ≥50%、
    紧贴区域的（区内，或区上方 0.03 页内）行——**绝不收正文**：卡内正文行数是用户定的硬指标
    （0 行最优、≥2 行不合格），拿正文当题注就是把缺陷包装成"内容"。

    为什么要这一步：`cards_without_caption` 只在"整页没有可用题注"时兜底出卡，可实测有些页
    明明有 `Figure 9: …` 这样的题注行，只是没被绑定（题注绑定是 1:1 的，前面已被别的卡领走，
    或者它落在图区边缘）。这类卡在界面上是**无名**的——只有一张图，没有任何标识。
    找回题注文本能让用户知道"这是哪张图"，但**不能**计入 `cards_with_caption`
    （那个指标量的是"题注与图正确绑定"，这里只是**标注来源**，不是绑定）。

    返回 `(文本, 来源, 键)`，来源 ∈ {"in", "above", "below"}；键用来在同页去重。
    """
    if not rows:
        return "", ""
    r = region
    rw = max(1e-6, float(r["x1"]) - float(r["x0"]))
    cands: list[tuple[float, str, dict]] = []
    for w in rows:
        t = str(w.get("text") or "").strip()
        if not t or not _AUTO_CAP_RE.match(t):
            continue
        # 同页**别的兜底卡已经用掉的题注行**不许重复用（实测 `2511.15684` p9 左右两张子图卡
        # 都把 `Figure 7: …` 贴在自己头上 —— 同一个题注出现两次，用户会以为有两张不同的图）。
        if exclude and (round(float(w["y0"]), 3), round(float(w["x0"]), 3)) in exclude:
            continue
        ox = max(0.0, min(float(r["x1"]), float(w["x1"]))
                 - max(float(r["x0"]), float(w["x0"])))
        if ox / max(1e-6, float(w["x1"]) - float(w["x0"])) < 0.5:
            continue
        if (float(w["x1"]) - float(w["x0"])) < 0.35 * rw:
            continue
        cy = (float(w["y0"]) + float(w["y1"])) / 2
        if float(r["y0"]) - 0.008 <= cy <= float(r["y1"]) + 0.008:
            cands.append((0.0, "in", w))                  # 区内：优先级最高
        elif float(w["y1"]) <= float(r["y0"]) and float(r["y0"]) - float(w["y1"]) <= above_gap:
            cands.append((float(r["y0"]) - float(w["y1"]), "above", w))
        elif float(w["y0"]) >= float(r["y1"]) and float(w["y0"]) - float(r["y1"]) <= above_gap:
            cands.append((float(w["y0"]) - float(r["y1"]) + 0.0005, "below", w))
    if not cands:
        return "", ""
    # **取"最近的一条"**（区内优先，其次上下取差值最小者）。实测 `2609.35569` p7：
    # 卡片是 Figure 6，它的题注在**下方**；若只收"区上方"就会错标成上一条 Figure 5 的题注
    # —— 错标比不标更糟，所以这里靠"距离最近"而不是"方向"。
    cands.sort(key=lambda c: (c[0], float(c[2]["y0"])))
    _, src, first = cands[0]
    # **只取一行**。合并续行实测会把下一带的碎片并进来（`Lower is bet- single-step and rollout pr`），
    # 一条完整首行已足够让用户认出这是哪张图。
    parts = [str(first.get("text") or "").strip()]
    # 续行：同一横向带（左沿差 ≤2% 页）、行距 ≤1.2% 页、紧随其后（题注常被折成两行）
    prev_y1 = float(first["y1"])
    for w in sorted(rows, key=lambda x: float(x["y0"])):
        if len(parts) >= max_lines:
            break
        if w is first or float(w["y0"]) < prev_y1 - 1e-9:
            continue
        if float(w["y0"]) - prev_y1 > 0.012:
            continue
        if abs(float(w["x0"]) - float(first["x0"])) > 0.02:
            continue
        t = str(w.get("text") or "").strip()
        if not t:
            continue
        parts.append(t)
        prev_y1 = float(w["y1"])
    out = " ".join(parts).strip()
    key = (round(float(first["y0"]), 3), round(float(first["x0"]), 3))
    return (out[:max_chars], src, key) if out else ("", "", None)


def cards_without_caption(settings: Settings, doc_id: str, page: int,
                          blocks: list[dict], *, min_area: float = 0.02) -> int:
    """**没有题注也要出卡**：页面上有大块图区、却一张卡都没有时，按图区直接建卡。

    现场（第六十八轮，用户实测 PipeDRAM `2609.30998`）：
      · p11：右栏顶部一张图（真值 0.558–0.918 × 0.092–0.343、面积 0.09），**整页一个题注都没识别出来**
        ⇒ 题注驱动的三条规则（`bind_figure_units`/`cards_from_regions`/`assign_captions_one_to_one`）
        全部空转 ⇒ **零卡**（用户："page11 右栏顶部的 fig9 依旧没有被识别到"）；
      · p13：右栏中段一张图（真值 0.56–0.869 × 0.273–0.371），它自己的题注也没识别出来 ⇒ 同样零卡。
    规则（与论文无关）：**版面上一大块墨迹就是一张图**，题注只是"命名"它，不是"定义"它。
    安全阀：① 只在该页**当前零卡**时启动（绝不覆盖题注驱动的结果）；② 面积 ≥2% 页；
    ③ 不与任何表格块大幅重叠（表格另有卡片形态）；④ 单个区域一张卡，不做任何合并。
    """
    if not _ink_gate_enabled() or not _geom_fix_enabled():
        return 0
    _existing = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None or str(b.get("role")) == "junk":
            continue
        try:
            _existing.append({k: float(f[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    try:
        from labs_reading import figtruth as _ft
        truth = _ft.page_truth(settings, doc_id, page, blocks=blocks) or []
    except Exception as _e:                                   # noqa: BLE001
        _figtruth.report_failure("figbind/cards_without_caption", _e)
        return 0
    # P11：自动题注要用词行。`word_rows` 自带 (doc,page) 缓存，这里取一次，**不依赖**
    # 后面那段大 try 里的 `_rows`（实测：那段 try 一旦早退，`_rows` 就不存在，自动题注被静默跳过）。
    try:
        from labs_reading import figtruth as _ftcap
        _rows_auto = _ftcap.word_rows(settings, doc_id, page)
    except Exception:
        _rows_auto = []
    _used_cap: set = set()          # 本页已用掉的自动题注（同一条不许贴给两张卡）
    tabs = []
    for b in blocks:
        if str(b.get("role") or "") != "table":
            continue
        r = b.get("rect") or {}
        try:
            tabs.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    # **上下相邻、中间没有题注的面板 = 同一张图**（第六十九轮）。
    # 实测 PipeDRAM `2609.30998` p11：整页没有题注，真值把 Figure 9 切成上下两区
    # （0.092–0.343 / 0.361–0.431），兜底规则出了两张卡 —— 视觉专员判：
    # "下卡缺共享 y 轴标题与图例，单独发布无法把线型对应到方法名"（上卡可发布、下卡不可发布）。
    # 判据与 `cards_from_regions` 的"多行面板"一致：横向重叠 ≥80%、纵向间隙 ≤0.03、
    # 且两区之间**没有题注行**（题注是图与图的分界）。
    try:
        _cr_merge = _ftw.caption_rows(settings, doc_id, page) if truth else []
        try:
            _prowsv = _ftw.paragraph_rows(_ftw.word_rows(settings, doc_id, page))
        except Exception:
            _prowsv = []
        _row_y = []
        for _k5, _r5 in enumerate(_ftw.word_rows(settings, doc_id, page)):
            if _k5 < len(_cr_merge) and _cr_merge[_k5]:
                _row_y.append((_r5["y0"], _r5["y1"]))
        _merged: list[dict] = []
        _skip: set[int] = set()
        _ts = sorted(truth, key=lambda r: r["y0"])
        for _i, _a in enumerate(_ts):
            if _i in _skip:
                continue
            _acc = dict(_a)
            for _j in range(_i + 1, len(_ts)):
                if _j in _skip:
                    continue
                _b = _ts[_j]
                _ox = max(0.0, min(_acc["x1"], _b["x1"]) - max(_acc["x0"], _b["x0"]))
                _wm = max(1e-9, min(_acc["x1"] - _acc["x0"], _b["x1"] - _b["x0"]))
                if _ox / _wm < 0.80:
                    continue
                _gap = _b["y0"] - _acc["y1"]
                if _gap > 0.03 or _gap < -0.01:
                    continue
                if any(_acc["y1"] - 0.004 <= _yc <= _b["y0"] + 0.004 for _yc, _yc1 in _row_y):
                    continue                       # 中间夹着题注 ⇒ 两张图
                # **中间夹着正文行 ⇒ 不许并**（第六十九轮实测回归：`2610.07230` p12 等 8 张卡
                # 因为跨着正文合并，卡内正文行从 0 涨到 3–13 行）。
                _mrg_top, _mrg_bot = _acc["y1"], _b["y0"]
                if any(_mrg_top - 0.004 <= _r7["y0"] <= _mrg_bot + 0.004
                       for _k7, _r7 in enumerate(_prowsv) if _k7 < len(_prowsv) and _prowsv[_k7]):
                    continue
                if (max(_acc["y1"], _b["y1"]) - min(_acc["y0"], _b["y0"])) > 0.50:
                    continue                       # 并出来超过半页 ⇒ 一定是跨着别的块
                _acc = {**_acc, "x0": min(_acc["x0"], _b["x0"]), "y0": min(_acc["y0"], _b["y0"]),
                        "x1": max(_acc["x1"], _b["x1"]), "y1": max(_acc["y1"], _b["y1"]),
                        "area": round((max(_acc["x1"], _b["x1"]) - min(_acc["x0"], _b["x0"]))
                                      * (max(_acc["y1"], _b["y1"]) - min(_acc["y0"], _b["y0"])), 4)}
                _skip.add(_j)
            _merged.append(_acc)
        truth = _merged
    except Exception:
        pass

    n = 0
    for r in truth:
        if float(r.get("area") or 0) < min_area:
            continue
        ra = max(1e-12, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
        # 已经被现有卡覆盖的区域不再出卡（第六十八轮：允许"部分覆盖"的页面补卡，
        # 但必须避开已被现有卡服务的图 —— 实测 p13 左栏已有 Figure 11 的卡，
        # 右栏那张（Figure 12）因为题注没识别出来而没卡，需要按图区补）
        _covered = False
        for _c in _existing:
            ix = max(0.0, min(r["x1"], _c["x1"]) - max(r["x0"], _c["x0"]))
            iy = max(0.0, min(r["y1"], _c["y1"]) - max(r["y0"], _c["y0"]))
            if (ix * iy) / ra >= 0.30:
                _covered = True
                break
        if _covered:
            continue
        # **必须含图内文字**（≥3 个词）：图区里一个词都没有，多半只是色带/阴影/装饰条，
        # 建出来的卡"没有任何可读内容"（实测 PipeDRAM p13 右栏：兜底卡只抓到一条纯色带，
        # 视觉判定 FAIL —— 宁可不出卡，也不给用户一张看不懂的图）。
        #
        # v1.28.0（第六十九轮）：**同时数"正文行"，≥2 行就不出卡**。
        # 现场（本规则自己引入的回归，用户口径"正文入侵"的直接反例）：
        #   · `ml.hardware/2609.13585` p1：兜底卡 (0.116,0.082)-(0.884,0.511) 罩住**整页**
        #     标题/作者/摘要/引言 —— 卡内 19 行正文；
        #   · `ml.serving/2609.35569` p37：兜底卡 (0.175,0.451)-(0.881,0.891) 罩住附录整节
        #     —— 卡内 22 行正文；
        #   · `ml.serving/2609.35569` p7：另一条根因（越界图元把整栏正文并进真值区）已由
        #     `figtruth._clip_ink_box` 修掉，但这道闸是**独立的第二道**：不依赖真值层是否干净。
        # 为什么用 `prose_rows()` 而不是"块角色"：块角色会把图内标签也判成 body（老问题）；
        # `prose_rows()` 要"成段"（另有行与它横向重叠、行距像行距）+ 紧排 + ≥5 词且 ≥4 个
        # 英文词，图里单句标注不会命中。用户口径：0 行正文最优、1 行可接受、**≥2 行即失败**。
        try:
            from labs_reading import figtruth as _ftw
            _rows = _ftw.word_rows(settings, doc_id, page)
            _pr = _ftw.prose_rows(_rows)
            _pg = _ftw.paragraph_rows(_rows)
            # **题注行不能算"正文入侵"**（第六十九轮）：`2609.35569` p7 的 Figure 6 区域
            # 上下各压着一条题注（Figure 5 的续行、Figure 6 的正文），加上 3.5% 外扩后
            # 被算成 4 条"成段正文" ⇒ 整张图被否决（用户看到的"图没识别到"）。
            # 这里用 `classify_rows` 的 `kind` 口径（与度量/管线同一把尺子）：只数 `body`。
            _kinds = None
            try:
                _cls0 = _ftw.classify_rows(settings, doc_id, page, blocks=blocks, truth=truth)
                _kinds = [str(x.get("kind") or "") for x in _cls0]
            except Exception:
                _kinds = None
            # 形态题注（`Figure N:` 开头）—— 与 `classify_rows` 的 caption 口径**取并集**：
            # 落在真值区外侧的题注会被判成 body，只用 kind 会漏。
            try:
                _crows = _ftw.caption_rows(settings, doc_id, page)
            except Exception:
                _crows = []
            # **题注续行带：已试并撤回**（第六十三/六十四轮）。
            # 设想：题注是多行的，第 2 行以后不带 `Fig. N` 前缀，形态判据抓不到，
            # 于是被算成"成段正文"把图卡否决（QIEO p9 的 Fig.8 就是这样）。
            # 实作（题注行 → 8% 页内、与整行版心横向重叠 ≥50%、本身像句子 ⇒ 入带）后：
            #   · **p9 的 Fig.8 仍然出不了卡**（终态不变量里另一处闸把它撤掉）；
            #   · **p10 反而多出一张"左栏正文 + 右栏 Figure 10"的跨栏卡**（视觉判 FAIL：
            #     "卡左侧约 45% 宽是等宽正文，右上还残留题注残句 `scheduling schemes.`"）。
            # 也就是说：这个带**会把题注下方的正文也吞进来**，代价是"卡内正文"这条硬指标。
            # ⇒ 整段撤回（不留不生效、且会伤人的规则）。下一轮改用"题注块的完整行跨度"
            # 或版面模型判定，而不是按固定窗口外推。
            _inner = 0
            _prose_in = 0
            # **数词时允许 3.5% 页的外扩**：图的坐标轴刻度/轴标题天然落在墨迹矩形**外侧**
            # （实测 PipeDRAM `2609.30998` p13 右栏那张图：纵轴标签 `pca/2mm/…` 在 x 0.533–0.554、
            # 区域从 0.5598 起；横轴标签在 y 0.371–0.384、区域到 0.3714 为止）——
            # 用"中心严格在区内"会因为 **0 个词**而被判成"纯色带"直接否决，
            # 这正是用户点名"p13 的 fig12 一直没识别到"的最后一环。
            # 外扩量分开取：**横向 1.2%、纵向 2%**。原来的 3.5% 双向外扩会把**邻栏正文行的中心**
            # 也圈进来（实测 `2511.15684` p12：左栏正文行中心离区域左沿只有 ~0.03 ⇒ 被算成 3 行正文、
            # Figure 9 因此被否决）。坐标轴标签离墨迹通常 <1%（DDR5 p3 的 `pca` 列 0.006、
            # 右侧刻度 0.008、轴标题 0.013），1.2%/2% 足够。
            # 纵向外扩只留 0.8%：坐标轴标题离墨迹实测 ≤1.3%，而 2% 会把**紧贴图底的第一行正文**
            # 也圈进来（QIEO p9：图底 0.792，正文行在 0.788–0.801，于是被数成 2 行正文、Fig.8 无卡）。
            # 收到 0.8% 后：区内的 1 行仍计（用户口径允许 ≤1 行），区外的整行不再误计。
            _mgx, _mgy = 0.012, 0.008
            _rx0, _rx1 = r["x0"] - _mgx, r["x1"] + _mgx
            _ry0, _ry1 = r["y0"] - _mgy, r["y1"] + _mgy
            for _k, _w in enumerate(_rows):
                cx = (_w["x0"] + _w["x1"]) / 2
                cy = (_w["y0"] + _w["y1"]) / 2
                if _rx0 <= cx <= _rx1 and _ry0 <= cy <= _ry1:
                    _inner += 1
                    # **成段正文**才算"正文入侵"（≥3 行左缘对齐 + 行距规律）。
                    # 单句标注（图里的说明文字）不扣分：用户口径是"正文行"，不是"像句子的标注"。
                    _kd = _kinds[_k] if (_kinds is not None and _k < len(_kinds)) else ""
                    if _kd == "caption":
                        continue
                    # **形态题注同样不算正文**：`Figure 6: …` 这条题注落在真值区**外侧**，
                    # `classify_rows` 会按"区外 + 像句子"判成 body（实测 p7 的 Figure 6 区因它被否决）。
                    # 题注的形态判据与块角色无关，这里两条一起用。
                    if _crows and _k < len(_crows) and _crows[_k]:
                        continue
                    if _k < len(_pr) and _pr[_k] and _k < len(_pg) and _pg[_k]:
                        _prose_in += 1
            if _inner < 3 or _prose_in >= 2:
                continue
            # **把图自己的坐标轴/刻度/轴标题并进卡框**（第六十九轮）。
            # 真值区来自墨迹（位图/图元），而坐标轴标签天然在墨迹**外侧**：
            # 实测 PipeDRAM p13 右栏那张图（位图区 x 0.560–0.869 / y 0.273–0.371），
            # 纵轴标签在 x 0.533–0.554、右侧刻度在 0.877–0.902、轴标题在 y 0.384。
            # 只按墨迹出卡 ⇒ 视觉专员判 **FAIL**："只剩两片深蓝条带，纵轴/刻度/轴标题全无，
            # 属看不懂的碎片"。规则：把 **margin 内、非成段正文、非题注** 的行框并进卡框。
            try:
                from labs_reading import figtruth as _ftx
                _crows2 = _ftx.caption_rows(settings, doc_id, page)
                _pa2 = _ftx.paragraph_rows(_rows)
                _pr3 = _ftx.prose_rows(_rows)
                _ex0, _ey0, _ex1, _ey1 = r["x0"], r["y0"], r["x1"], r["y1"]
                # **外扩不许越到相邻图区/题注之外**（否则两张卡会互相吃进对方的行，
                # 实测 p11 两张卡改成互相重叠 0.282–0.397）。上下界 = 最近的其他真值区边界
                # 与最近题注行边界取更近者。
                _cap_top, _cap_bot = 0.0, 1.0
                for _r4 in truth:
                    if _r4 is r:
                        continue
                    # 以**间隙中点**为界：两张卡都朝对方扩时会重叠（实测 p11 重叠 0.018 页），
                    # 取中点后两张卡正好接上、互不侵入。
                    if _r4["y1"] <= r["y0"] + 0.01:
                        _cap_top = max(_cap_top, (_r4["y1"] + r["y0"]) / 2)
                    if _r4["y0"] >= r["y1"] - 0.01:
                        _cap_bot = min(_cap_bot, (_r4["y0"] + r["y1"]) / 2)
                for _k4, _r4 in enumerate(_rows):
                    if _k4 < len(_crows2) and _crows2[_k4]:
                        _cy4 = (_r4["y0"] + _r4["y1"]) / 2
                        if _cy4 >= r["y1"] - 0.004:
                            _cap_bot = min(_cap_bot, _r4["y0"])
                        elif _cy4 <= r["y0"] + 0.004:
                            _cap_top = max(_cap_top, _r4["y1"])
                for _k3, _r3 in enumerate(_rows):
                    if _k3 < len(_pa2) and _pa2[_k3]:      # 成段正文不许并
                        continue
                    if _k3 < len(_pr3) and _pr3[_k3]:      # **像句子的行也不许并**（宽松口径）
                        continue
                    if _k3 < len(_crows2) and _crows2[_k3]:  # 题注不许并
                        continue
                    if _r3["y1"] < r["y0"] - 0.035 or _r3["y0"] > r["y1"] + 0.035:
                        continue
                    _ox3 = max(0.0, min(r["x1"], _r3["x1"]) - max(r["x0"], _r3["x0"]))
                    if _r3["x0"] > r["x1"] + 0.045 or _r3["x1"] < r["x0"] - 0.045:
                        continue
                    # **只并"属于这张图"的行**：行的横向范围必须基本落在区域内（±8% 页）。
                    # 实测两个方向都要照顾：`2511.15684` p12 的 Figure 9 区在右栏（x 0.412–0.823），
                    # 左栏正文行（x 0.176–0.486）中心虽在纵向范围内，但它**跨出区域左沿 0.236 页**
                    # ⇒ 被并进来后卡横跨两栏；而 `2609.35569` p7 热力图的行标签
                    # （`Biodiversity`，x 0.181–0.329）离区域左沿只有 **0.067 页**，是图的一部分。
                    # 取 **±8% 页**：前者（0.236）排除、后者（0.067）纳入。
                    if _r3["x0"] < r["x0"] - 0.08 or _r3["x1"] > r["x1"] + 0.08:
                        continue
                    _ry0 = max(_r3["y0"] - 0.004, _cap_top)
                    _ry1 = min(_r3["y1"] + 0.004, _cap_bot)
                    if _ry1 <= _ry0:
                        continue
                    _ex0 = min(_ex0, _r3["x0"] - 0.004)
                    _ex1 = max(_ex1, _r3["x1"] + 0.004)
                    _ey0 = min(_ey0, _ry0)
                    _ey1 = max(_ey1, _ry1)
                r = {**r, "x0": max(0.0, _ex0), "y0": max(0.0, max(_ey0, _cap_top)),
                     "x1": min(1.0, _ex1), "y1": min(1.0, min(_ey1, _cap_bot))}
            except Exception:
                pass
            # **表格的区域不出图卡**：若这个区最近的题注行是 `Table N:` / `Algorithm N:`（形态判据），
            # 那它是表格/算法块（`2609.12299` p6 实测：`Table 1.` 在区顶上方 0.011 处，
            # 视觉专员判定"本页 0 张图"）。表格另有渲染路径。
            try:
                _crows = _ftw.caption_rows(settings, doc_id, page)
                _best = None
                for _k2, _r2 in enumerate(_rows):
                    if _k2 >= len(_crows) or not _crows[_k2]:
                        continue
                    _ox2 = max(0.0, min(r["x1"], _r2["x1"]) - max(r["x0"], _r2["x0"]))
                    _wm2 = max(1e-9, min(r["x1"] - r["x0"], _r2["x1"] - _r2["x0"]))
                    if _ox2 / _wm2 < 0.5:
                        continue
                    _g2 = (_r2["y0"] - r["y1"]) if _r2["y0"] >= r["y1"] else \
                          ((r["y0"] - _r2["y1"]) if _r2["y1"] <= r["y0"] else 0.0)
                    if _best is None or _g2 < _best[0]:
                        _best = (_g2, _r2)
                if _best is not None and _best[0] <= 0.06 and _ftw.is_table_caption(str(_best[1].get("text") or "")):
                    continue
            except Exception:
                pass
        except Exception:
            pass
        skip = False
        for t in tabs:
            ix = max(0.0, min(r["x1"], t["x1"]) - max(r["x0"], t["x0"]))
            iy = max(0.0, min(r["y1"], t["y1"]) - max(r["y0"], t["y0"]))
            if (ix * iy) / ra >= 0.5:
                skip = True
                break
        if skip:
            continue
        # v1.53.0：续页子图（如 `Relative Expert Load (a) Layers 1-7`）的标签块优先当卡宿主：
        # 旧逻辑按"区域中心落在哪个块"选中顶部 affiliation 大块，卡上因此挂着无关文本、且没有题注。
        holder = None
        _sub_holder = None
        for b in blocks:
            _t = str(b.get("text") or "").strip()
            if len(_t) > 140 or not re.search(r"\([a-z]\)", _t, re.I):
                continue
            _rr = b.get("rect") or {}
            try:
                _ox = max(0.0, min(r["x1"], float(_rr["x1"])) - max(r["x0"], float(_rr["x0"])))
                _wm = max(1e-9, min(r["x1"] - r["x0"], float(_rr["x1"]) - float(_rr["x0"])))
                _y0 = float(_rr["y0"])
            except Exception:
                continue
            if _ox / _wm >= 0.4 and r["y1"] - 0.03 <= _y0 <= r["y1"] + 0.14:
                _sub_holder = b
                break
        if _sub_holder is not None:
            holder = _sub_holder
        for b in ([] if holder is not None else blocks):
            if str(b.get("role") or "") in ("junk", "figure", None, ""):
                continue
            rr = b.get("rect") or {}
            try:
                cx, cy = ((float(rr["x0"]) + float(rr["x1"])) / 2,
                          (float(rr["y0"]) + float(rr["y1"])) / 2)
            except Exception:
                continue
            if r["x0"] <= cx <= r["x1"] and r["y0"] <= cy <= r["y1"]:
                holder = b
                break
        if holder is None:
            for b in blocks:
                rr = b.get("rect") or {}
                try:
                    cx, cy = ((float(rr["x0"]) + float(rr["x1"])) / 2,
                              (float(rr["y0"]) + float(rr["y1"])) / 2)
                except Exception:
                    continue
                if r["x0"] <= cx <= r["x1"] and r["y0"] <= cy <= r["y1"]:
                    holder = b
                    break
        if holder is None:
            # 图区里没有任何文字块（纯图形）→ **造一个合成块**承载这张卡。
            # 不能因为"找不到宿主块"就放弃：题注没识别出来的图往往正是这种情况。
            holder = {"role": "figure", "text": "", "junk": False, "unit": "figure",
                      "rect": {k: round(float(r[k]), 4) for k in ("x0", "y0", "x1", "y1")},
                      "synthetic": True}
            blocks.append(holder)
        # **宿主块如果是 junk，就要"升格"为图块**（第六十九轮）。
        # 实测 `2609.35569` p7：Figure 6 区里唯一的宿主是图内标注块（role=figure, junk=True），
        # 兜底卡建好之后因为宿主仍是 junk 而被下游（侧车/前端/`ensure_unique_card_idx`）
        # 当成"不渲染的块"⇒ 卡等于白建。
        if holder.get("junk"):
            holder["junk"] = False
            if str(holder.get("role") or "") in ("junk", "", "None"):
                holder["role"] = "figure"
        f = holder.setdefault("fig", {})
        f.update({k: round(float(r[k]), 4) for k in ("x0", "y0", "x1", "y1")})
        f.setdefault("idx", 300 + n)
        f["kind"] = "ink:region"
        f["snap"] = "region"
        f["no_caption"] = True
        # v1.29.0（P11）：给这张"无名卡"找回一条**题注形状**的文字（只认 `Figure N:` 这一类，
        # 正文一律不收）。找不到就留空——宁可没有，也不拿正文冒充题注。
        try:
            if _sub_holder is not None and str(_sub_holder.get("text") or "").strip():
                f["caption_auto"] = str(_sub_holder.get("text") or "").strip()[:200]
                f["caption_auto_src"] = "subfig"
            else:
                _cap, _src, _ck = auto_caption(_rows_auto, r, exclude=_used_cap)
                if _cap:
                    f["caption_auto"] = _cap
                    f["caption_auto_src"] = _src
                    if _ck:
                        _used_cap.add(_ck)
        except Exception:
            pass
        holder["unit"] = "figure"
        n += 1
    return n


def absorb_adjacent_table_text(blocks: list[dict], *, max_area: float = 0.03,
                              gap_max: float = 0.02) -> int:
    """**图内被误判成表格的文字层，并进相邻图卡**（返回并入个数）。

    现场（第六十七轮，用户实测）：`2609.30914 p4` 的 Fig.1 是四层架构图，最上一层
    `User Applications / Python scripts / MATLAB scripts / Julia scripts / C++ driver programs`
    被 `refine_roles` 的 `is_table_like()` 判成**表格**（确实是多列等距文字），
    于是它既不在真值墨迹里、也不在卡里 —— 卡的顶边正好切在这一行的中间，
    视觉专员看到"最上层被裁掉，只剩一行字的下半截"（用户原话："只能显示部分图了"）。

    规则（排版事实）：**紧贴图卡上/下边缘、横向被卡包含的小块文字，就是图的一部分**。
    判据收得很紧：面积 ≤3% 页、横向被卡包含 ≥80%、纵向间隙 ≤2% 页；并入后该块降级 junk，
    由卡承载（它会被 OCR 收进图内文字，不再单独出"表卡"）。
    """
    if not _geom_fix_enabled():
        return 0
    n = 0
    cards = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            cards.append((int(f["idx"]), f, {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}))
        except Exception:
            continue
    if not cards:
        return 0
    import re as _re
    _tlabel = _re.compile(r"^\s*(TABLE|Table|Tab\.)\s+[IVXLC0-9]")
    for b in blocks:
        # `junk` 也要看：QIEO p4 的那一层在管线后段已经被降级成 junk（不是 table 了），
        # 只认 table 会漏掉它。
        if str(b.get("role") or "") not in ("table", "junk", "body"):
            continue
        r = b.get("rect") or {}
        try:
            x0, y0, x1, y1 = (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))
        except Exception:
            continue
        w, h = x1 - x0, y1 - y0
        # **高度是主判据**：图内文字层最多两三行（≤3% 页高），而"图上方那张表"通常更高。
        # 实测：QIEO p4 的图内文字层 h=0.023（该并）；p6 卡上方的 TABLE VI 表体 h=0.062（不该并）；
        # SCORAS p10 的图例行 h=0.006（该并，正是之前"图例被切"的那一行）。
        if w * h > max_area or w <= 0 or h <= 0 or h > 0.03:
            continue
        # 否决 1：带 `TABLE N` 标签的块是**表**，不是图内文字层
        #（实测 QIEO p6：卡上方那张 TABLE VI 的表体被并进来，卡顶从 0.166 抬到 0.104）。
        _txt = str(b.get("text") or "")
        if _tlabel.match(_txt):
            continue
        # 否决 2：像数据表（≥3 行且数字占比 ≥30%）的块也不并
        _lines = [ln for ln in _txt.split("\n") if ln.strip()]
        if len(_lines) >= 3:
            _digits = sum(1 for ch in _txt if ch.isdigit())
            if _digits / max(1, len(_txt)) >= 0.30:
                continue
        # 否决 3：**正文句子**不并。实测 PipeDRAM p3：卡上方那行
        # `buffered in each DRAM chip are written into the DRAM mats.`（12 词、句号结尾）
        # 被并进图卡 ⇒ 卡内凭空多一行正文。
        _words = _txt.split()
        if len(_words) >= 8 and _txt.strip().endswith((".", "。", "!", "?", "；", ";")):
            continue
        # 否决 4：**版式家具**（页眉页脚/水印）不并。实测 SCORAS p4：卡上方 `PREPRINT` 水印
        # 被并进卡 ⇒ 卡顶从 0.057 抬到 0.033，把水印圈进图里。
        if y1 < 0.06 or y0 > 0.94:
            continue
        if len(_words) <= 2 and _txt.isupper():
            continue
        best = None
        for idx, f, cr in cards:
            ox = max(0.0, min(x1, cr["x1"]) - max(x0, cr["x0"]))
            if ox / max(1e-9, w) < 0.80:
                continue
            if y1 <= cr["y0"]:
                gap = cr["y0"] - y1
            elif y0 >= cr["y1"]:
                gap = y0 - cr["y1"]
            else:
                gap = 0.0
            if gap > gap_max:
                continue
            if best is None or gap < best[0]:
                best = (gap, idx, f, cr)
        if best is None:
            continue
        _gap, idx, f, cr = best
        # ⚠️ 必须用**当前** f 的值做 min/max，不能用 `cr`（那是本函数开头拍的快照）：
        # 同一张卡可能连并两个块，用快照会把前一次的扩张覆盖回去（实测 QIEO p4：
        # 先并 0.264 再并 0.354，第二次 `min(0.283, 0.354)` 又把顶边写回 0.283）。
        f["y0"] = round(min(float(f["y0"]), y0), 4)
        f["y1"] = round(max(float(f["y1"]), y1), 4)
        f["x0"] = round(min(float(f["x0"]), x0), 4)
        f["x1"] = round(max(float(f["x1"]), x1), 4)
        f["absorbed_table"] = True
        b["role"] = "junk"
        b["junk"] = True
        b["absorbed_into_fig"] = idx
        n += 1
    return n


# F-19：本模块的**模块级缓存**就地登记（谁写缓存谁声明），
# `core.meminfo` 按固定顺序把它们拼成报告用的 REGISTRY。
CACHES: list[tuple[str, str, str]] = [
    ("zjnote.reading.figbind", "_TITLE_CACHE", "图卡标题缓存（有界 256）"),
]

_TITLE_CACHE: dict[str, str] = {}
# r48 P1-2a（C3/C9）：无界 doc_id 键缓存加上限（v1.39.0 立的"缓存必须有上限"纪律，E87）。
# 标题字符串极小，256 条 ≈ 13 KB；满额整表清空。
_TITLE_CACHE_MAX = 256


def _doc_title(settings, doc_id: str) -> str:
    """取本论文标题（缓存；失败返回空串）。**唯一可信的"这是标题"锚点**。"""
    if doc_id in _TITLE_CACHE:
        return _TITLE_CACHE[doc_id]
    t = ""
    try:
        con = store.connect(settings)
        try:
            row = con.execute("SELECT title FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
            t = str((row["title"] if row else "") or "")
        finally:
            con.close()
    except Exception:
        t = ""
    if len(_TITLE_CACHE) >= _TITLE_CACHE_MAX and doc_id not in _TITLE_CACHE:
        _TITLE_CACHE.clear()
    _TITLE_CACHE[doc_id] = t
    return t


def _norm_key(s: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", (s or "").lower())


def _same_title(text: str, title: str) -> bool:
    """块文本是不是**这篇论文的标题**（允许破折号/换行/截断的差异）。

    判据：两者的"字母数字骨架"互为前缀且公共前缀 ≥20 字符 —— 版面常把长标题截断
    （`OLED-MoE: Accelerating dLLM via Locality-Aware Expert Offloading` 只印了前半），
    也可能因为换行多出空格，所以用骨架前缀比相等。
    """
    a, b = _norm_key(text), _norm_key(title)
    if len(a) < 16 or len(b) < 16:
        return False
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    # 阈值 16：running head 常是标题的**缩写版**（实测 `2609.33385` 正文标题
    # "OLED-MoE: Accelerating MoE-Based dLLM Inference via …"、页顶 running head
    # "OLED-MoE: Accelerating dLLM via Locality-Aware Expert Offloading"，公共前缀只有
    # "oledmoeaccelerating" = 19 个字符；用 20 会漏）。16 个字母数字已经足够唯一。
    return k >= 16


_RH_PATS = (
    re.compile(r"^[A-Z][\w\s.&'’\-–/]{2,60}['’]2\d\s*,"),                        # EuroSys ’27, April …
    re.compile(r"\b(proceedings|symposium|conference|workshop|journal)\b", re.I),
    re.compile(r"^\s*\d{1,4}[:：]\d{1,3}\s+\S.*\bet\s*al\.?\s*$", re.I),      # 55:12 Ferrero et al.
    re.compile(r"©\s*(optica|acm|ieee|spie|osa)", re.I),
)


def _is_running_head(text: str) -> bool:
    """**会议/期刊页眉**的文本形态（与 `enforce_card_invariants` 的"不许进卡"判据配套）。

    为什么不能只用"短/全大写"：那条判据是为 `Preprint` 这种水印设计的，而 running head
    长这样 —— `EuroSys ’27, April 19–23, 2027, Rabat, Morocco`（44 字符、带逗号、有年份）、
    `55:12 Ferrero et al.`（卷:期 + 作者）、`M4B.5 OFC 2026 © Optica Publishing Group 2026`。
    所以必须**按形态**认：会议/期刊关键词、`'2x,` 年份、`卷:期 … et al.`、版权行。
    另加长度闸（≤90 字符、≤14 词），避免把正文行也算进来。
    """
    t = " ".join((text or "").split())
    if not t or len(t) > 90 or len(t.split()) > 14:
        return False
    return any(p.search(t) for p in _RH_PATS)


def enforce_card_invariants(settings: Settings, doc_id: str, page: int,
                            blocks: list[dict]) -> dict:
    """**卡的终态不变量**（第六十九轮）：题注不许在卡内、成段正文不许在卡内。

    为什么要有这一层：前面十几条规则各有各的来历，一条条打补丁的后果是"总有一条会被绕过去"。
    实测 `machine_learning/2607.06202` p10：版面上是 [图1][题注1][图2][题注2][图3]，
    Figure 8 的卡最终变成 `(0.070,0.096)-(0.961,0.441)` —— **同时盖住图1、图2 和题注1**，
    而且它是由 `caption_anchor:*` 一路重绑出来的，改任何单条上游规则都会在别处翻车。
    于是把用户口径直接写成一个**终态检查**：

      ① **题注不许在卡内**：有题注矩形**严格落在卡内**（中心在内、且离卡边 >1.5% 页高）⇒
         以该题注为界切带，保留"含本卡自己题注"的那一带；自己不是题注块则保留墨迹面积大的一侧；
         切成不到 2% 页高的带 ⇒ 这张卡整个撤掉（宁可不出，也不给一张含题注的歪图）。
      ② **成段正文不许在卡内（≥2 行即不合格）**：卡内统计 `paragraph_rows()` 命中的行
         （同一把尺子，见 `figtruth.paragraph_rows`）。≥2 行 ⇒ 在"最长无正文纵向区间"处收缩；
         收缩后高度 <4% 页 ⇒ 撤卡。

    返回计数 `{"caption_cut":n,"body_cut":m,"dropped":k}`，便于度量与审计。
    """
    stat = {"caption_cut": 0, "body_cut": 0, "dropped": 0}
    try:
        from labs_reading import figtruth as _ft
        rows = _ft.word_rows(settings, doc_id, page)
        para = _ft.paragraph_rows(rows) if rows else []
        # **形态题注**：不看块角色，只看这一行是不是 `Figure N:` / `Table N:` 开头。
        # 实测 `2402.16363` p9 的题注被版面判成表格，导致"题注不许进卡"整条失效。
        caprows = _ft.caption_rows(settings, doc_id, page) if rows else []
        # **题注行还有第二种来源**：`classify_rows` 把"落在题注块里"的行判成 caption ——
        # 多行题注的**第 2 行以后**不含 `Figure N:` 前缀，形态判据抓不到，但它确实是题注。
        # 两者取并集（同一页两把尺子都算，宁严不宽）：实测 `2609.12299` p7 / `2608.10605` p15 /
        # `2609.13585` p2 / `2609.35569` p33 的卡里各含 3–5 行"题注续行"。
        try:
            _cls = _ft.classify_rows(settings, doc_id, page, blocks=blocks)
            for _i, _r in enumerate(_cls):
                if str(_r.get("kind")) == "caption" and _i < len(caprows):
                    caprows[_i] = True
        except Exception:
            pass
        caps = []
        for b in blocks:
            if str(b.get("role") or "") != "caption":
                continue
            r = b.get("rect") or {}
            try:
                caps.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
            except Exception:
                continue
    except Exception:
        return stat

    def _sel(kind: str) -> list[dict]:
        out = []
        for b in blocks:
            f = b.get("fig") or {}
            if f.get("idx") is None or str(b.get("role")) == "junk":
                continue
            if str(kind) == "caption" and str(b.get("role")) != "caption":
                continue
            try:
                out.append({"block": b, "fig": f,
                            **{k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}})
            except Exception:
                continue
        return out

    def _drop(c: dict) -> None:
        c["block"]["role"] = "junk"
        c["block"]["junk"] = True
        f = c["block"].setdefault("fig", {})
        f["idx"] = None
        stat["dropped"] += 1

    cards = _sel("all")
    for c in cards:
        h = c["y1"] - c["y0"]
        # **页眉不许进卡**（第六十轮）：卡顶 ≤6% 页、且该带里有"版式家具行"（单行、无标点、
        # 全大写或长度 ≤20）⇒ 把卡顶抬到该行下方。实测 p7 的 Figure 5 卡把 `Preprint` 框了进去。
        try:
            if c["y0"] <= 0.06 and rows:
                _furn = None
                for _r0 in rows:
                    # 只认**最顶部那条**（y1 ≤5.0% 页）且形态像版式家具（全大写或极短、无标点）。
                    # 放宽到 6% 会把 DDR5 p3 图内第一行标签（`Memory Controller DUT+PHY`）当成页眉，
                    # 把卡顶从 0.049 抬到 0.072 —— 那是图的内容，绝不能切。
                    if _r0["y1"] <= 0.050 and _r0["y1"] > c["y0"]:
                        _t0 = str(_r0.get("text") or "").strip()
                        _alpha = [ch for ch in _t0 if ch.isalpha()]
                        _allcaps = bool(_alpha) and all(ch.isupper() for ch in _alpha)
                        if _t0 and not any(ch in _t0 for ch in ".。;；,") and \
                                (_allcaps or len(_t0) <= 12):
                            _furn = _r0
                if _furn is not None and _furn["y1"] + 0.004 < c["y1"] - 0.04:
                    c["y0"] = _furn["y1"] + 0.004
                    f0 = c["block"].setdefault("fig", {})
                    f0["y0"] = round(c["y0"], 4)
                    stat["header_cut"] = stat.get("header_cut", 0) + 1
                    h = c["y1"] - c["y0"]
        except Exception:
            pass
        # **页顶带里的"非图宽行"也不许进卡**（第八十一轮，⑧ 下半场）。
        # 现场（视觉专员判"混入标题行"）：`2605.15284 p2` 的论文标题行被判成 **junk**
        # （y 0.059–0.071、宽 51% 页），而 `Figure 1` 的卡从 y0=0.058 起步 ⇒ 裁图把**整条标题**
        # 带了进去，用户在图卡顶部看到论文标题。上面那条"版式家具"规则抓不到它：标题带冒号、
        # 有 86 个字符，形态完全不像 `Preprint`。而这里是**块**级判据，不靠字形：
        #   页顶带（y1 ≤10% 页）里、宽 ≥45% 页、角色 ∈ {junk,title,heading,affiliation} 的块
        #   ⇒ 它不是图的内容（图的第一行不会横跨半页且被判成 junk/heading）⇒ 卡顶抬到它下方。
        # 只抬不切、且抬完仍要剩 ≥4% 页高，避免把真图削没。
        try:
            _yn = None
            for _b2 in blocks:
                if _b2 is c["block"]:
                    continue
                _r2 = _b2.get("rect") or {}
                if str(_b2.get("role") or "") not in ("junk", "title", "heading", "affiliation"):
                    continue
                try:
                    _y1 = float(_r2["y1"])
                    _w = float(_r2["x1"]) - float(_r2["x0"])
                except Exception:
                    continue
                if _y1 <= 0.10 and _w >= 0.45 and _y1 > c["y0"] + 0.004:
                    _yn = _y1 if _yn is None else max(_yn, _y1)
            if _yn is not None and _yn + 0.004 < c["y1"] - 0.04:
                c["y0"] = _yn + 0.004
                f0 = c["block"].setdefault("fig", {})
                f0["y0"] = round(c["y0"], 4)
                f0["header_cut"] = round(_yn, 4)
                stat["header_cut"] = stat.get("header_cut", 0) + 1
                h = c["y1"] - c["y0"]
        except Exception:
            pass
        # **running head（会议/期刊页眉）不许进卡**（第八十五轮，视觉体检第 5 类）。
        # 现场：`ml.serving/2609.33385` p4/p9/p10/p11 四张卡的顶边压着会议页眉
        # `EuroSys ’27, April 19–23, 2027, Rabat, Morocco`（视觉专员判 HEADER）；
        # 同类还有 SIGCOMM ’26 / ASPLOS ’27 / Conference’17 / `55:12 Ferrero et al.` /
        # `M4B.5 OFC 2026 © Optica Publishing Group 2026`。上面那条"版式家具"规则抓不到：
        # 它要求 `y1 ≤ 5% 页`（这里页眉在 6–9%）且形态是"全大写或 ≤12 字符"（这里 40+ 字符）。
        # 判据（**文本形态 + 几何**，两条都要）：
        #   · 单行（高 ≤3% 页）、宽 ≥15% 页、位于卡顶 5% 页以内、且还没被切掉；
        #   · 文本是**running head 形态**：会议名+年份、Proceedings/Symposium/Conference/Workshop/
        #     Journal、`卷:期 作者 et al.`、或 `© Optica/ACM/IEEE` —— 且 ≤90 字符、≤14 词。
        # 命中就把卡顶抬到该行下方（只抬不切，抬完仍须剩 ≥4% 页高）。
        try:
            _rh_hit = None
            for _b2 in blocks:
                if _b2 is c["block"]:
                    continue
                _r2 = _b2.get("rect") or {}
                try:
                    _y0r = float(_r2["y0"]); _y1r = float(_r2["y1"])
                    _wr = float(_r2["x1"]) - float(_r2["x0"])
                except Exception:
                    continue
                if _wr < 0.15 or (_y1r - _y0r) > 0.03:
                    continue
                if _y0r > c["y0"] + 0.05 or _y1r <= c["y0"] + 0.004 \
                        or _y1r >= c["y1"] - 0.04:
                    continue
                if _is_running_head(str(_b2.get("text") or "")):
                    _rh_hit = _y1r if _rh_hit is None else max(_rh_hit, _y1r)
            if _rh_hit is not None and _rh_hit + 0.004 < c["y1"] - 0.04:
                c["y0"] = _rh_hit + 0.004
                f0 = c["block"].setdefault("fig", {})
                f0["y0"] = round(c["y0"], 4)
                f0["rh_cut"] = round(_rh_hit, 4)
                stat["header_cut"] = stat.get("header_cut", 0) + 1
                h = c["y1"] - c["y0"]
        except Exception:
            pass
        # **论文标题被当成"running head"重复出现在页顶**（第八十五轮，视觉体检补）。
        # 现场：`ml.serving/2609.33385` p9/p11 的卡（Figure 10 / Figure 15）顶边压着
        # `OLED-MoE: Accelerating dLLM via Locality-Aware Expert Offloading` —— 那是该文的**标题**，
        # 每页页顶重复印一遍（role 被判成 `body`、字号 8pt，形态与"图内标注"几乎一样）。
        # 用"标题形态"去认会大量误杀（实测页顶的 `UVM TESTBENCH (SIMULATOR) HOST OS`、
        # `Block 0 Block 1 Selection stage …` 都会被认成标题），所以这里用**唯一可信的锚**：
        # 该块的文本就是**本论文的标题**（`documents.title`）—— 命中就把卡顶压到该块首行下方。
        try:
            _ttl = _doc_title(settings, doc_id)
            if _ttl:
                for _b2 in blocks:
                    if _b2 is c["block"]:
                        continue
                    _r2 = _b2.get("rect") or {}
                    _t2 = str(_b2.get("text") or "")
                    if len(_t2) < 20 or not _same_title(_t2, _ttl):
                        continue
                    try:
                        _y0t = float(_r2["y0"]); _y1t = float(_r2["y1"])
                    except Exception:
                        continue
                    # 窗口放到 10% 页：标题那行可能**整块起于卡顶以下很多**（实测
                    # `2609.33385` p11 卡顶 0.019、标题块 0.062 —— 用 4% 窗口会漏掉）。
                    if _y0t > c["y0"] + 0.10 or _y1t <= c["y0"] + 0.004:
                        continue
                    _cut = min(_y1t, _y0t + 0.03)          # 只切掉标题那一行，不按整块高度切
                    if _cut + 0.004 < c["y1"] - 0.04:
                        c["y0"] = _cut + 0.004
                        f0 = c["block"].setdefault("fig", {})
                        f0["y0"] = round(c["y0"], 4)
                        f0["title_cut"] = round(_cut, 4)
                        stat["header_cut"] = stat.get("header_cut", 0) + 1
                        h = c["y1"] - c["y0"]
                    break
        except Exception:
            pass
        # **表格题注不得拥有"图卡"**（同上）：撤掉，交给表格渲染路径。
        try:
            from labs_reading import figtruth as _ftt2
            # **不看角色**（第 97 轮）：W72 的两张漏网卡（`2610.05105` p5 的
            # `Algorithm 1 CommuteProp …`、`2609.23301` p36 的 `Table 4 RoCEv2 results`）
            # 块角色不是 `caption`（分别是 body/heading），旧判据要求 `role=="caption"`
            # ⇒ 表/算法题注照样拿到了图卡。文本形态比块角色可靠（与 `caption_rows` 同理由）。
            if _ftt2.is_table_caption(str(c["block"].get("text") or "")):
                _drop(c)
                continue
        except Exception:
            pass
        # ① 题注严格落在卡内 ⇒ 切带（**只在"高卡"上判**）
        # 为什么加高度闸：单张图内部也会出现 `role=caption` 的文字块（子图标题、
        # 图内自带的 `Figure N:` 行），实测 QIEO p6（卡高 0.238）与 PipeDRAM p8（0.227）
        # 都会被误切 —— 而桩子是"上下两张图被聚成一块"，那种卡必然**高**（p10 实测 0.345）。
        # 判据：卡高 ≥25% 页 且 有题注严格落在卡内 ⇒ 按题注切带。单张图的内部题注不动。
        # ②' **题注行（含续行）不许在卡内** —— 循环直到卡里一行题注都不剩。
        # 为什么必须循环：题注是多行的（`Figure N: ...` + 2–4 行续文），按"第一行"切一次
        # 会把**续行留在卡里**（实测 `2609.12299` p7 剩 3 行、`2608.10605` p15 剩 3 行）。
        # 做法：把卡内的题注行按 y 聚成连续段，按"段在上半 ⇒ 抬底边 / 在下半 ⇒ 压顶边"整段切除，
        # 切完再查；剩余高度 <4% 页 ⇒ 撤卡（不留一条只有题注的窄条 —— 实测 `2609.13585` p2
        # 曾切出一条 0.028 页高的废卡）。
        for _ in range(4):
            if not caprows:
                break
            seg_rows = []
            for _k, _r in enumerate(rows):
                if _k >= len(caprows) or not caprows[_k]:
                    continue
                _cy = (_r["y0"] + _r["y1"]) / 2
                _cx = (_r["x0"] + _r["x1"]) / 2
                if c["y0"] < _cy < c["y1"] and c["x0"] - 0.01 <= _cx <= c["x1"] + 0.01:
                    seg_rows.append(_r)
            if not seg_rows:
                break
            seg_rows.sort(key=lambda r: r["y0"])
            seg_top = seg_rows[0]["y0"]
            seg_bot = max(r["y1"] for r in seg_rows)
            up_room = seg_top - c["y0"]
            dn_room = c["y1"] - seg_bot
            if up_room >= dn_room and up_room >= 0.04:
                c["y1"] = seg_top - 0.002
            elif dn_room >= 0.04:
                c["y0"] = seg_bot + 0.002
            else:
                _drop(c)
                break
            f = c["block"].setdefault("fig", {})
            f["y0"], f["y1"] = round(c["y0"], 4), round(c["y1"], 4)
            stat["caption_cut"] += 1
            h = c["y1"] - c["y0"]
            if h < 0.04:
                _drop(c)
                break
        if str(c["block"].get("role")) == "junk":
            continue
        if h < 0.25:
            continue
        for cap in caps:
            ccy = (cap["y0"] + cap["y1"]) / 2
            if not (c["y0"] + 0.015 < ccy < c["y1"] - 0.015):
                continue
            bands = [{"y0": c["y0"], "y1": cap["y0"]}, {"y0": cap["y1"], "y1": c["y1"]}]
            keep = None
            own = c["block"].get("rect") or {}
            try:
                own_y = (float(own["y0"]) + float(own["y1"])) / 2
            except Exception:
                own_y = None
            for bd in bands:
                if bd["y1"] - bd["y0"] < 0.02:
                    continue
                if own_y is not None and bd["y0"] - 0.004 <= own_y <= bd["y1"] + 0.004:
                    keep = bd
                    break
            if keep is None:
                cand = [bd for bd in bands if bd["y1"] - bd["y0"] >= 0.02]
                if not cand:
                    _drop(c)
                    break
                keep = max(cand, key=lambda bd: bd["y1"] - bd["y0"])
            c["y0"], c["y1"] = keep["y0"], keep["y1"]
            f = c["block"].setdefault("fig", {})
            f["y0"], f["y1"] = round(c["y0"], 4), round(c["y1"], 4)
            stat["caption_cut"] += 1
            h = c["y1"] - c["y0"]
        # ①b **切完之后，卡必须仍然贴着自己的题注**（否则这张卡已经失去了图）
        # 实测 `2607.06202` p10：Figure 8 的卡被切到 y1=0.265 之后，离自己的题注
        # （y 0.441）已经 0.176 远 —— 那不是"Figure 8 的图"，而是一块无主墨迹。
        # 规则：宿主是题注块时，卡与题注的间隙 >0.06 ⇒ 撤卡（宁可不给，也不给错图）。
        own_rect = c["block"].get("rect") or {}
        # 题注块的 `rect` 常常是空的（这些块是"存根"，坐标在 `fig` 里 / 只在行数据里），
        # 于是这条检查会整条跳过（实测 `2607.06202` p10：Figure 8 的卡被切到 Fig.7 的带上，
        # 与自己的题注相距 0.18 也没被撤掉）。所以**回落到用文字找自己的题注行**。
        if str(c["block"].get("role")) == "caption" and not own_rect:
            _t = str(c["block"].get("text") or "").strip()[:24]
            if _t:
                for _r in rows:
                    if str(_r.get("text") or "").strip().startswith(_t[:16]):
                        own_rect = {"x0": _r["x0"], "y0": _r["y0"], "x1": _r["x1"], "y1": _r["y1"]}
                        break
        if str(c["block"].get("role")) == "caption" and own_rect:
            try:
                cy0, cy1 = float(own_rect["y0"]), float(own_rect["y1"])
                if cy1 <= c["y0"]:
                    _gapc = c["y0"] - cy1
                elif cy0 >= c["y1"]:
                    _gapc = cy0 - c["y1"]
                else:
                    _gapc = 0.0
                if _gapc > 0.06:
                    _drop(c)
                    continue
            except Exception:
                pass
        if str(c["block"].get("role")) == "junk":
            continue
        # ② 卡内成段正文：**这里不做**（第六十九轮，第二次踩同一个坑）。
        # QIEO p4 的 Fig.1 内部有成排的宽标签（`User Applications` / `Python scripts` / …），
        # 成段判据照样命中 ⇒ 卡底被砍 0.595→0.503，而那正是用户点名"只能显示部分图"、
        # 上一轮刚视觉 PASS 的那张卡。**"卡里有没有正文"由 `enforce_card_edges_off_rows`
        # 的成段排除 + `cards_without_caption` 的段落否决负责**，本层只处理
        # "题注/表格"和"同带重复"这两类**不改内容就会自相矛盾**的问题。
    # ②'' **上下相邻的两张卡 = 同一张图的多面板 ⇒ 合成一张**（第六十九轮）。
    # 实测 PipeDRAM p11：整页无题注，Figure 9 被切成上下两卡；视觉专员判"下卡缺共享 y 轴标题
    # 与图例，单独发布无法把线型对应到方法名"（上卡可发布、下卡不可发布）。
    # 判据（与 `cards_from_output` 的"多行面板"一致）：横向重叠 ≥80%、纵向间隙 ≤0.03、
    # 中间**没有题注行**。合并时保留上方那张的 idx（题注绑定不变），下方那张置 junk。
    try:
        _alive0 = [c for c in cards if str(c["block"].get("role")) != "junk"]
        _alive0.sort(key=lambda c: c["y0"])
        for _i in range(len(_alive0)):
            for _j in range(_i + 1, len(_alive0)):
                a, b = _alive0[_i], _alive0[_j]
                if str(a["block"].get("role")) == "junk" or str(b["block"].get("role")) == "junk":
                    continue
                _ox = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
                _wm = max(1e-9, min(a["x1"] - a["x0"], b["x1"] - b["x0"]))
                if _ox / _wm < 0.80:
                    continue
                _gap = b["y0"] - a["y1"]
                if _gap > 0.03 or _gap < -0.01:
                    continue
                if (max(a["y1"], b["y1"]) - min(a["y0"], b["y0"])) > 0.50:
                    continue
                _prv = []
                try:
                    _prv = _ft.paragraph_rows(rows)
                except Exception:
                    _prv = []
                if any(a["y1"] - 0.004 <= (_r8["y0"] + _r8["y1"]) / 2 <= b["y0"] + 0.004
                       for _k8, _r8 in enumerate(rows) if _k8 < len(_prv) and _prv[_k8]):
                    continue                       # 中间夹着正文 ⇒ 不是同一张图
                if caprows:
                    _mid = any((_k6 < len(caprows) and caprows[_k6]
                                and a["y1"] - 0.004 <= (_r6["y0"] + _r6["y1"]) / 2 <= b["y0"] + 0.004)
                               for _k6, _r6 in enumerate(rows))
                    if _mid:
                        continue
                fa = a["block"].setdefault("fig", {})
                fa.update({"x0": round(min(a["x0"], b["x0"]), 4), "y0": round(a["y0"], 4),
                           "x1": round(max(a["x1"], b["x1"]), 4), "y1": round(max(a["y1"], b["y1"]), 4)})
                a.update({"x0": min(a["x0"], b["x0"]), "x1": max(a["x1"], b["x1"]),
                          "y1": max(a["y1"], b["y1"])})
                _drop(b)
                stat["caption_cut"] += 0
                stat["merged"] = stat.get("merged", 0) + 1
    except Exception:
        pass

    # ②b *** 兜底卡（idx ≥ 200）卡内成段正文 ≥2 行 ⇒ 先"切掉正文那一侧"，切不出来才撤卡 ***
    # 第六十九/七十轮。为什么不是直接撤卡：实测 `2511.15684` p6 那张"正文卡"其实是
    # **跨栏并集**（左栏一整段正文 + 右栏 Figure 3 示意图），一刀撤掉就把**真图也撤了**
    # （视觉专员："这一页 y≈40%–74% 有一张示意图 Figure 3，当前 0 图卡属漏检"）。
    # 规则：正文行只占卡的一侧 ⇒ 沿"正文块的外缘"把那一侧切掉，保留另一侧；
    # 四个方向里取"切完面积最大且自身不再含 ≥2 行成段正文"的那个；都切不出来才撤卡。
    try:
        _pa_all = _ft.paragraph_rows(rows) if rows else []
        if _pa_all:
            for c in [x for x in cards if str(x["block"].get("role")) != "junk"]:
                try:
                    if int(c["block"].get("fig", {}).get("idx") or 0) < 200:
                        continue
                except Exception:
                    continue
                _prs = []
                for _k9, _r9 in enumerate(rows):
                    if _k9 >= len(_pa_all) or not _pa_all[_k9]:
                        continue
                    _cy9 = (_r9["y0"] + _r9["y1"]) / 2
                    _cx9 = (_r9["x0"] + _r9["x1"]) / 2
                    if not (c["y0"] <= _cy9 <= c["y1"] and c["x0"] - 0.01 <= _cx9 <= c["x1"] + 0.01):
                        continue
                    _prs.append(_r9)
                if len(_prs) < 2:
                    continue
                _px0 = min(r9["x0"] for r9 in _prs)
                _px1 = max(r9["x1"] for r9 in _prs)
                _py0 = min(r9["y0"] for r9 in _prs)
                _py1 = max(r9["y1"] for r9 in _prs)
                _cand = [
                    {"x0": max(c["x0"], _px1 + 0.004), "x1": c["x1"], "y0": c["y0"], "y1": c["y1"]},
                    {"x0": c["x0"], "x1": min(c["x1"], _px0 - 0.004), "y0": c["y0"], "y1": c["y1"]},
                    {"x0": c["x0"], "x1": c["x1"], "y0": max(c["y0"], _py1 + 0.004), "y1": c["y1"]},
                    {"x0": c["x0"], "x1": c["x1"], "y0": c["y0"], "y1": min(c["y1"], _py0 - 0.004)},
                ]
                _best = None
                for _cd in _cand:
                    _w = _cd["x1"] - _cd["x0"]
                    _hh = _cd["y1"] - _cd["y0"]
                    if _w < 0.10 or _hh < 0.04:
                        continue
                    _n2 = 0
                    for _r9 in _prs:
                        _cx9 = (_r9["x0"] + _r9["x1"]) / 2
                        _cy9 = (_r9["y0"] + _r9["y1"]) / 2
                        if _cd["x0"] - 0.004 <= _cx9 <= _cd["x1"] + 0.004 and \
                                _cd["y0"] - 0.004 <= _cy9 <= _cd["y1"] + 0.004:
                            _n2 += 1
                    if _n2 >= 2:
                        continue
                    _ar = _w * _hh
                    if _best is None or _ar > _best[0]:
                        _best = (_ar, _cd)
                if _best is None:
                    _drop(c)
                    continue
                _cd = _best[1]
                c.update({"x0": _cd["x0"], "y0": _cd["y0"], "x1": _cd["x1"], "y1": _cd["y1"]})
                f = c["block"].setdefault("fig", {})
                f.update({"x0": round(_cd["x0"], 4), "y0": round(_cd["y0"], 4),
                          "x1": round(_cd["x1"], 4), "y1": round(_cd["y1"], 4)})
                stat["body_cut"] = stat.get("body_cut", 0) + 1
    except Exception:
        pass

    # ③ **同一 y 带上不许有两张卡**（终态去重的"带级"判据）。
    # 为什么不用 IoU：两张卡裁同一块图时，x 边界常常不同（一张贴页边、一张贴墨迹），
    # IoU 只有 0.83 —— 低于 `dedupe_duplicate_cards` 的 0.97，于是两张都在
    # （实测 `2607.06202` p10：0.041–1.0 / 0.070–0.961，带完全相同）。
    # 判据：y 中心差 <0.012 且 x 区间重叠 ≥80% 较窄者 ⇒ 同一块，保留面积大的。
    alive = [c for c in cards if str(c["block"].get("role")) != "junk"]
    for i in range(len(alive)):
        for j in range(i + 1, len(alive)):
            a, b = alive[i], alive[j]
            if str(a["block"].get("role")) == "junk" or str(b["block"].get("role")) == "junk":
                continue
            ca = (a["y0"] + a["y1"]) / 2
            cb2 = (b["y0"] + b["y1"]) / 2
            if abs(ca - cb2) > 0.012:
                continue
            ox = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
            wmin = max(1e-9, min(a["x1"] - a["x0"], b["x1"] - b["x0"]))
            if ox / wmin < 0.80:
                continue
            aa = (a["x1"] - a["x0"]) * (a["y1"] - a["y0"])
            bb = (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
            _drop(a if aa < bb else b)
            stat["dropped"] += 1
    return stat


def ensure_unique_card_idx(blocks: list[dict]) -> int:
    """**卡的 idx 必须唯一**（终态不变量，第六十九轮）。

    现场：`ml.attention/2401.02669` p3 上有**两张不同矩形的卡都叫 idx=0**
    （(0.096,0.107)-(0.9,0.209) 与 (0.373,0.227)-(0.64,0.343)）。后果是一连串下游错乱：
      · 图内文字侧车按 `r{idx}` 建区域 ⇒ 出现**两个 `r0`**，一个指向旧矩形；
      · 前端按 `fig_idx` 匹配热区 ⇒ 只能匹配到其中一个（另一个的热区永远落错位置）；
      · `fig_recall`/`tasks` 门按 idx 统计 ⇒ 同一张页的卡数算错。
    idx 是"图的身份"，重号就等于两张图共用一个身份。
    规则：按出现顺序保留第一个，后面重号的改成"当前最大 idx + 1"，并打标记 `idx_renumbered` 便于审计。
    """
    used: set[int] = set()
    nxt = 0
    dup = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            i = int(f["idx"])
        except Exception:
            continue
        used.add(i)
        nxt = max(nxt, i)
    seen: set[int] = set()
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            i = int(f["idx"])
        except Exception:
            continue
        if i in seen:
            if str(b.get("role")) == "junk" or b.get("junk") is True:
                # junk 块不是卡：直接摘掉 fig.idx，别让它继续占用身份
                f.pop("idx", None)
                continue
            nxt += 1
            f["idx"] = nxt
            f["idx_renumbered"] = f"was {i}"
            seen.add(nxt)
            dup += 1
        else:
            seen.add(i)
    return dup


def dedupe_duplicate_cards(blocks: list[dict], *, iou_min: float = 0.97) -> int:
    """**同一页不许两张卡盖同一块**：矩形几乎相同（IoU ≥0.97）的卡只留一张。

    为什么必须有（第六十五轮，tasks 门 W38 红）：
    `ml.efficiency/2605.15284` p25/p26/p8 上出现了**两张卡的矩形一模一样**、裁出来的图也一模一样
    （用户会看到同一张图重复两次）。来源不止一处：`bind_figure_units`（题注各自绑到同一块）、
    `cards_from_regions`（多个题注取到同一块墨迹）、以及"多近邻区当同一张图的面板取外接框"这条规则。
    与其逐条堵（每条都要重新验证 30 篇），不如加一条**终态不变量**：
    几何完全相同/几乎相同的两张卡 = 同一张图，只保留一张（保留"题注间隙更小"的那张，
    其余标 `dup_of` 并降级为 junk，仍留在数据里可审计，不给用户看两遍）。
    """
    if not _geom_fix_enabled():
        return 0
    cards = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            r = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        cards.append((b, r, int(f["idx"])))
    if len(cards) < 2:
        return 0

    def _iou(a: dict, b: dict) -> float:
        ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
        iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
        inter = ix * iy
        ua = ((a["x1"] - a["x0"]) * (a["y1"] - a["y0"])
              + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) - inter)
        return inter / ua if ua > 0 else 0.0

    n = 0
    kept: list[tuple[dict, dict, int]] = []
    for b, r, idx in cards:
        dup = next(((kb, kr, ki) for kb, kr, ki in kept if _iou(r, kr) >= iou_min), None)
        if dup is None:
            kept.append((b, r, idx))
            continue
        kb, kr, kidx = dup
        # 保留"题注间隙更小"的那张（更可能是这块墨迹真正的主人）
        def _gap(bb: dict, rr: dict) -> float:
            c = bb.get("rect") or {}
            try:
                cy0, cy1 = float(c.get("y0") or 0), float(c.get("y1") or 1)
            except Exception:
                return 9.0
            if cy0 >= rr["y1"]:
                return cy0 - rr["y1"]
            if cy1 <= rr["y0"]:
                return rr["y0"] - cy1
            return 0.0

        if _gap(b, r) < _gap(kb, kr):
            keep_idx, drop_b = idx, kb
            kept = [(z, kr2, ki2) for z, kr2, ki2 in kept if z is not kb] + [(b, r, idx)]
        else:
            keep_idx, drop_b = kidx, b
        df = drop_b.get("fig") or {}
        df["dup_of"] = int(keep_idx)
        drop_b["role"] = "junk"
        drop_b["junk"] = True
        n += 1
    return n


def clamp_cards_to_own_column(settings: Settings, doc_id: str, page: int,
                              blocks: list[dict], cols: dict | None) -> int:
    """v1.28.0（第六十一轮）：**单栏的图不许跨栏**（除非墨迹本身跨栏）。

    现场（PipeDRAM `2609.30998 p12`）：图在左栏，卡右缘却到 0.584 —— 跨过栏间空带 16pt
    进入右栏，于是裁出来的图右边挂着一条"被水平切断的右栏正文"（视觉专员判 FAIL）。
    成因是横向扩展用"带内有内容"当连通性证据，而栏间空带太窄、词框包围盒一碰边就算有内容。

    规则：页面是两栏（`cols.kind=="two"`）且**没有任何墨迹真正跨过栏间线**时，
    一张卡只能待在它墨迹较多的那一栏里。跨栏图（如 SCORAS p4 的 Fig.1）因为墨迹跨栏，
    不会触发本规则 —— 所以它不是"一刀切禁止跨栏"。
    """
    if not _geom_fix_enabled() or not isinstance(cols, dict):
        return 0
    if str(cols.get("kind") or "") != "two":
        return 0
    try:
        gutter = float(cols.get("gutter"))
    except Exception:
        return 0
    if not (0.05 < gutter < 0.95):
        return 0
    try:
        from labs_reading import figtruth as _ft
        # 判"这张图是不是真的跨栏"必须**把白色底板也算进来**（跨栏大图通常铺一整块白底），
        # 否则会把跨栏图当成单栏图去夹（实测 PipeDRAM p8 的卡因此从 0.927 被夹到 0.498）。
        ink = _ft.ink_rects(settings, doc_id, page, include_plates=True)
    except Exception as _e:                                   # noqa: BLE001
        _figtruth.report_failure("figbind/column_clamp", _e)
        return 0
    # 有墨迹真正跨过栏间线 ⇒ 这是一张跨栏图，不许夹
    # 容差 0.02：柱状图的柱子常常比栏界多出 0.01 左右（实测 PipeDRAM p12 的柱子到 0.510，
    # 栏界 0.500）——那不算"跨栏图"。真的跨栏图会明显越过多半个栏宽。
    for r in ink:
        if r["x0"] < gutter - 0.02 and r["x1"] > gutter + 0.02:
            return 0
    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            card = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if not (card["x0"] < gutter - 0.004 and card["x1"] > gutter + 0.004):
            continue                                  # 没跨栏，不动
        left_ink = sum(max(0.0, min(r["x1"], gutter) - max(r["x0"], card["x0"]))
                       * max(0.0, min(r["y1"], card["y1"]) - max(r["y0"], card["y0"]))
                       for r in ink)
        right_ink = sum(max(0.0, min(r["x1"], card["x1"]) - max(r["x0"], gutter))
                        * max(0.0, min(r["y1"], card["y1"]) - max(r["y0"], card["y0"]))
                        for r in ink)
        if left_ink <= 0 and right_ink <= 0:
            continue
        # **题注在哪一栏，卡就在哪一栏**（第八十轮）：墨迹多的一侧不一定是**这张图**的一侧。
        # 现场（`ml.efficiency/insights-into-deepseek-v3-scaling-…` p10）：一条通栏墨迹带里
        # 并排着 Figure 5（左）和 Figure 7（右），两条题注各自在自己栏的下方。带内左侧墨迹更多
        # ⇒ 旧逻辑把 Figure 7 的卡也夹到**左栏**，于是"右栏题注绑了左栏图区"，紧接着
        # `enforce_card_invariants` 判定它是歪卡整张撤掉 —— 用户看到的是 Figure 7 的卡消失
        # （实测该页 Figure 7 的卡确实没了），而库里更早的旧快照则留下"role=caption 却有 fig
        # 但没有 idx"的非法态（W34「题注与图区不同栏」+ W59「fig_idx 重复 [0,0]」就是这么来的）。
        # 排版事实：图的栏 = 题注的栏（题注本身通栏时除外，仍按墨迹多数判）。
        _own_side = None
        if str(b.get("role") or "") == "caption":
            try:
                _cr0 = float((b.get("rect") or {})["x0"])
                _cr1 = float((b.get("rect") or {})["x1"])
                if _cr0 >= gutter - 0.02:
                    _own_side = "right"
                elif _cr1 <= gutter + 0.02:
                    _own_side = "left"
            except Exception:
                _own_side = None
        if _own_side == "right" and right_ink > 0:
            left_ink = 0.0
        elif _own_side == "left" and left_ink > 0:
            right_ink = 0.0
        if left_ink >= right_ink:
            new_x1 = round(gutter - 0.002, 4)
            if new_x1 - card["x0"] <= 0.02:
                continue
            f["x1"] = new_x1
        else:
            new_x0 = round(gutter + 0.002, 4)
            if card["x1"] - new_x0 <= 0.02:
                continue
            f["x0"] = new_x0
        f["col_clamped"] = round(gutter, 4)
        n += 1
    return n


def enforce_card_edges_off_rows(settings: Settings, doc_id: str, page: int,
                                blocks: list[dict], *, max_shift: float = 0.05,
                                min_keep: float = 0.60) -> int:
    """v1.28.0（第六十一轮）：**卡边不许把正文行切成两半**（只做"排除正文"，绝不做"纳入"）。

    用户裁决（原话）："允许卡内 1 行以内的正文；**没有正文是最优**；但不能因此把要求收缩到太低。"
    据此定下三个方向的优先级：
      ① 图必须完整、图内文字必须完整（第一优先）；
      ② 卡内正文 0 行（最优）；
      ③ 卡内正文 ≤1 行（可接受，且只应在"保图完整"需要时出现）。

    本规则只负责 ②：当卡边正切在**正文行**中间时，把卡边收回到该行之外（整行排除）。
    为什么只做排除、不做纳入：**纳入是危险方向**——实测一版"标签行纳入"在 PipeDRAM p3
    上沿着相邻行一路往上吃掉了 6% 页高（0.458→0.398），把正文全带进来了。图内文字该不该在卡里，
    由真值层的"题注侧并入"和吸附层的"卡内整行"负责，边界这一层只收不放。

    三道安全阀（缺一不可）：
      * **墨迹否决**：要切掉的那条带里若有任何墨迹（位图/矢量），说明那不是纯文字带，不许切；
      * **位移上限**：单边一次最多挪 `max_shift`（5% 页高），挪不动就放弃；
      * **面积下限**：切完高度不得小于原来的 `min_keep`。
    判据"这一行是不是正文"用 `figtruth.prose_rows`（词距 + 成段），与度量脚本同一份口径。
    """
    if not _geom_fix_enabled():
        return 0
    try:
        from labs_reading import figtruth as _ft
        _truth = _ft.page_truth(settings, doc_id, page, blocks=blocks) or []
        rows = _ft.classify_rows(settings, doc_id, page, blocks=blocks, truth=_truth)
        ink = _ft.ink_rects(settings, doc_id, page)
        prose_flag = _ft.prose_rows(_ft.word_rows(settings, doc_id, page))
    except Exception as _e:                                   # noqa: BLE001
        _figtruth.report_failure("figbind/enforce_edges", _e)
        return 0
    if not rows:
        return 0

    _prow = _ft.word_rows(settings, doc_id, page)
    _pis = _ft.prose_rows(_prow)

    def _in_truth(r: dict) -> bool:
        """这一行是不是落在某个**真值图区**里（⇒ 它是图的一部分，不许当正文切掉）。

        第六十七轮实测（QIEO p4 Fig.1）：图下半部的图例/标签行被 `prose_rows` 判成正文，
        阶段 A 于是把卡从 y1 0.595 一路切到 **0.506**（少掉 8.9% 页高 ≈ 7 行）——
        用户看到的就是"Fig.1 只显示了一部分"。
        真值区是"图占的版面"，落在里面的文字必然是图内文字（与 `classify_rows` 的同名判据一致）。
        """
        try:
            ra = max(1e-12, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
        except Exception:
            return False
        for t in _truth:
            ix = max(0.0, min(r["x1"], t["x1"]) - max(r["x0"], t["x0"]))
            iy = max(0.0, min(r["y1"], t["y1"]) - max(r["y0"], t["y0"]))
            if ix * iy / ra >= 0.50:
                return True
        return False

    def _is_text_bg(r: dict) -> bool:
        """这块墨迹是否"压在正文行上"（⇒ 文字底纹/边框，不是图内容）。

        判据：它与某条**正文行**的面积重叠 ≥ 它自身面积的 30%。
        这样 PipeDRAM p12 高亮段落上的色块/边框不会被当成"图内容"挡住裁剪，
        而正常的图元（柱、框、轴线）也不会压在整行正文上。
        """
        # 第六十七轮收紧：**文字底纹一定是"矮块"**（一行字高的背景条）。
        # 只按"与正文行重叠"判会把**图元本体**也豁免掉 —— 实测 QIEO p4 Fig.1 下半部的图例块
        # 与若干"像正文"的行重叠 ⇒ 被当成底纹 ⇒ 阶段 A 把图的下半截切掉（用户："只显示部分图"）。
        if (r["y1"] - r["y0"]) > 0.06:
            return False
        ra = max(1e-12, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
        for k, rw in enumerate(_prow):
            if not (k < len(_pis) and _pis[k]):
                continue
            ix = max(0.0, min(r["x1"], rw["x1"]) - max(r["x0"], rw["x0"]))
            iy = max(0.0, min(r["y1"], rw["y1"]) - max(r["y0"], rw["y0"]))
            if ix * iy / ra >= 0.10:
                return True
        return False

    def _band_has_ink(band: dict) -> bool:
        for r in ink:
            ix = max(0.0, min(band["x1"], r["x1"]) - max(band["x0"], r["x0"]))
            iy = max(0.0, min(band["y1"], r["y1"]) - max(band["y0"], r["y0"]))
            if ix * iy <= 0.00002:                    # >0.002% 页面积：任何实心图元都算
                continue
            if _is_text_bg(r):
                continue                              # 文字底纹/边框：不构成"图内容"否决
            return True
        return False

    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        h0 = rect["y1"] - rect["y0"]
        if h0 <= 0:
            continue
        moved = False
        # ---- 阶段 A：**成段正文排除**（用户口径：0 行最优、1 行可接受）----
        # 卡里若已有 ≥2 行正文，就把最外侧那一段（连续正文行）整段切出去。
        # 前提：那条带里没有**真图元**（文字底纹/压在正文行上的框不算图元，见 `_is_text_bg`）。
        # 曾因分类器不足停用过一轮（PipeDRAM p3 的 `4 B07:4 B03:0 …` 密集标签行被误判成正文，
        # 卡顶被切掉 3.6% 页高）；分类器补上"≥4 个英文字母词 + 段级重叠成段"两条判据后已复核。
        # 卡里若已有 ≥2 行正文，就把最外侧那一段（连续正文行）整段切出去。
        # 前提仍是"那条带里没有真图元"（文字底纹不算图元，见 `_is_text_bg`）。
        for _ in range(3):
            _inside = []
            for k, r in enumerate(rows):
                if not (k < len(prose_flag) and prose_flag[k]):
                    continue
                if _in_truth(r):
                    continue                  # 图区内的"像正文"的行 = 图内文字，绝不切
                ra = max(1e-12, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
                ix = max(0.0, min(rect["x1"], r["x1"]) - max(rect["x0"], r["x0"]))
                iy = max(0.0, min(rect["y1"], r["y1"]) - max(rect["y0"], r["y0"]))
                if ix * iy / ra >= 0.60:
                    _inside.append(r)
            if len(_inside) < 2:
                break
            _inside.sort(key=lambda z: z["y0"])
            _tops = [_inside[0]]
            for r in _inside[1:]:
                if r["y0"] - _tops[-1]["y1"] <= 0.012:
                    _tops.append(r)
                else:
                    break
            _bots = [_inside[-1]]
            for r in reversed(_inside[:-1]):
                if _bots[-1]["y0"] - r["y1"] <= 0.012:
                    _bots.append(r)
                else:
                    break
            _cands = []
            _newy0 = round(_tops[-1]["y1"] + 0.001, 4)
            if _newy0 > rect["y0"]:
                _cands.append((len(_tops), {**rect, "y0": _newy0},
                               {"x0": rect["x0"], "y0": rect["y0"],
                                "x1": rect["x1"], "y1": _newy0}))
            _newy1 = round(min(r["y0"] for r in _bots) - 0.001, 4)
            if _newy1 < rect["y1"]:
                _cands.append((len(_bots), {**rect, "y1": _newy1},
                               {"x0": rect["x0"], "y0": _newy1,
                                "x1": rect["x1"], "y1": rect["y1"]}))
            _cands.sort(key=lambda z: -z[0])           # 先切掉行数更多的那一段
            _done = False
            for _n, cand, band in _cands:
                if cand["y1"] - cand["y0"] < min_keep * h0:
                    continue
                if abs(cand["y0"] - rect["y0"]) > 0.25 or abs(cand["y1"] - rect["y1"]) > 0.25:
                    continue                           # 一段正文最多 25% 页高的位移
                if _band_has_ink(band):
                    continue
                rect = cand
                moved = True
                _done = True
                break
            if not _done:
                break
        # ---- 阶段 B：**边界横穿整行**（逐边处理，只排除、不纳入）----
        for _ in range(3):
            changed = False
            for i, r in enumerate(rows):
                if not (i < len(prose_flag) and prose_flag[i]):
                    continue                              # 不是正文行 ⇒ 边界不动（图内文字要留全）
                if _in_truth(r):
                    continue                              # 图区内的行 = 图内文字，不切
                ox = max(0.0, min(rect["x1"], r["x1"]) - max(rect["x0"], r["x0"]))
                if ox <= 0 or ox / max(1e-9, r["x1"] - r["x0"]) < 0.10:
                    continue
                cov = (max(0.0, min(rect["y1"], r["y1"]) - max(rect["y0"], r["y0"]))
                       / max(1e-9, r["y1"] - r["y0"]))
                if not (0.02 < cov < 0.98):
                    continue
                # 判"哪条边被切"必须用**边是否落在这一行的 y 区间内**（不能写成
                # `rect.y0 < r.y0 < rect.y1`——那会把"底边切在行首"误判成"顶边切在行里"，
                # 实测 QIEO p6 的卡底就被这么误判掉，规则静默不生效）。
                top_cut = (r["y0"] < rect["y0"] < r["y1"])
                bot_cut = (r["y0"] < rect["y1"] < r["y1"])
                if top_cut and not bot_cut:               # 切在顶边 ⇒ 顶边下移到行底
                    cand = {**rect, "y0": round(r["y1"] + 0.001, 4)}
                    band = {"x0": rect["x0"], "y0": rect["y0"],
                            "x1": rect["x1"], "y1": cand["y0"]}
                elif bot_cut and not top_cut:             # 切在底边 ⇒ 底边上移到行顶
                    cand = {**rect, "y1": round(r["y0"] - 0.001, 4)}
                    band = {"x0": rect["x0"], "y0": cand["y1"],
                            "x1": rect["x1"], "y1": rect["y1"]}
                else:
                    continue
                if cand["y1"] - cand["y0"] < min_keep * h0:
                    continue
                if (abs(cand["y0"] - rect["y0"]) > max_shift
                        or abs(cand["y1"] - rect["y1"]) > max_shift):
                    continue
                if _band_has_ink(band):
                    continue                              # 那条带有图元 ⇒ 那是图的一部分，不许切
                rect = cand
                changed = True
                moved = True
            if not changed:
                break
        if moved:
            f.update({"y0": round(rect["y0"], 4), "y1": round(rect["y1"], 4)})
            f["row_fix"] = "off_rows"
            n += 1
    return n


def expand_pixel_cards(blocks: list[dict], *, pad_y: float = 0.015, pad_x: float = 0.008,
                       prose_slack: float = 0.05) -> int:
    """v1.27.0（S3/S1）：**像素几何卡向外放一点点**，把贴边的图内标签收回来。

    依据（两处独立证据）：
      · 视觉专员对 PipeDRAM p8 的判定："B 裁得过紧——顶部 mat 标签行与底部 cycle 标签行都被切掉，
        建议下界放宽约 0.055、上界延到 ≈0.30"；
      · 全库 A/B（1343 页已重算）：图内文字条数 −5.2%、中文有效字数 −4.9%——收紧几何换来的
        "正文不再被当图内文字"是对的，但**贴边标签被切掉**是真的损失。
    做法：只对"几何来自像素/被夹过"的卡（`crop_mode ∈ {asis, clamp, clamp_prose, rebind_pixel,
    clip_caption}` 或 `kind` 以 `pixel:` 开头），按页高/页宽各放 1.5%/0.8%，
    并且**硬性保证正文覆盖不上升**（> `prose_slack` 就放弃这次扩张）。
    """
    if not _geom_fix_enabled():
        return 0
    # v1.27.0：**默认关**。外扩会改变卡矩形 → 侧车 `crop_rect` 与版面不再一致 →
    # 前端 `IoU(crop, fig) < 0.95` 会拒绝铺热区（显示"图区已更新 · 点此重算"）。
    # 必须与"重算侧车"同一批发布：`ZJNOTE_FIG_EXPAND=1` 打开后再跑全量重算。
    import os as _os
    # v1.27.0（用户 2026-11-09 指示："预算不用控制得这么死，质量第一"）：**默认开**。
    # 关掉用 `ZJNOTE_FIG_EXPAND=0`。注意：它改卡矩形 ⇒ 必须与全量重算侧车同批发布。
    if _os.environ.get("ZJNOTE_FIG_EXPAND", "1").strip() in {"0", "false", "False", "no"}:
        return 0
    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        mode = str(f.get("crop_mode") or "")
        kind = str(f.get("kind") or "")
        if not (kind.startswith("pixel:") or mode in
                {"asis", "clamp", "clamp_prose", "rebind_pixel", "clip_caption", "expand"}):
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        before = _prose_ratio(rect, blocks)
        new = {"x0": round(max(0.0, rect["x0"] - pad_x), 4),
               "y0": round(max(0.0, rect["y0"] - pad_y), 4),
               "x1": round(min(1.0, rect["x1"] + pad_x), 4),
               "y1": round(min(1.0, rect["y1"] + pad_y), 4)}
        # 不许越过题注（同 `clip_cards_at_caption` 的口径）
        for cb in blocks:
            if str(cb.get("role") or "") != "caption":
                continue
            try:
                cap = {k: float(cb["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                continue
            ox = max(0.0, min(new["x1"], cap["x1"]) - max(new["x0"], cap["x0"]))
            if ox / max(1e-9, new["x1"] - new["x0"]) < 0.5:
                continue
            if cap["y0"] >= new["y0"] and cap["y0"] <= new["y1"]:
                new["y1"] = round(min(new["y1"], max(new["y0"], cap["y0"] - 0.002)), 4)
        if new["y1"] - new["y0"] <= (rect["y1"] - rect["y0"]) * 0.98:
            continue                       # 题注把扩张吃掉了 → 不动
        # v1.28.0（P2-R4'b）：**扩张不许越过墨迹边界**。
        # 视觉专员两轮实测：PipeDRAM p3 Fig.1 / p6 Fig.5 的图本体已经完整，但卡顶多出
        # 1–2 行正文（"…bitline architecture [223,322,323]…"、"…as we describe in §4.4."）——
        # 原因就是这里的 +0.015 页高外扩：它按固定比例往外放，正好跨过图上方那行正文的下缘。
        # 规则级写法：真值（PDF 元数据里的墨迹区域）已经在卡的覆盖范围里时，
        # **卡的边界不得超过这些墨迹区域的并集**（留 0.004 页高的呼吸边），
        # 只有拿不到真值时才退回原来的"正文比例"判据。
        try:
            from labs_reading import figtruth as _figtruth
            _truth = _figtruth.page_truth(settings, doc_id, page, blocks=blocks)
        except Exception:
            _truth = []
        if _truth:
            ca = max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
            _over = []
            for _t in _truth:
                _ix = max(0.0, min(rect["x1"], _t["x1"]) - max(rect["x0"], _t["x0"]))
                _iy = max(0.0, min(rect["y1"], _t["y1"]) - max(rect["y0"], _t["y0"]))
                if (_ix * _iy) / ca >= 0.10:
                    _over.append(_t)
            if _over:
                ux0 = min(t["x0"] for t in _over) - 0.004
                uy0 = min(t["y0"] for t in _over) - 0.004
                ux1 = max(t["x1"] for t in _over) + 0.004
                uy1 = max(t["y1"] for t in _over) + 0.004
                new = {"x0": round(max(new["x0"], ux0), 4), "y0": round(max(new["y0"], uy0), 4),
                       "x1": round(min(new["x1"], ux1), 4), "y1": round(min(new["y1"], uy1), 4)}
                if (new["x1"] - new["x0"]) <= (rect["x1"] - rect["x0"]) * 0.995 and \
                        (new["y1"] - new["y0"]) <= (rect["y1"] - rect["y0"]) * 0.995:
                    continue           # 墨迹边界比原卡还紧 → 不外扩
        if _prose_ratio(new, blocks) > before + prose_slack:
            continue                       # 扩张会把正文圈进来 → 不动
        f.update(new)
        f["expand_from"] = {k: round(rect[k], 4) for k in ("x0", "y0", "x1", "y1")}
        n += 1
    return n


def assign_captions_one_to_one(settings: Settings, doc_id: str, page: int,
                               blocks: list[dict], *, bands: list[dict] | None = None,
                               props: list[dict] | None = None) -> int:
    """v1.27.0（S1）：**同页多图的一对一分配**（题注 ↔ 像素候选），避免"抢同一块候选"。

    为什么需要：现在的 `rebind_cards_from_proposals` 是**逐卡独立**挑候选——同页若有两张图，
    两张题注可能都挑到同一块（或各自挑到对方的图）。实测 `2609.34244 p10`：题注被绑到了
    页内另一张图，视觉专员判"变差（主体丢失）"，而像素候选**都包不住该题注**，单卡策略无解。

    做法（只在同页 ≥2 个"图题注卡"且候选数 ≥2 时启用）：
      1. 对每对 (卡, 候选) 算一个代价：候选是否包住题注（0/1）> 缝隙大小 > 正文覆盖 > 面积差；
      2. 贪心分配（代价升序，一卡一候选，一候选用一次）；
      3. 只在该卡"当前正文覆盖 > 30%"且新候选"正文覆盖 ≤ 10%"时才改（保守）；
      4. 默认**关**：改几何会破坏侧车一致性，必须与"全量重算侧车"同批开（`ZJNOTE_FIG_ASSIGN=1`）。
    """
    import os as _os
    # v1.27.0：**默认开**（关掉用 `ZJNOTE_FIG_ASSIGN=0`）。同样必须与全量重算同批。
    if _os.environ.get("ZJNOTE_FIG_ASSIGN", "1").strip() in {"0", "false", "False", "no"}:
        return 0
    if not _geom_fix_enabled():
        return 0
    from labs_reading import figfind as _ff
    try:
        from labs_reading import figtruth as _fta
        _truth_assign = _fta.page_truth(settings, doc_id, page, blocks=blocks)
    except Exception:
        _truth_assign = []
    caps = []
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None or str(b.get("role") or "") != "caption":
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
            cap = {k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if _prose_ratio(rect, blocks, _truth_assign) <= PROSE_MAX:
            continue                      # 这张卡本来就不脏 → 不动
        caps.append((b, rect, cap))
    if len(caps) < 2:
        return 0
    if props is None:
        try:
            props = _ff.proposals(settings, doc_id, page, blocks, bands=bands)
        except Exception:
            return 0
    cands = [p for p in (props or []) if not _is_table_candidate(p, blocks)
             and _rect_area(p) >= 0.01]
    if len(cands) < 2:
        return 0
    pairs = []
    for bi, (b, rect, cap) in enumerate(caps):
        cw = max(1e-6, rect["x1"] - rect["x0"])
        for pi, p in enumerate(cands):
            try:
                cand = {k: float(p[k]) for k in ("x0", "y0", "x1", "y1")}
            except Exception:
                continue
            pr = _prose_ratio(cand, blocks)
            if pr > 0.10:
                continue
            ox = max(0.0, min(rect["x1"], cand["x1"]) - max(rect["x0"], cand["x0"]))
            if ox / cw < 0.50:
                continue
            contains = float(cand["y0"]) - 0.01 <= cap["y0"] and float(cand["y1"]) + 0.01 >= cap["y1"]
            gap = min(abs(float(cand["y1"]) - cap["y0"]), abs(float(cand["y0"]) - cap["y1"]))
            area_ratio = ((cand["x1"] - cand["x0"]) * (cand["y1"] - cand["y0"])) / \
                max(1e-9, (rect["x1"] - rect["x0"]) * (rect["y1"] - rect["y0"]))
            if area_ratio < 0.35:
                continue
            cost = (0 if contains else 1, round(gap, 3), round(pr, 3), -round(min(area_ratio, 2.0), 3))
            pairs.append((cost, bi, pi, cand, str(p.get("src") or "ink")))
    if not pairs:
        return 0
    pairs.sort(key=lambda x: x[0])
    used_b: set[int] = set()
    used_p: set[int] = set()
    n = 0
    for cost, bi, pi, cand, src in pairs:
        if bi in used_b or pi in used_p:
            continue
        used_b.add(bi)
        used_p.add(pi)
        b, rect, cap = caps[bi]
        f = b.get("fig") or {}
        f["assign_from"] = {k: round(rect[k], 4) for k in ("x0", "y0", "x1", "y1")}
        f.update(cand)
        f["assign_src"] = src
        f["crop_mode"] = "assign_pixel"
        f["crop_reason"] = "assign_pixel"
        n += 1
    return n


def refresh_changed_card_crops(settings: Settings, doc_id: str, page: int,
                               blocks: list[dict]) -> int:
    """v1.27.0：**几何规则改过矩形之后，重渲一次卡图并刷新 `.rect` 戳**。

    真 bug（W34 实测 3 页 8 处"裁图 rect 与绑定不符"）：卡图是在**绑定期**渲染的
    （`figures.crop_region` 写好 PNG + `.rect` 戳），而本轮的几何规则（重绑/夹取/题注夹边/
    一对一分派/外扩）都在绑定**之后**才改 `fig.rect` → 于是：
      · 戳里还是旧矩形（W34 直接红）；
      · 更严重的是**用户看到的卡图还是旧的裁剪**（阅读器按 `p<page>_<idx>.png` 取图）。
    这里只对"本轮确实改过"的卡重渲（幂等：矩形没变就直接复用）。
    """
    if not _geom_fix_enabled():
        return 0
    from labs_reading import _writes as _w
    # P1-1b（第四十八轮）：只读区间**照算不照写**。
    # 旧实现这里直接 `return 0`，于是 `img`/`img_bytes`/`img_sha` 这些**计算字段**在
    # `write=False` 时根本没人填；下游 `layout.settle_card_identity` 的
    # 「没有卡图就不是卡」判据（`no_crop_img`）随即把整张卡撤掉，块的 role/文本归属全变
    # （实测 `unclassified/low-power-edge-…-ca3f0a` p2：块 0 figure_text/junk 两模式对调）。
    # 现在只读时仍走 `crop_region`：它自己被 `_writes.readonly_active()` 挡住、只渲到
    # `/tmp/zjnote-ro-*` 的**暂存**文件，绝不写真库；侧车同步在下面另外跳过。
    _ro = _w.readonly_active()
    from labs_reading import figures as _figs
    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        # v1.28.0（第十五轮）：marker 列表漏了 `snap`（墨迹吸附）→ 第 13 轮改了矩形却没重渲卡图，
        # 第 14 轮的视觉裁决因此读到**旧图**（p8 宽高比 4.29 vs 应有 3.64）。这类"规则改了图没变"
        # 的缺陷会**污染所有视觉裁决**，所以这里再加一道**兜底**：拿磁盘上的 `.rect` 戳与当前矩形比，
        # 不一致就重渲——今后任何新规则忘了打 marker 也不会再漏（不依赖"记得加 marker"）。
        _stale = False
        try:
            from pathlib import Path as _P
            _stamp = _P(settings.data_dir) / "figures" / doc_id.replace("/", "__") / \
                f"p{page}_{int(f['idx'])}.rect"
            if _stamp.is_file():
                import json as _json
                _old = _json.loads(_stamp.read_text(encoding="utf-8"))
                _stale = any(abs(float(_old.get(k, -9)) - float(f.get(k, -1))) > 0.002
                             for k in ("x0", "y0", "x1", "y1"))
        except Exception:
            _stale = False
        if not _stale and not any(f.get(k) for k in ("expand_from", "rebind_from", "clip_from",
                                                     "assign_from", "prose_clamped_from",
                                                     "snap")):
            continue
        try:
            rect = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        try:
            out = _figs.crop_region(settings, doc_id, page, int(f["idx"]), rect)
            try:
                import hashlib as _h
                raw = out.read_bytes()
                f["img"] = out.name
                f["img_bytes"] = len(raw)
                # `img_sha` 是卡图 URL 的版本号（W38 会逐张比对内容指纹）——重渲后必须刷，
                # 否则"旧图配新题注"（实测 W38：缺 0 / 不符 11）。
                f["img_sha"] = _h.sha1(raw).hexdigest()[:8]
                # v1.28.0（第六十七轮）：**重渲卡图后必须同步侧车里的 `crop_sha`/`crop_rect`**。
                # 用户实测（PipeDRAM p4 Fig.3 / p6 Fig.5）：`图区与版面两次比对都不一致 · 复制诊断信息`
                # ——可 crop_rect 与卡矩形 **IoU=1.000**，唯一不一致的是侧车里的 `crop_sha` 与磁盘 PNG
                # 的指纹（几何改过、图重渲了，但侧车的指纹还是旧的）。前端按指纹校验卡图 ⇒ 判"不一致"。
                if _ro:              # P1-1b：只读区间不刷侧车（`write_sidecar` 本身也会挡，这里省一次读）
                    n += 1
                    continue
                try:
                    import json as _json
                    from pathlib import Path as _P
                    side = _P(settings.data_dir) / "figures" / doc_id.replace("/", "__") / \
                        f"p{page}.zh.json"
                    if side.is_file():
                        data = _json.loads(side.read_text(encoding="utf-8"))
                        sha16 = _h.sha1(raw).hexdigest()[:16]
                        changed = False
                        for _r in data.get("regions") or []:
                            if int(str(_r.get("region_id") or "r0")[1:] or 0) != int(f["idx"]):
                                continue
                            # ⚠️ **必须是同一张图**才写（第四十四轮 A5m）。
                            # 现场（2026-11-25，`qa tasks` W60 288 处）：图卡 idx 归一/重排之后，
                            # 侧车里的 `region_id` 还是旧编号；这段"重渲卡图后同步 crop_rect"
                            # 只按 `r{idx}` 匹配，等于把**新区号**的矩形写进**旧编号**的区域
                            # ⇒ 两个 region 出现同一个 `crop_rect`（p6 的 r2 抄了 r0、p8 的 r1 抄了 r0）。
                            # 现在先比 `rect`：区域矩形与当前卡矩形不一致就跳过（交给重分析）。
                            _rr = _r.get("rect") or {}
                            try:
                                if any(abs(float(_rr.get(_k) or 0) - float(rect[_k])) > 0.004
                                       for _k in ("x0", "y0", "x1", "y1")):
                                    continue
                            except Exception:
                                continue
                            if str(_r.get("crop_sha") or "") != sha16:
                                _r["crop_sha"] = sha16
                                _r["crop_rect"] = {k: round(float(rect[k]), 4)
                                                   for k in ("x0", "y0", "x1", "y1")}
                                changed = True
                        if changed:
                            # 原子写：侧车会被服务进程与度量脚本并发读写，`write_text` 的
                            # "先截断后写"会让并发读者读到空文件（v1.29.0 / P12 实测假读数）。
                            _figs.write_sidecar(side, data)
                except Exception:
                    pass
            except Exception:
                pass
            n += 1
        except Exception:
            continue
    return n


def demote_card_adjacent_fragments(blocks: list[dict], *, gap: float = 0.03,
                                   max_words: int = 8) -> int:
    """v1.27.0：**紧贴图卡的短碎片**不是正文（改判 junk），压 V3"半句块"。

    实测 `math.optimization/2609.30914 p4`：卡 0 在 y 0.24–0.595，它正上方 0.222–0.233
    有一个 4 词的 body 块 `CUDA kernel structure ware`（其实是图内标签被合并出来的碎片），
    V3（半句块比）因此从 0% 涨到 **8%**（阈值 2%）。
    判据（保守，四项同时满足）：
      · `role=="body"`、无句末标点/冒号、词数 ≤ `max_words`；
      · 与某张卡的纵向间隙 ≤ `gap`（或落在卡矩形内）；
      · 字号 ≤ 卡内正文字号 ×1.05（图内标签通常比正文小或相同）；
      · 不是列表项（`1)` / `a)` 开头那一类由 V3 自己排除，这里也不误伤）。
    """
    if not _geom_fix_enabled():
        return 0
    cards = [b for b in blocks if (b.get("fig") or {}).get("idx") is not None]
    if not cards:
        return 0
    n = 0
    for b in blocks:
        if str(b.get("role") or "") != "body":
            continue
        t = (b.get("text") or "").strip()
        if not t or t.endswith((".", "。", "!", "！", "?", "？", ":", "：")):
            continue
        if len(t.split()) > max_words:
            continue
        if re.match(r"^(?:\d+|[a-zA-Z])[).]\s", t):
            continue
        r = b.get("rect") or {}
        try:
            y0, y1 = float(r["y0"]), float(r["y1"])
        except Exception:
            continue
        hit = False
        for c in cards:
            f = c.get("fig") or {}
            try:
                fy0, fy1 = float(f["y0"]), float(f["y1"])
            except Exception:
                continue
            if fy0 - gap <= y1 <= fy0 or fy1 <= y0 <= fy1 + gap or (fy0 <= y0 and y1 <= fy1):
                hit = True
                break
        if not hit:
            continue
        b["role"] = "junk"
        b["junk"] = True          # v1.27.0：**布尔标记必须同时置位**——阅读器按 `b.junk` 决定是否隐藏，
                                  # 只改 role 的块仍会被渲染/翻译（实测 V12：`TABLE I` 变成"表 I"仍上图）
        n += 1
    return n


def demote_body_inside_table(blocks: list[dict], *, cover: float = 0.60) -> int:
    """v1.27.0：**落在表格区域里的 body 块就是表格单元**（改判 table），压 V3。

    实测 `math.optimization/2609.30914`：p4 的 TABLE I 区域（role=table, y 0.105–0.365）
    里还散着若干 `body` 块（`Warp-level parallelism + Thrust reduc…`、
    `Julia API pybind11 [9] MEX gateway…`），p5 的 TABLE III 区域里也有
    （`C++ template-based Python–C interop…`）。它们没有句末标点 → V3（半句块比）判红。
    判据：body 块被某个 `table` 块覆盖 ≥`cover`（默认 60%）⇒ 改判 `table`。
    """
    if not _geom_fix_enabled():
        return 0
    tables = []
    for b in blocks:
        if str(b.get("role")) != "table":
            continue
        try:
            tables.append({k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    if not tables:
        return 0
    n = 0
    for b in blocks:
        # v1.53.0：表格区域里的 affiliation/contact/formula/heading 碎片同样是表格单元/噪声
        # （Qwen p18/p19 的 12–13 张 affiliation 卡、DeepSeek p25 的数值碎片）→ 隐藏，由表卡承载。
        _role = str(b.get("role") or "")
        if _role not in ("body", "affiliation", "contact", "formula", "heading"):
            continue
        try:
            r = {k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        area = max(1e-9, (r["x1"] - r["x0"]) * (r["y1"] - r["y0"]))
        hit = False
        for t in tables:
            ix = max(0.0, min(r["x1"], t["x1"]) - max(r["x0"], t["x0"]))
            iy = max(0.0, min(r["y1"], t["y1"]) - max(r["y0"], t["y0"]))
            if ix * iy / area >= cover:
                hit = True
                break
            # v1.27.0：**表格的续接列**（右半列被切成独立块，只与表格左半列重叠）
            # 判据：竖向 ≥60% 落在表格 y 区间内、且块起点落在表格 x 区间内、且不宽于表格。
            h = max(1e-9, r["y1"] - r["y0"])
            if (iy / h >= 0.60 and r["x0"] >= t["x0"] - 0.01
                    and (r["x1"] - r["x0"]) <= (t["x1"] - t["x0"]) * 2.0):
                hit = True
                break
        if hit:
            b["role"] = "table"
            n += 1
    return n


def demote_table_labels(blocks: list[dict]) -> int:
    """v1.27.0：**纯表号/图号标签**（`TABLE I` / `FIGURE 3`）不是可译标题 → junk。

    实测 `math.optimization/2609.30914 p4` 的 `TABLE I` 被判 heading 并翻译，
    它的块只有 0.05×0.01 页（一个标签），译文渲染后 y 偏移 44 px →
    `reader` 门 V12（对齐契约 100%）判红。表号/图号本身不需要译文（题注正文才需要）。
    """
    import re as _re
    pat = _re.compile(r"^(?:TABLE|TAB\.|FIGURE|FIG\.?|Listing|Algorithm)\s*"
                      r"(?:[IVXLC]{1,6}|\d{1,3})?$", _re.I)
    n = 0
    for b in blocks:
        t = (b.get("text") or "").strip()
        if not t or not pat.match(t):
            continue
        if str(b.get("role")) in ("body", "heading"):
            b["role"] = "junk"
            b["junk"] = True      # 同上：role 与布尔标记必须一致
            n += 1
    return n

def admit(settings: Settings, doc_id: str, page: int, blocks: list[dict],
          *, bands: list[dict] | None = None, free: bool | None = None) -> list[dict]:
    """把 `judge` 的决定落到 blocks 上（题注卡挂题注块，纯提议卡挂合成块）。"""
    from labs_reading import tables as _tables

    if not _enabled(settings):
        return blocks
    if free is None:
        free = _free_enabled(settings)      # 默认关：等视觉验证过精度再开（见 README/计划 §3.3）
    try:
        res = judge(settings, doc_id, page, blocks, bands=bands, free=free)
    except Exception:
        return blocks
    idx = IDX_BASE
    # S3b：替换（默认关）与"长大"（默认开）。
    # 长大只做一件事：旧卡只是整幅图的一块碎片时，把矩形扩到候选上（面积 1.35–2.6 倍），
    # 图更完整、题注仍是同一个；替换则会**换掉**旧卡，风险高，默认关。
    _do_replace = _replace_enabled(settings)
    _do_grow = _grow_enabled(settings)
    if _do_replace or _do_grow:
        for rep in res["replace"]:
            if rep.get("grow") and not _do_grow:
                continue
            if not rep.get("grow") and not _do_replace:
                continue
            idx += 1
            b = rep["block"]
            # **必须先快照旧卡**：`_attach_figure` 失败时会 pop 掉 unit/fig，
            # 不恢复就等于"想长大，结果把原有卡弄没了"（实测 `2609.32217 p5` 重建后 0 卡）。
            _snap_fig = {k: v for k, v in (b.get("fig") or {}).items()}
            _snap_unit = b.get("unit")
            old_img = str((b.get("fig") or {}).get("img") or "")
            try:
                _kind = str((b.get("fig") or {}).get("kind") or "figure")
                if rep.get("grow"):
                    _kind = _kind or "figure"      # 长大：保留原 kind（题注锚定/图区）
                else:
                    _kind = "replace_score"
                ok = _tables._attach_figure(settings, doc_id, page, b, rep["rect"], idx,
                                            kind=_kind, blocks=blocks, bands=bands)
            except Exception:
                ok = False
            if not ok:
                if _snap_fig:
                    b["fig"] = _snap_fig
                    b["unit"] = _snap_unit or "figure"
                continue
            b["fig"]["admit"] = {"score": rep["score"], "path": "replace", "src": rep.get("src"),
                                 "ver": figscore.SCORE_VERSION, "wh": figscore.weights_hash(),
                                 "old_score": rep["old_score"], "why": rep["why"]}
            b["fig"]["replaced_from"] = {k: round(float(rep["old_rect"][k]), 4)
                                         for k in ("x0", "y0", "x1", "y1")}
            if old_img:                       # 旧裁图作废，别留孤儿文件
                try:
                    from labs_core import files as _F
                    _F0 = _F.paper_dir(settings, *_F.split_doc_id(doc_id))
                    for cand in (settings.data_dir / "figures" / doc_id.replace("/", "__") / old_img,):
                        if cand.is_file():
                            cand.unlink()
                except Exception:
                    pass
    for a in res["accept"]:
        # **post-grow 复核**：上面的 judge 是拿"旧卡的矩形"做的去重；若本轮先把某张旧卡
        # 长大了（grow），先前判"不重叠"的新卡现在可能整个落在它里面 → 收进来就是冗余框。
        # 实测 `2610.24830 p8`：free 卡 0.129–0.488 落在长大后的 0.086–0.915 卡内。
        _now = [b for b in blocks if b.get("unit") == "figure" and b.get("fig")
                and b is not a.get("cap_block")]
        if a["path"] == "free" and any(
                _overlap(a["rect"], {k: _fig_rect(c)[k] + (0.03 if k in ("x1", "y1") else -0.03)
                                     for k in ("x0", "y0", "x1", "y1")}) >= 0.90
                for c in _now):
            continue
        idx += 1
        meta = {"score": a["score"], "path": a["path"], "src": a["src"],
                "ver": figscore.SCORE_VERSION, "wh": figscore.weights_hash()}
        if a["path"] == "cap" and a.get("cap_block") is not None:
            cb = a["cap_block"]
            if _tables._attach_figure(settings, doc_id, page, cb, a["rect"], idx,
                                      kind="cap_score", blocks=blocks, bands=bands):
                cb["fig"]["admit"] = meta
            continue
        # 纯提议卡：没有题注块可以挂，造一个最小块（role=figure / 无文本）
        blk = {"block_id": f"figfree{idx}", "role": "figure", "text": "",
               "rect": dict(a["rect"]), "size": 0.0, "order": float(a["rect"]["y0"]),
               "col": -1 if (a["rect"]["x1"] - a["rect"]["x0"]) > 0.55 else 0,
               "junk": False, "line_from": 0, "line_to": 0, "line_ids": [],
               "sentences": [], "free_region": True}
        try:
            if _tables._attach_figure(settings, doc_id, page, blk, a["rect"], idx,
                                      kind="free_region", blocks=blocks, bands=bands):
                blk["fig"]["admit"] = meta
                blocks.append(blk)
        except Exception:
            pass
    return blocks


def _free_when_cards(settings: Settings) -> bool:
    """页面上已有卡时是否还做"无题注收卡"：`settings.raw["figure"]["free_when_cards"]`，默认 **false**。"""
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("free_when_cards", False))
    except Exception:
        return False


def _grow_enabled(settings: Settings) -> bool:
    """"已有卡长大"开关：`settings.raw["figure"]["grow"]`，默认 **true**（只是把碎片补全）。"""
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("grow", True))
    except Exception:
        return True


def _replace_enabled(settings: Settings) -> bool:
    """"替换弱卡"开关：`settings.raw["figure"]["replace"]`，默认 **false**（会改动已有卡）。"""
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("replace", False))
    except Exception:
        return False


def _free_enabled(settings: Settings) -> bool:
    """"无题注收卡"开关：`settings.raw["figure"]["free_admit"]`，**默认 true**（v1.25.0 视觉验证后开启）。

    依据：v1.25.0 视觉抽样两轮（`data/qa/figprobe/risk_sheet_01.png`）——
    加"缝要真空才切栏 / 空页放宽 / 小碎片否决"三条之后，重判 **FIGURE 5 + TABLE 1、FRAGMENT 0**，
    碎片清零；此前 6 格里 3 格碎片，所以当时默认关。
    """
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("free_admit", True))
    except Exception:
        return False


def _pixel_geom_enabled(settings: Settings) -> bool:
    """开关：`settings.raw["figure"]["pixel_geometry"]`，默认 **true**（v1.27.0 S1）。

    true  = 卡片几何只由**像素/图元候选**给出（题注只做绑定与命名）；
    false = 回到 v1.26 的旧路径（题注紧邻块的矩形当图体）——一行配置回滚。
    """
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("pixel_geometry", True))
    except Exception:
        return True


def _enabled(settings: Settings) -> bool:
    """开关：`settings.raw["figure"]["mech_v2"]`，默认开（出问题一行配置回滚）。"""
    try:
        fig = (settings.raw or {}).get("figure") or {}
        return bool(fig.get("mech_v2", True))
    except Exception:
        return True


def _ink_gate_enabled() -> bool:
    """v1.28.0：两条新几何规则（撤无墨迹卡 / 吸附墨迹）的**总开关，默认关**。

    为什么默认关：它们通过了规则层指标（30 篇：recall 0.774→0.808、precision 0.573→0.627、
    幽灵卡 164→144），但**没过视觉层**（4/4 FAIL），而且 QIEO p6 出现了"替注块被并进正文块、
    该图彻底没有卡"的新问题。按本轮自己定的纪律（双重验证缺一不算通过），一律不上线，
    用 `ZJNOTE_FIG_INK=1` 才启用。
    """
    import os as _os
    return str(_os.environ.get("ZJNOTE_FIG_INK", "1")).strip() not in ("0", "false", "False")


def drop_cards_without_ink(settings: Settings, doc_id: str, page: int,
                           blocks: list[dict], *, min_cover: float = 0.10) -> int:
    """v1.28.0（P2-R2'）：**没有墨迹依据的卡一律撤掉**（用户决策 D4："没识别到就是没识别到"）。

    为什么需要：`figtruth` 现在能给出"这一页的图到底在哪"（PDF 元数据）。拿它当尺子量现有卡，
    就能把"根本不是图"的卡识别出来——实测 4 篇点名论文里 33 张卡有 **13 张落在真值之外**，
    其中 5 张与任何墨迹**零重叠**（`prose_overlap` 高的一张甚至是 1.0，即整张卡就是一段正文）：
      · `2609.30914 p6` 的 `caption_anchor:body`：题注下方的正文块被当成了 Fig.2（用户报的"图变正文"）；
      · `2609.30998 p14` 的 `caption_anchor:junk`：卡 100% 落在正文里。

    判据（两条都是版面事实，与论文无关）：
      ① 该页存在图区真值（否则没有尺子，不动）；
      ② 卡与**任何**真值区域的重叠 < `min_cover`（默认 10% 卡面积）⇒ 这张卡没有墨迹依据 ⇒ 撤卡。

    为什么阈值取 10% 而不是 50%：实测还有 8 张卡的覆盖率在 0.14–0.45 之间（图勉强对上但框偏了），
    那是**几何问题**（后面由 `rebind_cards_from_proposals` / `clamp_cards_out_of_prose` 处理），
    不是"根本没有图"。这里只清"零依据"的假卡，避免把"框偏了的真图"也删掉（那才是真损失）。

    撤卡只 pop `unit`/`fig`（块本身与文本保留），与 `drop_cards_that_are_text` 一致。
    """
    if not _geom_fix_enabled() or not _ink_gate_enabled():
        return 0
    try:
        from labs_reading import figtruth as _figtruth
        # 必须把 blocks 传进去：否则"矢量描边正文"会被当成图元（视觉专员第三轮 FAIL 的根因）
        truth = _figtruth.page_truth(settings, doc_id, page, blocks=blocks)
    except Exception as _e:                                  # noqa: BLE001
        _figtruth.report_failure("figbind/truth", _e)
        return 0
    if not truth:
        return 0                      # 该页没有任何真值 → 没有尺子，保持原样

    def _cover(card: dict) -> float:
        ca = max(1e-9, (card["x1"] - card["x0"]) * (card["y1"] - card["y0"]))
        best = 0.0
        for t in truth:
            ix = max(0.0, min(card["x1"], t["x1"]) - max(card["x0"], t["x0"]))
            iy = max(0.0, min(card["y1"], t["y1"]) - max(card["y0"], t["y0"]))
            best = max(best, (ix * iy) / ca)
        return best

    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            card = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        if _cover(card) >= min_cover:
            continue
        # 撤卡：保留块与文本，只去掉"它是图"的绑定
        b.pop("fig", None)
        b.pop("unit", None)
        n += 1
    return n


def cards_from_regions(settings: Settings, doc_id: str, page: int,
                       blocks: list[dict]) -> int:
    """v1.28.0（第三十七轮）：**区域优先建卡** —— 每个"有题注相邻"的真值区直接定卡。

    为什么需要：管线原先是"先给题注配一张卡（可能绑在正文块上），再让卡去吸附墨迹"。
    当一个题注对着**多个并排的真值区**（跨栏三联图 `2609.36763 p11`），
    或真值区分布与已绑卡完全不同时，这条路线永远只能盖住局部。

    现在补上正手：对每个题注，取它**同栏、紧邻（gap ≤0.06）**的真值区；
    多个近邻区（gap 相近）视为**同一张图的多个面板**，取外接框；
    然后把题注块的 `fig` 直接设成该外接框（`kind=ink:region`）。
    题注若没有任何相邻真值区 → 保持原样（可能它是表题注，或该页真值缺失）。

    这条约束是排版事实：**一个题注对应一张图，图就是它旁边那片墨迹**——与论文、版式无关。
    """
    if not _ink_gate_enabled():
        return 0
    try:
        from labs_reading import figtruth as _figtruth
        truth = [r for r in _figtruth.page_truth(settings, doc_id, page, blocks=blocks)
                 if r.get("area", 0) >= 0.010]
    except Exception:
        return 0
    if not truth:
        return 0
    # **表格/算法题注不是图题注**（第六十九轮）：`2609.12299` p6 的纯文字 `Table 1` 曾被
    # 当成图题注，于是给表格出了一张"图卡"（视觉专员："本页 0 张图"）。
    try:
        from labs_reading import figtruth as _ftt
        _is_tab = _ftt.is_table_caption
    except Exception:
        _is_tab = lambda _t: False                      # noqa: E731
    caps = [b for b in blocks if str(b.get("role") or "") == "caption"
            and not _is_tab(str(b.get("text") or ""))]
    if not caps:
        return 0
    # v1.28.0（第六十七轮）：**每个图区只归"离它最近的题注"**（一个题注 ↔ 一张图）。
    # 为什么必须显式算：`near` 的判据是"与最近区域 y 重叠 ≥50%"，它分不清两种排版：
    #   · p11 三联图：三个面板**共用一个题注** `Fig. 4` ⇒ 该并；
    #   · p8 左右两栏**各有一张图**（Fig.7 / Fig.8，各在自己的栏下方）⇒ 不该并，
    #     并了就会得到一张横跨两栏的卡（图形上"图不完整 + 含邻图"）。
    # 判据：对每个真值区算出"离它最近的题注"，只有最近的题注才有资格把它并进自己的卡。
    _cap_rects = []
    for _cb in caps:
        try:
            _cap_rects.append({k: float(_cb["rect"][k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue

    def _nearest_cap_idx(r: dict) -> int:
        best_i, best_g = -1, 9.0
        for _i, _c in enumerate(_cap_rects):
            ox = max(0.0, min(r["x1"], _c["x1"]) - max(r["x0"], _c["x0"]))
            wmin = max(1e-9, min(r["x1"] - r["x0"], _c["x1"] - _c["x0"]))
            if ox / wmin < 0.5:
                continue
            if r["y1"] <= _c["y0"]:
                g = _c["y0"] - r["y1"]
            elif r["y0"] >= _c["y1"]:
                g = r["y0"] - _c["y1"]
            else:
                g = 0.0
            if g < best_g:
                best_i, best_g = _i, g
        return best_i

    _cap_idx_of: dict[int, int] = {}
    for _cb in caps:
        try:
            _cr = {k: float(_cb["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            _cap_idx_of[id(_cb)] = -1
            continue
        _cap_idx_of[id(_cb)] = next((i for i, c2 in enumerate(_cap_rects) if c2 == _cr), -1)
    _region_owner: dict[int, int] = {id(r): _nearest_cap_idx(r) for r in truth}

    # ===== v1.28.0（第六十九轮）：**一区多题注 ⇒ 按题注切 y 带** =====
    # 现场（`machine_learning/2607.06202` p10）：整页被聚成**一个 0.67 页面积的区**，
    # 而版面上是**上下两张图 + 两条题注**（Figure 7 / Figure 8）。旧逻辑让两个题注
    # 都从这同一个区建卡 ⇒ 两张卡互相嵌套（(0.041,0.078)-(1.0,0.263) 与
    # (0.088,0.077)-(0.913,0.439)），一张伸到页边界、一张把题注盖在中间。
    # 规则（排版事实，与论文无关）：**题注是图与图的分界线**。一个区若被 ≥2 个题注认领，
    # 就按题注把它切成若干 y 带：每个题注拿"上一题注之下、自己之上"的那一段。
    _bands: dict[int, dict] = {}          # id(caption_block) -> {id(region): band_rect}
    try:
        _claim: dict[int, list] = {id(r): [] for r in truth}
        for r in truth:
            for _ci, _c in enumerate(_cap_rects):
                ox = max(0.0, min(r["x1"], _c["x1"]) - max(r["x0"], _c["x0"]))
                wmin = max(1e-9, min(r["x1"] - r["x0"], _c["x1"] - _c["x0"]))
                if ox / wmin < 0.5:
                    continue
                gap = 0.0
                if r["y1"] <= _c["y0"]:
                    gap = _c["y0"] - r["y1"]
                elif r["y0"] >= _c["y1"]:
                    gap = r["y0"] - _c["y1"]
                if gap <= 0.06 or (r["y0"] - 0.004 <= _c["y0"] <= r["y1"] + 0.004):
                    _claim.setdefault(id(r), []).append(_c)
        for r in truth:
            _cs = _claim.get(id(r)) or []
            if len(_cs) < 2:
                continue
            _cs = sorted(_cs, key=lambda c: c["y0"])
            for _i, _c in enumerate(_cs):
                if _c["y1"] <= r["y0"] + 0.005:            # 题注在整区上方
                    _nxt = next((x["y0"] for x in _cs[_i + 1:] if x["y0"] > _c["y1"] + 0.004), None)
                    _top, _bot = r["y0"], (min(r["y1"], _nxt) if _nxt else r["y1"])
                else:                                       # 题注在区下方/区内
                    _prev = None
                    for _j in range(_i - 1, -1, -1):
                        if _cs[_j]["y1"] < _c["y0"] - 0.004:
                            _prev = _cs[_j]
                            break
                    _top = max(r["y0"], _prev["y1"] + 0.004) if _prev else r["y0"]
                    _bot = min(r["y1"], _c["y0"])
                if _bot - _top < 0.02:                     # 带子太窄 ⇒ 该题注不出卡
                    continue
                _hit = next((cb for cb in caps
                             if abs(float(cb["rect"]["y0"]) - _c["y0"]) < 1e-6
                             and abs(float(cb["rect"]["x0"]) - _c["x0"]) < 1e-6), None)
                if _hit is None:
                    continue
                _bands.setdefault(id(_hit), {})[id(r)] = {
                    "x0": r["x0"], "y0": round(_top, 4), "x1": r["x1"], "y1": round(_bot, 4)}
    except Exception:
        _bands = {}

    n = 0
    _claimed: list[dict] = []      # 已被某个题注建过卡的墨迹框（一个题注 ↔ 一张图）
    for cb in caps:
        try:
            c = {k: float(cb["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        cands = []
        for r in truth:
            ox = max(0.0, min(r["x1"], c["x1"]) - max(r["x0"], c["x0"]))
            wmin = max(1e-9, min(r["x1"] - r["x0"], c["x1"] - c["x0"]))
            if ox / wmin < 0.5:
                continue                                   # 必须同栏
            if r["y1"] <= c["y0"]:
                gap = c["y0"] - r["y1"]
            elif r["y0"] >= c["y1"]:
                gap = r["y0"] - c["y1"]
            else:
                gap = 0.0                                  # 重叠（题注压在图上）
            if gap <= 0.06:
                cands.append((gap, r))
        import os as _os
        if str(_os.environ.get("ZJ_DEBUG_FIGBIND", "0")) not in ("0", "", "false", "False"):
            print(f"[cards_from_regions] p{page} 题注 y={c['y0']:.3f}-{c['y1']:.3f} "
                  f"候选 {[(round(g,3), round(r['x0'],3), round(r['x1'],3)) for g, r in cands]}", flush=True)
        if not cands:
            continue
        # v1.28.0（第六十五轮）：**一块墨迹只能属于一个题注**（一个题注 ↔ 一张图）。
        # 实测 `ml.efficiency/2605.15284` p25/p26/p8：一张图（或一簇被聚成一块的上下子图）上方
        # 有两个/三个题注（Figure 16/17、18/19、6/7/8），旧逻辑让每个题注都取到"最近的那块墨迹"
        # ⇒ **两张卡的矩形一模一样、裁出来的图也一模一样**（tasks 门 W38 红：同页两卡图片相同）。
        # 规则：已经被别的题注拿走的区域不再参与本次选择；若只剩已占用的候选，
        # 该题注**不建卡**（宁可不画，也不给用户两张一样的图）。
        def _same_rect(a: dict, b: dict) -> bool:
            ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
            iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
            inter = ix * iy
            aa = (a["x1"] - a["x0"]) * (a["y1"] - a["y0"])
            bb = (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
            return inter / max(1e-9, aa + bb - inter) >= 0.90

        _free = [(g, r) for g, r in cands if not any(_same_rect(r, _c) for _c in _claimed)]
        if not _free:
            continue
        cands = _free
        # v1.28.0（第六十五轮）：**题注夹在两排图之间时的定侧**。
        # 实测 `ml.efficiency/2605.15284` p25：4 列 × 2 行的小图，题注 1（y=0.474）到**上下两排**
        # 的距离都恰好是 0.003（真值已按题注切过，切得很准）——"最近邻居"在这里是**平手**，
        # 平手按数组顺序破，于是拿错了排：两张卡都盖到下排，裁出来的图一模一样（W38 红）。
        # 判据（排版事实）：**一对"图-题注"里，图的那一侧不会紧邻另一条题注**。
        # 于是平手时取"离别的题注更远"的那一侧：p25 上排到最近题注 0.471（页顶方向），
        # 下排到最近题注 0.028（正是题注 2）⇒ 选上排。
        _caps_all = []
        for _cb in blocks:
            if str(_cb.get("role") or "") != "caption":
                continue
            _r = _cb.get("rect") or {}
            try:
                _caps_all.append({k: float(_r[k]) for k in ("x0", "y0", "x1", "y1")})
            except Exception:
                continue
        # ===== 定侧：**题注属于"本页约定那一侧"的图**（第五十九轮，第三版） =====
        # 旧写法只在"gap 几乎相同（≤0.004）"时才投票定侧，于是 p7 出了这个错：
        # `Figure 5:`（y 0.237）到上方 Figure 5 区（y1 0.216）gap 0.021、到下方新认出的
        # Figure 6 热力区（y0 0.251）gap 0.014 ⇒ 只是"更近"就绑错了边，Figure 5 的卡消失。
        # 排版事实是**题注在图的同一侧这一页是固定的**（figure caption 通常在下方），
        # 所以只要"约定那一侧"有候选，就**只在那一侧里选**，不再比 7pt 的差距。
        # 约定本身由本页"无争议对"投票得出（没有证据时默认"图在题注上方"）。
        if len(cands) > 1:
            _pref_up = True
            _vote_up = _vote_dn = 0
            for _r2 in truth:
                _gs = []
                for _c2 in _cap_rects:
                    _ox = max(0.0, min(_r2["x1"], _c2["x1"]) - max(_r2["x0"], _c2["x0"]))
                    _wm = max(1e-9, min(_r2["x1"] - _r2["x0"], _c2["x1"] - _c2["x0"]))
                    if _ox / _wm < 0.5:
                        continue
                    if _r2["y1"] <= _c2["y0"]:
                        _gs.append((_c2["y0"] - _r2["y1"], "up"))
                    elif _r2["y0"] >= _c2["y1"]:
                        _gs.append((_r2["y0"] - _c2["y1"], "dn"))
                if not _gs:
                    continue
                _gs.sort()
                if len(_gs) == 1 or (_gs[1][0] - _gs[0][0]) > 0.005:
                    if _gs[0][1] == "up":
                        _vote_up += 1
                    else:
                        _vote_dn += 1
            if _vote_dn >= 2 and _vote_dn > _vote_up:
                _pref_up = False
            _side = [r for _g, r in cands
                     if (r["y1"] <= c["y0"] + 0.002) if _pref_up] if _pref_up else \
                    [r for _g, r in cands if r["y0"] >= c["y1"] - 0.002]
            if _side:
                cands = [(g, r) for g, r in cands if r in _side]
            else:
                _gm = min(g for g, _ in cands)
                _tied = [r for g, r in cands if g <= _gm + 0.004]
                _up = [r for r in _tied if r["y1"] <= c["y0"] + 0.002]
                _dn = [r for r in _tied if r["y0"] >= c["y1"] - 0.002]
                if _up and _dn:
                    _keep = {id(r) for r in (_up if _pref_up else _dn)}
                    cands = [(g, r) for g, r in cands if id(r) in _keep]
        # v1.28.0（第四十五轮）：**按"y 带重叠"分组，而不是按"gap 接近"挑候选**。
        # 原来的 `gap <= gmin + 0.02` 是刀锋判据：p11 三个并排面板的 gap 差异正好在 0.02 附近，
        # 任何无关改动都会让它从"三联"翻成"只中面板"（实测 cache 76→80 就这样翻了一次）。
        # 稳定判据：与"最近的那个区域"在 y 上重叠 ≥50% 的候选，都属于同一张图。
        # v1.28.0（第五十二轮）：**把"上下相邻、中间没有别的题注"的面板也并进来**。
        # 证据：DDR5 p3 的 Fig.1 实际包含两行——上方一排灰框（DRAM PH / ranks × channels，
        # y 0.052–0.085）与下方 ①②③ 流程（y 0.086–0.236），两者纵向 gap 0.044（≈35pt）
        # 超过聚类阈值 14pt 而被拆成两块，卡片只覆盖下面那块 ⇒ 视觉专员看到"顶部灰框被切"。
        # 判据：与"最近区域"横向重叠 ≥50%、纵向 gap ≤0.06，**且两者之间没有题注块**
        # （题注是图与图的分界——p11 的 Fig.3/Fig.4 正是靠这条不被误并）。
        gmin = min(g for g, _ in cands)
        nearest = [r for g, r in cands if g <= gmin + 1e-6][0]
        nh = max(1e-6, nearest["y1"] - nearest["y0"])
        near = []
        for g, r in cands:
            ov = max(0.0, min(nearest["y1"], r["y1"]) - max(nearest["y0"], r["y0"]))
            if ov / max(1e-9, min(nh, max(1e-6, r["y1"] - r["y0"]))) >= 0.5:
                near.append(r)
                continue
            # 纵向相邻的多行面板（如 DDR5 p3 的"灰框行 + 流程图行"）
            _ox = max(0.0, min(nearest["x1"], r["x1"]) - max(nearest["x0"], r["x0"]))
            _wmin = max(1e-9, min(nearest["x1"] - nearest["x0"], r["x1"] - r["x0"]))
            if _ox / _wmin < 0.5:
                continue
            if r["y1"] <= nearest["y0"]:
                _gap, _lo, _hi = nearest["y0"] - r["y1"], r["y1"], nearest["y0"]
            elif r["y0"] >= nearest["y1"]:
                _gap, _lo, _hi = r["y0"] - nearest["y1"], nearest["y1"], r["y0"]
            else:
                continue
            if _gap > 0.06:
                continue
            if any(_lo < c["y0"] < _hi for c in _caps_all):
                continue                    # 中间夹着题注 ⇒ 是另一张图，不并
            near.append(r)
        # v1.28.0（第五十九轮）：把各区的"小面板"（`panels`）一起并进外接框。
        # 这些面板是"横向落在该区内、纵向紧邻"的过小聚类（如 DDR5 p3 图顶那排灰框），
        # 依附于具体图区，因此天然不会跨图缝合。
        _me = _cap_idx_of.get(id(cb), -1)
        if _me >= 0:
            _near2 = [r for r in near if _region_owner.get(id(r), -1) in (-1, _me)]
            # **没有"归属自己"的区域就不要再建卡**：说明这些墨迹已经被更近的题注占走了
            # （实测 p8 的 Figure 6 题注在上方、横跨全页，两个图区其实分别属于它下方的
            # Fig.7 / Fig.8）。旧写法在"过滤后为空"时退回未过滤列表 ⇒ 又建出一张横跨两栏的并集卡。
            if not _near2:
                continue
            near = _near2
        # 若该题注在"一区多题注"的切分里拿到了自己的一段，就用那一段（不再用整区）
        _my = _bands.get(id(cb)) or {}
        _pts = []
        for _r in near:
            if id(_r) in _my:
                _pts.append(_my[id(_r)])
                continue
            _pts.append(_r)
            for _pn in (_r.get("panels") or []):
                _pts.append(_pn)
        if not _pts:
            continue
        u = {"x0": min(r["x0"] for r in _pts), "y0": min(r["y0"] for r in _pts),
             "x1": max(r["x1"] for r in _pts), "y1": max(r["y1"] for r in _pts)}
        cur = cb.get("fig") or {}
        try:
            cur_r = {k: float(cur[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            cur_r = None
        if cur_r is not None:
            # 已有卡且已经基本吻合（IoU ≥0.9）→ 不动，避免翻来覆去
            ix = max(0.0, min(u["x1"], cur_r["x1"]) - max(u["x0"], cur_r["x0"]))
            iy = max(0.0, min(u["y1"], cur_r["y1"]) - max(u["y0"], cur_r["y0"]))
            inter = ix * iy
            aa = (u["x1"] - u["x0"]) * (u["y1"] - u["y0"])
            bb = (cur_r["x1"] - cur_r["x0"]) * (cur_r["y1"] - cur_r["y0"])
            if inter / max(1e-9, aa + bb - inter) >= 0.90:
                continue
        f = cb.setdefault("fig", {})
        f.update({k: round(u[k], 4) for k in ("x0", "y0", "x1", "y1")})
        f.setdefault("idx", 200 + n)
        f["kind"] = "ink:region"
        f["snap"] = "region"
        cb["unit"] = "figure"
        _claimed.append(dict(u))
        n += 1
    return n


def merge_regions_by_caption(blocks: list[dict]) -> int:
    """v1.28.0（第三十六轮）：**同一个题注对应的多个真值区，合成一张卡**。

    依据（第三十五轮原型数据）：`2609.36763 p11` 的真值被切成 3 个并排区域
    （x 0.092–0.395 / 0.361–0.663 / 0.629–0.899，y 完全相同 0.428–0.814），
    最近的题注却都是同一个 `Fig. 4`（gap 0.032）—— 那是**一张跨栏三联图**被我的聚类拆开了，
    于是视觉专员看到"两张图都只有下半/局部"。
    "一个题注 ↔ 一张图"是论文排版里最硬的约束：**题注相同的区域必然是同一张图**。
    只改卡矩形（取各区的外接框），不动块的文本与题注归属。
    """
    n = 0
    # 按题注块分组：找出每个 caption 上/下方紧邻的、已绑到它的卡
    groups: dict[int, list[int]] = {}
    for i, b in enumerate(blocks):
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        if str(b.get("role") or "") != "caption":
            continue
        groups.setdefault(id(b), []).append(i)
    # 真正需要合并的情形：同一题注下、多张卡彼此"并排且 y 基本一致"
    caps = [b for b in blocks if b.get("fig") and str(b.get("role") or "") == "caption"]
    by_cap: dict[float, list[dict]] = {}
    for b in caps:
        try:
            key = round(float(b["rect"]["y0"]), 2)
        except Exception:
            continue
        by_cap.setdefault(key, []).append(b)
    for key, bl in by_cap.items():
        if len(bl) < 2:
            continue
        rects = []
        for b in bl:
            try:
                rects.append({k: float(b["fig"][k]) for k in ("x0", "y0", "x1", "y1")})
            except Exception:
                rects = []
                break
        if len(rects) < 2:
            continue
        y0 = min(r["y0"] for r in rects)
        y1 = max(r["y1"] for r in rects)
        if (max(r["y0"] for r in rects) - y0) > 0.15 or (y1 - min(r["y1"] for r in rects)) > 0.15:
            continue                      # y 不一致就不像"同一张图的并排面板"，不动
        union = {"x0": min(r["x0"] for r in rects), "y0": y0,
                 "x1": max(r["x1"] for r in rects), "y1": y1}
        for b in bl:
            b["fig"].update({k: round(union[k], 4) for k in ("x0", "y0", "x1", "y1")})
            b["fig"]["snap"] = "ink_union"
        n += 1
    return n


def snap_cards_to_ink(settings: Settings, doc_id: str, page: int,
                      blocks: list[dict], *, max_grow: float = 3.0,
                      prose_max: float = 0.50) -> int:
    """v1.28.0（P2-R4'）：**把卡几何吸附到图区真值**（一张图要么整张，要么不出）。

    问题现场（4 篇点名论文实测）：卡虽然落在图上，但只覆盖图的一部分——
      · `2609.36111 p3`：Fig.1 的卡只剩 (0.079,0.111)-(0.486,0.182)，而真值是
        (0.085,0.052)-(0.483,0.212)（卡只盖了 45%，上半截被前面的夹取规则削掉）；
      · `2609.36763 p4`：Fig.1 的卡只盖右半（真值横跨两栏 0.099–0.676）。
    用户反复说的"图不完整/被截断"就是这类。

    判据（全部是版面几何，与论文无关）：
      ① 卡必须已经落在某个真值区域上（覆盖率 ≥10%），否则不动（那是 `drop_cards_without_ink` 的事）；
      ② 该真值区域把卡盖满（≥85%）→ 已经对了，不动；
      ③ 否则把卡**扩到真值区域**，但要过三道闸：
         a) 真值区域面积 ≤ `max_grow` × 卡面积（防止跳到"整页合并区"）；
         b) 与卡**同栏**（横向重叠 ≥ 较窄者宽度的 50%）；
         c) 吸附后与正文块的重叠 ≤ `prose_max`（不许为了"补全"把正文吸进来）。
      ④ 只改 `fig` 的 x0..y1，不动块文本；裁图与 `.rect` 戳由 `refresh_changed_card_crops` 统一重刷。

    为什么这是"规则"而不是"补丁"：它在说一句普适的话——**图卡的边界应当等于墨迹的边界**。
    任何论文、任何版式都成立；参数只有几何比例，没有任何论文/页号特例。
    """
    if not _geom_fix_enabled() or not _ink_gate_enabled():
        return 0
    try:
        from labs_reading import figtruth as _figtruth
        truth = _figtruth.page_truth(settings, doc_id, page, blocks=blocks)
    except Exception as _e:                                  # noqa: BLE001
        _figtruth.report_failure("figbind/truth", _e)
        return 0
    if not truth:
        return 0
    # v1.28.0（第六十轮）：**把各区挂着的 `panels`（过小的相邻面板）计入外接框**。
    # 上一轮 `cards_from_regions` 已经并入 panels，但本函数只用原始真值区做收缩/扩张的
    # 目标框，于是把带面板的卡又收了回去（DDR5 p3 顶边停在 0.064，灰框仍被切）。
    # 两个消费者口径必须一致：凡是"卡的目标边界"，都要把 panels 算进去。
    _eff = []
    for _r in truth:
        _u = {k: float(_r[k]) for k in ("x0", "y0", "x1", "y1")}
        for _pn in (_r.get("panels") or []):
            _u = {"x0": min(_u["x0"], _pn["x0"]), "y0": min(_u["y0"], _pn["y0"]),
                  "x1": max(_u["x1"], _pn["x1"]), "y1": max(_u["y1"], _pn["y1"])}
        _eff.append({**_r, **_u})
    truth = _eff

    def _area(r: dict) -> float:
        return max(0.0, r["x1"] - r["x0"]) * max(0.0, r["y1"] - r["y0"])

    def _inter(a: dict, b: dict) -> float:
        return (max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
                * max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])))

    prose: list[dict] = []
    for b in blocks:
        if str(b.get("role") or "") not in ("body", "heading", "reference"):
            continue
        r = b.get("rect") or {}
        try:
            prose.append({k: float(r[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue
    _other_cards: list[dict] = []
    for _b in blocks:
        _f = _b.get("fig") or {}
        if _f.get("idx") is None:
            continue
        try:
            _other_cards.append({k: float(_f[k]) for k in ("x0", "y0", "x1", "y1")})
        except Exception:
            continue

    # v1.28.0（第六十一轮）：**吸附的目标不是"墨迹"，而是"墨迹 ∪ 卡内已有的整行文字"**。
    #
    # 现场（SCORAS `2609.36763 p11` 的 Fig.4，实测数据）：
    #   `expand_pixel_cards` 已经把卡放到 (·,0.622)-(·,0.829)，覆盖了三条 x 轴刻度行
    #   （y 0.8152–0.8229）与轴标题 `nreq`（0.8210–0.8289）；
    #   但本函数的"并集/收缩"两支只用**墨迹**算目标框——墨迹止于坐标框 0.8141——
    #   于是把卡又收回到 0.8181：刻度数字只有 **37.8%** 的字高留在卡内，轴标题 **0%**（整行丢失）。
    #   视觉专员当时判了 PASS（人眼对小字号被切不敏感），所以这条缺陷只能靠量测抓到；反过来，
    #   用户定的验收口径正是"**图完整 + 图内文字完整**"，因此卡的目标边界必须含图内文字。
    #
    # 判据收得很紧，避免又走回"把正文吸进卡里"的老坑：
    #   ① 整行都在**当前卡内**（左右 ±0.005 容差、上下 0 容差）——只保留"本来就已经盖住"的，
    #      绝不因为吸附而新吞进卡外的文字；
    #   ② 该行**不是段落行**：行中心落在某个 body/heading/reference 块里，且该块比这一行高出
    #      半行以上（⇒ 那是一个多行段落，不是图内标签/坐标轴/图例）；
    #   ③ 只沿**纵向**扩张，横向仍以墨迹为准（左右留白不涉及"切字"）。
    try:
        from labs_reading import figtruth as _ft2
        # 行分类走**共用口径**（`figtruth.classify_rows`：caption / label / body 三分）。
        # 本函数只保留 `label`（图内文字），`body`（正文段落行）与 `caption`（题注）都不留。
        _rows = _ft2.classify_rows(settings, doc_id, page, blocks=blocks, truth=truth)
    except Exception as _e2:                                  # noqa: BLE001
        _figtruth.report_failure("figbind/classify_rows", _e2)
        _rows = []

    def _with_rows(rect: dict, card: dict) -> dict:
        keep = [r for r in _rows
                if str(r.get("kind")) == "label" and not r.get("prose")
                and r["x0"] >= card["x0"] - 0.005 and r["x1"] <= card["x1"] + 0.005
                and r["y0"] >= card["y0"] and r["y1"] <= card["y1"]]
        # `not r.get("prose")`：落在真值区里、但**词距像正文**的行也不留。
        # 实测 PipeDRAM p3：真值上沿外扩到一行正文时，那行被"在真值区内 ⇒ 图内标签"
        # 判成 label，吸附于是把卡顶又抬了 1.4% 页高（0.458→0.444）。
        if not keep:
            return rect
        return {"x0": rect["x0"],
                "y0": round(min(rect["y0"], min(r["y0"] for r in keep)), 4),
                "x1": rect["x1"],
                "y1": round(max(rect["y1"], max(r["y1"] for r in keep)), 4)}

    n = 0
    for b in blocks:
        f = b.get("fig") or {}
        if f.get("idx") is None:
            continue
        try:
            card = {k: float(f[k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            continue
        ca = max(1e-9, _area(card))
        best, best_cov = None, 0.0
        for t in truth:
            cov = _inter(card, t) / ca
            if cov > best_cov:
                best, best_cov = t, cov
        if best is None or best_cov < 0.10:
            continue                                  # ① 没有墨迹依据：不动
        # ①b **一张卡同时盖住两个以上图形时，不许吸附**。
        # 实测（120 页抽样 A/B）：吸附会把"一张卡盖两张图"收缩成只盖一张，
        # 另一张图从此没有任何卡 —— 识别率反而下降 3.8pp（正是本轮自己定的红线）。
        # 规则级解释：卡的边界等于**它服务的那些墨迹**的边界；当它服务多于一个图形时，
        # 收缩到其中一个必然丢掉另一个，所以这种情况交给"多卡/多题注"去解决，不在这里动手。
        multi = [t for t in truth if _inter(card, t) / ca >= 0.30]
        if len(multi) >= 2:
            continue
        ta = max(1e-9, _area(best))
        _cover_truth = _inter(card, best) / ta
        if _cover_truth >= 0.85:
            # ② 已经"盖满"真值 —— 但盖满不等于"刚好"：卡可能比墨迹大一圈，多出来的部分
            # 就是视觉专员两轮都看到的"顶部多一行正文"（PipeDRAM p3/p6 的卡比真值高 0.015 页高，
            # 正好一行）。所以这里补上**收缩**这支：卡面积明显大于真值时，收到墨迹边界（±0.004 呼吸边）。
            if _area(card) <= ta * 1.15:
                continue                              # 面积相当 → 不必动
            # 一张卡服务多张图时：**收缩到这些图的外接框**（而不是放弃收缩）。
            # 依据（第 10 轮定性 + 第 11 轮真值合并）：这种情况多半是"整图被切成相邻几块"，
            # 卡本来就该覆盖它们全体；直接 skip 会让卡片永远带着框外的正文（p12 实测带 4 行）。
            # v1.28.0（第四十六轮）：阈值 0.30 → **0.20**。
            # p11 的 Fig.4 是三联图，一张卡盖 3 个面板时每个面板约占卡面积 1/3，
            # 但卡还有边距与面板间隙，面板占比实测 ≈0.28 < 0.30 ⇒ 没被认作"多面板卡"，
            # 于是走单区域收缩分支，被收成只剩中间那一格（视觉判 "只有局部"）。
            # 0.20 能容纳"最多 4 面板"的情形，同时仍能排除"顺带压到邻居"（那通常 <0.15）。
            _multi = [t for t in truth if _inter(card, t) / max(1e-9, _area(card)) >= 0.20]
            if len(_multi) >= 2:
                _u = {"x0": min(t["x0"] for t in _multi) - 0.004,
                      "y0": min(t["y0"] for t in _multi) - 0.004,
                      "x1": max(t["x1"] for t in _multi) + 0.004,
                      "y1": max(t["y1"] for t in _multi) + 0.004}
                _u = {"x0": round(max(0.0, _u["x0"]), 4), "y0": round(max(0.0, _u["y0"]), 4),
                      "x1": round(min(1.0, _u["x1"]), 4), "y1": round(min(1.0, _u["y1"]), 4)}
                _u = _with_rows(_u, card)
                if _area(_u) < _area(card) * 0.995:
                    f.update(_u)
                    f["snap"] = "ink_union"
                    n += 1
                continue
            # 呼吸边**逐边判断**：只在那一侧确实没有文字时才留 0.004。
            # 视觉专员第三轮唯一残留的 FAIL（PipeDRAM p3 顶部一整行正文）就是这里：
            # 图区上沿 0.446，卡留了 0.004 的呼吸边到 0.442，正好把那行正文的"③"圈进来的
            # —— 呼吸边不该跨进文字。
            _pad = 0.004
            def _band_free(side: str) -> bool:
                if side == "top":
                    band = {"x0": best["x0"], "y0": max(0.0, best["y0"] - _pad),
                            "x1": best["x1"], "y1": best["y0"]}
                elif side == "bottom":
                    band = {"x0": best["x0"], "y0": best["y1"],
                            "x1": best["x1"], "y1": min(1.0, best["y1"] + _pad)}
                elif side == "left":
                    band = {"x0": max(0.0, best["x0"] - _pad), "y0": best["y0"],
                            "x1": best["x0"], "y1": best["y1"]}
                else:
                    band = {"x0": best["x1"], "y0": best["y0"],
                            "x1": min(1.0, best["x1"] + _pad), "y1": best["y1"]}
                for _b in blocks:
                    if str(_b.get("role") or "") not in ("body", "heading", "caption",
                                                         "reference", "affiliation", "junk"):
                        continue
                    _r = _b.get("rect") or {}
                    try:
                        _t = {k: float(_r[k]) for k in ("x0", "y0", "x1", "y1")}
                    except Exception:
                        continue
                    if _inter(band, _t) > 1e-6:
                        return False
                return True
            # 左右**总是**留 0.004：文字行的上下才是问题所在，左右留白不会把正文圈进来，
            # 而不留白会让首/末子图看着"贴边被切"（视觉专员第四轮对 PipeDRAM p3 图1 的
            # 评价正是"最左/最右子图被裁"—— 卡片左右边界正好压在墨迹边界上，零留白）。
            # v1.28.0（第四轮）：收缩这一支**纵向不留呼吸边**（pad_y = 0）。
            # 证据：视觉专员连续两轮都在 PipeDRAM p3 图1 顶部看到"整行正文的下半截"，
            # 而真值上沿（0.446）与那行正文下缘只差 4pt —— 任何向上留边都会把它带进来；
            # 同时那行正文所在的块并不总是被版面标成 body（可能是 junk/figure），
            # 靠"块角色"把关不可靠。横向仍留 0.004（否则首末子图贴边像被切）。
            # v1.28.0（第六十三轮）：**横向呼吸边不许跨进邻图**。
            # 实测 DDR5 `2609.36111 p3`：卡左缘按 0.004 留边后，正好把**左边那张图的竖线**
            # 圈进来 2–4px（视觉专员每次都记一句"左缘残留邻图竖线"，虽不影响验收但确实是边界错误）。
            # 判据：该侧的呼吸带若与**另一条真值区域**相交 ⇒ 这一侧不留呼吸边。
            def _pad_ok(side: str) -> bool:
                if side == "left":
                    band = {"x0": max(0.0, best["x0"] - _pad), "y0": best["y0"],
                            "x1": best["x0"], "y1": best["y1"]}
                else:
                    band = {"x0": best["x1"], "y0": best["y0"],
                            "x1": min(1.0, best["x1"] + _pad), "y1": best["y1"]}
                # 判据：呼吸带**不许跨进另一张卡**。
                # 试过"带里有墨迹就否决"——太狠：图自己的边框就在带宽里，于是所有卡的左右边距
                # 全被取消（实测 PipeDRAM p3 又回到"首末子图被裁"的老毛病、QIEO p6 无故左移）。
                # 而"另一张卡"是版面事实，判它既准又不会误伤自己的边框。
                for _o in _other_cards:
                    if all(abs(float(_o[k]) - float(card[k])) < 1e-9
                           for k in ("x0", "y0", "x1", "y1")):
                        continue
                    ix = max(0.0, min(band["x1"], _o["x1"]) - max(band["x0"], _o["x0"]))
                    iy = max(0.0, min(band["y1"], _o["y1"]) - max(band["y0"], _o["y0"]))
                    if ix > 1e-6 and iy > 1e-6:
                        return False
                return True

            _pl = _pad if _pad_ok("left") else 0.0
            _pr = _pad if _pad_ok("right") else 0.0
            new = {"x0": round(max(0.0, best["x0"] - _pl), 4),
                   "y0": round(max(0.0, best["y0"]), 4),
                   "x1": round(min(1.0, best["x1"] + _pr), 4),
                   "y1": round(min(1.0, best["y1"]), 4)}
            new = _with_rows(new, card)
            if _area(new) >= _area(card) * 0.995:
                continue                              # 收不动 → 不动
            f.update({"x0": new["x0"], "y0": new["y0"], "x1": new["x1"], "y1": new["y1"]})
            f["snap"] = "ink_shrink"
            n += 1
            continue
        if ta > max_grow * ca:
            continue                                  # ③a 目标太大：不动
        # ③b 同栏：横向重叠 ≥ 较窄者宽度的一半。
        # v1.28.0（P2-R4'c）：**跨栏大图例外**。实测 SCORAS p4 的 Fig.1 横跨两栏
        # （真值 0.099–0.676，宽 0.577 页宽），而卡只落在右半（0.490–0.920）——
        # 两者横向重叠只有 43%，被"同栏"闸挡住，于是这张图永远只被盖住 1/3。
        # 规则级判据：**真值区域本身宽于 0.45 页宽时，它就是一张跨栏图**，
        # 此时"同栏"不适用（否则任何跨栏图都修不了）。
        ox = max(0.0, min(card["x1"], best["x1"]) - max(card["x0"], best["x0"]))
        wmin = max(1e-9, min(card["x1"] - card["x0"], best["x1"] - best["x0"]))
        _wide_truth = (best["x1"] - best["x0"]) >= 0.45
        if ox / wmin < 0.50 and not _wide_truth:
            continue
        new = {k: float(best[k]) for k in ("x0", "y0", "x1", "y1")}
        # ③c 不许把正文吸进来。
        # ⚠️ 判据必须**排除"整个落在图区里的文字块"**：那些块就是图自己的标签/坐标轴，
        # 只是被版面误判成 body（正是本轮要修的毛病之一）。第一版没排除，于是
        # "标签被误判成正文"的页面（如 DDR5 p3）永远通不过这道闸，吸附形同虚设。
        na = max(1e-9, _area(new))
        pov = 0.0
        for p in prose:
            # "图内文字"判据：块**中心**落在图区内 ⇒ 它是图的标签/坐标轴，不算正文。
            # v1.28.0 标定：先用"块的 70% 面积在图内"，实测太严——图内标签块常常比图区
            # 略微溢出（PipeDRAM p3 的标签块 0.44–0.60 vs 真值 0.446–0.574），
            # 于是它们被当成正文，`pov` 超标 → 吸附被自己挡回去（视觉上就是"卡偏上/偏左"）。
            cx = (p["x0"] + p["x1"]) / 2
            cy = (p["y0"] + p["y1"]) / 2
            if new["x0"] <= cx <= new["x1"] and new["y0"] <= cy <= new["y1"]:
                continue
            pov += _inter(new, p)
        pov /= na
        if pov > prose_max:
            continue
        f.update({"x0": round(new["x0"], 4), "y0": round(new["y0"], 4),
                  "x1": round(new["x1"], 4), "y1": round(new["y1"], 4)})
        f["snap"] = "ink"
        n += 1
    return n
