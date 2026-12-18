"""图内文字的**精确定位**（v1.16.0，R14-P2）。

为什么要有这一层：VLM 只擅长"这段写的是什么"，**不擅长给准坐标**——实测 531 条热区里只有 18.6%
能吸附到 PDF 词层（光栅图 363 条里只有 1 条），其余全是模型猜的框：框内墨迹 0.169–0.269、
框外环带 0.155–0.194（几乎一样），用户看到的就是"悬停框乱得一塌糊涂、中点都对不上"。

三级优先链（越前越准、越省）：
  1. `words`  —— PDF 文本层词框（矢量图专用，误差 0，已有）；
  2. `ocr`    —— 裁图像素上跑 OCR（rapidocr-onnxruntime，离线），拿**真框**；
  3. `pixels` —— 纯像素行带定位（cv2 形态学），OCR 不可用/漏检时兜底；
  4. `vlm`    —— 都失败才保留模型给的估算框（前端画虚线，明说"估算"）。

对外只暴露 `locate(texts, png, reg, page_size)`：就地写 `box_page` / `snap` / `snap_ratio`。
"""
from __future__ import annotations

import difflib
import io
import re
from typing import Any

PRECISE = ("words", "ocr", "pixels")

# 匹配打分权重（可用环境变量调；默认值由 4 个图区 39/49→45/49 的实测扫参得到）
import os as _os
W_TEXT = float(_os.environ.get("ZJ_LABEL_W_TEXT", "1.5"))
W_DIST = float(_os.environ.get("ZJ_LABEL_W_DIST", "0.5"))
W_REUSE = float(_os.environ.get("ZJ_LABEL_W_REUSE", "0.15"))


def _norm(t: str) -> str:
    t = (t or "").lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", t)


# --------------------------------------------------------------------------- OCR
_OCR: dict[str, Any] = {"engine": None, "tried": False}


def _engine():
    if _OCR["tried"]:
        return _OCR["engine"]
    _OCR["tried"] = True
    try:                                   # 延迟导入：没装 OCR 也不影响其它功能
        from rapidocr_onnxruntime import RapidOCR
        _OCR["engine"] = RapidOCR()
    except Exception:
        _OCR["engine"] = None
    return _OCR["engine"]


def ocr_available() -> bool:
    return _engine() is not None


def ocr_boxes(png: bytes, *, min_h: int = 900) -> list[dict]:
    """裁图 → OCR 行框（**裁图像素坐标**）。离线、无网络。

    v1.16.0（R14-P2）：**小图先放大再 OCR**。实测 Piper p5 的 PP×EP 网格图 629×336，
    1× 只召回 16 个框；3× 召回 41 个（图内标签只有 6–8px 高，检测器要更大的尺度）。
    放大只影响"检测框精度"，不影响文字质量（文字仅用于匹配，容忍模糊）。
    """
    eng = _engine()
    if eng is None or not png:
        return []
    scale = 1.0
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(io.BytesIO(png)).convert("RGB")
        if im.height < min_h:
            scale = min(3.0, max(1.0, min_h / max(1, im.height)))
            im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
        a = np.asarray(im)
        res, _ = eng(a)
    except Exception:
        return []
    out = []
    for item in res or []:
        try:
            box, text, score = item[0], item[1], item[2]
        except Exception:
            continue
        xs = [float(p[0]) / scale for p in box]
        ys = [float(p[1]) / scale for p in box]
        if not xs or not ys:
            continue
        out.append({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys),
                    "text": str(text), "score": float(score)})
    return out


# ------------------------------------------------------------------------ pixels
def ink_boxes(png: bytes, *, max_boxes: int = 400) -> list[dict]:
    """纯像素的"文字行带"检测（裁图像素坐标）。OCR 不可用时的兜底。

    做法：灰度 → Otsu 二值 → 水平膨胀（把字连成行）→ 连通域 → 过滤长直线/大框/噪点。
    只用于"把 VLM 的中心点吸到最近的一行字上"，不需要识别内容。
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except Exception:
        return []
    try:
        a = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
    except Exception:
        return []
    if a.size == 0:
        return []
    H, W = a.shape
    try:
        _, bw = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # 粘连：横向 0.6% 页宽，纵向 0.3% 页高（把"两个词一行"连起来，又不跨行）
        kx = max(3, int(W * 0.006) | 1)
        ky = max(1, int(H * 0.004) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        dil = cv2.dilate(bw, ker, iterations=1)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
    except Exception:
        return []
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < 8 or h < 5:
            continue
        if w * h < 40:
            continue
        # 长直线/大框：长宽比极端或填充率极低
        if w > W * 0.92 and h < H * 0.02:
            continue
        if h > H * 0.5 or w > W * 0.98:
            continue
        fill = area / max(1.0, float(w * h))
        if fill < 0.12:
            continue
        out.append({"x0": float(x), "y0": float(y), "x1": float(x + w), "y1": float(y + h),
                    "text": "", "score": 0.0, "fill": round(float(fill), 3)})
        if len(out) >= max_boxes:
            break
    return out


# ------------------------------------------------------------------------ 匹配
def _to_page(box: dict, reg: dict, W: int, H: int, pad: float = 0.0012) -> list[float]:
    """裁图像素框 → 页面归一化框（**加一点点内边距**）。

    为什么要 pad：OCR/像素行带给的是**紧贴字形**的框，视觉上看"框边从字腰切过"
    （视觉专员实测 "PHY" 被切成两半）。pad ≈0.12% 页宽（A4 下约 0.7pt），只为了让框
    把字**包住**，不会改变"框在哪"。
    """
    w = max(1e-9, float(reg["x1"]) - float(reg["x0"]))
    h = max(1e-9, float(reg["y1"]) - float(reg["y0"]))
    return [round(max(0.0, float(reg["x0"]) + box["x0"] / max(1, W) * w - pad), 4),
            round(max(0.0, float(reg["y0"]) + box["y0"] / max(1, H) * h - pad), 4),
            round(min(1.0, float(reg["x0"]) + box["x1"] / max(1, W) * w + pad), 4),
            round(min(1.0, float(reg["y0"]) + box["y1"] / max(1, H) * h + pad), 4)]


def _merge(boxes: list[dict]) -> dict:
    return {"x0": min(b["x0"] for b in boxes), "y0": min(b["y0"] for b in boxes),
            "x1": max(b["x1"] for b in boxes), "y1": max(b["y1"] for b in boxes),
            "text": " ".join(b.get("text") or "" for b in boxes),
            "score": min(float(b.get("score") or 0) for b in boxes)}


def _slice_box(line: dict, target: str) -> dict | None:
    """把"整行框"按 target 在行文本里的**字符位置**切出它自己那一段（H1，v1.19.0）。

    为什么需要：OCR 返回的是**行框**，而 VLM 常常只报行里的一个短标签（`mat0` / `16`）。
    `_similarity` 对"包含关系"给 0.95，于是整行框被当成这个标签的框 —— 实测 PipeDRAM p3
    的 `mat0`（4 字符）拿到了 **0.403 页宽** 的框，把旁边十几个小标签全盖住。
    这里按字符占比做**线性切分**：框宽 = 行宽 × len(target)/len(line_text)，
    并对齐到 target 在行文本里的实际起点。精度不如逐词框，但比整行好一个量级，且会标
    `box_fit="sliced"`（前端可区分）。
    """
    txt = str(line.get("text") or "")
    if not txt or not target:
        return None
    low, tlow = txt.lower(), str(target).lower().strip()
    if not tlow:
        return None
    i = low.find(tlow)
    if i < 0:                                   # 退化为去空白匹配
        stripped = re.sub(r"\s+", "", low)
        j = stripped.find(re.sub(r"\s+", "", tlow))
        if j < 0:
            return None
        i = min(len(txt) - 1, int(j * len(txt) / max(1, len(stripped))))
    n = len(txt)
    x0, x1 = float(line["x0"]), float(line["x1"])
    w = x1 - x0
    # 前后各留 0.15 个字符的余量，避免切到相邻字符
    a = max(0.0, (i - 0.15) / n)
    b = min(1.0, (i + len(tlow) + 0.15) / n)
    if b - a <= 0.02:                           # 切得太窄（<2% 行宽）→ 不可信
        return None
    return {"x0": x0 + w * a, "y0": float(line["y0"]), "x1": x0 + w * b,
            "y1": float(line["y1"]), "text": target,
            "score": float(line.get("score") or 0.0)}


# v1.20.0（R19-①）：**短语行不许按词切分**。
# 用户原话："图片内一句长句会被拆分成多个短句/词，一句图内长句反而被翻译得断断续续…
# 同一行的长句你不能离谱拆分"。旧实现只看"3–12 个 ≤26 字符的 token"就切，
# 于是 `Shared C++ Core — Single Source of Truth` 被切成 7 个词（实测 13 处）。
_STOPWORDS = frozenset("""a an the of to in on at by for with from and or nor but if then than
    as is are was were be been being this that these those it its their there here
    we our you your they them he she his her not no yes can may will would should could
    between across over under within without into onto via per using used use such each
    other another same both all any some more most less least very much many few""".split())
_PHRASE_PUNCT = re.compile(r"[—–:：;；,，、()（）\[\]{}<>/|·]|\s-\s|\bvs\.?\b", re.I)


def texts_words_ratio(words: list[str], toks: list[str]) -> float:
    """"普通单词"在整行 token 里的占比（用于判短语）。"""
    return (len(words) / len(toks)) if toks else 0.0


def _looks_like_phrase(txt: str, toks: list[str]) -> bool:
    """判断这一行是"一句话/一个短语"而不是"一排并列短标签"。

    判据（任一命中即认为是短语，**不切分**）：
      · 含标点（破折号/冒号/逗号/括号/斜杠…）；
      · 含停用词（of/the/and/for/in/with…）——网格标签里不会出现；
      · 小写词占比 > 30%（句子与短语以功能词/普通词为主，标签多为首字母大写或纯大写）；
      · 平均词长 > 12 字符（说明是长单词/术语串，不是刻度/编号）。
    """
    if _PHRASE_PUNCT.search(txt):
        return True
    # 只统计"像普通单词的 token"：带数字的（mat0/2^9/128B）、单字母的（A/B）、全大写的都排除，
    # 否则 `mat0 mat1 mat2…` 这种网格标签会因为"全是小写"被误判成短语（实测踩到）。
    words = [t for t in toks if len(t) >= 3 and t.isalpha() and not t.isupper()]
    if texts_words_ratio(words, toks) > 0.30:
        return True
    if any(len(t) >= 3 and t.strip(".,;:").lower() in _STOPWORDS for t in toks):
        return True
    if words and sum(len(t) for t in words) / len(words) > 12:
        return True
    return False


def _split_line_tokens(line: dict, max_tokens: int = 12) -> list[dict]:
    """把一行的 OCR 文本按 token 切成一串子框（供 extras 用，H1）。

    实测 PipeDRAM p3 右侧图的一行 OCR 是 `mat0 mat1 mat2 …`（76 个字标签挤在几行里），
    旧实现把整行当一个热区（文本=整行），于是每个"大框"都盖住一排小字。
    **但**同一行的短语/整句绝不能按词切（v1.20.0）：切了之后悬停只能看到零散单词，
    译文也变成断断续续的词块。判据见 `_looks_like_phrase`。
    """
    txt = str(line.get("text") or "")
    toks = [m for m in re.finditer(r"\S+", txt)]      # 保留 match 对象（下面要 t.start()/t.end()）
    words = [t.group(0) for t in toks]
    if len(toks) < 3 or len(toks) > max_tokens:
        return []
    if any(len(w) > 26 for w in words):            # 长短语说明这不是"一排短标签"
        return []
    if _looks_like_phrase(txt, words):             # ★ 短语/整句：整行保留为一个热区
        return []
    n = max(1, len(txt))
    x0, x1 = float(line["x0"]), float(line["x1"])
    w = x1 - x0
    out = []
    for t in toks:
        a = max(0.0, (t.start() - 0.15) / n)
        b = min(1.0, (t.end() + 0.15) / n)
        if b - a <= 0.01:
            continue
        out.append({"x0": x0 + w * a, "y0": float(line["y0"]), "x1": x0 + w * b,
                    "y1": float(line["y1"]), "text": t.group(0),
                    "score": float(line.get("score") or 0.0)})
    return out if len(out) >= 3 else []


def _pairs_ok(a: dict, b: dict) -> bool:
    """两个行框是否属于**同一个多行标签**：上下紧邻、横向大致同区。"""
    ha = max(1.0, a["y1"] - a["y0"])
    hb = max(1.0, b["y1"] - b["y0"])
    gap = max(a["y0"], b["y0"]) - min(a["y1"], b["y1"])
    if gap > 0.9 * max(ha, hb):
        return False
    ox = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    return ox >= 0.25 * min(a["x1"] - a["x0"], b["x1"] - b["x0"])


def _similarity(txt: str, target: str) -> float:
    """OCR 文本与 VLM 文本的相似度（都已归一化）。

    为什么要"覆盖度"：一个多行说明在 OCR 里是 2–3 行，逐行比值都低；只要这几行合起来覆盖了
    VLM 文本的大部分，就该认。反过来短标签（`PHY`）也要能对上长 VLM 文本里的那一段。
    """
    if not txt or not target:
        return 0.0
    if txt == target:
        return 1.0
    if target in txt or txt in target:
        return 0.95
    base = difflib.SequenceMatcher(None, txt, target).ratio()
    sm = difflib.SequenceMatcher(None, txt, target)
    cover = sum(bl.size for bl in sm.get_matching_blocks()) / max(1, len(target))
    return max(base, cover * 0.92)


def _center(b: dict) -> tuple[float, float]:
    return ((b["x0"] + b["x1"]) / 2.0, (b["y0"] + b["y1"]) / 2.0)


def _best_match(target: str, boxes: list[dict], used: set[int],
                vlm_center: tuple[float, float] | None = None,
                diag: float = 1.0) -> tuple[float, list[int]]:
    """在 OCR/像素行框里找与 target 对应的一框或相邻多框。

    v1.16.0（R14-P2）：只靠文本相似度会毁在**重复标签**上——Piper p5 的 PP×EP 网格里
    "Multi-head Attention" 出现 5 次，逐条都吸到同一个框，剩下的全退回估算。
    这里把"离 VLM 原框中心多远"也算进去：同一段文字的不同实例各归各位；
    对 OCR 字迹模糊（"Mals Hed"）的短标签，几何邻近也能兜住。
    评分 = 1.2×文本相似度 − 2.0×归一化中心距 − 0.25×（该框已被用过的次数）
    """
    t = _norm(target)
    if not boxes:
        return 0.0, []
    best_s, best_idx = -9.9, []
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i]["y0"], boxes[i]["x0"]))
    for pos, i in enumerate(order):
        cand = [i]
        # 单框 + 最多 3 行合并（多行标签）
        for extra in ([], [1], [1, 2], [1, 2, 3]):
            idx = [i] + [order[pos + k] for k in extra if pos + k < len(order)]
            if len(set(idx)) != len(idx):
                continue
            merged = _merge([boxes[k] for k in idx])
            txt = _norm(merged.get("text") or "")
            r = _similarity(txt, t)
            if len(idx) > 1 and r < 0.8:
                continue                       # 多行必须更确定才采纳
            c = _center(merged)
            d = 0.0
            if vlm_center is not None:
                d = (((c[0] - vlm_center[0]) ** 2 + (c[1] - vlm_center[1]) ** 2) ** 0.5) / max(1.0, diag)
            reuse = sum(1 for k in idx if k in used)
            score = W_TEXT * r - W_DIST * min(d, 1.0) - W_REUSE * reuse
            if score > best_s:
                best_s, best_idx = score, idx
    if best_s < -9:
        return 0.0, []
    # 还原一个"可读的比例"：单框取文本相似度；几何兜底时给 0.5
    idx0 = best_idx
    merged = _merge([boxes[k] for k in idx0]) if idx0 else {}
    txt = _norm(merged.get("text") or "")
    return float(_similarity(txt, t)), idx0


def _zoom_ocr_match(target: str, box_page: list, png: bytes, reg: dict,
                    W: int, H: int) -> list[float] | None:
    """VLM 框周围抠一小块、放大 3× 再 OCR —— 救"小标签被整图 OCR 漏掉"。"""
    t = _norm(target)
    if not t or len(box_page) != 4:
        return None
    eng = _engine()
    if eng is None:
        return None
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(io.BytesIO(png)).convert("RGB")
    except Exception:
        return None
    w = max(1e-9, float(reg["x1"]) - float(reg["x0"]))
    h = max(1e-9, float(reg["y1"]) - float(reg["y0"]))
    x0 = (float(box_page[0]) - float(reg["x0"])) / w * W
    x1 = (float(box_page[2]) - float(reg["x0"])) / w * W
    y0 = (float(box_page[1]) - float(reg["y0"])) / h * H
    y1 = (float(box_page[3]) - float(reg["y0"])) / h * H
    pad_x = max(6.0, abs(x1 - x0) * 0.6)
    pad_y = max(4.0, abs(y1 - y0) * 0.8)
    cx0 = int(max(0, min(x0, x1) - pad_x)); cx1 = int(min(W, max(x0, x1) + pad_x))
    cy0 = int(max(0, min(y0, y1) - pad_y)); cy1 = int(min(H, max(y0, y1) + pad_y))
    if cx1 - cx0 < 8 or cy1 - cy0 < 6:
        return None
    try:
        crop = im.crop((cx0, cy0, cx1, cy1))
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        res, _ = eng(np.asarray(crop))
    except Exception:
        return None
    best, best_b = 0.0, None
    for item in res or []:
        try:
            box, text = item[0], str(item[1])
        except Exception:
            continue
        r = _similarity(_norm(text), t)
        if r > best:
            best, best_b = r, box
    if best < 0.72 or best_b is None:
        return None
    xs = [float(p[0]) / 3.0 + cx0 for p in best_b]
    ys = [float(p[1]) / 3.0 + cy0 for p in best_b]
    return _to_page({"x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)}, reg, W, H)


def locate(texts: list[dict], png: bytes, reg: dict, *, page_size: tuple[int, int] | None = None,
           min_ratio: float = 0.6) -> dict:
    """把每条 VLM 文字**对齐到真实文字位置**（就地改 texts）。返回统计。

    参数
    ----
    texts : [{"source":..., "box_page":[...]}]（VLM 的原框已在 box_page 里，作为兜底）
    png   : 图区裁图（PNG bytes）
    reg   : 图区页面归一化 rect
    """
    stats = {"ocr": 0, "pixels": 0, "vlm": 0, "ocr_boxes": 0, "ink_boxes": 0, "engine": "none"}
    if not texts or not png:
        return stats
    try:
        from PIL import Image
        W, H = Image.open(io.BytesIO(png)).size
    except Exception:
        return stats
    if page_size:
        W, H = W, H

    ocr_all = ocr_boxes(png)
    ocr = [b for b in ocr_all if float(b.get("score") or 0) >= 0.5]
    stats["ocr_boxes"] = len(ocr)
    stats["ocr_low_conf"] = len(ocr_all) - len(ocr)
    ink = ink_boxes(png) if not ocr else []
    stats["ink_boxes"] = len(ink)
    pool = ocr if ocr else ink
    stats["engine"] = "ocr" if ocr else ("pixels" if ink else "none")

    used: set[int] = set()
    pending: list[dict] = []
    diag = (W ** 2 + H ** 2) ** 0.5
    for t in texts:
        target = str(t.get("source") or t.get("text") or "")
        if not target:
            continue
        if pool:
            bp = t.get("box_page") or []
            vc = None
            if len(bp) == 4:
                vc = ((float(bp[0]) + float(bp[2])) / 2 - float(reg["x0"])) / max(1e-9, float(reg["x1"]) - float(reg["x0"])) * W, \
                     ((float(bp[1]) + float(bp[3])) / 2 - float(reg["y0"])) / max(1e-9, float(reg["y1"]) - float(reg["y0"])) * H
            ratio, idx = _best_match(target, pool, used, vc, diag)
            if idx and ratio >= (min_ratio if ocr else 0.0):
                merged = _merge([pool[k] for k in idx])
                # H1（v1.19.0）：**行框 vs 短标签**。包含关系会让 4 个字符的标签拿到整行框
                # （实测 PipeDRAM p3 的 mat0 框宽 0.403 页宽）。判据：目标明显短于 OCR 文本时
                # ① 先试"放大重 OCR"（最准）② 退化为**按字符位置切分**③ 都不行才用整行框。
                long_line = ocr and len(_norm(target)) < 0.55 * max(1, len(_norm(
                    str(merged.get("text") or ""))))
                if long_line:
                    got_zoom = _zoom_ocr_match(str(t.get("source") or ""),
                                               t.get("box_page") or [], png, reg, W, H)
                    if got_zoom is not None:
                        t["box_page"] = got_zoom
                        t["snap"] = "ocr-zoom"
                        t["snap_ratio"] = 0.72
                        t["box_fit"] = "zoom"
                        used.update(idx)
                        stats["ocr"] += 1
                        stats["fit_zoom"] = stats.get("fit_zoom", 0) + 1
                        continue
                    sl = _slice_box(merged, target)
                    if sl is not None:
                        t["box_page"] = _to_page(sl, reg, W, H)
                        t["snap"] = "ocr"
                        t["snap_ratio"] = round(float(ratio), 2)
                        t["box_fit"] = "sliced"
                        used.update(idx)
                        stats["ocr"] += 1
                        stats["fit_sliced"] = stats.get("fit_sliced", 0) + 1
                        continue
                    # 切不开（fuzzy 命中但字面找不到，例如 OCR 把 `mat0` 认成 `mato`）：
                    # **不要**退回整行框（那正是"大框盖小框"的来源）。改为保留 **VLM 原框**作估算，
                    # 前端画虚线并如实标 `snap=vlm`；同时不占用 used，行框还能服务别的条目。
                    vb = t.get("box_page") or []
                    if len(vb) == 4:
                        t["snap"] = "vlm"
                        t["box_fit"] = "estimate"
                        stats["fit_estimate"] = stats.get("fit_estimate", 0) + 1
                        continue
                    t["box_page"] = _to_page(merged, reg, W, H)
                    t["snap"] = "ocr"
                    t["snap_ratio"] = round(float(ratio), 2)
                    t["box_fit"] = "line"
                    used.update(idx)
                    stats["ocr"] += 1
                    stats["fit_line"] = stats.get("fit_line", 0) + 1
                    continue
                t["box_page"] = _to_page(merged, reg, W, H)
                t["snap"] = "ocr" if ocr else "pixels"
                t["snap_ratio"] = round(float(ratio), 2)
                used.update(idx)
                stats["ocr" if ocr else "pixels"] += 1
                continue
        got = _zoom_ocr_match(str(t.get("source") or ""), t.get("box_page") or [], png, reg, W, H)
        if got is not None:
            t["box_page"] = got
            t["snap"] = "ocr-zoom"
            t["snap_ratio"] = 0.6
            stats["ocr"] += 1
            continue
        pending.append(t)
        continue
    # 第一轮结束后统一判定"没定位到"的条目：这一区 OCR 覆盖率高 ⇒ 隐藏（宁可不指），
    # 覆盖率低（纯光栅、OCR 弱）⇒ 保留虚线估算并如实标注。
    coverage = (stats["ocr"] + stats["pixels"]) / max(1, len(texts))
    for t in pending:
        t["snap"] = "unlocated" if coverage >= 0.7 else str(t.get("snap") or "vlm")
        stats["vlm"] += 1

    # v1.16.0（R14-P2b）：**OCR 多出来的标签也要出热区**。
    # 用户实测：Piper p5 的 PP×EP 网格里有 50+ 个 "Multi-head Attention / FFN / Boost" 之类的小标签
    # 完全没有悬停框——因为 VLM 只报了 62 条。这些标签 OCR 认得、坐标也准，只是没有译文。
    # 这里把它们作为**附加条目**返回（`source` 用 OCR 文本），由调用方去重、翻译、并进 texts。
    extras: list[dict] = []
    if ocr:
        for i, b in enumerate(ocr):
            if i in used:
                continue
            txt = str(b.get("text") or "").strip()
            if len(_norm(txt)) < 2:
                continue
            # H1（v1.19.0）：一行里挤着多个短标签（`mat0 mat1 mat2 …`）时**按 token 拆开**，
            # 否则整行会变成一个大热区，把下面一连串小字全盖住。
            parts = _split_line_tokens(b)
            if parts:
                for part in parts:
                    extras.append({"source": str(part.get("text") or ""), "target": "",
                                   "box_page": _to_page(part, reg, W, H),
                                   "snap": "ocr", "snap_ratio": 0.5,
                                   "from_ocr_only": True, "box_fit": "token"})
                stats["extras_split"] = stats.get("extras_split", 0) + 1
                if len(extras) >= 200:
                    break
                continue
            extras.append({"source": txt, "target": "", "box_page": _to_page(b, reg, W, H),
                           "snap": "ocr", "snap_ratio": 0.5, "from_ocr_only": True})
            if len(extras) >= 200:
                break
    stats["extra"] = len(extras)
    return {**stats, "extras": extras}
