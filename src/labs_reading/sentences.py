"""句切分 + 句→矩形映射：阅读器"逐句对齐"的数据基础。

两个设计约束（都是可断言的）：

1. **切句必须保护**缩写（et al. / e.g. / Fig. / Eq. / Sec. / vs. …）、小数点、
   公式 `$…$`、引用号 `[12]`、URL、版本号；否则一句话被切成碎片，译文跟着碎。
2. **矩形不靠字号估算**：块内每行都有 `(cs,ce,x0,x1)`（页内字符偏移 + 归一化 bbox），
   句子字符区间落在哪些行，就在那些行上按字符比例线性插值出 x。
   因此"译句矩形 ⊆ 源块矩形"是**结构保证**，不是经验值。

块的文本是各行用 `\\n` 拼起来的，因此块内偏移与行是一一可算的。
"""
from __future__ import annotations

# 句末标点（中英）
_END = ".!?。！？"      # 只有句末标点才算句子边界（分号/冒号不切句）
# 常见缩写（结尾带点）——命中则不是句末
_ABBREV = {
    "e.g.", "i.e.", "et al.", "al.", "fig.", "figs.", "eq.", "eqs.", "sec.", "secs.",
    "tab.", "ref.", "refs.", "vs.", "etc.", "approx.", "no.", "nos.", "cf.", "dr.",
    "prof.", "mr.", "ms.", "st.", "inc.", "ltd.", "co.", "dept.", "univ.", "resp.",
    "min.", "max.", "avg.", "std.", "ca.", "viz.", "ibid.", "pp.", "vol.", "ch.",
}
MAX_SENT_CHARS = 700          # 软上限：超过它才考虑强制断开
MAX_SENT_HARD = 1400          # 硬上限：往后看这么多字符仍无句末标点，才真的强制断
# 实测教训：旧值 420 会把 700+ 字符的**正常长句**在逗号处切断，
# 于是句尾出现「…, yet faulttolerant,」这种以逗号结尾的句子（V2 违规 4 例）。


def _prev_token(text: str, i: int) -> str:
    """取 i 位置（标点）之前的一个"词"（含点），用于缩写判定。"""
    j = i
    while j > 0 and not text[j - 1].isspace():
        j -= 1
    return text[j:i + 1].lower()


def _in_math(text: str, i: int) -> bool:
    """i 是否落在 $…$ / \\(…\\) 内（粗略但足够：看两侧未配对符号）。"""
    seg = text[:i]
    if seg.count("$") % 2 == 1:
        return True
    if seg.count("\\(") > seg.count("\\)"):
        return True
    return False


def split_sentences(text: str) -> list[tuple[int, int]]:
    """把一段文本切成句子的 (start, end) 区间（不含首尾空白）。"""
    text = text or ""
    n = len(text)
    if n == 0:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in _END:
            nxt = text[i + 1] if i + 1 < n else ""
            # 小数点/版本号：两侧都是数字
            if ch == "." and i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            if ch == "." and _prev_token(text, i) in _ABBREV:
                i += 1
                continue
            if ch == "." and _in_math(text, i):
                i += 1
                continue
            # 单字母缩写（A. Smith / J.）
            tok = _prev_token(text, i)
            if ch == "." and len(tok) == 2 and tok[0].isalpha() and tok[1] == ".":
                i += 1
                continue
            # 后面紧跟小写字母或数字（"Fig. 3"、"e.g. 5" 已被上面拦住；这里挡 "3.5e-3"）
            if nxt and (nxt.islower()):
                i += 1
                continue
            end = i + 1
            # 收尾引号/括号归入本句
            while end < n and text[end] in "\"')]}":
                end += 1
            seg = text[start:end].strip()
            if seg:
                s0 = start + (len(text[start:end]) - len(text[start:end].lstrip()))
                out.append((s0, end))
            start = end
            i = end
            continue
        # 超长无标点：强制断开，避免出现"整页一句"。
        # 但**先往后看**：只要 MAX_SENT_HARD 内还有句末标点，就继续等它，绝不切在逗号上。
        if i - start >= MAX_SENT_CHARS:
            ahead = [text.find(t, i) for t in _END]
            ahead = [p for p in ahead if p >= 0]
            horizon = min(ahead) if ahead else -1
            if horizon < 0 or horizon > start + MAX_SENT_HARD:
                cut = text.rfind(", ", start, i)
                if cut < start:
                    cut = text.rfind(" ", start, i)
                cut = cut + 1 if cut > start else i
                seg = text[start:cut].strip()
                if seg:
                    s0 = start + (len(text[start:cut]) - len(text[start:cut].lstrip()))
                    out.append((s0, cut))
                start = cut
        i += 1
    tail = text[start:].strip()
    if tail:
        s0 = start + (len(text[start:]) - len(text[start:].lstrip()))
        out.append((s0, n))
    # 去掉纯标点/空白句
    return [(a, b) for a, b in out if text[a:b].strip(" \t\n\u3000.,;:!?·-—")]


def block_sentences(block: dict) -> list[dict]:
    """块 → 句列表，每句带 rects（可能跨行，故是列表）。

    依赖 block 里的：
      text        —— 各行用 \\n 拼接
      _lines      —— [{t, cs, ce, x0, y0, x1, y1}]（group_lines 提供，内部字段）
    返回：[{i, text, from, to, line_from, line_to, rects:[{x0,y0,x1,y1}]}]
    """
    text = block.get("text") or ""
    lines = block.get("_lines") or []
    if not text.strip():
        return []
    if not lines:
        r = block.get("rect") or {}
        rects = [{k: r.get(k) for k in ("x0", "y0", "x1", "y1")}] if r else []
        return [{"i": 0, "text": text, "from": 0, "to": len(text),
                 "line_from": block.get("line_from"), "line_to": block.get("line_to"),
                 "rects": rects}]

    # 块内偏移 → 行号
    sep = block.get("_sep", " ")
    exact = block.get("_spans")
    spans: list[tuple[int, int, dict]] = []      # (block_from, block_to, line)
    if exact and len(exact) == len(lines):
        # 精确区间（含连字符接合后的偏移）优先，避免句→行映射错位
        for (b0, b1, _n), ln in zip(exact, lines):
            spans.append((b0, b1, ln))
    else:
        cur = 0
        for ln in lines:
            t = ln.get("t") or ""
            spans.append((cur, cur + len(t), ln))
            cur += len(t) + len(sep)

    out: list[dict] = []
    for idx, (a, b) in enumerate(split_sentences(text)):
        rects: list[dict] = []
        l_from = l_to = None
        for (s0, s1, ln) in spans:
            if s1 <= a or s0 >= b:
                continue
            lo = max(a, s0) - s0
            hi = min(b, s1) - s0
            t = ln.get("t") or ""
            if not t or hi <= lo:
                continue
            frac0 = lo / max(1, len(t))
            frac1 = hi / max(1, len(t))
            x0 = ln["x0"] + (ln["x1"] - ln["x0"]) * frac0
            x1 = ln["x0"] + (ln["x1"] - ln["x0"]) * frac1
            if x1 - x0 < 0.004:                  # 行尾标点等过窄片段
                x1 = min(ln["x1"], x0 + 0.004)
            rects.append({"x0": round(x0, 4), "y0": round(ln["y0"], 4),
                          "x1": round(x1, 4), "y1": round(ln["y1"], 4)})
            l_from = ln.get("n") if l_from is None else l_from
            l_to = ln.get("n")
        if not rects:
            continue
        out.append({
            "i": idx,
            "text": text[a:b].strip(),
            "from": a, "to": b,
            "line_from": l_from, "line_to": l_to,
            "rects": rects,
        })
    return out
