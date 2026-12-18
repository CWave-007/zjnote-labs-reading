"""块合并：把"句子中间被切开"的碎片并回完整段落。

规则（2026-10-30 整篇校验后的设计）：
  - 正文/小标题：若块**不以句末标点结尾** → 与相邻块合并（连字符结尾直接拼接）；
  - 题注/表格/代码是"流外块"：正文被浮动表格/图题打断时，**跨过它们**找同一段的续句
    （实测 2609.30914 p7 左栏末句 "…is obtained from a" 的续句在右栏表格之后，
     不跨块合并就变成两个都不以句末结尾的卡片）；
  - 代码/表格清单被页内行距切成几十块 → 同栏同类块并成一张"清单卡"；
  - 合并后重编号 block_id，避免撞号。
纯函数，无 IO，可单测。
"""
from __future__ import annotations

END = (".", "。", "!", "！", "?", "？", ":", "：")
FLOW = ("body", "heading")
LIST = ("code", "table")
LOOKAHEAD = 8                                      # 最多跨过 8 个流外块


def _rect_union(a: dict, b: dict) -> dict:
    a, b = a or {}, b or {}
    return {
        "x0": min(a.get("x0", 1), b.get("x0", 1)),
        "y0": min(a.get("y0", 1), b.get("y0", 1)),
        "x1": max(a.get("x1", 0), b.get("x1", 0)),
        "y1": max(a.get("y1", 0), b.get("y1", 0)),
    }


def _join(left: str, right: str) -> str:
    l = (left or "").rstrip()
    r = (right or "").lstrip()
    if l.endswith("-"):
        return l[:-1] + r
    return (l + " " + r).strip()


def _combine(b: dict, nxt: dict) -> dict:
    merged = dict(b)
    merged["text"] = _join(b.get("text") or "", nxt.get("text") or "")
    # 跨栏合并出来的段落：栏号置 -1（整幅），否则它只在前一栏可见，
    # 读后一栏时这段就"消失"了（实测 2609.30914 p7 的 Wake model 段）。
    if b.get("col") != nxt.get("col"):
        merged["col"] = -1
    merged["char_end"] = nxt.get("char_end")
    merged["line_to"] = nxt.get("line_to")
    # v1.13.0：行号必须**逐项相加**，不能只留首尾 —— 只留首尾会让这个块"声称"拥有
    # 中间那些其实属于别的块的行（2609.30914 p1 的 b5 因此声称 39–61、把 6 个块整个包住，
    # 点哪儿都命中它）。repair_geometry 依赖 line_ids 做行归属，这里必须一起维护。
    merged["line_ids"] = (b.get("line_ids") or []) + (nxt.get("line_ids") or [])
    merged["rect"] = _rect_union(b.get("rect") or {}, nxt.get("rect") or {})
    # v1.13.0：**多矩形块**。跨栏/跨块续接的块在几何上是"两片"，只留并集会让它看起来
    # 覆盖整页（2609.30914 p1 的 b5：col0 底部 + col1 顶部，并集 x0.08–0.92 / y0.41–0.91，
    # 把同页 6 个块整个包住 → 点哪儿都命中它）。这里显式记下"它到底占哪几片"，
    # 高亮/命中都用这些片，并集只作兼容字段。
    parts = []
    for src in (b, nxt):
        for r in (src.get("rects") or [src.get("rect")]):
            if r:
                parts.append(dict(r))
    if parts:
        merged["rects"] = parts
    merged["_lines"] = (b.get("_lines") or []) + (nxt.get("_lines") or [])
    # v1.53.4：`_spans` 是 [块内起点, 块内终点, 行号]；右片必须按合并文本偏移重基准，
    # 否则后半段句子的 rect 丢失（DS p11 8 句只剩前 4 句 → partial_align）。
    _lt = (b.get("text") or "").rstrip()
    _off = (len(_lt) - 1) if _lt.endswith("-") else (len(_lt) + 1)
    _bs = [list(sp) for sp in (b.get("_spans") or []) if isinstance(sp, (list, tuple)) and len(sp) >= 2]
    _ns = []
    for sp in (nxt.get("_spans") or []):
        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
            _sp = list(sp)
            _sp[0] = int(_sp[0]) + _off
            _sp[1] = int(_sp[1]) + _off
            _ns.append(_sp)
    merged["_spans"] = _bs + _ns
    return merged


_CAPS_TAIL_MAX_WORDS = 16


def _caps_tail(b: dict) -> bool:
    """像"题注尾巴"的块：全大写、短、单行（"METEOROLOGICAL CONVENTION (0◦ = NORTH)."）。

    实测 `2609.30914` p7：题注第二行没有 "TABLE IX" 前缀，被当成正文并进了上一段，
    译文里出现"…is obtained from a METEOROLOGICAL CONVENTION (0◦ = NORTH)."这种混拼。
    """
    t = (b.get("text") or "").strip()
    if not t or b.get("role") not in ("body", "heading"):
        return False
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    caps = sum(1 for c in letters if c.isupper()) / len(letters)
    return caps >= 0.85 and len(t.split()) <= _CAPS_TAIL_MAX_WORDS and len(t) <= 140


def _lower_start(text: str) -> bool:
    """续句是否以小写开头（允许先出现破折号/引号/括号/项目符号）。

    实测 `2609.30914` p4：正文"…d = {50, 200, 1000}), and" 的续句以破折号开头
    （"— C++ driver programs CxxWrap …"），旧判据只看首字符 → 漏接，变成两段半句。
    """
    t = (text or "").strip().lstrip("—–-•·\"'“‘（(\u3000 ")
    return bool(t) and t[:1].islower()


_CONT_TAIL = (" and", " or", " but", " the", " of", " to", " in", " for", " with", " by",
              " that", " which", " as", " is", " are", " was", " were", " from", " on",
              " at", " than", " while", " when", " not", " a", " an", " we", " it")


def _ends_open(b: dict) -> bool:
    """以**连接词/冠词/介词**收尾 = 句子必未完（最强续接信号）。

    实测 `2609.30914` p4：正文"…（Rastrigin, Rosenbrock, d = {50,200,1000}）, and" 之后
    隔着表格，续句以大写开头（"Table I gives…"），只靠"小写开头"判据会漏接。
    """
    t = (b.get("text") or "").strip().lower()
    if not t or t.endswith((".", "。", "!", "！", "?", "？", ":", "：")):
        return False
    return any(t.endswith(x) for x in _CONT_TAIL)


def _heading_mix(a: dict, b: dict) -> bool:
    """标题与正文不得互相合并（"C. Multi-Language Integration" + 下一段正文）。

    标题永远不以句末标点结尾，若只看"开口"就会被并进正文段 —— 实测 `2609.30914` p3
    一个块里塞了 2 级标题 + 正文，逐段翻译把标题当句子译进段落。
    同类合并（标题+标题、正文+正文）仍然允许。
    """
    if a.get("head") or b.get("head"):
        return True                       # 独占行标题：永远不并
    return (a.get("role") == "heading") != (b.get("role") == "heading")


def _open_ended(b: dict) -> bool:
    if b.get("no_merge_after"):
        return False          # v1.13.0：被降级成 body 的列表项/整句是**结构断点**
    if b.get("role") == "heading":
        # 标题**永远不吸收后文**（v1.13.0）：`1. Introduction` 这类章节号标题本身不以
        # 句末标点结尾，会被 _open_ended 判成"未完结"，于是把整节引言并进标题块，
        # 用户看到的正是"Abstract/Introduction 断在不合理的位置"。
        return False
    t = (b.get("text") or "").strip()
    # 只在"确实未完结"时合并：不以句末标点结尾，或以冒号引导下文。
    # （不要用"长度短"做判据——会把 "done." 这样的完整短句也并掉，已有单测守着）
    return bool(b.get("role") in FLOW and t
                and (not t.endswith(END) or t.endswith((":", "："))))


def _bridge(blocks: list[dict]) -> list[dict]:
    """跨过流外块（表格/题注/代码）把被它们打断的续句接回去。

    续句判据（宁可漏接不可错接）：跳过非流块后遇到的**第一个**流块，
    与当前块同栏或跨栏都可以（双栏论文里段落在栏缝续接），但必须以**小写字母**开头
    （"piecewise-linear power curve…"、"empirically at bfloat16…"）。
    """
    out: list[dict] = []
    used: set[int] = set()
    for i, b in enumerate(blocks):
        if i in used:
            continue
        if _open_ended(b):
            skipped = 0
            for j in range(i + 1, min(i + 1 + LOOKAHEAD, len(blocks))):
                nb = blocks[j]
                nrole = nb.get("role")
                # 题注尾巴（全大写短行）也不是"续句"，跳过它继续找真正的续句
                if nrole not in FLOW or _caps_tail(nb):
                    skipped += 1
                    continue
                nt = (nb.get("text") or "").strip()
                # 只有"中间确实隔着流外块"才允许跨块/跨栏接续：
                # 相邻的异栏块（左栏末段 | 右栏首段）是两段，不许并（有单测守着）。
                if skipped and not _heading_mix(b, nb) and not _caps_tail(nb) and (
                        _lower_start(nt) or (_ends_open(b) and nb.get("role") == "body")):
                    # v1.13.0：**跨栏不并**（与 merge_fragments 同口径）。
                    # 实测 2609.30914 p4 的 b15 就这样把左右栏 5 片段并成一块，
                    # rect 横跨整页、文本却是拼接品，视觉上出现"同句重复 + 译文错配"。
                    if isinstance(b.get("col"), int) and isinstance(nb.get("col"), int) \
                            and b.get("col") != nb.get("col"):
                        nb["cont_in"] = True
                        nb["cont_kind"] = "bridge"
                    else:
                        b = _combine(b, nb)
                        used.add(j)
                break
        out.append(b)
    return out


def merge_fragments(blocks: list[dict], *, bridge: bool = True) -> list[dict]:
    out: list[dict] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        same_col = nxt is not None and nxt.get("col") == b.get("col")
        # 代码清单/表格被切成几十个小块（2609.30914 p12 一个 C++ 清单被切成 11 块）
        # → 同栏相邻的同类块一律并成一个"清单块"，阅读器里是一张卡而不是十一张。
        run_same = (b.get("role") in LIST and same_col
                    and nxt is not None and nxt.get("role") == b.get("role"))
        # 换栏续接：左栏末段在下一条栏（右栏）顶部继续，与"换页续接"同构。
        # 判据要严（否则会把两段无关文字并一起）：必须**开口**且下一块以小写字母开头。
        col_next = (nxt is not None and b.get("role") in FLOW
                    and nxt.get("role") == "body"
                    and isinstance(nxt.get("col"), int) and isinstance(b.get("col"), int)
                    and nxt["col"] > b["col"]
                    and _lower_start(nxt.get("text") or ""))
        adjacent = ((same_col or col_next) and nxt is not None
                    and ((_open_ended(b) and nxt.get("role") in FLOW
                          and not _heading_mix(b, nxt) and not _caps_tail(nxt)) or run_same))
        # v1.13.0（T1）：**换栏续接不再合并**，改成给下一块打 `cont_in` 标记。
        # 为什么：跨栏合并会把两段的 bbox 并成"整幅大矩形"（2609.30914 p1 的 b5 因此
        # 覆盖 x 0.08–0.92 / y 0.41–0.91，把同页 6 个块整个包住，点哪儿都命中它；
        # p2 的 b9 更夸张，rect 几乎整页）。阅读连续性由卡片顺序 + 「续上栏」标记表达，
        # 不再靠几何硬并。
        if adjacent and col_next:
            nxt["cont_in"] = True
            nxt["cont_kind"] = "col"
            adjacent = False
        if adjacent:
            out.append(_combine(b, nxt))
            i += 2
            continue
        out.append(b)
        i += 1
    if bridge:
        out = _bridge(out)
    for idx, blk in enumerate(out):
        blk["block_id"] = f"b{idx}"
        blk["order"] = idx
    return out

def merge_span_continuation(blocks: list[dict]) -> list[dict]:
    """v1.27.0：**通栏段后面紧跟的窄续行并回去**（修 DDR5 p1 摘要被切断）。

    背景：v1.27.0 的"通栏行整行归属"按行判定——真正跨过栏缝的行才算 span。
    摘要最后几行很短、不跨缝，于是被分到 col=0，和 col=-1 的摘要块**分成两块**，
    摘要看起来"被切开"（W32 实测：`ml.hardware/2609.36111 p1` 摘要 0.172–0.436
    之后又出现 0.103–0.378 × 0.384–0.396 的 5 词碎片）。

    判据（严格，四项同时满足）：
      ① 前一块是通栏（col=-1）、`role` 属 FLOW、且**开口**（无句末标点）；
      ② 后一块是 body、col≥0、首字母小写；
      ③ 后一块的 y 区间**落在前一块 y 区间之内**（同一条带，不是下一段）；
      ④ 后一块的 x 区间落在前一块 x 区间之内，且宽 ≤60% 前块宽（短行特征）。
    """
    out: list[dict] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        try:
            br = {k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
            nr = {k: float(nxt["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
        except Exception:
            out.append(b)
            i += 1
            continue
        ok = (nxt is not None
              and int(b.get("col", -2)) == -1 and b.get("role") in FLOW
              and int(nxt.get("col", -2)) >= 0 and nxt.get("role") == "body"
              and _open_ended(b) and _lower_start(nxt.get("text") or "")
              and br["y0"] - 0.004 <= nr["y0"] and nr["y1"] <= br["y1"] + 0.004
              and br["x0"] - 0.004 <= nr["x0"] and nr["x1"] <= br["x1"] + 0.004
              and (nr["x1"] - nr["x0"]) <= 0.6 * max(1e-6, br["x1"] - br["x0"]))
        if ok:
            out.append(_combine(b, nxt))
            i += 2
            continue
        out.append(b)
        i += 1
    return out

def merge_open_body_continuation(blocks: list[dict], *, gap: float = 0.04) -> list[dict]:
    """v1.27.0：**相邻 body 块的续行合并**（修 `tial CPU baseline…` 这类被切开的句子）。

    实测 `math.optimization/2609.30914 p4`：`… drawn from industrial use cases. Har`（0.664–0.724）
    后面 0.756 处又出现 `tial CPU baseline for a population size of P = 10,`——
    前块开口、后块小写开头、竖向间隙 0.032、横向被前块包住，是同一句被切断。
    判据（四项同时）：前块 body + 开口；后块 body + 首字母小写；竖向 gap ≤ `gap`；
    后块 x 区间落在前块 x 区间内。
    """
    out: list[dict] = []
    LIST_MARK = re.compile(r"^(?:\d+|[a-zA-Z])[).]\s")
    i = 0
    while i < len(blocks):
        b = blocks[i]
        # 跳过中间的列表项：`drawn from industrial use cases. Har` →（`d) maximum generation`）→
        # `tial CPU baseline …`，续句被列表项隔开（实测 2609.30914 p4）。
        j = i + 1
        skipped = 0
        while (j < len(blocks) and skipped < 2
               and LIST_MARK.match((blocks[j].get("text") or "").strip())):
            j += 1
            skipped += 1
        nxt = blocks[j] if j < len(blocks) else None
        ok = False
        if nxt is not None and b.get("role") == "body" and nxt.get("role") == "body" \
                and _open_ended(b) and _lower_start(nxt.get("text") or ""):
            try:
                br = {k: float(b["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
                nr = {k: float(nxt["rect"][k]) for k in ("x0", "y0", "x1", "y1")}
                ok = (0 <= nr["y0"] - br["y1"] <= gap
                      and br["x0"] - 0.01 <= nr["x0"] and nr["x1"] <= br["x1"] + 0.01)
            except Exception:
                ok = False
        if ok:
            out.append(_combine(b, nxt))
            i = j + 1              # 跳过被合并的块（中间可能还有列表项，原样保留在后面）
            continue
        out.append(b)
        i += 1
    return out

def merge_bitfield_rows(blocks: list[dict], *, max_gap: float = 0.02) -> list[dict]:
    """v1.27.0：**竖排比特域表**（`SIGN` / `EXPONENT HIGH` / `[14:11]` / …）合成一块。

    实测 `net.reliability/2610.02240 p5`：这是一张"位域布局表"，被拆成 5 组 `code` + 5 组 `junk`
    （`SIGN`、`[15]`、`EXPONENT HIGH`、`[14:11]`…），pdfplumber 也检不出表格结构，
    于是 `ui` 门的 W12（图表卡必须是真 `<table>`）判红——它是**该页唯一的表格**。
    做法：把竖向相邻（gap ≤ `max_gap`）、同栏、都是短行（≤40 字符、无句末标点）、
    且角色是 code/junk/table 的块并成一块，并把角色设为 `table`（后续由 `is_table_like`/单元格重建兜底）。
    只有并出 ≥3 行才算成功（避免把两三个碎片当表）。
    """
    if not blocks:
        return blocks
    out: list[dict] = []
    run: list[dict] = []

    def _flush() -> None:
        nonlocal run
        if len(run) >= 3:
            base = run[0]
            merged = dict(base)
            merged["text"] = "\n".join((b.get("text") or "") for b in run)
            merged["raw"] = merged["text"]
            xs0 = min(float(b["rect"]["x0"]) for b in run)
            ys0 = min(float(b["rect"]["y0"]) for b in run)
            xs1 = max(float(b["rect"]["x1"]) for b in run)
            ys1 = max(float(b["rect"]["y1"]) for b in run)
            merged["rect"] = {"x0": xs0, "y0": ys0, "x1": xs1, "y1": ys1}
            merged["role"] = "table"
            merged.pop("junk", None)
            merged["bitfield_rows"] = len(run)
            for k in ("line_ids", "_lines", "_spans", "sentences"):
                vals = []
                for b in run:
                    v = b.get(k)
                    if isinstance(v, list):
                        vals.extend(v)
                if vals:
                    merged[k] = vals
            out.append(merged)
        else:
            out.extend(run)
        run = []

    def _row_like(b: dict) -> bool:
        t = (b.get("text") or "").strip()
        if not t or len(t) > 40:
            return False
        if t.endswith((".", "。", "!", "!", "?", "？")):
            return False
        return str(b.get("role")) in ("code", "junk", "table")

    for b in blocks:
        if not _row_like(b):
            _flush()
            out.append(b)
            continue
        if run:
            prev = run[-1]
            try:
                gap = float(b["rect"]["y0"]) - float(prev["rect"]["y1"])
                same_col = int(b.get("col", -1)) == int(prev.get("col", -2))
            except Exception:
                gap, same_col = 9.0, False
            if gap > max_gap or not same_col:
                _flush()
        run.append(b)
    _flush()
    for i, blk in enumerate(out):
        blk["block_id"] = f"b{i}"
        blk["order"] = i
    return out

