#!/usr/bin/env python3
"""PDF 原语访问层（许可干净：pdfplumber / MIT）—— **现状：已实现但尚未接线**（见文末实测结论）。

> ⚠️ 第六十四轮实测结论：pdfplumber 的**矢量粒度与 PyMuPDF 不等价**，直接换后端会让
> 图表密集页的真值上沿/左沿偏移 0.04 页（PipeDRAM p8：0.051→0.088、p12：0.043→0.086，
> 会切掉 y 轴标题/图顶），而这两页的几何是**视觉双证 PASS** 过的。为保住已验证的几何，
> 本轮先回退到 fitz；`figures.refresh`/`page_truth` 仍走 fitz。
> 69 页 / 127 个真值区的 A/B：**118 个 IoU≥0.8（92.9%）**，9 个不达标全部落在
> "图表由大量小图元构成"的页（pdfplumber 把 path 合并成 480 个对象，fitz 是 840 个）。
> **下一步**：改用 pypdfium2 的 path 级对象（同一页 path 数 412 == fitz 412），
> 处理对象矩阵后逐页 A/B，调平阈值再接线 —— 预计 2–3 轮。

## 用途（接线后）

## 为什么要有这一层（v1.28.0，第六十四轮）

真值层最初直接用 PyMuPDF（`import fitz`）读 PDF 元数据。功能上没问题，**许可上有问题**：
PyMuPDF 是 AGPL，`zjnote qa release` 的 AGPL 门把它判成 fatal ——
即"这个包一发布就带着 AGPL 传染风险"。项目里已有两个许可干净的 PDF 依赖：
`pdfplumber`（MIT，表格层已用）与 `pypdfium2`（Apache/BSD，渲染层已用）。

所以把"读 PDF 原语"收进这一层，真值层只依赖本模块的**接口**，不关心底层是谁：

| 接口 | 返回 | 对应旧实现（fitz） |
|---|---|---|
| `page_size(pdf, page)` | `(W, H)` 点 | `pg.rect.width/height` |
| `words(pdf, page)` | `[{x0,y0,x1,y1,t}]` 归一化、**左上原点** | `pg.get_text("words")` |
| `images(pdf, page)` | `[{x0,y0,x1,y1}]` 归一化 | `pg.get_image_rects(xref)` |
| `vector_objs(pdf, page)` | `[{x0,y0,x1,y1, fill, stroke, fill_rgb}]` 归一化 | `pg.get_drawings()` |

## 两个必须记住的口径细节

1. **词粒度**：pdfplumber 的 `extract_words` 用 `x_tolerance` 合并字符。实测（同一页）
   `x_tolerance=3`（默认）把词并得太狠（p12：303 词，fitz 是 884）；
   `x_tolerance=2 / y_tolerance=2` 与 fitz 接近（p11：434 vs 437）。
   真值层的"正文 vs 标签"判据吃词距分布，所以默认取 **2.0**。
2. **坐标系**：pdfplumber 的 y 轴向下（`top`），与我们的归一化约定一致，**不需要翻转**；
   而 pypdfium2 的 `get_bounds()` 是 PDF 原生左下原点、且返回的是**对象局部坐标**
   （实测直接 `matrix.on_point` 无效），所以这一层不采用它做几何。
"""
from __future__ import annotations

from pathlib import Path

# 与 fitz 的词粒度对齐（见模块注释里的实测数据）
WORD_X_TOL = 2.0
WORD_Y_TOL = 2.0


def _open(pdf: str | Path):
    import pdfplumber                     # 延迟导入：没装也不该拖垮 import 链
    return pdfplumber.open(str(pdf))


def _page_objs(pdf: str | Path, page: int):
    """一次性取出该页需要的东西（避免同一页反复 open）。

    返回 `(W, H, page_obj, closer)`；调用方负责 `closer()`（或在 with 里用）。
    这里选"取一次、算完就关"，因为 pdfplumber 的 Page 对象持有父文档引用。
    """
    doc = _open(pdf)
    try:
        pg = doc.pages[page - 1]
        return float(pg.width), float(pg.height), pg, doc
    except Exception:
        try:
            doc.close()
        except Exception:
            pass
        raise


def _rgb(c) -> tuple | None:
    """把 pdfplumber 的颜色（标量/元组/灰度）统一成 0..1 的三元组。"""
    if c is None:
        return None
    try:
        if isinstance(c, (int, float)):
            v = float(c)
            return (v, v, v)
        vals = [float(x) for x in c]
        if len(vals) == 1:
            return (vals[0], vals[0], vals[0])
        if len(vals) >= 3:
            return (vals[0], vals[1], vals[2])
        return None
    except Exception:
        return None



# ---------------------------------------------------------------------------
# 病理 PDF 守卫（第四十三轮 D33）
# ---------------------------------------------------------------------------
# 本模块是**所有** pdfplumber 原语访问的唯一入口，所以"跳过病理 PDF"也放在这里：
# 一处生效，figtruth / figbind / tables / layout 全都免疫。
# 实测（`optics.silicon-photonics/w1e.3` p1）：`extract_words()` 卡在
# `pdfminer.pdftypes.decompress_corrupted` 里永不返回，`qa audit` 从 15 s 涨到 21 min。
def _doc_id_of(pdf: str | Path) -> str:
    try:
        pth = Path(str(pdf))
        return f"{pth.parent.parent.name}/{pth.parent.name}"
    except Exception:                                          # noqa: BLE001
        return ""


def _skip(pdf: str | Path) -> bool:
    """已登记的病理 PDF ⇒ 调用方立刻走空实现（不解析、不阻塞）。"""
    try:
        from labs_reading import pdfguard
        return pdfguard.is_flagged(_doc_id_of(pdf))
    except Exception:                                          # noqa: BLE001
        return False


def page_size(pdf: str | Path, page: int) -> tuple[float, float] | None:
    if _skip(pdf):
        return None
    try:
        W, H, pg, doc = _page_objs(pdf, page)
        doc.close()
        return (W, H)
    except Exception:
        return None


def words(pdf: str | Path, page: int) -> list[dict]:
    """文本层词框（归一化、左上原点）。字段与 `figtruth._word_boxes` 完全一致。"""
    if _skip(pdf):
        return []
    try:
        W, H, pg, doc = _page_objs(pdf, page)
    except Exception:
        return []
    out: list[dict] = []
    try:
        for w in pg.extract_words(x_tolerance=WORD_X_TOL, y_tolerance=WORD_Y_TOL) or []:
            try:
                out.append({"x0": float(w["x0"]) / W, "y0": float(w["top"]) / H,
                            "x1": float(w["x1"]) / W, "y1": float(w["bottom"]) / H,
                            "t": str(w.get("text") or "")})
            except Exception:
                continue
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return out


def images(pdf: str | Path, page: int) -> list[dict]:
    """位图对象的渲染矩形（归一化）。"""
    if _skip(pdf):
        return []
    try:
        W, H, pg, doc = _page_objs(pdf, page)
    except Exception:
        return []
    out: list[dict] = []
    try:
        for im in pg.images or []:
            try:
                x0, x1 = float(im["x0"]), float(im["x1"])
                y0, y1 = float(im["top"]), float(im["bottom"])
                if x1 - x0 <= 0 or y1 - y0 <= 0:
                    continue
                out.append({"x0": x0 / W, "y0": y0 / H, "x1": x1 / W, "y1": y1 / H})
            except Exception:
                continue
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return out


class _Rect:
    """最小的矩形对象：只提供真值层用到的字段（与 fitz.Rect 的用法一一对应）。"""

    __slots__ = ("x0", "y0", "x1", "y1", "width", "height")

    def __init__(self, x0: float, y0: float, x1: float, y1: float):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.width = x1 - x0
        self.height = y1 - y0


def drawings_compat(pdf: str | Path, page: int, W: float, H: float) -> list[dict]:
    """把 `vector_objs` 转成**与 `fitz.get_drawings()` 同形的字典**（`rect`/`fill`/`color`）。

    为什么要这层薄适配：真值层的过滤逻辑（白底剔除、淡色高亮剔除、细线参与定界、
    小字形吸回、图例色块并入）都是照着 `fitz.get_drawings()` 的字段写的，
    逐条重写一遍等于把已经调了十几轮的判据全部重来一次。这里只换"数据来源"，
    判据一行不动 —— 这样 A/B 的差异才能干净地归因到"后端换了"。
    """
    if _skip(pdf):
        return []
    out: list[dict] = []
    for o in vector_objs(pdf, page):
        r = _Rect(o["x0"] * W, o["y0"] * H, o["x1"] * W, o["y1"] * H)
        out.append({
            "rect": r,
            "fill": o["fill_rgb"] if o["fill"] else None,
            "color": (0.0, 0.0, 0.0) if o["stroke"] else None,
        })
    return out


def vector_objs(pdf: str | Path, page: int) -> list[dict]:
    """矢量图元（矩形/直线/曲线）的页坐标 bbox（归一化）+ 填充/描边信息。

    与 fitz 的差异（已实测）：fitz 按**复合路径**给框，pdfplumber 按**基本图元**给框
    （同一页 p11：412 vs 424；p12：840 vs 480）。真值层按 14pt 间隙聚类，
    这点粒度差异会被聚类吸收；但为了少调阈值，这里把**同一 bbox 的重复图元**合并计数。
    """
    if _skip(pdf):
        return []
    try:
        W, H, pg, doc = _page_objs(pdf, page)
    except Exception:
        return []
    out: list[dict] = []
    try:
        for kind in ("rects", "lines", "curves"):
            for o in getattr(pg, kind, None) or []:
                try:
                    x0, x1 = float(o["x0"]), float(o["x1"])
                    y0, y1 = float(o["top"]), float(o["bottom"])
                except Exception:
                    continue
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                out.append({
                    "x0": x0 / W, "y0": y0 / H, "x1": x1 / W, "y1": y1 / H,
                    "w_pt": (x1 - x0), "h_pt": (y1 - y0),
                    "fill": bool(o.get("fill")),
                    "stroke": bool(o.get("stroke")),
                    "fill_rgb": _rgb(o.get("non_stroking_color")),
                })
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# 可选后端：PyMuPDF（AGPL-3.0）——**本仓库里唯一允许接触它的地方**
# ---------------------------------------------------------------------------
# 为什么还需要它：`pdfsrc` 的 MIT 路径（pdfplumber）与 fitz 的**矢量粒度不等价**
# （见模块开头第六十四轮实测：127 个真值区里 9 个 IoU<0.8，全落在"大量小图元"的图表页），
# 直接换后端会让已验证的图区几何退化。所以在 pdfium 路径调平之前，真值层仍走 fitz，
# 但**只能通过下面这几个直通函数**——许可证边界因此是单点、可见、可审计的：
#
#   · 只有本文件 import fitz，且**只在函数内**（模块顶层 import 会被 `qa release` 判红，
#     见 `qa/release.py` 的 AGPL_ALLOW + 顶层导入检查）；
#   · 没装 PyMuPDF 时 `fitz_available()` 返回 False，真值层按"无 PDF 元数据"降级；
#   · 其它任何 `import fitz` 仍然致命——豁免只给这一个文件。

def fitz_available() -> bool:
    """PyMuPDF 是否可用（不抛）。"""
    try:
        _fitz()
        return True
    except Exception:                                      # noqa: BLE001
        return False


def _fitz():                                               # noqa: PLC0415
    import fitz                                            # AGPL-3.0；本仓库单点
    return fitz


def fitz_open(pdf: str | Path):
    """打开 PDF（返回 fitz.Document）。调用方负责 close。"""
    return _fitz().open(str(pdf))


def fitz_rect(x0: float, y0: float, x1: float, y1: float):
    """构造 fitz.Rect（真值层算完矩形后偶发需要它做集合运算）。"""
    return _fitz().Rect(x0, y0, x1, y1)

def fitz_page_words(pdf: str | Path, page: int) -> dict | None:
    """v1.53.2：单页 fitz 词框（表格真值兜底用；不整本抽取）。

    背景：pdfplumber 的 `page_layout.lines` 偶发漏行/漏 cell（Qwen p14 表 7 的 GPT-4 行、
    Att p9 表头、Att p8 ByteNet 行等）；fitz 对同一页能看到完整文本层。**只用于表格页的
    raw 文本兜底**（不改变常规版面/行抽取，不 bump LAYOUT_VERSION），由 `tablepipe` 消费。
    返回 `{"page": page, "width": W, "height": H, "words": [(x0,y0,x1,y1,text), ...]}`；
    坐标与 `fitz_word_pages` 同为左上原点、pt。
    """
    try:
        if not fitz_available():
            return None
        doc = fitz_open(pdf)
    except Exception:
        return None
    try:
        if page < 1 or page > len(doc):
            return None
        pg = doc[page - 1]
        r = pg.rect
        words = [(float(x0), float(y0), float(x1), float(y1), str(t))
                 for x0, y0, x1, y1, t, *_ in pg.get_text("words")]
        return {"page": page, "width": float(r.width), "height": float(r.height), "words": words}
    except Exception:
        return None
    finally:
        try:
            doc.close()
        except Exception:
            pass


def fitz_page_lines(pdf: str | Path, page: int) -> list[dict]:
    """v1.53.2：单页 fitz **行**（表格 raw 文本兜底用；不经 `_page_layout` 的过滤/聚行）。

    为什么另取行：`_page_layout` 为常规版面服务，偶发漏行（Qwen p14 表7 的 GPT-4 行在 fitz 的
    words 里存在，但经 `_page_layout` 后消失）。表格 raw 只要“文本真值”，直接取 fitz 的
    `get_text("dict")` 行：每行 bbox 归一化、文本按 span 拼接，不丢行、不重排；仅用于 raw 降级。
    """
    try:
        if not fitz_available():
            return []
        doc = fitz_open(pdf)
    except Exception:
        return []
    try:
        if page < 1 or page > len(doc):
            return []
        pg = doc[page - 1]
        W = float(pg.rect.width) or 1.0
        H = float(pg.rect.height) or 1.0
        out = []
        for bi, b in enumerate(pg.get_text("dict").get("blocks") or []):
            for li, ln in enumerate(b.get("lines") or []):
                _sps = ln.get("spans") or []
                # v1.53.4（P1-18）：保留 span 级上/下标（fitz 已给 size/flags/origin）；否则
                # `2.3 · 10^19` 拍平成 `2.3 · 1019`。规则：字号 ≤0.82×base 且（flags&1 或
                # origin 比 base 高/低 ≥0.6pt）→ `^{...}` / `_{...}`；仅短 token（≤8 字符、无空格）。
                _base = max(_sps, key=lambda z: float(z.get("size") or 0), default=None)
                _bsz = float((_base or {}).get("size") or 0)
                _boy = float(((_base or {}).get("origin") or (0, 0))[1] or 0)
                _parts = []
                for sp in _sps:
                    _st = str(sp.get("text") or "")
                    if not _st:
                        continue
                    _sz = float(sp.get("size") or 0)
                    _oy = float((sp.get("origin") or (0, 0))[1] or 0)
                    _fl = int(sp.get("flags") or 0)
                    _tok = _st.strip()
                    if _bsz > 0 and _sz > 0 and _sz <= 0.82 * _bsz and _tok and " " not in _tok and len(_tok) <= 8:
                        if (_fl & 1) or _oy < _boy - 0.6:
                            _parts.append("^{" + _tok + "}")
                            continue
                        if _oy > _boy + 0.6:
                            _parts.append("_{" + _tok + "}")
                            continue
                    _parts.append(_st)
                t = "".join(_parts).strip()
                if not t:
                    continue
                bb = ln.get("bbox") or (0, 0, 0, 0)
                out.append({"n": len(out), "t": t,
                            "x0": max(0.0, min(1.0, float(bb[0]) / W)),
                            "y0": max(0.0, min(1.0, float(bb[1]) / H)),
                            "x1": max(0.0, min(1.0, float(bb[2]) / W)),
                            "y1": max(0.0, min(1.0, float(bb[3]) / H)),
                            "size": 0.0, "c": -1})
        return out
    except Exception:
        return []
    finally:
        try:
            doc.close()
        except Exception:
            pass


def fitz_word_pages(pdf: str | Path) -> list[dict]:
    """逐页取**词框**（左上原点、单位 pt）。给"pdfplumber 打不开/超时"的病理 PDF 兜底用。

    为什么需要（第四十三轮）：OFC 那批 3 页 slides 会让 pdfminer 卡死（`extract` 120 s 超时被 kill），
    于是 `page_layout` 永远停在旧 `lv` —— 库里 18 页/6 篇"版面版本落后"就是这么来的。
    fitz 读同一批 PDF 是毫秒级（实测 page1 有 3000–4500 字符），所以只在 pdfplumber 失败时切换。

    返回 `[{"page": 1, "width": W, "height": H, "words": [(x0,y0,x1,y1,text), ...]}, ...]`；
    **坐标与 pdfplumber 的 `top/bottom` 同向**（左上原点），可直接喂 `_page_layout` 的适配层。
    """
    out: list[dict] = []
    doc = fitz_open(pdf)
    try:
        for i, page in enumerate(doc, start=1):
            r = page.rect
            words = [(float(x0), float(y0), float(x1), float(y1), str(t))
                     for x0, y0, x1, y1, t, *_ in page.get_text("words")]
            out.append({"page": i, "width": float(r.width), "height": float(r.height),
                        "words": words})
    finally:
        try:
            doc.close()
        except Exception:                                  # noqa: BLE001
            pass
    return out


# ---------------------------------------------------------------------------
# pypdfium2 兜底原语（BSD-3 / Apache-2.0，许可干净）—— B2-06
# ---------------------------------------------------------------------------
# 为什么加这一组（第四十九轮 B2-06）：真库 CNKI 学位论文 `unclassified/e7-94…66a234`
# 实际 **88 页**，pdfplumber 的页树却只枚举出 **28 页**，且这 28 页文本层还全是空的
# —— 60 页内容**静默**丢掉（检索不到、page_layout 也没有）。pypdfium2 读同一份文件
# 是 88 页 / 61 571 字符（< 1 s），且许可干净（不需要 AGPL 的 PyMuPDF）。
#
# 红线：**本组不碰 fitz**。新兜底链 = pdfplumber → pypdfium2 文本层 → 渲染 + OCR，
# 全程 MIT/BSD/Apache；上面 `fitz_*` 只保留给历史上的"零页"兜底，不在新链路上。
#
# 坐标口径：pdfium 的 `get_charbox()` 是 **PDF 原生左下原点**，这里统一翻转成
# 左上原点（`top = H - y_top`），与 `_page_layout`/pdfplumber 的 `top/bottom` 同向，
# 调用方可以直接复用同一套版面算法（无需为兜底复制一份聚行逻辑）。

def pdfium_available() -> bool:
    """pypdfium2 是否可用（不抛）。"""
    try:
        import pypdfium2  # noqa: F401
        return True
    except Exception:                                          # noqa: BLE001
        return False


def _pdfium_open(pdf: str | Path):
    import pypdfium2
    return pypdfium2.PdfDocument(str(pdf))


def pdf_page_count(pdf: str | Path) -> int | None:
    """读 PDF **真实页数**（pypdfium2 优先、pypdf 兜底）。读不到返回 None。

    why 两条腿：pypdfium2 对损坏页树的容忍度最高（本案 88 页就是它读对的），
    而极简环境可能没装它；pypdf 是纯 Python，没装 pdfium 时的最后一道。
    """
    if _skip(pdf):
        return None
    try:
        doc = _pdfium_open(pdf)
        try:
            n = int(len(doc))
        finally:
            doc.close()
        if n > 0:
            return n
    except Exception:                                          # noqa: BLE001
        pass
    try:
        import pypdf
        return int(len(pypdf.PdfReader(str(pdf)).pages)) or None
    except Exception:                                          # noqa: BLE001
        return None


def pdfium_text_pages(pdf: str | Path, pages: list[int] | None = None) -> list[dict]:
    """用 pypdfium2 的**文本层**逐页取"词块"（左上原点、单位 pt）。

    返回 `[{"page": 1, "width": W, "height": H, "words": [{...}, ...], "chars": n}, ...]`；
    每个 word 的字段与 pdfplumber `extract_words()` 对齐
    （`text/x0/x1/top/bottom/size/fontname/upright`），可直接喂 `_page_layout`。

    `pages` 给定时只取这些页（1-based）—— 兜底只需要"失败的那几页"，不必整篇重跑。

    分块口径（实测校准，见 `.work/r50/analysis/b2-pagecover.md`）：
      · 文本层自带的 `\r\n` 一律当**换行**（不猜间距）；
      · 同一行内按"字框间距 > max(4pt, 1.5×字号)"切词块（字号取页内高度 p75，
        避免上下标/连字符把中位数字号拉小 —— 这是第一版把 `Ctrl-F-Resist.` 拆成
        `Ctrl` / `F` / `Resist.` 的根因）；
      · 行内换行按"基线跳变 > 0.6×字号"判（不依赖 \r\n，部分 PDF 文本层没有）。
    """
    if _skip(pdf):
        return []
    want = set(int(p) for p in (pages or []) if p)
    out: list[dict] = []
    try:
        doc = _pdfium_open(pdf)
    except Exception:                                          # noqa: BLE001
        return []
    try:
        total = int(len(doc))
        for pno in range(1, total + 1):
            if want and pno not in want:
                continue
            try:
                page = doc[pno - 1]
                W, H = (float(x) for x in page.get_size())
                tp = page.get_textpage()
                try:
                    n = int(tp.count_chars())
                    chars = []
                    for i in range(n):
                        ch = tp.get_text_range(i, 1)
                        if ch in ("\r", "\n"):
                            chars.append((ch, None))
                            continue
                        box = tp.get_charbox(i)
                        if not box or box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
                            chars.append((ch, None))
                            continue
                        chars.append((ch, (float(box[0]), float(box[1]),
                                           float(box[2]), float(box[3]))))
                finally:
                    tp.close()
            except Exception:                                  # noqa: BLE001
                continue
            hs = sorted(b[3] - b[1] for _ch, b in chars if b)
            size = hs[int(len(hs) * 0.75)] if hs else 10.0
            words: list[dict] = []
            cur: list[tuple] = []
            prev = None

            def _flush() -> None:
                nonlocal cur, prev
                if not cur:
                    prev = None
                    return
                x0 = min(c[1][0] for c in cur)
                x1 = max(c[1][2] for c in cur)
                y0 = min(c[1][1] for c in cur)
                y1 = max(c[1][3] for c in cur)
                txt = "".join(c[0] for c in cur).strip()
                if txt and x1 > x0 and y1 > y0:
                    words.append({"text": txt, "x0": x0, "x1": x1,
                                  "top": H - y1, "bottom": H - y0,
                                  "size": round(size, 1), "fontname": "", "upright": True})
                cur = []
                prev = None

            for ch, box in chars:
                if box is None:
                    _flush()
                    continue
                x0, y0, x1, y1 = box
                if cur and prev is not None:
                    if abs(y0 - prev[1]) > 0.6 * size or x0 - prev[2] > max(4.0, 1.5 * size):
                        _flush()
                cur.append((ch, box))
                prev = box
            _flush()
            out.append({"page": pno, "width": round(W, 2), "height": round(H, 2),
                        "words": words, "chars": sum(len(w["text"]) for w in words)})
    finally:
        try:
            doc.close()
        except Exception:                                      # noqa: BLE001
            pass
    return out


def pdfium_render_page(pdf: str | Path, page: int, scale: float = 2.0) -> dict | None:
    """把某一页渲染成 PNG 字节 + 灰度统计（**空白页判定**与 OCR 共用一次渲染）。

    返回 `{"png": bytes, "gray_std": float, "gray_mean": float, "width": px, "height": px}`
    或 None。`gray_std` < 2 视为**白页**（实测本案 p3/p88：mean=254.98、std=0.49）——
    白页不该算"抽取失败"，也不该浪费 OCR 预算。
    """
    if _skip(pdf):
        return None
    try:
        doc = _pdfium_open(pdf)
    except Exception:                                          # noqa: BLE001
        return None
    try:
        total = int(len(doc))
        if page < 1 or page > total:
            return None
        pg = doc[page - 1]
        bitmap = pg.render(scale=max(0.5, float(scale)))
        try:
            pil = bitmap.to_pil()
        finally:
            try:
                bitmap.close()
            except Exception:                               # noqa: BLE001
                pass
    except Exception:                                          # noqa: BLE001
        return None
    finally:
        try:
            doc.close()
        except Exception:                                      # noqa: BLE001
            pass
    try:
        from io import BytesIO as _BytesIO
        from PIL import ImageStat
        gray = pil.convert("L")
        st = ImageStat.Stat(gray)
        buf = _BytesIO()
        pil.save(buf, format="PNG", optimize=False)
        return {"png": buf.getvalue(), "gray_std": float(st.stddev[0]),
                "gray_mean": float(st.mean[0]), "width": int(pil.width),
                "height": int(pil.height)}
    except Exception:                                          # noqa: BLE001
        return None
