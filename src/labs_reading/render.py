"""页面与图区渲染（pypdfium2，BSD-3/Apache-2.0；不用 AGPL 的 PyMuPDF）。

渲染结果按 (doc, page, dpi) 落盘缓存，重复打开不再渲染。
"""
from __future__ import annotations

import threading

import hashlib
from pathlib import Path

from labs_core.config import Settings
from labs_core import files as F
from labs_reading import _writes


def _cache_path(settings: Settings, doc_id: str, name: str) -> Path:
    safe = doc_id.replace("/", "__")
    p = settings.data_dir / "render" / safe / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _cache_path_of(settings: Settings, doc_id: str, name: str) -> Path:
    """同上，但**不建目录**（只读命中检查用；P1-1 只读态不落盘）。"""
    safe = doc_id.replace("/", "__")
    return settings.data_dir / "render" / safe / name


# v1.23.0（R22-④）：**pypdfium2 的 PDF 文档对象不是线程安全的**。
# 重建脚本用线程并发（workers>1）时，多线程同时 open/render 同一个 PDF 会偶发抛异常，
# 而 `figures._analyze_region` 把渲染异常当成"这张图没有内容"吞掉 → 图区直接消失
# （实测全库重建后 374 页的图区数变少、个别页从 2 个掉到 0 个）。
# 这里用一个进程内锁把渲染串行化：慢一点，但结果确定。
_RENDER_LOCK = threading.Lock()


def page_png(settings: Settings, doc_id: str, page: int, *, dpi: int = 130,
             force: bool = False) -> bytes:
    """整页渲染 PNG。"""
    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        raise FileNotFoundError(f"该论文没有 PDF：{doc_id}")
    out = _cache_path(settings, doc_id, f"p{page}@{dpi}.png")
    if out.exists() and not force:
        return out.read_bytes()
    import pypdfium2 as pdfium
    with _RENDER_LOCK:                      # v1.23.0：pypdfium2 非线程安全，串行化
        doc = pdfium.PdfDocument(str(pdf))
        try:
            if page < 1 or page > len(doc):
                raise IndexError(f"页码越界：{page}（共 {len(doc)} 页）")
            pg = doc[page - 1]
            bitmap = pg.render(scale=dpi / 72.0)
            img = bitmap.to_pil()
            import io
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            out.write_bytes(buf.getvalue())
            return buf.getvalue()
        finally:
            try:
                doc.close()
            except Exception:
                pass


def page_image(settings: Settings, doc_id: str, page: int, *, dpi: int = 120):
    """整页渲染成 PIL Image（**不落盘**，v1.25.0 图卡机制换代 S1）。

    为什么不复用 `page_png`：它按 (doc,page,dpi) 落盘缓存。图卡提议层要读像素统计，
    全库约 5000 个图页 → 光 PNG 就是 700 MB 级别，9p 盘上不值得。
    单页渲染实测 ~40 ms，只发生在 `page_blocks` 的**冷路径**（图卡绑定阶段），可接受。
    """
    import pypdfium2 as pdfium

    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        raise FileNotFoundError(f"该论文没有 PDF：{doc_id}")
    with _RENDER_LOCK:                      # pypdfium2 非线程安全，串行化
        doc = pdfium.PdfDocument(str(pdf))
        try:
            if page < 1 or page > len(doc):
                raise IndexError(f"页码越界：{page}（共 {len(doc)} 页）")
            bitmap = doc[page - 1].render(scale=dpi / 72.0)
            return bitmap.to_pil()
        finally:
            try:
                doc.close()
            except Exception:
                pass


def crop_png(settings: Settings, doc_id: str, page: int, rect: dict, *, dpi: int = 200,
             write: bool = True) -> bytes:
    """按归一化 rect 裁剪（图区取证/图译用）。

    ⚠️ 第四十五轮（2026-11-25）：**入口强制归一化类型**。
    现场：图内文字刷新时 3 页打印 `裁图失败 ... TypeError: unsupported operand type(s)
    for -: 'str' and 'int'` —— `page - 1` 拿到了字符串页码（调用方从 JSON/文件名取的
    `"11"` 而不是 `11`）。异常被 `_analyze_region` 吞掉 ⇒ 该图区**静默消失**，
    整页 regions 变 0 ⇒ 侧车被覆盖成空（`ml.serving/…cloudmatrix384` p11/p17/p29
    三页的图内文字实测被抹掉）。这里把 `page` 收成 int、`rect` 四个坐标收成 float，
    让"谁传了字符串"不再能把图区变成 0；同时 rect 归一化后参与缓存键，
    同几何的 str/float 两种写法命中同一张缓存图。

    `write=False`（P1-1 隔离）：只渲染到内存、**不写 `data/render` 缓存**；命中缓存仍直接读。
    """
    import io

    import pypdfium2 as pdfium
    from PIL import Image

    page = int(page)
    dpi = int(dpi)
    _rect = {k: float(rect.get(k) if rect.get(k) is not None else d)     # noqa: SIM118
             for k, d in (("x0", 0.0), ("y0", 0.0), ("x1", 1.0), ("y1", 1.0))}
    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        raise FileNotFoundError(f"该论文没有 PDF：{doc_id}")
    key = hashlib.sha1(f"{doc_id}|{page}|{_rect}|{dpi}".encode()).hexdigest()[:16]
    out = _cache_path_of(settings, doc_id, f"fig-{page}-{key}.png")
    if out.exists():
        return out.read_bytes()
    with _RENDER_LOCK:                      # v1.23.0：pypdfium2 非线程安全，串行化
        doc = pdfium.PdfDocument(str(pdf))
        try:
            pg = doc[page - 1]
            bitmap = pg.render(scale=dpi / 72.0)
            img = bitmap.to_pil()
        finally:
            try:
                doc.close()
            except Exception:
                pass
    w, h = img.size
    x0 = max(0, int(_rect["x0"] * w))
    y0 = max(0, int(_rect["y0"] * h))
    x1 = min(w, int(_rect["x1"] * w) + 1)
    y1 = min(h, int(_rect["y1"] * h) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("裁剪区域为空")
    crop = img.crop((x0, y0, x1, y1))
    buf = io.BytesIO()
    crop.save(buf, format="PNG", optimize=True)
    if write and not _writes.readonly_active():
        out = _cache_path(settings, doc_id, f"fig-{page}-{key}.png")
        out.write_bytes(buf.getvalue())
    return buf.getvalue()


def page_size(settings: Settings, doc_id: str) -> tuple[int, float, float]:
    """返回 (页数, 首页宽, 首页高)（pt）。"""
    import pypdfium2 as pdfium
    domain, pid = F.split_doc_id(doc_id)
    pdf = F.pdf_path(settings, domain, pid)
    if not pdf:
        raise FileNotFoundError(doc_id)
    doc = pdfium.PdfDocument(str(pdf))
    try:
        n = len(doc)
        p0 = doc[0]
        return n, float(p0.get_width()), float(p0.get_height())
    finally:
        try:
            doc.close()
        except Exception:
            pass
