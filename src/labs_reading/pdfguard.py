#!/usr/bin/env python3
"""病理 PDF 守卫：把"会让 pdfplumber 死循环的文档"登记下来，之后一律**快速跳过**。

## 为什么需要（第四十三轮 D33）

真实语料里有一批病理 PDF（OFC/ICCV 的 slides、某些投稿模板），`pdfminer` 在
`pdftypes.decompress_corrupted` 里会**死循环**。项目里已有两处各自兜底：

- `rag/index._extract_safe()`：抽版面时用独立进程 + 硬超时（超时 kill）；
- `reading/tables.extract_page_tables()`：表格抽取的同类兜底。

但 `reading/layout.page_blocks()` 的热路径上还有**第三个**入口：`tables._page_data()`
（pdfplumber 的 `extract_words`/`find_tables`）。实测 `optics.silicon-photonics/w1e.3` p1：

| 调用 | 现象 |
|---|---|
| `page_blocks(m3j.1, 1)` | 0.08 s ✅ |
| `page_blocks(w1e.3, 1)` | **> 90 s 不返回**（栈在 `pdfminer…decompress_corrupted`） |
| `qa audit`（抽 120 页） | 由 15 s 涨到 **21 min** |

于是把"哪篇是病理 PDF"变成**一份登记表 + 一个带超时的执行器**：
第一次撞上（25 s 超时）就登记；之后所有入口（版面/表格/重建）看到登记表直接跳过，
**只慢一次**，不会再让阅读器整页转圈、也不会把门禁拖成几十分钟。

## 用法

```python
from labs_reading import pdfguard

if pdfguard.is_flagged(doc_id):        # 已知病理 → 立刻走降级路径
    return []

ok, val = pdfguard.bounded(fn, doc_id=doc_id, timeout=25.0)   # 未知 → 带硬超时执行
```

登记表：`data/qa/pathological-pdfs.json`（人可读，可手工删掉某条重试）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

DEFAULT_TIMEOUT = 25.0
_FLAGGED: set[str] = set()
_LOADED = False


def _registry(settings=None) -> Path:
    if settings is not None:
        base = Path(getattr(settings, "data_dir", "") or ".")
        cand = base.parent / "data" / "qa" / "pathological-pdfs.json"
        if cand.parent.is_dir():
            return cand
        return base / "qa" / "pathological-pdfs.json"
    return Path(__file__).resolve().parents[2] / "data" / "qa" / "pathological-pdfs.json"


def _load(settings=None) -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    f = _registry(settings)
    try:
        for it in (json.loads(f.read_text(encoding="utf-8")).get("items") or []):
            if it.get("doc_id"):
                _FLAGGED.add(str(it["doc_id"]))
    except Exception:                                          # noqa: BLE001
        pass


def is_flagged(doc_id: str, settings=None) -> bool:
    _load(settings)
    return bool(doc_id) and doc_id in _FLAGGED


def mark(doc_id: str, why: str, *, settings=None) -> None:
    """登记一篇病理 PDF（同一 doc 只记一次；写盘失败不影响运行）。"""
    if not doc_id:
        return
    _load(settings)
    if doc_id in _FLAGGED:
        return
    _FLAGGED.add(doc_id)
    f = _registry(settings)
    rows = []
    try:
        if f.is_file():
            rows = json.loads(f.read_text(encoding="utf-8")).get("items") or []
    except Exception:                                          # noqa: BLE001
        rows = []
    rows.append({"doc_id": doc_id, "why": why,
                 "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"items": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:                                          # noqa: BLE001
        pass


def bounded(fn, *, doc_id: str = "", timeout: float = DEFAULT_TIMEOUT,
            settings=None) -> tuple[bool, object]:
    """在**独立进程**里跑 `fn()`；超时就 kill 并登记 `doc_id`。

    返回 `(ok, value)`：`ok=False` 表示超时/异常（调用方按"抽不到"降级）。
    为什么用进程而不是 `signal.alarm`：pdfminer 的 C 层循环吞掉字节码边界的信号
    （与 `rag/index._extract_safe` 同一条教训）。
    """
    import multiprocessing as mp
    import threading as _th

    # ⚠ 第四十四轮修正（门禁卡死）：**非主线程不要 fork 子进程**。
    # 实测 `qa tasks` 在 w65 处卡住不动（进程活着但不再前进）；`fork` 在多线程进程里
    # 继承锁状态，若父线程正持锁（sqlite/日志/计数器），子进程一进入就自锁。
    # `pdfplumber` 的死循环只在**已登记的病理 PDF** 上发生（那些页在 `_skip()` 里已直接返回空），
    # 所以非主线程直接**就地执行**即可，不再起子进程、也不再冒险超时。
    if _th.current_thread() is not _th.main_thread():
        try:
            return True, fn()
        except Exception:                                      # noqa: BLE001
            return False, None

    ctx = mp.get_context("fork")
    q = ctx.Queue()

    def _run():
        try:
            q.put(("ok", fn()))
        except Exception as e:                                 # noqa: BLE001
            q.put(("err", f"{type(e).__name__}: {e}"))

    pr = ctx.Process(target=_run, daemon=True)
    pr.start()
    try:
        kind, val = q.get(timeout=timeout)
    except Exception:                                          # noqa: BLE001
        kind, val = None, None
    pr.join(2)
    if pr.is_alive():
        pr.kill()
        pr.join(2)
        mark(doc_id, f"pdfplumber 超时 >{timeout:.0f}s（已登记，后续直接跳过）", settings=settings)
        return False, None
    if kind != "ok":
        return False, None
    return True, val
