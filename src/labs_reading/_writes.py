"""进程内「只读 / 不落盘」上下文（P1-1 隔离开关）。

入口函数（`page_blocks(write=False)` / `analyze_page(persist=False)`）有显式参数；
但 `page_blocks` → figbind → tables 这类**深调用链**没法把参数逐层往下传，
所以这里用一个线程本地计数器兜底：进入只读操作时 +1，写原语（crop_region /
块缓存写 / reflow / 侧车写 / 渲染缓存写）检查 `readonly_active()` 为真即不落盘。

计数器可嵌套、可重入，异常退出时由 `readonly.__exit__` 兜底归零。
"""
from __future__ import annotations

import threading

_local = threading.local()


def _depth() -> int:
    return int(getattr(_local, "depth", 0))


def readonly_active() -> bool:
    """当前线程是否处于只读区间（任何写原语都应跳过落盘）。"""
    return _depth() > 0


class readonly:
    """进入只读区间（嵌套安全）。用法：`with readonly(): ...`。"""

    def __enter__(self):
        _local.depth = _depth() + 1
        return self

    def __exit__(self, *exc):
        _local.depth = max(0, _depth() - 1)
        return False
