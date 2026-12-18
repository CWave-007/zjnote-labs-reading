"""labs_reading 命令行入口：仅提供 `--selftest`（不联网、不写库）。"""
from __future__ import annotations

import sys

from labs_reading import __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in ("--selftest", "-s"):
        print("用法: python -m labs_reading --selftest")
        return 2
    print(f"labs_reading {__version__} 自检")
    # 只用纯函数：不依赖库根、不依赖网络
    from labs_reading.layout import split_paragraphs, looks_like_non_prose_fragment
    blocks = [{"block_id": "b0", "text": "Hello world. This is a sentence.",
               "rect": {"x0": 0, "y0": 0, "x1": 100, "y1": 10}}]
    n_split = split_paragraphs(blocks)          # 就地切分，返回切点数（int）
    print(f"  段落切点={n_split} 块数={len(blocks)} 非散文判定={looks_like_non_prose_fragment('Fig. 3: results')}")
    assert isinstance(n_split, int) and len(blocks) >= 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
