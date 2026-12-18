"""labs-reading 契约测试：版面块语义 / 渲染 / 像素路 / 对照翻译。

分工说明（重要）：**"PDF 取词→聚行判栏"在 labs-rag**（`_page_layout`），本仓的输入是
已经抽好的页行数据（`page_layout` 行），输出是**块级语义**（角色、段落、题注、图卡、译文）。
所以这里用 `fixtures.DEMO_PAGE`（主仓 v1.44.28 实测输出）作为稳定输入，用合成 PDF 验证
渲染与像素路 —— 这样既真实又不依赖 labs-rag。

黄金值来源：主仓 zjnote v1.44.28 在同样 fixture 上的实测输出（见每条断言上方的注释）。
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import types

import pytest

from fixtures import make_settings, seed_page_layout, seed_pdf, DEMO_PAGE


def test_main_repo_not_importable():
    assert importlib.util.find_spec("zjnote") is None, "测试环境里存在主仓 zjnote，独立性验证无效"


def test_version_and_data_files_inside_package():
    """包数据随包发布：字表与术语表必须落在**已安装的包目录内**。"""
    import labs_reading
    pkg = pathlib.Path(labs_reading.__file__).parent
    vocab = pkg / "figure_vocab.bin"
    gloss = pkg / "glossary_dict.json"
    assert vocab.is_file() and vocab.stat().st_size > 100_000
    assert gloss.is_file() and gloss.stat().st_size > 1_000


def test_block_roles_golden(tmp_path):
    """块语义黄金值：标题/机构/小标题/正文/表格题注/图题必须被分清。

    实测（主仓 v1.44.28，DEMO_PAGE + 无墨迹 PDF）：
    ['title', 'affiliation', 'heading', 'body', 'body', 'caption', 'caption']
    """
    from labs_reading import layout as L
    s, conn = make_settings(tmp_path)
    seed_pdf(s, ink_boxes=False)
    seed_page_layout(conn)
    pb = L.page_blocks(s, "ml.serving/demo", 1)
    blocks = pb["blocks"]
    assert [b.get("role") for b in blocks] == [
        "title", "affiliation", "heading", "body", "body", "caption", "caption"]
    assert blocks[0]["text"] == "PagedAttention: Efficient Memory Management for LLM Serving"
    assert blocks[5]["text"].startswith("Table 1: Throughput comparison")
    assert blocks[6]["text"].startswith("Figure 1: Paged KV cache layout")
    assert (pb.get("columns") or {}).get("kind") == "one"


def test_blocks_have_stable_ids(tmp_path):
    """block_id 稳定（下游译文 sidecar 按 block_id 映射，重算不能改名）。"""
    from labs_reading import layout as L
    s, conn = make_settings(tmp_path)
    seed_pdf(s, ink_boxes=False)
    seed_page_layout(conn)
    a = [b["block_id"] for b in L.page_blocks(s, "ml.serving/demo", 1)["blocks"]]
    b = [b["block_id"] for b in L.page_blocks(s, "ml.serving/demo", 1)["blocks"]]
    assert a == b and a[0] == "b0"


def test_render_page_and_size(tmp_path):
    """渲染通路（pypdfium2）：整页 PNG + 页尺寸。"""
    from labs_reading import render as R
    s, conn = make_settings(tmp_path)
    seed_pdf(s)
    png = R.page_png(s, "ml.serving/demo", 1)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 2000
    assert R.page_size(s, "ml.serving/demo") == (1, 612.0, 792.0)


def test_pixel_path_ink_boxes(tmp_path):
    """像素路（cv2）离线可用：合成页里两个实心黑框必须被检出（OCR 未装也能跑）。"""
    from labs_reading import labels as LB, render as R
    s, conn = make_settings(tmp_path)
    seed_pdf(s, ink_boxes=True)
    png = R.page_png(s, "ml.serving/demo", 1)
    boxes = LB.ink_boxes(png)
    assert len(boxes) >= 2, f"黑框没检出：{len(boxes)}"
    for b in boxes[:2]:
        assert b["x1"] > b["x0"] and b["y1"] > b["y0"]


def test_pure_predicates_golden():
    """纯函数黄金值（实测）：题注类型判定 / 代码样判定。"""
    from labs_reading import tabular as TB, translate as TR
    assert TB.caption_kind("Table 1: Throughput comparison") == "table"
    assert TB.caption_kind("Figure 2: Architecture overview") == "figure"
    assert TR.is_code_like_text("x = foo.bar();") is True
    assert TR.is_code_like_text("We propose a method.") is False


def test_split_paragraphs_is_noop_on_single_sentence():
    """段落切分契约：单句块不切（返回 0 = 未改动），且不新增块。"""
    from labs_reading import layout as L
    blocks = [{"block_id": "b1", "text": "Only one sentence here.",
               "rect": {"x0": 0, "y0": 0, "x1": 100, "y1": 9}}]
    rc = L.split_paragraphs(blocks)
    assert rc == 0 and len(blocks) == 1 and blocks[0]["block_id"] == "b1"


class _FakeLLM:
    """假的模型客户端：只实现 translate 走到的 `chat()` 契约。"""

    def __init__(self, text="这是译文。", exc=None):
        self.calls: list[dict] = []
        self.text = text
        self.exc = exc

    def chat(self, route, messages, **kw):
        self.calls.append({"route": route, "messages": messages, **kw})
        if self.exc is not None:
            raise self.exc
        return types.SimpleNamespace(text=self.text, cached=False, model="fake-1", tokens_out=7)


def test_translate_contract(tmp_path):
    """对照翻译契约：走 `translate` 路由、注入词表、返回结构与错误语义。"""
    from labs_reading import translate as TR
    s, _conn = make_settings(tmp_path)
    fake = _FakeLLM()
    r = TR.translate_text(s, fake, "PagedAttention reduces fragmentation.",
                          target="zh", terms={"PagedAttention": "分页注意力"})
    assert r["text"] == "这是译文。" and r["error"] is None and r["tokens_out"] == 7
    call = fake.calls[0]
    assert call["route"] == "translate"
    assert "PagedAttention" in call["messages"][0]["content"], "原文没进 prompt"
    assert "分页注意力" in call["messages"][0]["content"], "术语表没注入 prompt"
    # 缓存键形状：<prompt 版本>|<source>><target>|g<词表哈希前10位>
    # 实测样例：2026-11-04.1+04a441b9|en>zh|gd042d110ba
    import re as _re
    assert _re.fullmatch(r"[\w.+-]+\|en>zh\|g[0-9a-f]{10}", str(call["prompt_version"])), \
        call["prompt_version"]
    assert call["use_cache"] is True


def test_translate_budget_error(tmp_path):
    """预算是硬闸门：命中时返回可读错误，绝不抛到调用方。"""
    from labs_reading import translate as TR
    from labs_llm.budget import BudgetExceeded
    s, _conn = make_settings(tmp_path)
    fake = _FakeLLM(exc=BudgetExceeded("今日额度已用完"))
    r = TR.translate_text(s, fake, "Some text to translate.")
    assert r["text"] == "" and r["error"] == "预算限制：今日额度已用完"


def test_empty_text_short_circuit(tmp_path):
    """空文本不发请求（省 token）：cached=True、无错误、零调用。"""
    from labs_reading import translate as TR
    s, _conn = make_settings(tmp_path)
    fake = _FakeLLM()
    r = TR.translate_text(s, fake, "   ")
    assert r == {"text": "", "cached": True, "error": None}
    assert fake.calls == []


def test_demo_page_fixture_is_intact():
    """固化输入的完整性：12 行、单栏、归一化坐标在 [0,1]。"""
    assert len(DEMO_PAGE["lines"]) == 12
    assert DEMO_PAGE["cols"]["kind"] == "one"
    for ln in DEMO_PAGE["lines"]:
        assert 0.0 <= ln["x0"] < ln["x1"] <= 1.0 and 0.0 <= ln["y0"] < ln["y1"] <= 1.0
    assert json.dumps(DEMO_PAGE["lines"][:1], ensure_ascii=False)  # 可序列化（无自定义对象）
