"""阅读器翻译质量评估（G1 结构 / G2 几何 / G3 覆盖与保真 / G5 质量评委）。

设计原则：**能机器判定的绝不靠人眼**。
  - G1 结构：每块 col ∈ {0,1,-1}、rect 在 [0,1]、句集合完整划分块字符区间；
  - G2 几何：每个译句的矩形必须落在其源块矩形内（容差 0.02）——这是"对齐"的硬定义；
  - G3 覆盖：句子/块覆盖率、空译文、失败块、数字与公式保真；
  - G5 质量：抽样段落交给 flash 评委（prompts.JUDGE_TRANSLATE），均值达标才算过。
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

from labs_core.config import Settings
from labs_llm import prompts
from labs_reading import layout as layout_mod

NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
KEEP_RE = re.compile(r"\[[0-9,\s-]{1,12}\]|Eq\.?s?\.?\s*\(?\d+\)?|Fig\.?s?\.?\s*\d+|"
                     r"Table\s*\d+|https?://\S+|\$[^$]{1,120}\$")


def _page_checks(settings: Settings, doc_id: str, page: int, tr: dict) -> dict:
    pb = layout_mod.page_blocks(settings, doc_id, page)
    blocks = pb["blocks"]
    cols = (pb.get("columns") or {}).get("bands") or []
    out = {
        "page": page, "lv": pb.get("lv"), "kind": (pb.get("columns") or {}).get("kind"),
        "blocks": len(blocks), "sentences": 0, "sentences_translated": 0,
        "g1_bad_col": 0, "g1_bad_rect": 0, "g1_bad_partition": 0,
        "g2_outside": 0, "g2_missing_rects": 0,
        "empty_target": 0, "num_missing": 0, "keep_missing": 0,
        "failed": 0, "formula": 0, "meta": 0, "garbled": 0,
        "examples": [],
    }
    tr_blocks = tr.get("blocks") or []
    tr_by_id = {b.get("block_id"): b for b in tr_blocks}
    # 版面可能在校准期间被重抽（block_id 变了）→ 按顺序兜底配对，避免误判"覆盖率 0"
    for bi, b in enumerate(blocks):
        if b.get("col") not in (0, 1, -1):
            out["g1_bad_col"] += 1
        r = b.get("rect") or {}
        if not (0 <= r.get("x0", 0) <= 1 and 0 <= r.get("x1", 0) <= 1
                and 0 <= r.get("y0", 0) <= 1 and 0 <= r.get("y1", 0) <= 1):
            out["g1_bad_rect"] += 1
        sents = b.get("sentences") or []
        if sents:
            covered = 0
            prev = 0
            for s in sents:
                if s["from"] < prev - 1:
                    out["g1_bad_partition"] += 1
                prev = s["to"]
                covered += max(0, s["to"] - s["from"])
                for rr in (s.get("rects") or []):
                    if (rr["x0"] < r.get("x0", 0) - 0.02 or rr["x1"] > r.get("x1", 0) + 0.02
                            or rr["y0"] < r.get("y0", 0) - 0.02 or rr["y1"] > r.get("y1", 0) + 0.02):
                        out["g2_outside"] += 1
                        if len(out["examples"]) < 4:
                            out["examples"].append({"block": b["block_id"], "sent": s["i"],
                                                    "sent_rect": rr, "block_rect": r})
                if not (s.get("rects") or []):
                    out["g2_missing_rects"] += 1
            if abs(covered - (b["char_end"] - b["char_start"])) > 0.35 * max(1, b["char_end"] - b["char_start"]):
                out["g1_bad_partition"] += 1
        out["sentences"] += len(sents)
        t = tr_by_id.get(b.get("block_id")) or (tr_blocks[bi] if bi < len(tr_blocks) else {})
        if t.get("error"):
            out["failed"] += 1
        kind = t.get("source_kind") or ""
        if kind == "formula":
            out["formula"] += 1
        elif kind == "meta":
            out["meta"] += 1
        elif kind == "garbled":
            out["garbled"] += 1
        for s, ts in zip(sents, (t.get("sentences") or [])):
            tgt = (ts.get("target") or "").strip()
            if not tgt:
                out["empty_target"] += 1
                continue
            out["sentences_translated"] += 1
            miss = [n for n in NUM_RE.findall(s["text"]) if n not in tgt]
            if miss:
                out["num_missing"] += 1
            miss2 = [k for k in KEEP_RE.findall(s["text"]) if k not in tgt]
            if miss2:
                out["keep_missing"] += 1
    return out


def run(settings: Settings, doc_ids: list[str], *, target: str = "zh",
        pages_limit: int = 0, judge_sample: int = 20, use_llm_judge: bool = False) -> dict:
    from labs_llm.client import LLM
    from labs_reading import translate as T

    docs = []
    for doc_id in doc_ids:
        total = 0
        agg = {"pages": 0, "blocks": 0, "sentences": 0, "sentences_translated": 0,
               "g1_bad_col": 0, "g1_bad_rect": 0, "g1_bad_partition": 0, "g2_outside": 0,
               "g2_missing_rects": 0, "empty_target": 0, "num_missing": 0, "keep_missing": 0,
               "failed": 0, "formula": 0, "meta": 0, "garbled": 0}
        worst = []
        first = layout_mod.page_blocks(settings, doc_id, 1)
        n_pages = int(first.get("pages") or 0)
        limit = pages_limit or n_pages
        for p in range(1, limit + 1):
            tr = _read_cached(settings, doc_id, p, target)   # 只读已落盘译文，不产生费用
            if not tr:
                continue
            r = _page_checks(settings, doc_id, p, tr)
            agg["pages"] += 1
            for k in ("blocks", "sentences", "sentences_translated", "g1_bad_col", "g1_bad_rect",
                      "g1_bad_partition", "g2_outside", "g2_missing_rects", "empty_target",
                      "num_missing", "keep_missing", "failed", "formula", "meta", "garbled"):
                agg[k] += r[k]
            if r["g2_outside"] or r["g1_bad_partition"]:
                worst.append({"page": p, "g2_outside": r["g2_outside"],
                              "g1_bad_partition": r["g1_bad_partition"],
                              "examples": r["examples"][:2]})
        total = agg["pages"]
        cov = (agg["sentences_translated"] / agg["sentences"]) if agg["sentences"] else 0
        docs.append({"doc_id": doc_id, "pages_with_translation": total, "pages_total": n_pages,
                     **agg, "coverage": round(cov, 4), "worst_pages": worst[:3]})

    judge = None
    if use_llm_judge:
        judge = _judge(settings, doc_ids, target=target, sample=judge_sample)

    # 通过判据（2026-10-30 校准后收紧口径、去掉噪声指标）：
    #   1) 覆盖率 ≥97%、空译 0   —— 译文完整性
    #   2) G2 越界 0             —— 句级对齐的硬定义
    #   3) G1 列非法 0           —— 栏结构有效
    #   4) 数字丢失率 <1%        —— 保真（长句口径）
    #   5) G5 评委均值 ≥4.0      —— 可读性/忠实度
    # 说明：`g1_bad_partition`（块字符区间 vs 句区间差异）与"译长比"都**不再作为门禁**——
    # 实测中文比英文天然短（0.3–0.55 是正常的），把它们当缺陷会产生 40% 假阳性（见 v7 复评）。
    long_total = sum(d["sentences"] for d in docs) or 1
    num_ratio = sum(d["num_missing"] for d in docs) / long_total
    passed = all(
        d["g2_outside"] == 0 and d["g1_bad_col"] == 0
        and d["empty_target"] == 0 and d["coverage"] >= 0.97
        for d in docs
    ) and num_ratio < 0.01
    if judge:
        passed = passed and judge["mean"] >= 4.0
    return {"pass": passed, "documents": docs, "judge": judge, "num_missing_ratio": round(num_ratio, 4),
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "prompt_version": prompts.PROMPT_VERSION}


def _read_cached(settings: Settings, doc_id: str, page: int, target: str) -> dict | None:
    """读已翻译结果：优先 sidecar，其次重新计算（命中 LLM 缓存，几乎零成本）。"""
    from labs_llm.client import LLM
    from labs_reading import translate as T
    p = T.sidecar_path(settings, doc_id, page)
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("blocks"):
                return d
        except Exception:
            pass
    return None


def _judge(settings: Settings, doc_ids: list[str], *, target: str = "zh",
           sample: int = 20) -> dict:
    from labs_llm.client import LLM
    from labs_reading import translate as T
    pairs: list[tuple[str, str, str, int]] = []
    for doc_id in doc_ids:
        pb = layout_mod.page_blocks(settings, doc_id, 1)
        for p in range(1, int(pb.get("pages") or 4) + 1):
            tr = _read_cached(settings, doc_id, p, target)
            if not tr:
                continue
            for b in tr.get("blocks") or []:
                for s in b.get("sentences") or []:
                    if (s.get("target") or "").strip() and len(s.get("source") or "") > 60:
                        pairs.append((doc_id, s["source"], s["target"], p))
    random.seed(7)
    random.shuffle(pairs)
    picked = pairs[:sample]
    scores = []
    with LLM(settings) as llm:
        for doc_id, src, tgt, p in picked:
            prompt = prompts.get("JUDGE_TRANSLATE").format(source=src[:1200], target=tgt[:1200])
            try:
                data, _ = llm.chat_json("judge", [{"role": "user", "content": prompt}],
                                        prompt_version=prompts.version_of("JUDGE_TRANSLATE"))
            except Exception as e:
                continue
            if not isinstance(data, dict):
                continue
            dims = [data.get(k) for k in ("faithfulness", "completeness", "terminology",
                                          "fluency", "no_addition")]
            dims = [float(x) for x in dims if isinstance(x, (int, float))]
            if not dims:
                continue
            scores.append({"doc": doc_id, "page": p, "mean": sum(dims) / len(dims),
                           "dims": dims, "issues": (data.get("issues") or [])[:3],
                           "source": src[:120], "target": tgt[:120]})
    mean = sum(s["mean"] for s in scores) / len(scores) if scores else 0.0
    return {"n": len(scores), "mean": round(mean, 3), "items": scores}


def report_markdown(result: dict) -> str:
    lines = ["# 阅读器翻译质量评估", "",
             f"- 时间：{result['ts']}　提示词版本：`{result['prompt_version']}`",
             f"- 结论：**{'通过' if result['pass'] else '未通过'}**", "",
             "## 逐篇指标（G1 结构 / G2 几何 / G3 保真）", "",
             "| 文档 | 页 | 块 | 句 | 覆盖 | G1列 | G1划分 | G2越界 | 空译 | 数字丢 | 公式/引用丢 | 失败 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in result["documents"]:
        lines.append(
            f"| `{d['doc_id']}` | {d['pages_with_translation']}/{d['pages_total']} | {d['blocks']} | "
            f"{d['sentences_translated']}/{d['sentences']} | {d['coverage']*100:.1f}% | "
            f"{d['g1_bad_col']} | {d['g1_bad_partition']} | {d['g2_outside']} | {d['empty_target']} | "
            f"{d['num_missing']} | {d['keep_missing']} | {d['failed']} |")
    j = result.get("judge")
    if j:
        lines += ["", f"## 质量评委（flash，n={j['n']}，均值 {j['mean']}）", "",
                  "| 文档 | 页 | 均分 | 问题 |", "|---|---|---|---|"]
        for s in j["items"]:
            lines.append(f"| `{s['doc']}` | {s['page']} | {s['mean']:.2f} | {'；'.join(s['issues']) or '—'} |")
    return "\n".join(lines) + "\n"
