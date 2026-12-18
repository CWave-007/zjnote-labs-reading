# labs-reading

> PDF 版面与阅读层：把页行数据变成可回源的块语义（标题/正文/题注/图卡/表格），
> 并提供页面渲染、图内文字（词层/离线 OCR/像素/VLM 多级定位）、对照翻译、术语表与引用框选。
> 版本 `1.54.0` · 包名 `labs_reading` · 24 个模块（约 29,553 行）· 依赖 `labs-core`、`labs-llm` 及 PDF/图像库 · 许可 **AGPL-3.0-or-later**
> 子仓：<https://github.com/CWave-007/zjnote-labs-reading> ｜ 主仓：<https://github.com/CWave-007/zjnote>

## 1. 定位与在 zjnote 中的位置

本仓负责单篇 PDF 的「深度解析与阅读层」：`layout` 把已抽好的页行数据聚成块并标角色；
`figures`/`figfind`/`figscore`/`figbind`/`figtruth`/`labels`/`cropfit` 负责图区、图卡、图内文字与定位；
`tables`/`tablepipe`/`tabular` 负责表格重建与图/表判定；`translate`/`docterms`/`domainterms`/`abbrev`
负责对照翻译与术语；`render`/`pdfsrc`/`pdfguard` 负责 PDF 访问、渲染与病理文档守卫；
`locator` 把引用偏移变成可高亮矩形；`eval` 提供机器可判定的质量检查；`_writes` 提供只读隔离。

- **输入约定**：「PDF 取词 → 聚行判栏」在 `labs-rag`（`_page_layout`），本仓读取其写入的
  `page_layout` 行数据（含归一化行框与栏结构）；本仓不重复实现取词。
- **依赖**：`labs-core`、`labs-llm`，以及 `pdfplumber`、`pypdfium2`、`pypdf`、`Pillow`、`numpy`、
  `opencv-python-headless`、`PyMuPDF`；可选 `[ocr]`（`rapidocr-onnxruntime`、`onnxruntime`）。
- **被依赖**：`labs-rag`（渲染、PDF 原语与图内文字链路）、`labs-ingest`（翻译/图卡/表格）；主仓
  `zjnote/reading` 与本仓同源。批处理驱动 `batch.py` 留在主仓，不随本仓发布。
- **独立安装后能做**：对已建索引的 zjnote 库做块语义读取、页面/裁剪渲染、图区与图内文字识别、
  表格重建、段落翻译与术语表、侧车状态对账、引用定位；无模型密钥时仍可完成版面、渲染与规则判定。

## 2. 开源参考与依据

### 2.1 PDF 访问与许可边界：谁做什么

| 组件 | 许可 | 在本仓的角色 | 依据 |
|---|---|---|---|
| `pdfplumber` | MIT | 词框/字符 bbox、表格线框抽取（`tables`、`figfind`、`figures` 的页数据） | `pdfsrc.py`、`tables.py` 注释 |
| `pypdfium2`（PDFium） | Apache-2.0 / BSD-3-Clause | 页面与图区渲染（`render.page_png/crop_png`）、页数/文本兜底 | `render.py`、`pdfsrc.py` |
| `pypdf` | BSD-3-Clause | 页数/纯文本兜底 | `pdfsrc.py` |
| `PyMuPDF`（`fitz`） | AGPL-3.0-or-later | 图区真值层（`get_image_rects`/`get_drawings`）与污染页单页干净重抽 | `figtruth.py`、`pdfsrc.py` |
| `Pillow` / `numpy` / `opencv-python-headless` | 各自项目许可 | 像素路：墨迹检测、连通域、形态学行带（`figfind`、`labels`、`cropfit`） | 模块注释 |
| `rapidocr-onnxruntime` + `onnxruntime` | Apache-2.0 / MIT | 可选离线 OCR；无网络也能给图内文字真框 | `labels.py` 优先链 |
| VLM（经 `labs-llm` 视觉路由） | 由所配模型决定 | 识别图内文字语义并给出估算框/翻译 | `figures.py` 模块注释 |

- **为什么需要 PyMuPDF 真值层**：早期图区靠「文字空隙 + 块角色」反推，图内无文字层或标签被误判为正文时
  会整块漏检/错绑；`figtruth.py` 改为直接读取 PDF 自身的位图渲染矩形与矢量路径聚类，只产出真值、
  不做取舍（是否成卡由 `figbind`/`figscore` 决定）。
- **许可处理**：`fitz` 只在 `pdfsrc.py` 函数内部导入，是全仓唯一直接导入点；`render` 明确使用
  pypdfium2 而非 PyMuPDF。v1.53.0 起 PyMuPDF 作为核心依赖随本仓分发，本仓与阅读器组合按
  AGPL-3.0-or-later（见 `NOTICE` 与主仓 `SOURCE-OFFER.md`）。
- **为什么默认不装 OCR 引擎**：`figures.py` 记录 VLM 原生收图并能直接给出 `{text, box}` 结构化结果，
  图译链路因此零额外引擎依赖；RapidOCR 是**可选**增强，用于给文本提供真框/离线兜底（`labels.py`
  的 words → ocr → pixels → vlm 优先链）。

### 2.2 版面与图卡：确定性规则、可解释评分、几何单一出口

- `layout.py`：块判定无 ML——字号变化 >1.5pt、垂直间隙 >行高 0.9 倍、上一行以句末标点结尾且
  间隙 >0.5 倍 → 新块；标题以字号显著大于本页中位数标 `heading`。`split_paragraphs` 只在
  **句间纵向间隙突增**时切段，并设六道闸（同栏重叠、参考文献不切、不产生半句块等），块 ID 保持稳定。
- `figfind`/`figscore`/`figbind`：图区候选来自像素墨迹、PDF 图元分组与旧三路（互兜底），
  再由可解释特征加权评分（`SCORE_VERSION=6`，权重与阈值由 `scripts/figscore_calib.py` 在标注集校准），
  最后按题注/几何/墨迹边界决定成卡与裁切；`geom.py` 统一定义页面归一化坐标，禁止跨单位运算。
- `cropfit.py`：只修「裁图矩形」，不改版面角色；明确记录「正文被截进图」和「只裁一条窄带」两类
  反向错误的修正规则，失败时退回上一步结果。
- `sentences.py`：切句保护缩写/小数/公式/引用号/URL；句→矩形用块内行字符偏移线性插值，
  因而「译句矩形 ⊆ 源块矩形」是结构保证而非经验值。
- `tabular.py`：图/表判定只有一处实现，复用题注形态、与 table 块重叠、行列结构三条证据；
  题注为 `Figure N:` 时要求结构证据也成立才判表，避免误杀带表格样式的图。

### 2.3 表格、公式与图内文字

- **表格**（`tables.py` / `tablepipe.py`）：pdfplumber 按线框/空白切列；`tablepipe` 从页级行几何
  重建整表并把表内 cell 从段落/公式/数字卡管线隔离；结构校验失败时输出**整表原样 raw 卡**
  （`noTable`），不输出残表或数字墙；翻译档位为「题注 + 表头翻译，单元格与数值保持原文」。
- **图卡与公式**：图卡保留原图裁切与题注绑定（`figbind`）；复杂公式保留原图区域卡，
  不对不可解析公式强行转文本（`figures`/`layout` 的 formula 处理与 `reader.md` 的契约）。
- **图内文字**：识别与翻译两段式（`analyze_page`）——阶段一本地 OCR/词层吸附并立即写侧车，
  阶段二 LLM 翻译 best-effort；`translate=False` 的只识别结果**不覆盖**已有译文。
  定位链按来源分级，同区去重优先保留更精确来源（`_SNAP_RANK`：words > pixels > ocr >
  ocr-zoom > vlm）；VLM 估算框会明确标记来源，不伪装成精确框。
- **术语与缩写**：`docterms` 为每篇建文档级术语表（标题+摘要+前两页文本，一次 LLM 调用，落盘复用）；
  `domainterms` 聚合领域术语并按篇数多数票取主流译法、把少数派写进 `alts`；
  `abbrev` 从正文挖掘 `Full Name (ACR)` 并读取离线词典 `glossary_dict.json`，每条必须带
  `source_kind`（url/doc/standard-gloss），**无出处不收**；本地可用 `data/glossary/dict__global.json` 覆盖。

### 2.4 翻译与缓存

- `translate_text` 缓存键 = 提示词版本 + 源/目标语言 + 词表哈希 + 模型；同页重复打开 0 调用；
  `force=True` 才显式绕过缓存。模块注释记录选 `thinking=off` 的依据（同句翻译耗时/thinking token
  远低于默认思考模式），并只翻当前可见页 + 预取下一页，不整库批翻。
- 中文跳过块、代码/公式/元信息/参考/附录跳过规则由 `scope_skip_map` 等统一给出；中文文档整页
  短路（0 调用、不建术语表）。
- `figure_vocab.bin` 是库内 PDF 正文 token 的 crc32 有序数组（约 930 KB，二分查表）；用于
  「模型拒绝翻译 + 全部长 token 不在语料词表」两个信号同时成立时标记 OCR 乱码，词表缺失时一律不标记。

## 3. 机制与正确性保障

- **块语义与稳定 ID**：`page_blocks` 先读 `page_layout`，`lv` 落后时单页自愈重抽；块结果按
  行数据 + 栏结构 + 版面版本 + 块缓存版本（`_BLOCKS_CACHE_VERSION=395`）缓存；
  `block_id` 稳定，供译文侧车按 ID 映射；`columns.kind` 与角色分类有黄金值测试。
- **污染页与碎片兜底**：对「图内矢量 XObject 自带错误坐标文字」等强证据页，只对该页用 fitz
  词框局部重抽并复用同一套 `_page_layout`；失败则保留原 lines。高风险页可隐藏碎片块、以原页
  区域裁图卡承载，保证可回源而不输出乱序数字墙。发布说明记录：全库 18,295 页中 89 页触发；
  代表页 blocks 73→22、不可读可见块 5→0。
- **表格保守兜底**：表带只在 `Table N` 题注或已有 table 块附近成带；表行碎片仅在强证据时合并为
  整表 raw 卡；失败/不满足条件时保持原逻辑，不会扩大改动面。
- **题注完整性**：`clean_caption_text` 只删「同字符重复的数学斜体占位 token」；优先用 fitz 干净行
  恢复完整题注，拒绝占位或更短结果；可信题注锚定由 `junk` 归为 `caption`。
- **图内侧车状态不撒谎**：`sidecar_stage` / `figure_page_status` 只从真实计数推导
  `no_regions` / `no_texts` / `recognized` / `partial` / `translated`；`ok=True` 仅在 `translated`；
  空页不再自称已翻译；`reconcile_figure_sidecars` 纯读对账并列出缺口；不伪造空侧车。
  发布说明与 `docs/user/reader.md` 如实登记残余：32 页无图区、7 页 partial、5 条空 target 等。
- **只读隔离**：`page_blocks(write=False)` 与 `analyze_page(persist=False)` 进入
  `_writes.readonly()` 线程本地计数；块缓存、渲染缓存、侧车、裁图、术语表等写原语检查
  `readonly_active()` 后跳过落盘；只读调用返回结构不变。
- **回源与坐标**：所有跨层坐标使用页面归一化 0–1；`locator` 按页面行区间解出矩形，分
  `exact` / `matched` / `page_only` 三级置信度；侧车保存原文、译文、页内框与裁切矩形，可回溯。
- **失败显式、有界**：`pdfguard` 对病理 PDF 首次 25 s 超时后登记、后续快速跳过；`render` 用锁
  串行化非线程安全的 pypdfium2；`translate_text` 把预算/网络错误转成可读 `error` 字段；
  `figtruth.report_failure` 记录被捕获的异常；`try/except` 路径不吞掉失败而不留痕。
- **测试**：本仓契约测试 12 例（角色黄金值、稳定块 ID、渲染、像素墨迹、纯函数判定、翻译契约、
  预算错误、空文本短路、包内数据文件、独立性）；主仓 v1.54.0 内容管线测试 29 例
  （`tests/test_v154_content_a2.py` 7、`a3.py` 6、`caption.py` 7、`sidecar.py` 9）以及
  layout/table/figure 回归；`eval.py` 提供 G1 结构、G2 几何、G3 覆盖与保真、G5 质量评委的机器判定。

## 4. 快速开始

### 安装（本地源码模式，依赖仓先装）

```bash
pip install -e ../labs-core
pip install -e ../labs-llm
pip install -e .
# 可选离线 OCR：pip install -e ".[ocr]"
# 若包已发布到你的索引：pip install labs-reading
```

### 自检

```bash
python -m labs_reading --selftest     # 纯函数自检：段落切分 / 非散文判定；不联网、不写库
python -m pytest tests -q             # 契约测试：合成 PDF + tmp_path，不读你的 papers/
```

### 最小用法

```python
import os
os.environ["ZJNOTE_HOME"] = "/path/to/your/library"
from labs_core.config import load_settings
from labs_reading import layout as L, render

s = load_settings()
pb = L.page_blocks(s, "ml.serving/demo", 1)     # 需库内已有 page_layout（先跑 labs-rag 建索引）
for b in pb["blocks"][:5]:
    print(b["block_id"], b["role"], (b.get("text") or "")[:60])

png = render.page_png(s, "ml.serving/demo", 1)  # 页面渲染（pypdfium2），带磁盘缓存
print(len(png), "bytes", render.page_size(s, "ml.serving/demo"))
```

纯函数与翻译示例（不依赖索引）：

```python
from labs_reading.layout import split_paragraphs, looks_like_non_prose_fragment
from labs_reading.tabular import caption_kind
from labs_reading.translate import is_code_like_text

print(caption_kind("Table 1: Throughput comparison"))   # table
print(looks_like_non_prose_fragment("Fig. 3: results"), is_code_like_text("x = foo.bar();"))

from labs_llm.client import LLM
from labs_reading import translate as TR
llm = LLM(s)                                             # 需要已配置的模型路由与密钥
r = TR.translate_text(s, llm, "PagedAttention reduces fragmentation.",
                      target="zh", terms={"PagedAttention": "分页注意力"})
print(r["text"], r["error"])
```

## 5. 依赖与兼容

- Python `>=3.11`；`labs-core==1.54.0`、`labs-llm==1.54.0`；`pdfplumber>=0.11`、`pypdfium2>=4`、
  `pypdf>=4`、`Pillow>=10`、`numpy>=1.26`、`opencv-python-headless>=4.9`、`PyMuPDF>=1.24`。
- 可选 extra：`labs-reading[ocr]` → `rapidocr-onnxruntime>=1.3`、`onnxruntime>=1.17`。
- 与主仓同号策略：版本 `1.54.0`，依赖精确钉到 `==1.54.0`；`.generated.json` 记录源 commit 与哈希。
- 本仓是 9 个子仓中显式按 **AGPL-3.0-or-later** 分发的模块；安装本仓会带入 PyMuPDF（AGPL）与
  图像/渲染二进制依赖，体积和许可约束都显著高于其他 `labs-*` 仓。
- 运行需可读 PDF 与 `ZJNOTE_HOME` 库根；渲染与 OCR 依赖本机 wheel（Windows 离线包随包提供运行时）。

## 6. 边界与非目标

- 不负责索引、检索、问答与综述（由 `labs-rag`/`labs-survey` 承担）；不负责批处理驱动、HTTP 路由与
  前端（主仓 `zjnote/reading/batch.py`、`api` 不在本仓）；不负责入库/元数据核验。
- 不保证「所有表格/图都能重建」：`tablepipe` 只覆盖强证据表带；更隐蔽的跨栏/多行表仍走旧逻辑；
  图卡边界、公式编号补卡、连字符等既有问题记录在 `docs/user/reader.md` 与发布说明。
- 图内文字依赖模型/VLM 时无法离线重生成；RapidOCR 为可选；无密钥时只完成识别/词层与已有译文。
- 失败时优先保留原 lines/原侧车或整表 raw 卡，不伪造内容；`no_regions`/`partial` 如实计数，不算成功。
- 不含学习模型（`figscore` 为可解释特征加权 + 脚本校准）；未接入外部版面/表格 benchmark。
- macOS 未验证；移动端仅基础响应式；`eval.py` 的 G5 质量评委需要模型。

## 7. 许可与引用

- 本仓许可 **AGPL-3.0-or-later**（`LICENSE` 为 AGPL 全文，`NOTICE` 说明派生自主仓 MIT 原创代码、
  MIT 允许与 AGPL 组合/再许可）。
- PyMuPDF 为 AGPL-3.0-or-later（或 Artifex 商业许可），自 v1.53.0 起是本仓**核心依赖**并随仓/随包分发；
  组合物按 AGPL-3.0-or-later 履行义务；源码提供见本仓、主仓与离线包内源码/主仓 `SOURCE-OFFER.md`。
  闭源/商业分发需自行取得 Artifex 商业许可。
- 主仓：<https://github.com/CWave-007/zjnote> ｜ 子仓：<https://github.com/CWave-007/zjnote-labs-reading>

## 8. 来源与维护

本仓是主仓 zjnote 的派生快照：`opensource/build_repos.py` 从 `zjnote/reading/` 复制（排除批处理驱动
`batch.py`），把仓内导入改写为绝对 `labs_*`，并随包携带 `figure_vocab.bin`、`glossary_dict.json`；
生成记录见 `.generated.json`。主仓是唯一真源：bug 修在主仓，重跑生成器后发布。
用户侧数据（译文侧车、图内侧车、渲染缓存、术语表）都在 `ZJNOTE_HOME` 的 `data/` 下，可删可重建，
但侧车的完整性状态与缺口清单应保留用于对账。
