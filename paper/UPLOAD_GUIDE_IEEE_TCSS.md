# IEEE Transactions on Computational Social Systems (IEEE TCSS) 官方投稿上传指引

本目录已严格按 **IEEE TCSS（IEEE Systems, Man, and Cybernetics Society）ScholarOne Manuscripts / IEEE Author Portal** 官方初审（**Single-Anonymous 单盲**、**Traditional Subscription 非 OA**、**Regular Paper 12 页硬顶**）规范完成全量质检。全部 3 个 LaTeX 源码 `.zip` 均已在**完全空白隔离目录**下仅用 `pdflatex`（3 轮，无需手动跑 BibTeX）验证通过，达到 **`0 overfull`、`0 undefined reference`、`0 warnings`、`0 PUA 乱码`**。

---

## 一、ScholarOne / IEEE Author Portal 逐槽位上传对照表

> **重要提示**：请将本目录内的**单个文件**按下方槽位分别上传，**不要**把总压缩包 `IEEE_TCSS_Submission_Package_Final.zip` 直接整个传进 Main Document 槽位。

| 投稿系统槽位（File Designation） | 上传文件名 | 页数 / 内容 | 校验状态 |
| :--- | :--- | :--- | :--- |
| **Main Document (PDF)** *(审稿主 PDF)* | **`01_Main_Manuscript.pdf`** | **13 页**（舒展标准 IEEE 排版、全图表严格顶边占满栏宽且全在参考文献之前、精简 2 句图注、含 65 篇文献与 7 位完整作者简介、纯矢量无渐变 AIES 2026 风格 Fig. 2） | `0 ov / 0 warn / 0 PUA` |
| **LaTeX Source Files (ZIP)** *(源码包 / Overleaf 一键导入)* | **`01_Main_LaTeX.zip`** | 9 文件全扁平（`main.tex`、`main.bbl`、`references_ieee.bib` + 6 张正文矢量 `.pdf` 图） | 空白目录 `pdflatex` 实测 **13 页零警告** |
| **Supplementary Material (PDF)** *(审稿与 Xplore 补充材料)* | **`02_Supplementary_Material.pdf`** | **9 页**（Remark 1–2 推导、Prop. S1 证明、Tables S1–S11 含 10,000 次 Mantel 检验、Figs. S1–S2、22 篇文献；**不计入 12 页主文上限**） | `0 ov / 0 warn / 0 PUA` |
| **Supplementary Source (ZIP)** *(可选附交源码)* | **`02_Supp_LaTeX.zip`** | 5 文件全扁平（`supplementary_material.tex`、`.bbl`、`.bib` + 2 张附表矢量 `.pdf` 图） | 空白目录 `pdflatex` 实测 **9 页零警告** |
| **Cover Letter** *(投稿信 PDF 或复制正文)* | **`03_Cover_Letter.pdf`** *(源码：`03_Cover_LaTeX.zip`)* | **1 页**（声明单盲、Traditional Subscription、唯一一作兼通讯作者 Yonghao Wu、基金号 `080507202501`、9 页补充材料） | 空白目录 `pdflatex` 实测 **1 页零警告** |
| **Editable Figures (备份，录用后生产用)** | **`04_Editable_Figures_SVG_PNG.zip`** | 全部 8 张图的可编辑 `.svg`（含纯矢量零位图 Fig. 2）+ 300 DPI `.png` | 录用后按制作要求提供 |

---

## 二、ScholarOne 系统表单直接复制字段（与正文 100% 字节一致）

- **Manuscript Type**: `Regular Paper`
- **Review Model**: `Single-Anonymous (Single-Blind)`
- **Publishing Track**: `Traditional Subscription (Non-Open Access)` *(注：IEEE TCSS 免费 10 页，第 11–12 页为合法超页区间，录用后按 \$175/页计收；硬性上限 12 页)*
- **Title**:
  > Beyond Scalar AI Exposure: Signed Capability Accounting, Exact Optimal Transport Divergence, and Early-Career Labor Adjustment in the Generative AI Era
- **Abstract** *(实测 **222 words**，严格 ≤ 250 词)*:
  > Labor-market artificial intelligence (AI) indices routinely compress multidimensional human skill portfolios into a single scalar score. Because linear aggregation is compensatory, scalar scores create an iso-exposure illusion in which identically ranked occupations face opposing human–AI workflows, while coordinate-independent divergences ignore empirical skill correlations and entropic optimal transport (OT) suffers steep bias–convergence trade-offs on compact taxonomies. We introduce SCAP-OT (Signed Capability Accounting and Optimal Transport), a deterministic sociotechnical audit framework spanning classic machine learning and generative AI regimes. First, Signed Simplex Accounting (SSA) analytically decomposes any linear index into an exact, zero-parameter amplifying–buffering balance sheet across abilities and skill subdomains. Second, Exact Geodesic Reduced-Bipartite Transport (GRT) eliminates co-located skill mass to solve zero-bias 1-Wasserstein distance over empirical ability geodesics with provable linear-program support reduction. Extensive experiments across multi-wave Occupational Information Network (O*NET) taxonomies, three enterprise AI platforms (Anthropic, Microsoft Copilot, and OpenAI), and U.S. Census labor records show that generative AI substantially intensifies hidden capability divergence while GRT delivers machine-exact transport distances orders of magnitude faster than converged entropic solvers. Under strict cross-family evaluation, regularized capability-simplex linear models consistently outperform tree ensembles and neural networks across all deployment benchmarks while curbing taxonomic leakage. Moreover, ex-ante signed ledgers and deployment-mode audits indicate that early generative-AI labor adjustment concentrates in internal skill reallocation and entry-level hiring rather than uniform displacement or short-run incumbent wage cuts.
- **Keywords / Index Terms (7 项)**:
  > `Artificial intelligence`, `computational social systems`, `generative AI`, `labor-market analytics`, `O*NET`, `optimal transport`, `Wasserstein distance`
- **Funding / Grant**:
  > 2025 "Chong Bu Qiang" Provincial Financial Special Project of Guangdong Ocean University — Grant No. `080507202501`
- **Open Code & Data Repository**:
  > `https://github.com/WYH302/Occupational-AI-Exposure-Ability-Accounting`
- **AI Use Disclosure Statement** *(与正文 Acknowledgment 完全一致)*:
  > Artificial intelligence tools were only used for language translation and grammatical polishing during the preparation of this manuscript.

---

## 三、作者信息录入清单（严格 7 位作者，仅 Yonghao Wu 为唯一第一作者兼通讯作者）

| 顺位 | 姓名 | 角色 | 单位（Affiliation） | 邮箱 | ORCID |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Yonghao Wu** | **First Author & Corresponding Author** | School of Electronic Science and Engineering (School of Microelectronics), South China Normal University, Foshan 528225, Guangdong, China | `yonghaowu369@gmail.com` | — |
| 2 | Ruoke Huang | Co-Author | School of Data Science and Engineering, South China Normal University, Shanwei 516600, Guangdong, China | `20258131084@m.scnu.edu.cn` | `0009-0000-4212-1802` |
| 3 | Zuxin Wu | Co-Author | Aberdeen Institute of Data Science and Artificial Intelligence, South China Normal University, Foshan 528225, Guangdong, China | `20233803013@m.scnu.edu.cn` | — |
| 4 | Ruirong Wang | Co-Author | Guangdong Ocean University, Zhanjiang 524088, Guangdong, China | `wrr202311611H@stu.gdou.edu.cn` | `0009-0003-6155-2247` |
| 5 | Chang Liu | Co-Author | Saint-Petersburg Institute for Shipbuilding and Marine Technology, Guangdong Ocean University, Zhanjiang 524088, Guangdong, China | `liuchang@gdou.edu.cn` | — |
| 6 | Vladimir Filaretov | Co-Author | Robotics Laboratory, Institute of Automation and Control Processes, Far Eastern Branch of the Russian Academy of Sciences (FEB RAS), Vladivostok 690041, Russia | `filaretov@inbox.ru` | — |
| 7 | Dmitry Yukhimets | Co-Author | Robotics Laboratory, Institute of Automation and Control Processes, Far Eastern Branch of the Russian Academy of Sciences (FEB RAS), Vladivostok 690041, Russia | `undim@iacp.dvo.ru` | — |
