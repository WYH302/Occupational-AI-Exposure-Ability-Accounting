# Occupational-AI-Exposure-Ability-Accounting (*SCAP-OT*)

**Beyond Scalar AI Exposure: Signed Capability Accounting, Exact Optimal Transport Divergence, and Early-Career Labor Adjustment in the Generative AI Era**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#quick-start)
[![SHA-256 Verified](https://img.shields.io/badge/Data_Provenance-SHA--256_Verified-2E8B78.svg)](#repository-layout)
[![Pure Vector Figures](https://img.shields.io/badge/Figures-Pure_Vector_SVG%2FPDF-2B5C8F.svg)](#repository-layout)

> **Authors**: Yonghao Wu (First and Corresponding Author), Ruoke Huang, Zuxin Wu, Ruirong Wang, Chang Liu, Vladimir Filaretov, and Dmitry Yukhimets  
> **Target Venue**: *IEEE Transactions on Computational Social Systems* (Regular Paper)  
> **Funding**: 2025 "Chong Bu Qiang" Provincial Financial Special Project of Guangdong Ocean University (Grant No. `080507202501`)

<p align="center">
  <img src="figures/fig1_framework_architecture.png" alt="Unified Architecture of SCAP-OT" width="98%">
</p>

---

## Core Framework & Empirical Highlights

Scalar occupational AI exposure indices compress **52 O\*NET abilities** across **774 six-digit U.S. SOC occupations** onto a single real line, creating a 50-dimensional iso-exposure null space (*iso-exposure illusion*) where identically ranked jobs face opposing human–AI workflows. **SCAP-OT** resolves this blind spot via two deterministic, zero-parameter modules:

1. **Signed Simplex Accounting (*SSA*)**:
   - Exact closed-form additive ledger on the unit simplex $\Delta_{51}$: $C_{oa} = v_{oa}(\alpha_a - \mu_R)/\sigma_R$, $Z_o = P_o - N_o = \sum_{g=1}^{10} C_o^{(g)}$ with $6.22\times 10^{-15}$ `float64` closure in $O(nK)$ time ($1.3\text{--}3.7\text{ ms}$ on CPU).
   - Characterizes column-standardization invariance under $L_2$ Ridge (Remark 2) and extracts order-2 Hill amplifying-channel dispersion $N_o^{\mathrm{eff}}$.
2. **Exact Geodesic Reduced-Bipartite Optimal Transport (*GRT*)**:
   - Eliminates co-located ability mass $r_a = \min(q_{oa}, q_{ka})$ to cut Kantorovich LP variables by $\ge 4\times$ ($\le 676$ vs. $2{,}704$, Proposition 1), solving exact $W_1$ over co-occurrence ($\mathbf{D}^{\mathrm{corr}}$) and nested-RCA ($\mathbf{D}^{\mathrm{nest}}$) geodesics at $4.07\text{ ms/pair}$ with zero entropic bias ($23\times\text{--}250\times$ faster than converged log-domain Sinkhorn with Altschuler rounding).
3. **Generational Amplification & Cross-Vendor Validation**:
   - Cross-major near-score pairs ($|\Delta Z|\le 0.025$) surpassing multi-year O\*NET P90 revisions climb from **43.7%** (Classic ML) to **63.1%** (LLM-AIOE) and **89.8%** (IG-AIOE) under exact $W_1^{\mathrm{corr}}$.
   - Capability divergence predicts real-world deployment gaps across **Anthropic** (2025–2026), **Microsoft Bing Copilot** (2025, 200K logs), and **OpenAI** (*Science* 2024), verified via **10,000-permutation node-label Mantel tests** ($p_{\mathrm{Mantel}} \le 0.0001$ on all nine $d_{JS}$ rows and $\le 0.0076$ on 8/9 $W_1^{\mathrm{corr}}$ rows; Supplementary Table S11).
4. **Fair Two-Track Dual-CV Audit (19 Models) & 4.22M Census ACS Analysis**:
   - Under 22-fold leave-one-major-group-out (LOGO) CV, regularized linear simplex models (**M1**: $0.4775$ mean LOGO $R^2$, $+0.046$ leak; **M2**: $0.5319$ on Microsoft Copilot) lead all four benchmarks while avoiding $+0.103\text{--}+0.164$ taxonomic leakage in tree ensembles and MLPs.
   - Across **4,219,701 U.S. Census ACS PUMS worker records** (2019–2024; 93.47M matched workers), strictly ex-ante 2020 O\*NET ledgers explain 2022–2024 youth-share shifts ($q_{\mathrm{BH}} = 0.017\text{--}0.047$) and wage dispersion ($q_{\mathrm{BH}} = 0.007$), complemented by a post-window automation-share age-cohort specificity check isolating age 18–25 contraction ($p = 6.62\times 10^{-4}$) alongside rigid incumbent wages ($p = 0.994$) and null prime/senior cohorts ($p \ge 0.377$).

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `experiments/v6/01a_download_core_and_anthropic.py` | Fetches & SHA-256 verifies O\*NET 24.3/27.1/30.3, FRS 2021/2023, Census crosswalk, and Anthropic AEI (2025–2026) |
| `experiments/v6/01b_download_and_aggregate_acs_pums.py` | Streams U.S. Census ACS 1-Year PUMS (2019/2022/2024, 4.22M workers) into 4-age-cohort panels |
| `experiments/v6/02_run_roi1_and_roi3_experiments.py` | Executes `float64` *SSA* ledgers, reduced-bipartite HiGHS $W_1$ LP, multi-caliper checks, and Anthropic validation |
| `experiments/v6/02b_deep_subdomain_and_float64_audit.py` | Full $m=6$ Anthropic BH-FDR family and float64 closure verification |
| `experiments/v6/03_run_roi2_acs_youth_employment.py` & `03b_*.py` | 22-fold LOGO CV, RidgeCV, and HC1 Wald inference across ACS youth, total employment, and CPI-U wages |
| `experiments/v6/04_build_ieee_figures.py` | Rebuilds all 7 Matplotlib publication figures (`.pdf`, `.svg`, 300-DPI `.png`) with flush edge-to-edge layout |
| `experiments/v6/05a_*.py` & `05b_*.py` | Fetches Microsoft/OpenAI benchmarks; runs 19-model two-track dual-CV, log-Sinkhorn vs. HiGHS OT ablation, and 4-cohort checks |
| `experiments/v6/06_run_mantel_dyadic_audit.py` | Runs 10,000-permutation node-label Mantel tests for dyadic pair dependence (Supplementary Table S11) |
| `experiments/v6/data/manifest_*.json` | Complete SHA-256 checksum provenance manifests for all 6 public data sources |
| `experiments/v6/results/` | Verified aggregated occupation-level CSV/JSON benchmark outputs (no raw personal microdata) |
| `figures/` | All 8 edge-to-edge publication figures (`.pdf`, editable `.svg`, 300-DPI `.png`, including pure-vector AIES-2026 style Fig. 2) |
| `paper/` | Compiled manuscript (`01_Main_Manuscript.pdf`), 9-page Supplementary Material (`02_Supplementary_Material.pdf`), Cover Letter, and blank-directory verified flat LaTeX `.zip` bundles |
| `analysis/`, `data/retained_tables/`, `demo.py`, `tests/` | Legacy zero-dependency verification bundle & offline interactive HTML explorer |

---

## Quick Start

```bash
# 1. Verify legacy offline bundle & unit tests (Python 3.10+ stdlib only)
python -m unittest discover -s tests -v

# 2. Install scientific stack for full SCAP-OT replication
pip install -r requirements.txt

# 3. Reproduce full SCAP-OT pipeline from public sources (CPU-only, no GPU required)
python experiments/v6/01a_download_core_and_anthropic.py
python experiments/v6/01b_download_and_aggregate_acs_pums.py
python experiments/v6/02_run_roi1_and_roi3_experiments.py
python experiments/v6/02b_deep_subdomain_and_float64_audit.py
python experiments/v6/03_run_roi2_acs_youth_employment.py
python experiments/v6/03b_test_automation_share_and_subdomains_on_youth.py
python experiments/v6/05a_download_openai_microsoft_sota.py
python experiments/v6/05b_full_sota_ablation_and_rtx3090_audit.py
python experiments/v6/04_build_ieee_figures.py
```

---

## Citation

```bibtex
@article{wu2026scapot,
  author  = {Wu, Yonghao and Huang, Ruoke and Wu, Zuxin and Wang, Ruirong and Liu, Chang and Filaretov, Vladimir and Yukhimets, Dmitry},
  title   = {Beyond Scalar AI Exposure: Signed Capability Accounting, Exact Optimal Transport Divergence, and Early-Career Labor Adjustment in the Generative AI Era},
  year    = {2026},
  note    = {Submitted to IEEE Transactions on Computational Social Systems. Code & data manifests: https://github.com/WYH302/Occupational-AI-Exposure-Ability-Accounting}
}
```
