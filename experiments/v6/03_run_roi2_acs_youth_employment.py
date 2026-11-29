"""Phase 2B (ROI #2): Macroeconomic Labor-Market Transmission Audit on Official U.S. Census
ACS 1-Year PUMS (2019, 2022, 2024):
  1. Total employment growth: Delta ln(E_o) (2022->2024, controlling for 2019->2022 pre-trend)
  2. Youth / entry-level (age 18-25) employment share shift: Delta Share_{18-25, o}
  3. Youth (age 18-25) log employment growth: Delta ln(E_{o, 18-25})
  4. Real full-time year-round log wage growth: Delta ln(W_o) (2022->2024 and 2019->2024)
All evaluated via strict 22-fold Leave-One-Major-Group-Out (LOGO) CV + HC1 Joint Wald + BH-FDR,
testing BOTH Classic AIOE (2021) and Language-Modeling AIOE (2023) baselines against Signed
Capability Balance Sheets (Parsimonious [G+, Neff] and Exact 4-Domain [Psych, Phys, Sens, Neff]).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed"
OUT = BASE / "results"


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        i = order[rank_rev]
        rank = rank_rev + 1
        val = min(prev, pvals[i] * m / rank)
        adj[i] = val
        prev = val
    return adj.tolist()


def run_logo_hc1(
    df: pd.DataFrame,
    y_col: str,
    z_col: str,
    extra_cols: list[str],
    control_cols: list[str],
    group_col: str = "soc2",
    weight_col: str | None = None,
) -> dict:
    cols = [y_col, z_col, group_col] + control_cols + extra_cols + ([weight_col] if weight_col else [])
    sub = df[cols].dropna().copy().reset_index(drop=True)
    y = sub[y_col].to_numpy(dtype=float)
    groups = sub[group_col].astype(str).to_numpy()
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    w = w / np.mean(w)

    n_groups = len(np.unique(groups))
    gkf = GroupKFold(n_splits=n_groups)

    def make_pipe(include_extra: bool) -> Pipeline:
        tr_list = [
            ("z_sp", SplineTransformer(n_knots=4, degree=3, include_bias=False), [z_col]),
            ("ctrls", StandardScaler(), control_cols),
        ]
        if include_extra:
            tr_list.append(("extra", StandardScaler(), extra_cols))
        return Pipeline([("prep", ColumnTransformer(tr_list)), ("ols", LinearRegression())])

    pred0 = np.zeros(len(sub))
    pred1 = np.zeros(len(sub))
    for tr, te in gkf.split(sub, y, groups):
        p0 = make_pipe(False)
        p1 = make_pipe(True)
        p0.fit(sub.iloc[tr], y[tr], ols__sample_weight=w[tr])
        p1.fit(sub.iloc[tr], y[tr], ols__sample_weight=w[tr])
        pred0[te] = p0.predict(sub.iloc[te])
        pred1[te] = p1.predict(sub.iloc[te])

    rmse0 = float(np.sqrt(mean_squared_error(y, pred0, sample_weight=w)))
    rmse1 = float(np.sqrt(mean_squared_error(y, pred1, sample_weight=w)))
    r2_oos0 = float(r2_score(y, pred0, sample_weight=w))
    r2_oos1 = float(r2_score(y, pred1, sample_weight=w))

    # Full-sample WLS with 2-digit SOC major-group FE + HC1 Wald
    sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit_transform(sub[[z_col]])
    sp_df = pd.DataFrame(sp, columns=[f"sp_{i}" for i in range(sp.shape[1])], index=sub.index)
    ctrl_df = pd.DataFrame(StandardScaler().fit_transform(sub[control_cols]), columns=control_cols, index=sub.index)
    fe_df = pd.get_dummies(sub[group_col], prefix="fe", drop_first=True, dtype=float)
    ext_df = pd.DataFrame(StandardScaler().fit_transform(sub[extra_cols]), columns=extra_cols, index=sub.index)

    X0 = sm.add_constant(pd.concat([sp_df, ctrl_df, fe_df], axis=1))
    X1 = sm.add_constant(pd.concat([sp_df, ctrl_df, fe_df, ext_df], axis=1))
    m0 = sm.WLS(y, X0, weights=w).fit(cov_type="HC1")
    m1 = sm.WLS(y, X1, weights=w).fit(cov_type="HC1")

    idx_e = [X1.columns.get_loc(c) for c in extra_cols]
    R_mat = np.zeros((len(idx_e), X1.shape[1]))
    for r_i, c_i in enumerate(idx_e):
        R_mat[r_i, c_i] = 1.0
    wt = m1.wald_test(R_mat, scalar=True)

    # Also test scalar Z linear trend alone (for clear macro comparison!)
    z_std = (sub[z_col] - sub[z_col].mean()) / sub[z_col].std()
    X_lin = sm.add_constant(pd.concat([pd.Series(z_std, name="z_lin"), ctrl_df, fe_df], axis=1))
    m_lin = sm.WLS(y, X_lin, weights=w).fit(cov_type="HC1")

    return {
        "N": int(len(sub)),
        "n_groups": int(n_groups),
        "scalar_z_beta": float(m_lin.params["z_lin"]),
        "scalar_z_se": float(m_lin.bse["z_lin"]),
        "scalar_z_p": float(m_lin.pvalues["z_lin"]),
        "r2_in_base": float(m0.rsquared),
        "r2_in_aug": float(m1.rsquared),
        "delta_r2_in": float(m1.rsquared - m0.rsquared),
        "r2_oos_base": r2_oos0,
        "r2_oos_aug": r2_oos1,
        "delta_r2_oos": float(r2_oos1 - r2_oos0),
        "rmse_oos_base": rmse0,
        "rmse_oos_aug": rmse1,
        "delta_rmse_oos": float(rmse1 - rmse0),
        "rmse_pct_change": float(100.0 * (rmse1 - rmse0) / rmse0),
        "joint_wald_stat": float(wt.statistic),
        "joint_p": float(wt.pvalue),
        "coefs": {c: {"beta": float(m1.params[c]), "se": float(m1.bse[c]), "p": float(m1.pvalues[c])} for c in extra_cols},
    }


def main():
    print("=== [PHASE 2B] LOADING ACS PUMS 2019/2022/2024 PANEL + MASTER LEDGER ===", flush=True)
    acs = pd.read_csv(PROC / "acs_pums_occp_panel_2019_2022_2024.csv", dtype={"OCCP": str})
    acs["OCCP"] = acs["OCCP"].str.zfill(4)
    # Parse clean 2018 Census Code <-> 2018 SOC Code crosswalk directly
    cw_raw = pd.read_excel(BASE / "data" / "raw" / "census" / "2018-occupation-code-list-and-crosswalk.xlsx", sheet_name="2018 Census Occ Code List", skiprows=4)
    cw = cw_raw[["2018 Census Code", "2018 SOC Code"]].dropna().copy()
    cw.columns = ["census_code", "soc_raw"]
    cw["census_code"] = cw["census_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    cw["soc_raw"] = cw["soc_raw"].astype(str).str.strip()
    cw = cw[cw["census_code"].str.match(r"^\d{4}$") & cw["soc_raw"].str.match(r"^\d{2}-\d{4}$")].copy()
    cw.to_csv(OUT / "census_soc_direct_crosswalk.csv", index=False)
    # Keep strict 1-to-1 Census OCCP <-> 6-digit SOC matches (no ambiguous multi-mapping)
    occp_counts = cw.groupby("census_code")["soc_raw"].nunique()
    soc_counts = cw.groupby("soc_raw")["census_code"].nunique()
    cw_1to1 = cw[cw["census_code"].isin(occp_counts[occp_counts == 1].index) & cw["soc_raw"].isin(soc_counts[soc_counts == 1].index)].copy()
    print(f"  Strict 1-to-1 Census OCCP <-> 6-digit SOC crosswalk entries: {len(cw_1to1)}", flush=True)

    master = pd.read_csv(OUT / "master_774_full_v6.csv", index_col="soc6")
    # Pivot ACS panel to wide by year
    p19 = acs[acs["year"] == 2019].set_index("OCCP")
    p22 = acs[acs["year"] == 2022].set_index("OCCP")
    p24 = acs[acs["year"] == 2024].set_index("OCCP")

    rows = []
    for _, r in cw_1to1.iterrows():
        occp, soc6 = r["census_code"], r["soc_raw"]
        if soc6 not in master.index:
            continue
        if not (occp in p19.index and occp in p22.index and occp in p24.index):
            continue
        r19, r22, r24 = p19.loc[occp], p22.loc[occp], p24.loc[occp]
        # Minimum raw sample reliability filter: >= 50 employed workers in each year
        if min(r19["n_raw"], r22["n_raw"], r24["n_raw"]) < 50:
            continue
        e19, e22, e24 = float(r19["emp_total"]), float(r22["emp_total"]), float(r24["emp_total"])
        y19, y22, y24 = float(r19["emp_18_25"]), float(r22["emp_18_25"]), float(r24["emp_18_25"])
        sh19, sh22, sh24 = float(r19["share_18_25"]), float(r22["share_18_25"]), float(r24["share_18_25"])
        w19, w22, w24 = float(r19["mean_log_real_wage"]), float(r22["mean_log_real_wage"]), float(r24["mean_log_real_wage"])

        # Harmonic mean employment weight across 2022 & 2024
        h_wt = 2.0 / (1.0 / max(e22, 1.0) + 1.0 / max(e24, 1.0))
        d_ln_emp_post = np.log(e24 / e22)
        d_ln_emp_pre = np.log(e22 / e19)
        d_share_youth_post = 100.0 * (sh24 - sh22)  # percentage points
        d_share_youth_pre = 100.0 * (sh22 - sh19)
        # Youth log emp growth (only where youth emp > 1000 weighted in all 3 years to prevent small-cell explosion)
        if min(y19, y22, y24) >= 1500:
            d_ln_youth_post = np.log(y24 / y22)
            d_ln_youth_pre = np.log(y22 / y19)
        else:
            d_ln_youth_post = np.nan
            d_ln_youth_pre = np.nan
        d_ln_wage_post = w24 - w22
        d_ln_wage_pre = w22 - w19
        d_ln_wage_19_24 = w24 - w19

        rows.append({
            "soc6": soc6,
            "occp": occp,
            "n_raw_2019": int(r19["n_raw"]),
            "n_raw_2022": int(r22["n_raw"]),
            "n_raw_2024": int(r24["n_raw"]),
            "emp_2022": e22,
            "emp_2024": e24,
            "h_emp_wt": h_wt,
            "share_18_25_2022": 100.0 * sh22,
            "share_ba_2022": 100.0 * float(r22["share_ba_plus"]),
            "d_ln_emp_post": d_ln_emp_post,
            "d_ln_emp_pre": d_ln_emp_pre,
            "d_share_youth_post": d_share_youth_post,
            "d_share_youth_pre": d_share_youth_pre,
            "d_ln_youth_post": d_ln_youth_post,
            "d_ln_youth_pre": d_ln_youth_pre,
            "d_ln_wage_post": d_ln_wage_post,
            "d_ln_wage_pre": d_ln_wage_pre,
            "d_ln_wage_19_24": d_ln_wage_19_24,
        })

    df_acs = pd.DataFrame(rows).set_index("soc6").join(master, how="inner")
    df_acs.to_csv(OUT / "acs_2019_2022_2024_matched_socs.csv")
    print(f"  Matched 1-to-1 ACS-SOC occupations (n_raw >= 50/yr): N = {len(df_acs)}", flush=True)
    print(f"  Total weighted U.S. workers represented in 2024: {df_acs['emp_2024'].sum()/1e6:.2f}M (raw rows 2019+2022+2024 = {(df_acs['n_raw_2019']+df_acs['n_raw_2022']+df_acs['n_raw_2024']).sum():,})", flush=True)
    print(f"  Summary stats (2022->2024 post-ChatGPT window):", flush=True)
    for col in ["d_ln_emp_post", "d_share_youth_post", "d_ln_youth_post", "d_ln_wage_post", "d_ln_wage_19_24"]:
        s = df_acs[col].dropna()
        print(f"    {col:20s} (N={len(s):3d}): mean={s.mean():+.4f}, sd={s.std():.4f}, p10={s.quantile(0.10):+.4f}, p90={s.quantile(0.90):+.4f}", flush=True)

    # Also test direct correlation of youth shift with Anthropic Observed Exposure & Automation Share!
    print("\n=== [CHECK] DIRECT CORRELATIONS WITH POST-CHATGPT YOUTH & TOTAL EMPLOYMENT ===", flush=True)
    for xcol in ["Z_pub_llm", "Z_pub_cls", "aei_observed_exposure", "aei_auto_share_2025", "aei_auto_share_2026", "P_llm", "N_llm", "N_eff_llm"]:
        for ycol in ["d_share_youth_post", "d_ln_youth_post", "d_ln_emp_post", "d_ln_wage_post"]:
            sub = df_acs[[xcol, ycol]].dropna()
            r = spearmanr(sub[xcol], sub[ycol])
            if r.pvalue < 0.10:
                print(f"    Spearman({xcol:22s}, {ycol:18s}) [N={len(sub):3d}]: rho={r.statistic:+.3f}, p={r.pvalue:.4f}", flush=True)

    # Run full battery of 22-fold LOGO CV + HC1 Joint Wald + BH-FDR tests!
    print("\n=== [MAIN ECONOMETRIC BATTERY] 22-FOLD LOGO CV + HC1 + BH-FDR ===", flush=True)
    outcomes = [
        ("d_share_youth_post", "d_share_youth_pre", "Youth (18-25) Emp Share Shift (pp, 2022-24)"),
        ("d_ln_youth_post", "d_ln_youth_pre", "Youth (18-25) Log Emp Growth (2022-24)"),
        ("d_ln_emp_post", "d_ln_emp_pre", "Total Log Emp Growth (2022-24)"),
        ("d_ln_wage_post", "d_ln_wage_pre", "Real Log Wage Growth (2022-24)"),
        ("d_ln_wage_19_24", "d_ln_wage_pre", "Real Log Wage Growth (2019-24)"),
    ]
    eval_rows = []
    subdom_names = ["Cog_Verbal", "Cog_Reasoning", "Cog_Quant", "Cog_Memory", "Cog_Perceptual", "Cog_Spatial", "Psychomotor", "Physical", "Sensory"]
    for wt_label, wt_col in [("Emp-weighted", "h_emp_wt"), ("Equal-weighted", None)]:
        for z_tag, z_col, mkey, pars_cols, full_cols in [
            ("LLM-AIOE (2023)", "Z_pub_llm", "llm_aioe", ["G_plus_llm", "N_eff_llm"], ["C_Psych_llm", "C_Phys_llm", "C_Sens_llm", "N_eff_llm"]),
            ("Classic AIOE (2021)", "Z_pub_cls", "classic_aioe", ["G_plus_cls", "N_eff_cls"], ["C_Psychomotor_cls", "C_Physical_cls", "C_Sensory_cls", "N_eff_cls"]),
        ]:
            sd_cols = [f"SD_{mkey}_{sd}" for sd in subdom_names]
            for y_col, pre_col, y_label in outcomes:
                ctrls = ["job_zone", "edu_score", "share_ba_2022", pre_col]
                if y_col == "d_share_youth_post":
                    ctrls = ctrls + ["share_18_25_2022"]
                r_p = run_logo_hc1(df_acs, y_col, z_col, pars_cols, ctrls, weight_col=wt_col)
                r_f = run_logo_hc1(df_acs, y_col, z_col, full_cols, ctrls, weight_col=wt_col)
                r_sd = run_logo_hc1(df_acs, y_col, z_col, sd_cols, ctrls, weight_col=wt_col)
                eval_rows.append({"weighting": wt_label, "index": z_tag, "outcome": y_col, "outcome_label": y_label, "spec": "Parsimonious (G+, Neff)", **r_p})
                eval_rows.append({"weighting": wt_label, "index": z_tag, "outcome": y_col, "outcome_label": y_label, "spec": "Signed Domain Ledger", **r_f})
                eval_rows.append({"weighting": wt_label, "index": z_tag, "outcome": y_col, "outcome_label": y_label, "spec": "10-Subdomain Ledger", **r_sd})

    # Also test: Adding Anthropic Observed Exposure + Automation Share directly to predict youth employment!
    for wt_label, wt_col in [("Emp-weighted", "h_emp_wt"), ("Equal-weighted", None)]:
        for y_col, pre_col, y_label in outcomes[:4]:
            ctrls = ["job_zone", "edu_score", "share_ba_2022", pre_col] + (["share_18_25_2022"] if y_col == "d_share_youth_post" else [])
            r_aei = run_logo_hc1(df_acs, y_col, "Z_pub_llm", ["aei_observed_exposure"], ctrls, weight_col=wt_col)
            eval_rows.append({"weighting": wt_label, "index": "LLM-AIOE (2023)", "outcome": y_col, "outcome_label": y_label, "spec": "+ Anthropic Observed Exposure", **r_aei})

    res_df = pd.DataFrame(eval_rows)
    res_df["q_bh"] = np.nan
    for (wt_t, idx_t, sp_t), grp in res_df.groupby(["weighting", "index", "spec"]):
        res_df.loc[grp.index, "q_bh"] = bh_fdr(grp["joint_p"].tolist())

    for _, row in res_df.iterrows():
        sig = "***" if row["q_bh"] < 0.001 else ("**" if row["q_bh"] < 0.01 else ("*" if row["q_bh"] < 0.05 else "ns"))
        z_sig = "*" if row["scalar_z_p"] < 0.05 else ""
        print(
            f"  [{row['weighting'][:6]:6s} | {row['index'][:12]:12s} | {row['spec'][:22]:22s}] {row['outcome']:18s} (N={row['N']:3d}): "
            f"Z_beta={row['scalar_z_beta']:+.4f}(p={row['scalar_z_p']:.3f}{z_sig}) | "
            f"dR2_in={row['delta_r2_in']:+.4f}, RMSE {row['rmse_oos_base']:.4f}->{row['rmse_oos_aug']:.4f} ({row['rmse_pct_change']:+.2f}%), "
            f"joint_p={row['joint_p']:.4f}, q_BH={row['q_bh']:.4f} {sig}",
            flush=True,
        )

    res_df.drop(columns=["coefs"]).to_csv(OUT / "table_acs_macro_youth_logo_cv.csv", index=False)
    (OUT / "roi2_acs_results.json").write_text(json.dumps(eval_rows, indent=2), encoding="utf-8")
    print("\n=== ROI #2 ACS YOUTH & EMPLOYMENT AUDIT COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
