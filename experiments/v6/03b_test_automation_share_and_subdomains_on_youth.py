"""3-second targeted econometric check:
1. Does real-world Anthropic 2026 Automation Share (aei_auto_share_2026) predict post-ChatGPT (2022->2024)
   youth (18-25) employment contraction INSIDE the strict 2-digit SOC FE + pre-trend + LLM-AIOE spline + 22-fold LOGO CV?
2. Exact RidgeCV OOS RMSE & HC1 subdomain coefficients for the 10-subdomain Signed Capability Ledger on ACS 2022->2024.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
df = pd.read_csv(OUT / "acs_2019_2022_2024_matched_socs.csv", index_col="soc6")


def eval_spec(sub_df, y_col, z_col, extra_cols, ctrl_cols, weight_col=None):
    cols = [y_col, z_col, "soc2"] + ctrl_cols + extra_cols + ([weight_col] if weight_col else [])
    sub = sub_df[cols].dropna().copy().reset_index()
    y = sub[y_col].to_numpy(dtype=float)
    groups = sub["soc2"].astype(str).to_numpy()
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    w = w / np.mean(w)
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    p0 = np.zeros(len(sub)); p1 = np.zeros(len(sub)); p2 = np.zeros(len(sub))
    for tr, te in gkf.split(sub, y, groups):
        m0 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ctrl_cols)])), ("m", LinearRegression())])
        m1 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ctrl_cols), ("e", StandardScaler(), extra_cols)])), ("m", LinearRegression())])
        m2 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ctrl_cols), ("e", StandardScaler(), extra_cols)])), ("m", RidgeCV(alphas=np.logspace(-1, 3, 25)))])
        m0.fit(sub.iloc[tr], y[tr], m__sample_weight=w[tr]); p0[te] = m0.predict(sub.iloc[te])
        m1.fit(sub.iloc[tr], y[tr], m__sample_weight=w[tr]); p1[te] = m1.predict(sub.iloc[te])
        m2.fit(sub.iloc[tr], y[tr], m__sample_weight=w[tr]); p2[te] = m2.predict(sub.iloc[te])

    rmse0 = float(np.sqrt(mean_squared_error(y, p0, sample_weight=w)))
    rmse1 = float(np.sqrt(mean_squared_error(y, p1, sample_weight=w)))
    rmse2 = float(np.sqrt(mean_squared_error(y, p2, sample_weight=w)))

    sp_df = pd.DataFrame(SplineTransformer(4, 3, include_bias=False).fit_transform(sub[[z_col]]), index=sub.index)
    c_df = pd.DataFrame(StandardScaler().fit_transform(sub[ctrl_cols]), columns=ctrl_cols, index=sub.index)
    fe_df = pd.get_dummies(sub["soc2"], prefix="fe", drop_first=True, dtype=float)
    e_df = pd.DataFrame(StandardScaler().fit_transform(sub[extra_cols]), columns=extra_cols, index=sub.index)
    X0 = sm.add_constant(pd.concat([sp_df, c_df, fe_df], axis=1))
    X1 = sm.add_constant(pd.concat([sp_df, c_df, fe_df, e_df], axis=1))
    fit0 = sm.WLS(y, X0, weights=w).fit(cov_type="HC1")
    fit1 = sm.WLS(y, X1, weights=w).fit(cov_type="HC1")
    idx_e = [X1.columns.get_loc(c) for c in extra_cols]
    R_mat = np.zeros((len(idx_e), X1.shape[1]))
    for ri, ci in enumerate(idx_e): R_mat[ri, ci] = 1.0
    wt = fit1.wald_test(R_mat, scalar=True)
    coefs = {c: (float(fit1.params[c]), float(fit1.bse[c]), float(fit1.pvalues[c])) for c in extra_cols}
    return {
        "N": len(sub), "dR2_in": float(fit1.rsquared - fit0.rsquared),
        "rmse0": rmse0, "rmse_ols": rmse1, "rmse_ridge": rmse2,
        "ols_pct": 100.0*(rmse1-rmse0)/rmse0, "ridge_pct": 100.0*(rmse2-rmse0)/rmse0,
        "joint_p": float(wt.pvalue), "coefs": coefs,
    }

print("=== 1. ANTHROPIC 2026 AUTOMATION SHARE -> POST-CHATGPT (2022-24) YOUTH & TOTAL EMP (WITH 2-DIGIT SOC FE + PRE-TREND + LLM-AIOE SPLINE) ===")
outcomes = [
    ("d_ln_youth_post", "d_ln_youth_pre", False),
    ("d_share_youth_post", "d_share_youth_pre", True),
    ("d_ln_emp_post", "d_ln_emp_pre", False),
    ("d_ln_wage_post", "d_ln_wage_pre", False),
]
extra_results = []
for wt_lab, wt_col in [("Emp-wt", "h_emp_wt"), ("Eq-wt", None)]:
    for y_col, pre_col, add_sh in outcomes:
        ctrls = ["job_zone", "edu_score", "share_ba_2022", pre_col] + (["share_18_25_2022"] if add_sh else [])
        r = eval_spec(df, y_col, "Z_pub_llm", ["aei_auto_share_2026"], ctrls, wt_col)
        b, se, p = r["coefs"]["aei_auto_share_2026"]
        print(f"  [{wt_lab:6s}] {y_col:18s} (N={r['N']:3d}): beta(Auto26)={b:+.4f} (SE={se:.4f}, p={p:.4f}) | dR2={r['dR2_in']:+.4f} | LOGO RMSE {r['rmse0']:.4f}->{r['rmse_ols']:.4f} ({r['ols_pct']:+.2f}%) / Rdg ({r['ridge_pct']:+.2f}%)")
        extra_results.append({"block": "AutoShare26", "wt": wt_lab, "outcome": y_col, **r})

print("\n=== 2. 10-SUBDOMAIN SIGNED CAPABILITY LEDGER (RIDGE OOS + TOP COEFFICIENTS) ===")
subdom_names = ["Cog_Verbal", "Cog_Reasoning", "Cog_Quant", "Cog_Memory", "Cog_Perceptual", "Cog_Spatial", "Psychomotor", "Physical", "Sensory"]
sd_cols = [f"SD_llm_aioe_{sd}" for sd in subdom_names]
for wt_lab, wt_col in [("Emp-wt", "h_emp_wt"), ("Eq-wt", None)]:
    for y_col, pre_col, add_sh in outcomes:
        ctrls = ["job_zone", "edu_score", "share_ba_2022", pre_col] + (["share_18_25_2022"] if add_sh else [])
        r = eval_spec(df, y_col, "Z_pub_llm", sd_cols, ctrls, wt_col)
        top2 = sorted([(k.replace("SD_llm_aioe_", ""), v[0], v[2]) for k, v in r["coefs"].items()], key=lambda x: x[2])[:3]
        tstr = ", ".join(f"{n}:{b:+.3f}(p={p:.3f})" for n, b, p in top2)
        print(f"  [{wt_lab:6s}] {y_col:18s} (N={r['N']:3d}): dR2={r['dR2_in']:+.4f}, joint_p={r['joint_p']:.4f} | RMSE OLS {r['ols_pct']:+.2f}% / Rdg {r['ridge_pct']:+.2f}% | {tstr}")
        extra_results.append({"block": "10Subdomain_LLM", "wt": wt_lab, "outcome": y_col, **r})

# Also check High-Exposure vs Low-Exposure youth employment split by Automation vs Augmentation!
print("\n=== 3. DIRECT QUARTILE CONTRAST: HIGH-AUTOMATION vs HIGH-AUGMENTATION JOBS (POST-CHATGPT YOUTH EMP 2022-24) ===")
sub2 = df.dropna(subset=["aei_auto_share_2026", "d_ln_youth_post", "d_share_youth_post"]).copy()
q_hi = sub2[sub2["aei_auto_share_2026"] >= sub2["aei_auto_share_2026"].quantile(0.75)]
q_lo = sub2[sub2["aei_auto_share_2026"] <= sub2["aei_auto_share_2026"].quantile(0.25)]
print(f"  Top-quartile Automation (Auto26 >= {sub2['aei_auto_share_2026'].quantile(0.75):.2f}, N={len(q_hi)}):")
print(f"    Mean d_ln_youth_post = {q_hi['d_ln_youth_post'].mean():+.4f} ({100*(np.exp(q_hi['d_ln_youth_post'].mean())-1):+.2f}%), Med = {q_hi['d_ln_youth_post'].median():+.4f}, d_share_youth = {q_hi['d_share_youth_post'].mean():+.2f} pp")
print(f"  Bottom-quartile Automation / High-Augmentation (Auto26 <= {sub2['aei_auto_share_2026'].quantile(0.25):.2f}, N={len(q_lo)}):")
print(f"    Mean d_ln_youth_post = {q_lo['d_ln_youth_post'].mean():+.4f} ({100*(np.exp(q_lo['d_ln_youth_post'].mean())-1):+.2f}%), Med = {q_lo['d_ln_youth_post'].median():+.4f}, d_share_youth = {q_lo['d_share_youth_post'].mean():+.2f} pp")
# Welch t-test & Mann-Whitney U
from scipy.stats import ttest_ind, mannwhitneyu
t_stat, t_p = ttest_ind(q_hi["d_ln_youth_post"], q_lo["d_ln_youth_post"], equal_var=False)
u_stat, u_p = mannwhitneyu(q_hi["d_ln_youth_post"], q_lo["d_ln_youth_post"])
print(f"  Gap (High-Auto minus High-Aug): {q_hi['d_ln_youth_post'].mean()-q_lo['d_ln_youth_post'].mean():+.4f} log pts (Welch t={t_stat:.2f}, p={t_p:.4f}; Mann-Whitney p={u_p:.4f})")

(OUT / "roi2b_auto_youth_deep.json").write_text(json.dumps(extra_results, indent=2), encoding="utf-8")
