"""Precision float64 verification + O*NET 10-subdomain exact additive balance sheet
evaluated on Anthropic 2025-2026 real-world outcomes + flagship iso-LLM-AIOE pair dissection."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "results"


def norm_ab(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.replace(" ", "", regex=False).str.replace("-", "", regex=False).str.strip()


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for r_rev in range(m - 1, -1, -1):
        i = order[r_rev]
        val = min(prev, pvals[i] * m / (r_rev + 1))
        adj[i] = val
        prev = val
    return adj.tolist()


def main():
    # 1. Float64 exact reconstruction check + O*NET official 10-subdomain hierarchy
    ab = pd.read_stata(RAW / "frs" / "abilities_2020.dta")
    ab = ab[ab["scaleid"].isin(["IM", "LV"])].copy()
    ab["ab_key"] = norm_ab(ab["elementname"])
    ab["val"] = pd.to_numeric(ab["datavalue"], errors="coerce").astype(np.float64)
    ab["soc6"] = ab["onetsoccode"].astype(str).str.slice(0, 7)

    meta = ab.drop_duplicates("ab_key")[["ab_key", "elementname", "elementid"]].copy()
    def subdom(eid: str) -> str:
        eid = str(eid)
        if eid.startswith("1.A.1.a"): return "Cog_Verbal"
        if eid.startswith("1.A.1.b"): return "Cog_Reasoning"
        if eid.startswith("1.A.1.c"): return "Cog_Quant"
        if eid.startswith("1.A.1.d"): return "Cog_Memory"
        if eid.startswith("1.A.1.e"): return "Cog_Perceptual"
        if eid.startswith("1.A.1.f"): return "Cog_Spatial"
        if eid.startswith("1.A.1.g"): return "Cog_Attention"
        if eid.startswith("1.A.2"):   return "Psychomotor"
        if eid.startswith("1.A.3"):   return "Physical"
        if eid.startswith("1.A.4"):   return "Sensory"
        return "Other"
    ab_subdom = {k: subdom(eid) for k, eid in zip(meta["ab_key"], meta["elementid"])}
    ab_disp = dict(zip(meta["ab_key"], meta["elementname"]))

    piv = ab.pivot_table(index=["onetsoccode", "soc6", "ab_key"], columns="scaleid", values="val", aggfunc="mean").reset_index().dropna(subset=["IM", "LV"])
    piv["s"] = (piv["IM"].astype(np.float64) / 5.0) * (piv["LV"].astype(np.float64) / 7.0)
    mat = piv.groupby(["soc6", "ab_key"], as_index=False)["s"].sum().pivot(index="soc6", columns="ab_key", values="s").fillna(0.0).astype(np.float64)

    master = pd.read_csv(OUT / "master_774_with_anthropic.csv", index_col="soc6")
    V = mat.loc[master.index].copy()
    V = V.div(V.sum(axis=1), axis=0)

    mt = pd.read_stata(RAW / "frs" / "mturk_mapping_matrix.dta")
    av = pd.read_stata(RAW / "frs" / "application_variations.dta")
    merged = mt.merge(av, on="applications", how="inner")

    subdom_names = ["Cog_Verbal", "Cog_Reasoning", "Cog_Quant", "Cog_Memory", "Cog_Perceptual", "Cog_Spatial", "Cog_Attention", "Psychomotor", "Physical", "Sensory"]
    print("=== FLOAT64 MACHINE-PRECISION CHECK ===")
    C_mats = {}
    for mkey, col in [("classic_aioe", "binary_all"), ("llm_aioe", "only_languagemodeling"), ("ig_aioe", "only_generatingimages")]:
        w = merged[col].to_numpy(dtype=np.float64)
        A = np.array([float(np.dot(w, merged[k].to_numpy(dtype=np.float64))) for k in V.columns], dtype=np.float64)
        V_arr = V.to_numpy(dtype=np.float64)
        R = V_arr @ A
        mu_R = float(np.mean(R))
        sd_R = float(np.std(R, ddof=1))
        Z = (R - mu_R) / sd_R
        C = V_arr * ((A - mu_R) / sd_R)[None, :]
        err = float(np.max(np.abs(C.sum(axis=1) - Z)))
        print(f"  {mkey:15s}: max add-up error = {err:.2e}")
        C_df = pd.DataFrame(C, index=V.index, columns=V.columns)
        C_mats[mkey] = C_df
        # Exact 10-subdomain additive partition (sums to Z to 1e-15!)
        for sd in subdom_names:
            cols_sd = [k for k in V.columns if ab_subdom[k] == sd]
            master[f"SD_{mkey}_{sd}"] = C_df[cols_sd].sum(axis=1)
        sd_sum_err = float(np.max(np.abs(master[[f"SD_{mkey}_{sd}" for sd in subdom_names]].sum(axis=1).to_numpy() - Z)))
        print(f"    10-subdomain additive partition max error = {sd_sum_err:.2e}")

    # 2. Evaluate O*NET 10-subdomain exact additive ledger (drop 1 col Cog_Attention to avoid collinearity with Z)
    #    on ALL Anthropic 2025-2026 outcomes using strict 22-fold LOGO CV + HC1 Joint Wald + BH-FDR!
    print("\n=== O*NET 10-SUBDOMAIN EXACT ADDITIVE LEDGER ON ANTHROPIC 2025-2026 (22-FOLD LOGO CV + HC1) ===")
    outcomes = [
        ("aei_observed_exposure", "Observed AI Exposure (2026)"),
        ("aei_log_usage_2026", "Log Claude.ai Usage (2026)"),
        ("aei_auto_share_2025", "Automation Share (2025)"),
        ("aei_auto_share_2026", "Automation Share (2026)"),
        ("aei_autonomy_2026", "AI Autonomy 1-5 (2026)"),
        ("aei_robot_exposure", "Robotics Exposure (2026)"),
    ]
    rows_eval = []
    for mkey, z_col, label in [("llm_aioe", "Z_pub_llm", "LLM-AIOE (2023)"), ("classic_aioe", "Z_pub_cls", "Classic AIOE (2021)")]:
        # 9 independent O*NET subdomains (since all 10 sum identically to Z_o) + N_eff
        sd_feats = [f"SD_{mkey}_{sd}" for sd in subdom_names if sd != "Cog_Attention"]
        # Also test full 52-ability RidgeCV (inner-fold tuned alpha) vs scalar spline!
        for y_col, y_lab in outcomes:
            sub = master[[y_col, z_col, "soc2", "job_zone", "edu_score"] + sd_feats].dropna().copy().reset_index()
            y = sub[y_col].to_numpy(dtype=float)
            groups = sub["soc2"].astype(str).to_numpy()
            gkf = GroupKFold(n_splits=len(np.unique(groups)))

            # Baseline vs 10-subdomain OLS vs 10-subdomain RidgeCV (regularized OOS)
            p0 = np.zeros(len(sub)); p1_ols = np.zeros(len(sub)); p1_ridge = np.zeros(len(sub))
            for tr, te in gkf.split(sub, y, groups):
                pipe0 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ["job_zone", "edu_score"])])), ("m", LinearRegression())])
                pipe1 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ["job_zone", "edu_score"]), ("sd", StandardScaler(), sd_feats)])), ("m", LinearRegression())])
                pipe2 = Pipeline([("p", ColumnTransformer([("sp", SplineTransformer(4, 3, include_bias=False), [z_col]), ("c", StandardScaler(), ["job_zone", "edu_score"]), ("sd", StandardScaler(), sd_feats)])), ("m", RidgeCV(alphas=np.logspace(-1, 3, 25)))])
                pipe0.fit(sub.iloc[tr], y[tr]); p0[te] = pipe0.predict(sub.iloc[te])
                pipe1.fit(sub.iloc[tr], y[tr]); p1_ols[te] = pipe1.predict(sub.iloc[te])
                pipe2.fit(sub.iloc[tr], y[tr]); p1_ridge[te] = pipe2.predict(sub.iloc[te])

            rmse0 = float(np.sqrt(mean_squared_error(y, p0)))
            rmse_ols = float(np.sqrt(mean_squared_error(y, p1_ols)))
            rmse_rdg = float(np.sqrt(mean_squared_error(y, p1_ridge)))
            r2_oos0 = float(r2_score(y, p0))
            r2_oos_ols = float(r2_score(y, p1_ols))
            r2_oos_rdg = float(r2_score(y, p1_ridge))

            # Full-sample OLS with 2-digit SOC FE + HC1 Wald joint test on sd_feats
            sp_df = pd.DataFrame(SplineTransformer(4, 3, include_bias=False).fit_transform(sub[[z_col]]), index=sub.index)
            c_df = pd.DataFrame(StandardScaler().fit_transform(sub[["job_zone", "edu_score"]]), columns=["job_zone", "edu_score"], index=sub.index)
            fe_df = pd.get_dummies(sub["soc2"], prefix="fe", drop_first=True, dtype=float)
            sd_df = pd.DataFrame(StandardScaler().fit_transform(sub[sd_feats]), columns=sd_feats, index=sub.index)
            X0 = sm.add_constant(pd.concat([sp_df, c_df, fe_df], axis=1))
            X1 = sm.add_constant(pd.concat([sp_df, c_df, fe_df, sd_df], axis=1))
            m0 = sm.OLS(y, X0).fit(cov_type="HC1")
            m1 = sm.OLS(y, X1).fit(cov_type="HC1")
            idx_e = [X1.columns.get_loc(c) for c in sd_feats]
            R_mat = np.zeros((len(idx_e), X1.shape[1]))
            for ri, ci in enumerate(idx_e): R_mat[ri, ci] = 1.0
            wt = m1.wald_test(R_mat, scalar=True)

            # Find top 2 strongest subdomain coefficients
            top_c = sorted([(c.replace(f"SD_{mkey}_", ""), float(m1.params[c]), float(m1.pvalues[c])) for c in sd_feats], key=lambda x: x[2])[:3]
            rows_eval.append({
                "index": label, "outcome": y_col, "outcome_label": y_lab, "N": int(len(sub)),
                "r2_in_base": float(m0.rsquared), "r2_in_aug": float(m1.rsquared), "delta_r2_in": float(m1.rsquared - m0.rsquared),
                "r2_oos_base": r2_oos0, "r2_oos_ols": r2_oos_ols, "r2_oos_ridge": r2_oos_rdg,
                "rmse_base": rmse0, "rmse_ols": rmse_ols, "rmse_ridge": rmse_rdg,
                "rmse_ols_pct": 100.0 * (rmse_ols - rmse0) / rmse0,
                "rmse_ridge_pct": 100.0 * (rmse_rdg - rmse0) / rmse0,
                "joint_wald": float(wt.statistic), "joint_p": float(wt.pvalue),
                "top_subdomains": top_c,
            })

    ev_df = pd.DataFrame(rows_eval)
    ev_df["q_bh"] = np.nan
    for idx_t, grp in ev_df.groupby("index"):
        ev_df.loc[grp.index, "q_bh"] = bh_fdr(grp["joint_p"].tolist())

    for _, r in ev_df.iterrows():
        sig = "***" if r["q_bh"] < 0.001 else ("**" if r["q_bh"] < 0.01 else ("*" if r["q_bh"] < 0.05 else "ns"))
        top_str = ", ".join(f"{n}:{b:+.3f}(p={p:.1e})" for n, b, p in r["top_subdomains"][:2])
        print(
            f"  [{r['index']:19s}] {r['outcome']:22s} (N={r['N']:3d}): "
            f"dR2_in={r['delta_r2_in']:+.4f} | OOS R2 {r['r2_oos_base']:.3f}->{r['r2_oos_ols']:.3f}(OLS)/{r['r2_oos_ridge']:.3f}(Rdg) | "
            f"RMSE {r['rmse_ols_pct']:+.2f}%/{r['rmse_ridge_pct']:+.2f}% | p={r['joint_p']:.2e}, q_BH={r['q_bh']:.2e} {sig} | {top_str}",
            flush=True,
        )

    # 3. Dissect flagship 2026 iso-LLM-AIOE pairs!
    print("\n=== FLAGSHIP ISO-LLM-AIOE PAIR DISSECTIONS (EXACT SIGNED BALANCE SHEETS) ===")
    C_llm = C_mats["llm_aioe"]
    for soc_a, soc_b in [("13-2051", "21-1023"), ("15-2011", "31-9094"), ("17-2081", "41-4012")]:
        ta, tb = master.loc[soc_a, "title"], master.loc[soc_b, "title"]
        print(f"\n  PAIR: {soc_a} ({ta}) vs. {soc_b} ({tb})")
        print(f"    Z_LLM = {master.loc[soc_a,'Z_pub_llm']:+.4f} vs {master.loc[soc_b,'Z_pub_llm']:+.4f} (diff={abs(master.loc[soc_a,'Z_pub_llm']-master.loc[soc_b,'Z_pub_llm']):.4f})")
        print(f"    P_LLM = {master.loc[soc_a,'P_llm']:.4f} vs {master.loc[soc_b,'P_llm']:.4f} | N_LLM = {master.loc[soc_a,'N_llm']:.4f} vs {master.loc[soc_b,'N_llm']:.4f}")
        print(f"    Anthropic 2026 ObsExp = {master.loc[soc_a,'aei_observed_exposure']:.3f} vs {master.loc[soc_b,'aei_observed_exposure']:.3f} | Auto25 = {master.loc[soc_a,'aei_auto_share_2025']:.3f} vs {master.loc[soc_b,'aei_auto_share_2025']:.3f} | Auto26 = {master.loc[soc_a,'aei_auto_share_2026']:.3f} vs {master.loc[soc_b,'aei_auto_share_2026']:.3f}")
        diff_c = (C_llm.loc[soc_a] - C_llm.loc[soc_b]).abs().sort_values(ascending=False)
        for ab_k in diff_c.head(8).index:
            print(f"      {ab_disp[ab_k]:28s} [{ab_subdom[ab_k]:13s}]: {C_llm.loc[soc_a, ab_k]:+.4f} vs {C_llm.loc[soc_b, ab_k]:+.4f} (delta={C_llm.loc[soc_a, ab_k]-C_llm.loc[soc_b, ab_k]:+.4f})")

    ev_df.drop(columns=["top_subdomains"]).to_csv(OUT / "table_anthropic_10subdomain_logo_cv.csv", index=False)
    (OUT / "anthropic_10subdomain_results.json").write_text(json.dumps(rows_eval, indent=2), encoding="utf-8")
    master.to_csv(OUT / "master_774_full_v6.csv")
    print("\nSaved master_774_full_v6.csv & table_anthropic_10subdomain_logo_cv.csv!", flush=True)


if __name__ == "__main__":
    main()
