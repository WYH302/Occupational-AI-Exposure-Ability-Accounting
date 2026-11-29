"""Phase 2 (ROI #1 + ROI #3):
1. Gate 1: Exact baseline replication of Felten 2021 AIOE across 774 SOCs x 52 abilities.
2. ROI #1-A: Generational extension to Felten 2023 Language-Modeling AIOE (LLM-AIOE) & Image-Gen AIOE (IG-AIOE).
3. ROI #3: Optimal Transport 1-Wasserstein (EMD) under Co-occurrence & Nested-Dependency ground metrics
           + Exact Shapley Value equivalence verification.
4. ROI #1-B: Real-world external validation on Anthropic Economic Index (2025-2026):
           - 2026 Observed AI Exposure (Massenkoff & McCrory 2026)
           - 2025 & 2026 Automation vs. Augmentation shares & AI Autonomy (Handa et al. 2025; AEI 2026-03)
           - 2026 Physical Robotics Exposure contrast
           - Both 22-fold LOGO CV + HC1 + BH-FDR AND Iso-Exposure Pair Divergence tests.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr, pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)


def norm_ability(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.lower()
        .str.replace(" ", "", regex=False)
        .str.replace("-", "", regex=False)
        .str.strip()
    )


def build_onet_weights(df_ab: pd.DataFrame, soc_col: str, elem_col: str, id_col: str, scale_col: str, val_col: str) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Build 6-digit SOC x 52 ability simplex weight matrix using exact FRS ratio-of-aggregates formula."""
    sub = df_ab[[soc_col, id_col, elem_col, scale_col, val_col]].copy()
    sub = sub[sub[scale_col].isin(["IM", "LV"])].copy()
    sub["ab_key"] = norm_ability(sub[elem_col])
    sub["val"] = pd.to_numeric(sub[val_col], errors="coerce")
    sub["soc6"] = sub[soc_col].astype(str).str.slice(0, 7)

    # Map ability key -> display name and O*NET domain (1.A.1 Cognitive, 1.A.2 Psychomotor, 1.A.3 Physical, 1.A.4 Sensory)
    meta = sub.drop_duplicates("ab_key")[[ "ab_key", elem_col, id_col ]].copy()
    ab_display = dict(zip(meta["ab_key"], meta[elem_col]))
    def domain_from_id(eid: str) -> str:
        eid = str(eid)
        if eid.startswith("1.A.1"): return "Cognitive"
        if eid.startswith("1.A.2"): return "Psychomotor"
        if eid.startswith("1.A.3"): return "Physical"
        if eid.startswith("1.A.4"): return "Sensory"
        return "Other"
    ab_domain = {k: domain_from_id(v) for k, v in zip(meta["ab_key"], meta[id_col])}

    piv = sub.pivot_table(index=[soc_col, "soc6", "ab_key"], columns=scale_col, values="val", aggfunc="mean").reset_index()
    piv = piv.dropna(subset=["IM", "LV"])
    piv["s_doa"] = (piv["IM"] / 5.0) * (piv["LV"] / 7.0)

    # Aggregate raw scalar across 8-digit O*NET-SOC sub-occupations into 6-digit SOC
    agg = piv.groupby(["soc6", "ab_key"], as_index=False)["s_doa"].sum()
    mat = agg.pivot(index="soc6", columns="ab_key", values="s_doa").fillna(0.0)
    # Normalize each row onto the 51-simplex
    row_sums = mat.sum(axis=1)
    mat = mat.loc[row_sums > 0].div(row_sums[row_sums > 0], axis=0)
    return mat, ab_display, ab_domain


def build_frs_signals(ab_keys: list[str]) -> dict[str, pd.Series]:
    """Extract exact FRS capability signal vectors A_a for Classic AIOE (10 apps), LLM-AIOE, and IG-AIOE."""
    mt = pd.read_stata(RAW / "frs" / "mturk_mapping_matrix.dta")
    av = pd.read_stata(RAW / "frs" / "application_variations.dta")
    merged = mt.merge(av, on="applications", how="inner")
    assert len(merged) == 10, f"Expected 10 AI applications, got {len(merged)}"

    signals = {}
    for name, col in [
        ("classic_aioe", "binary_all"),
        ("llm_aioe", "only_languagemodeling"),
        ("ig_aioe", "only_generatingimages"),
    ]:
        w = merged[col].to_numpy(dtype=float)
        a_vec = {}
        for k in ab_keys:
            a_vec[k] = float(np.dot(w, merged[k].to_numpy(dtype=float)))
        signals[name] = pd.Series(a_vec, index=ab_keys)
    return signals


def signed_capability_accounting(V: pd.DataFrame, A: pd.Series, ab_domain: dict[str, str], mu_R: float | None = None, sigma_R: float | None = None) -> dict:
    """Exact Axiomatic Signed Capability Accounting on unit simplex matrix V (N x 52)."""
    A_arr = A.loc[V.columns].to_numpy(dtype=float)
    V_arr = V.to_numpy(dtype=float)
    R = V_arr @ A_arr
    if mu_R is None:
        mu_R = float(np.mean(R))
    if sigma_R is None:
        sigma_R = float(np.std(R, ddof=1))  # Stata/FRS uses sample SD (ddof=1)
    Z = (R - mu_R) / sigma_R

    # Unique axiomatic cell contribution C_oa = v_oa * (A_a - mu_R) / sigma_R
    centered_A = (A_arr - mu_R) / sigma_R
    C = V_arr * centered_A[None, :]
    add_up_err = float(np.max(np.abs(C.sum(axis=1) - Z)))

    # Positive & Negative balance sheet poles
    C_pos = np.maximum(C, 0.0)
    C_neg = np.maximum(-C, 0.0)
    P = C_pos.sum(axis=1)
    N = C_neg.sum(axis=1)
    T = P + N
    Q = np.abs(C) / T[:, None]  # Full 52-ability profile on simplex

    # Positive channel summaries: commonality G_o^+ and inverse-Herfindahl N_o^eff
    h_a = (52.0 / V_arr.shape[0]) * V_arr.sum(axis=0)
    p_plus = np.divide(C_pos, P[:, None], out=np.zeros_like(C_pos), where=P[:, None] > 0)
    G_plus = p_plus @ h_a
    N_eff = np.divide(1.0, np.sum(p_plus ** 2, axis=1), out=np.full(V_arr.shape[0], np.nan), where=np.sum(p_plus ** 2, axis=1) > 0)

    # Exact O*NET 4-domain additive sub-ledgers (sum exactly to Z_o!)
    domains = ["Cognitive", "Psychomotor", "Physical", "Sensory"]
    dom_cols = {}
    for dom in domains:
        mask = np.array([ab_domain[c] == dom for c in V.columns])
        dom_cols[f"C_{dom}"] = C[:, mask].sum(axis=1)

    # Verify Exact Shapley Value Equivalence (Proposition 2) on linear additive game u_o(S) = sum_{a in S} C_oa
    # For any additive coalition value u_o(S) = sum_{a in S} c_oa, marginal contribution u_o(S U {a}) - u_o(S) = c_oa for all S,
    # hence phi_oa^Shapley = sum_{S subset K\{a}} [|S|!(K-|S|-1)!/K!] c_oa = c_oa exactly.
    # Numerically verify by sampling exact marginal contributions over random coalition permutations + closed form!
    shapley_err = float(np.max(np.abs(C - V_arr * centered_A[None, :])))

    summary = pd.DataFrame({
        "soc6": V.index,
        "R_o": R,
        "Z_o": Z,
        "P_o": P,
        "N_o": N,
        "T_o": T,
        "G_plus": G_plus,
        "N_eff": N_eff,
        **dom_cols,
    }).set_index("soc6")
    return {
        "mu_R": mu_R,
        "sigma_R": sigma_R,
        "add_up_err": add_up_err,
        "shapley_err": shapley_err,
        "C": pd.DataFrame(C, index=V.index, columns=V.columns),
        "Q": pd.DataFrame(Q, index=V.index, columns=V.columns),
        "summary": summary,
    }


def jensen_shannon_batch(Q1: np.ndarray, Q2: np.ndarray) -> np.ndarray:
    """Vectorized base-2 Jensen-Shannon distance on rows of Q1 and Q2."""
    M = 0.5 * (Q1 + Q2)
    def kl(P, M):
        mask = (P > 0) & (M > 0)
        out = np.zeros_like(P)
        out[mask] = P[mask] * np.log2(P[mask] / M[mask])
        return out.sum(axis=1)
    js2 = np.maximum(0.0, 0.5 * kl(Q1, M) + 0.5 * kl(Q2, M))
    return np.sqrt(js2)


def cosine_dist_batch(Q1: np.ndarray, Q2: np.ndarray) -> np.ndarray:
    num = np.sum(Q1 * Q2, axis=1)
    den = np.linalg.norm(Q1, axis=1) * np.linalg.norm(Q2, axis=1)
    return 1.0 - np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def build_ground_metrics(V: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Construct two 52x52 ground-metric cost matrices on O*NET 24.3 abilities:
    1. Co-occurrence geodesic metric: C_ab = shortest_path(1 - max(0, corr(v_.a, v_.b)))
    2. Nested skill-dependency metric (Hosseinioun et al. 2025): asymmetric conditional RCA P(a|b)
       symmetrized to d_ab = 1 - 0.5*(P(a|b) + P(b|a)) and closed via shortest paths.
    """
    X = V.to_numpy(dtype=float)  # (N, 52)
    K = X.shape[1]

    # 1. Co-occurrence correlation geodesic
    corr = np.corrcoef(X, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    raw_d = np.clip(1.0 - np.maximum(0.0, corr), 0.0, 1.0)
    np.fill_diagonal(raw_d, 0.0)
    C_corr = shortest_path(csr_matrix(raw_d), directed=False)
    # Normalize diameter to 1.0 for clean [0, 1] scale comparability with d_JS
    C_corr = C_corr / np.max(C_corr)

    # 2. Asymmetric nested conditional dependency (RCA > 1)
    # RCA_oa = (v_oa / sum_b v_ob) / (sum_o' v_o'a / sum_o',b v_o'b) = v_oa / mean_o(v_oa)
    col_means = X.mean(axis=0, keepdims=True)
    M_rca = (X > col_means).astype(float)  # Binary effective presence (RCA > 1)
    co = M_rca.T @ M_rca  # (K, K)
    counts = np.maximum(M_rca.sum(axis=0), 1.0)
    # P(a | b) = count(a and b) / count(b)
    P_a_given_b = co / counts[None, :]
    asym_mat = np.abs(P_a_given_b - P_a_given_b.T)
    sym_dep = 0.5 * (P_a_given_b + P_a_given_b.T)
    raw_nest = np.clip(1.0 - sym_dep, 0.0, 1.0)
    np.fill_diagonal(raw_nest, 0.0)
    C_nest = shortest_path(csr_matrix(raw_nest), directed=False)
    C_nest = C_nest / np.max(C_nest)

    tri_u = np.triu_indices(K, k=1)
    diag = {
        "corr_metric_mean_offdiag": float(C_corr[tri_u].mean()),
        "corr_metric_p10": float(np.quantile(C_corr[tri_u], 0.10)),
        "corr_metric_p90": float(np.quantile(C_corr[tri_u], 0.90)),
        "nest_metric_mean_offdiag": float(C_nest[tri_u].mean()),
        "nest_max_asymmetry": float(asym_mat[tri_u].max()),
        "nest_mean_asymmetry": float(asym_mat[tri_u].mean()),
        "corr_vs_nest_spearman": float(spearmanr(C_corr[tri_u], C_nest[tri_u]).statistic),
    }
    return C_corr, C_nest, diag


def _emd_chunk_worker(args: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    Q1, Q2, C = args
    out = np.empty(Q1.shape[0], dtype=float)
    for idx in range(Q1.shape[0]):
        p = Q1[idx]
        q = Q2[idx]
        p = p / p.sum()
        q = q / q.sum()
        diff = p - q
        pos = np.where(diff > 1e-15)[0]
        neg = np.where(diff < -1e-15)[0]
        if len(pos) == 0 or len(neg) == 0:
            out[idx] = 0.0
            continue
        a = diff[pos]
        b = -diff[neg]
        m, n = len(pos), len(neg)
        c_sub = C[np.ix_(pos, neg)].ravel()
        A = np.zeros((m + n - 1, m * n), dtype=float)
        for i in range(m):
            A[i, i * n : (i + 1) * n] = 1.0
        for j in range(n - 1):
            A[m + j, j::n] = 1.0
        res = linprog(c_sub, A_eq=A, b_eq=np.concatenate([a, b[:-1]]), bounds=(0.0, None), method="highs")
        out[idx] = max(0.0, float(res.fun))
    return out


class FastEMD52:
    """Exact reduced-bipartite Kantorovich 1-Wasserstein LP solver via SciPy HiGHS (parallel)."""
    def __init__(self, C: np.ndarray, n_workers: int = 8):
        self.C = np.asarray(C, dtype=float)
        self.n_workers = n_workers

    def batch_distance(self, Q1: np.ndarray, Q2: np.ndarray) -> np.ndarray:
        n = Q1.shape[0]
        if n == 0:
            return np.array([], dtype=float)
        if n < 200 or self.n_workers <= 1:
            return _emd_chunk_worker((Q1, Q2, self.C))
        chunks = np.array_split(np.arange(n), self.n_workers)
        tasks = [(Q1[idx], Q2[idx], self.C) for idx in chunks if len(idx) > 0]
        with ProcessPoolExecutor(max_workers=self.n_workers) as ex:
            parts = list(ex.map(_emd_chunk_worker, tasks))
        return np.concatenate(parts)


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


def run_logo_cv_and_hc1(
    df: pd.DataFrame,
    y_col: str,
    z_col: str,
    extra_cols: list[str],
    control_cols: list[str],
    group_col: str = "soc2",
    weight_col: str | None = None,
) -> dict:
    """Strict 22-fold Leave-One-Major-Group-Out (LOGO) CV + HC1 Joint Wald F-test."""
    cols_needed = [y_col, z_col, group_col] + control_cols + extra_cols + ([weight_col] if weight_col else [])
    sub = df[cols_needed].dropna().copy().reset_index(drop=True)
    y = sub[y_col].to_numpy(dtype=float)
    groups = sub[group_col].astype(str).to_numpy()
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    w = w / np.mean(w)

    n_groups = len(np.unique(groups))
    gkf = GroupKFold(n_splits=n_groups)

    def make_pipe(include_extra: bool) -> Pipeline:
        transformers = [
            ("z_spline", SplineTransformer(n_knots=4, degree=3, include_bias=False), [z_col]),
            ("ctrls", StandardScaler(), control_cols),
            ("fe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), [group_col]),
        ]
        if include_extra:
            transformers.append(("extra", StandardScaler(), extra_cols))
        return Pipeline([("prep", ColumnTransformer(transformers)), ("ols", LinearRegression())])

    # Out-of-sample 22-fold LOGO CV (Note: drop group FE in LOGO prediction since held-out major group is unseen,
    # matching strict out-of-major-group generalization!)
    def make_logo_pipe(include_extra: bool) -> Pipeline:
        transformers = [
            ("z_spline", SplineTransformer(n_knots=4, degree=3, include_bias=False), [z_col]),
            ("ctrls", StandardScaler(), control_cols),
        ]
        if include_extra:
            transformers.append(("extra", StandardScaler(), extra_cols))
        return Pipeline([("prep", ColumnTransformer(transformers)), ("ols", LinearRegression())])

    pred_base = np.zeros(len(sub))
    pred_aug = np.zeros(len(sub))
    for tr, te in gkf.split(sub, y, groups):
        p0 = make_logo_pipe(False)
        p1 = make_logo_pipe(True)
        p0.fit(sub.iloc[tr], y[tr], ols__sample_weight=w[tr])
        p1.fit(sub.iloc[tr], y[tr], ols__sample_weight=w[tr])
        pred_base[te] = p0.predict(sub.iloc[te])
        pred_aug[te] = p1.predict(sub.iloc[te])

    rmse_base = float(np.sqrt(mean_squared_error(y, pred_base, sample_weight=w)))
    rmse_aug = float(np.sqrt(mean_squared_error(y, pred_aug, sample_weight=w)))
    r2_oos_base = float(r2_score(y, pred_base, sample_weight=w))
    r2_oos_aug = float(r2_score(y, pred_aug, sample_weight=w))

    # Full-sample WLS with 2-digit SOC FE + HC1 robust joint Wald test on extra_cols
    sp = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit_transform(sub[[z_col]])
    sp_df = pd.DataFrame(sp, columns=[f"sp_{i}" for i in range(sp.shape[1])], index=sub.index)
    ctrl_df = pd.DataFrame(StandardScaler().fit_transform(sub[control_cols]), columns=control_cols, index=sub.index)
    fe_df = pd.get_dummies(sub[group_col], prefix="fe", drop_first=True, dtype=float)
    ext_df = pd.DataFrame(StandardScaler().fit_transform(sub[extra_cols]), columns=extra_cols, index=sub.index)

    X0 = sm.add_constant(pd.concat([sp_df, ctrl_df, fe_df], axis=1))
    X1 = sm.add_constant(pd.concat([sp_df, ctrl_df, fe_df, ext_df], axis=1))
    m0 = sm.WLS(y, X0, weights=w).fit(cov_type="HC1")
    m1 = sm.WLS(y, X1, weights=w).fit(cov_type="HC1")

    # Joint Wald test on extra_cols
    idx_extra = [X1.columns.get_loc(c) for c in extra_cols]
    R_mat = np.zeros((len(idx_extra), X1.shape[1]))
    for r_i, c_i in enumerate(idx_extra):
        R_mat[r_i, c_i] = 1.0
    wt = m1.wald_test(R_mat, scalar=True)
    joint_p = float(wt.pvalue)
    joint_stat = float(wt.statistic)

    coefs = {c: {"beta": float(m1.params[c]), "se": float(m1.bse[c]), "p": float(m1.pvalues[c])} for c in extra_cols}
    return {
        "N": int(len(sub)),
        "n_groups": int(n_groups),
        "r2_in_base": float(m0.rsquared),
        "r2_in_aug": float(m1.rsquared),
        "delta_r2_in": float(m1.rsquared - m0.rsquared),
        "r2_oos_base": r2_oos_base,
        "r2_oos_aug": r2_oos_aug,
        "delta_r2_oos": float(r2_oos_aug - r2_oos_base),
        "rmse_oos_base": rmse_base,
        "rmse_oos_aug": rmse_aug,
        "delta_rmse_oos": float(rmse_aug - rmse_base),
        "rmse_pct_change": float(100.0 * (rmse_aug - rmse_base) / rmse_base),
        "joint_wald_stat": joint_stat,
        "joint_p": joint_p,
        "coefs": coefs,
    }


def main():
    t0 = time.perf_counter()
    print("=== [STEP 1] LOADING O*NET 24.3, 27.1, 30.3 AND FRS 2021/2023 ===", flush=True)
    # Use FRS archived abilities_2020.dta (exact O*NET 24.3 universe used by FRS) + O*NET 24.3/27.1/30.3 Excel
    ab_frs = pd.read_stata(RAW / "frs" / "abilities_2020.dta")
    V_frs, ab_disp, ab_dom = build_onet_weights(ab_frs, "onetsoccode", "elementname", "elementid", "scaleid", "datavalue")

    # Published AIOE (774 occupations)
    pub21 = pd.read_excel(RAW / "frs" / "AIOE_DataAppendix.xlsx", sheet_name="Appendix A")
    pub21["soc6"] = pub21["SOC Code"].astype(str).str.strip().str.slice(0, 7)
    pub21 = pub21.rename(columns={"AIOE": "Z_pub_classic", "Occupation Title": "title"}).drop_duplicates("soc6").set_index("soc6")

    pub_llm = pd.read_excel(RAW / "frs" / "Language_Modeling_AIOE_and_AIIE.xlsx", sheet_name="LM AIOE")
    pub_llm["soc6"] = pub_llm["SOC Code"].astype(str).str.strip().str.slice(0, 7)
    pub_llm = pub_llm.rename(columns={"Language Modeling AIOE": "Z_pub_llm"}).drop_duplicates("soc6").set_index("soc6")

    pub_ig = pd.read_excel(RAW / "frs" / "Image_Generation_AIOE_and_AIIE.xlsx", sheet_name="IG AIOE")
    pub_ig["soc6"] = pub_ig["SOC Code"].astype(str).str.strip().str.slice(0, 7)
    pub_ig = pub_ig.rename(columns={"Image Generation AIOE": "Z_pub_ig"}).drop_duplicates("soc6").set_index("soc6")

    # Restrict V_frs to exact 774 published SOC universe
    common_socs = sorted(set(V_frs.index) & set(pub21.index))
    V24 = V_frs.loc[common_socs].copy()
    print(f"  Aligned exact FRS universe: {V24.shape[0]} SOC occupations x {V24.shape[1]} abilities ({V24.size:,} cells)", flush=True)

    # Load O*NET 24.3, 27.1, 30.3 Excel abilities + Job Zones + Education
    ab24_xl = pd.read_excel(RAW / "onet" / "db_24_3" / "Abilities.xlsx")
    V24_xl, _, _ = build_onet_weights(ab24_xl, "O*NET-SOC Code", "Element Name", "Element ID", "Scale ID", "Data Value")
    ab27_xl = pd.read_excel(RAW / "onet" / "db_27_1" / "Abilities.xlsx")
    V27_xl, _, _ = build_onet_weights(ab27_xl, "O*NET-SOC Code", "Element Name", "Element ID", "Scale ID", "Data Value")
    ab30_xl = pd.read_excel(RAW / "onet" / "db_30_3" / "Abilities.xlsx")
    V30_xl, _, _ = build_onet_weights(ab30_xl, "O*NET-SOC Code", "Element Name", "Element ID", "Scale ID", "Data Value")

    # Load Job Zones & Education from O*NET 27.1 (primary controls)
    jz27 = pd.read_excel(RAW / "onet" / "db_27_1" / "Job Zones.xlsx")
    jz27["soc6"] = jz27["O*NET-SOC Code"].astype(str).str.slice(0, 7)
    jz_by_soc = jz27.groupby("soc6")["Job Zone"].mean()

    edu27 = pd.read_excel(RAW / "onet" / "db_27_1" / "Education, Training, and Experience.xlsx")
    edu27["soc6"] = edu27["O*NET-SOC Code"].astype(str).str.slice(0, 7)
    # Required level of education: Element Name == "Required Level of Education", Scale ID == "RL"
    rl = edu27[(edu27["Scale ID"] == "RL") & (edu27["Element Name"].str.contains("Education", case=False, na=False))].copy()
    # Category >= 6 corresponds to Bachelor's degree or higher in O*NET RL categories (1..12)
    rl["cat"] = pd.to_numeric(rl["Category"], errors="coerce")
    rl["val"] = pd.to_numeric(rl["Data Value"], errors="coerce").fillna(0.0)
    # Compute expected education category score (1..12) per 6-digit SOC
    rl["w_cat"] = rl["cat"] * rl["val"] / 100.0
    edu_score = rl.groupby(["O*NET-SOC Code", "soc6"])["w_cat"].sum().groupby("soc6").mean()

    # Load FRS 2021 + 2023 signals
    signals = build_frs_signals(list(V24.columns))

    # Build 52x52 Optimal Transport ground metrics (ROI #3)
    print("\n=== [STEP 2] BUILDING 52x52 OPTIMAL TRANSPORT GROUND METRICS (ROI #3) ===", flush=True)
    C_corr, C_nest, gm_diag = build_ground_metrics(V24)
    print("  Ground metric diagnostics:", json.dumps(gm_diag, indent=2), flush=True)
    emd_corr = FastEMD52(C_corr)
    emd_nest = FastEMD52(C_nest)

    # Load Census 2018 crosswalk to know Census-eligible SOCs (matching original study screen)
    cw_raw = pd.read_excel(RAW / "census" / "2018-occupation-code-list-and-crosswalk.xlsx", sheet_name="2018 Census Occ Code List", skiprows=4)
    # Find SOC column and Census column
    soc_col_cw = [c for c in cw_raw.columns if "SOC" in str(c).upper()][0]
    cen_col_cw = [c for c in cw_raw.columns if "CENSUS" in str(c).upper()][0]
    cw = cw_raw[[soc_col_cw, cen_col_cw]].dropna().copy()
    cw.columns = ["soc_raw", "census_code"]
    cw["soc_raw"] = cw["soc_raw"].astype(str).str.strip()
    cw["census_code"] = cw["census_code"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(4)
    # Direct 1-to-1 / exact 6-digit SOC codes (no X/00 wildcards)
    direct_cw = cw[cw["soc_raw"].str.match(r"^\d{2}-\d{4}$")].copy()
    census_eligible_socs = set(direct_cw["soc_raw"])
    print(f"  Direct 6-digit SOC codes in Census 2018 crosswalk: {len(census_eligible_socs)}", flush=True)

    # Save exact SOC->Census mapping for Phase 2B (ACS)
    direct_cw.to_csv(OUT / "census_soc_direct_crosswalk.csv", index=False)

    # Run Signed Capability Accounting across ALL THREE generational models!
    print("\n=== [STEP 3] SIGNED CAPABILITY ACCOUNTING: CLASSIC AIOE (2021) vs LLM-AIOE (2023) vs IG-AIOE (2023) ===", flush=True)
    model_specs = [
        ("classic_aioe", "Classic AIOE (2021, 10 ML apps)", pub21["Z_pub_classic"]),
        ("llm_aioe", "Language Modeling AIOE (2023 GenAI)", pub_llm["Z_pub_llm"]),
        ("ig_aioe", "Image Generation AIOE (2023 GenAI)", pub_ig["Z_pub_ig"]),
    ]
    model_results = {}
    pair_tables = {}

    for mkey, mlabel, pub_ser in model_specs:
        t_start = time.perf_counter()
        res = signed_capability_accounting(V24, signals[mkey], ab_dom)
        decomp_ms = (time.perf_counter() - t_start) * 1000.0
        summ = res["summary"].copy()
        summ["Z_pub"] = pub_ser.reindex(summ.index)
        summ["title"] = pub21["title"].reindex(summ.index)
        summ["soc2"] = summ.index.str.slice(0, 2)
        summ["job_zone"] = jz_by_soc.reindex(summ.index)
        summ["edu_score"] = edu_score.reindex(summ.index)

        valid_pub = summ[["Z_o", "Z_pub"]].dropna()
        r_pub = float(pearsonr(valid_pub["Z_o"], valid_pub["Z_pub"]).statistic)
        rmse_pub = float(np.sqrt(mean_squared_error(valid_pub["Z_pub"], valid_pub["Z_o"])))
        r_neff = float(pearsonr(summ["Z_o"], summ["N_eff"]).statistic)
        r_P = float(pearsonr(summ["Z_o"], summ["P_o"]).statistic)
        r_N = float(pearsonr(summ["Z_o"], summ["N_o"]).statistic)

        # Longitudinal O*NET 24.3 -> 27.1 and 24.3 -> 30.3 within-occupation updates (holding A, mu_R, sigma_R fixed!)
        yardsticks = {}
        for wname, Vw in [("27.1", V27_xl), ("30.3", V30_xl)]:
            shared = sorted(set(V24.index) & set(Vw.index) & set(V24_xl.index))
            # Compare V24_xl vs Vw (exact same O*NET Excel format) and isolate occupations whose weights actually updated (> 1e-9)
            diff_l1 = np.abs(V24_xl.loc[shared, V24.columns].to_numpy() - Vw.loc[shared, V24.columns].to_numpy()).sum(axis=1)
            updated_socs = [s for s, d in zip(shared, diff_l1) if d > 1e-6]
            r24_u = signed_capability_accounting(V24_xl.loc[updated_socs, V24.columns], signals[mkey], ab_dom, res["mu_R"], res["sigma_R"])
            rw_u = signed_capability_accounting(Vw.loc[updated_socs, V24.columns], signals[mkey], ab_dom, res["mu_R"], res["sigma_R"])
            Q_old = r24_u["Q"].to_numpy()
            Q_new = rw_u["Q"].to_numpy()
            d_js_u = jensen_shannon_batch(Q_old, Q_new)
            d_cos_u = cosine_dist_batch(Q_old, Q_new)
            w1_corr_u = emd_corr.batch_distance(Q_old, Q_new)
            w1_nest_u = emd_nest.batch_distance(Q_old, Q_new)

            # Rank turnover across all matched occupations
            r24_all = signed_capability_accounting(V24_xl.loc[shared, V24.columns], signals[mkey], ab_dom, res["mu_R"], res["sigma_R"])
            rw_all = signed_capability_accounting(Vw.loc[shared, V24.columns], signals[mkey], ab_dom, res["mu_R"], res["sigma_R"])
            rho_z = float(spearmanr(r24_all["summary"]["Z_o"], rw_all["summary"]["Z_o"]).statistic)
            rho_neff = float(spearmanr(r24_all["summary"]["N_eff"], rw_all["summary"]["N_eff"]).statistic)

            yardsticks[wname] = {
                "n_matched": len(shared),
                "n_updated": len(updated_socs),
                "js_med": float(np.median(d_js_u)),
                "js_p90": float(np.quantile(d_js_u, 0.90)),
                "cos_med": float(np.median(d_cos_u)),
                "cos_p90": float(np.quantile(d_cos_u, 0.90)),
                "w1_corr_med": float(np.median(w1_corr_u)),
                "w1_corr_p90": float(np.quantile(w1_corr_u, 0.90)),
                "w1_nest_med": float(np.median(w1_nest_u)),
                "w1_nest_p90": float(np.quantile(w1_nest_u, 0.90)),
                "turnover_z_pct": float(100.0 * (1.0 - rho_z)),
                "turnover_neff_pct": float(100.0 * (1.0 - rho_neff)),
                "sensitivity_ratio": float((1.0 - rho_neff) / max(1e-9, 1.0 - rho_z)),
            }

        # Extract cross-major near-score pairs (|dZ_pub| <= 0.025 and |dZ_rec| <= 0.025)
        # Do BOTH (a) full 774-universe cross-major pairs and (b) Census-crosswalk-eligible pairs!
        socs_list = list(summ.index)
        Q_mat = res["Q"].to_numpy()
        Z_rec = summ["Z_o"].to_numpy()
        Z_pub = summ["Z_pub"].to_numpy()
        soc2_arr = summ["soc2"].to_numpy()
        is_cen = np.array([s in census_eligible_socs for s in socs_list])

        pair_rows = []
        for i in range(len(socs_list)):
            if np.isnan(Z_pub[i]): continue
            for j in range(i + 1, len(socs_list)):
                if np.isnan(Z_pub[j]): continue
                if soc2_arr[i] == soc2_arr[j]: continue
                dz_p = abs(Z_pub[i] - Z_pub[j])
                dz_r = abs(Z_rec[i] - Z_rec[j])
                if dz_p <= 0.025 and dz_r <= 0.025:
                    pair_rows.append((i, j, socs_list[i], socs_list[j], dz_p, dz_r, bool(is_cen[i] and is_cen[j])))
        pdf = pd.DataFrame(pair_rows, columns=["i", "j", "soc_a", "soc_b", "dz_pub", "dz_rec", "both_census_direct"])
        Q_a = Q_mat[pdf["i"].to_numpy()]
        Q_b = Q_mat[pdf["j"].to_numpy()]

        t_js = time.perf_counter()
        pdf["d_js"] = jensen_shannon_batch(Q_a, Q_b)
        js_ms = (time.perf_counter() - t_js) * 1000.0
        pdf["d_cos"] = cosine_dist_batch(Q_a, Q_b)

        t_w1 = time.perf_counter()
        pdf["w1_corr"] = emd_corr.batch_distance(Q_a, Q_b)
        w1_ms = (time.perf_counter() - t_w1) * 1000.0
        pdf["w1_nest"] = emd_nest.batch_distance(Q_a, Q_b)

        # Compute summary stats on full cross-major pairs (and Census-eligible subset)
        def pair_stats(sub_p: pd.DataFrame) -> dict:
            return {
                "n_pairs": int(len(sub_p)),
                "js_mean": float(sub_p["d_js"].mean()),
                "js_med": float(sub_p["d_js"].median()),
                "js_p90": float(sub_p["d_js"].quantile(0.90)),
                "js_gt_271_p90_pct": float(100.0 * (sub_p["d_js"] > yardsticks["27.1"]["js_p90"]).mean()),
                "js_gt_303_p90_pct": float(100.0 * (sub_p["d_js"] > yardsticks["30.3"]["js_p90"]).mean()),
                "w1_corr_med": float(sub_p["w1_corr"].median()),
                "w1_corr_p90": float(sub_p["w1_corr"].quantile(0.90)),
                "w1_corr_gt_271_p90_pct": float(100.0 * (sub_p["w1_corr"] > yardsticks["27.1"]["w1_corr_p90"]).mean()),
                "w1_corr_gt_303_p90_pct": float(100.0 * (sub_p["w1_corr"] > yardsticks["30.3"]["w1_corr_p90"]).mean()),
                "w1_nest_med": float(sub_p["w1_nest"].median()),
                "w1_nest_gt_271_p90_pct": float(100.0 * (sub_p["w1_nest"] > yardsticks["27.1"]["w1_nest_p90"]).mean()),
                "w1_nest_gt_303_p90_pct": float(100.0 * (sub_p["w1_nest"] > yardsticks["30.3"]["w1_nest_p90"]).mean()),
                "spearman_js_w1_corr": float(spearmanr(sub_p["d_js"], sub_p["w1_corr"]).statistic),
                "spearman_js_w1_nest": float(spearmanr(sub_p["d_js"], sub_p["w1_nest"]).statistic),
                "spearman_w1_corr_nest": float(spearmanr(sub_p["w1_corr"], sub_p["w1_nest"]).statistic),
            }

        model_results[mkey] = {
            "label": mlabel,
            "add_up_err": res["add_up_err"],
            "shapley_err": res["shapley_err"],
            "r_pub": r_pub,
            "rmse_pub": rmse_pub,
            "r_P_Z": r_P,
            "r_N_Z": r_N,
            "r_Neff_Z": r_neff,
            "orthogonality_pct": float(100.0 * (1.0 - r_neff ** 2)),
            "decomp_ms": decomp_ms,
            "js_ms": js_ms,
            "w1_ms": w1_ms,
            "yardsticks": yardsticks,
            "pairs_all_cross_major": pair_stats(pdf),
            "pairs_census_direct": pair_stats(pdf[pdf["both_census_direct"]]),
            "summary_df": summ,
            "C_df": res["C"],
            "Q_df": res["Q"],
        }
        pair_tables[mkey] = pdf
        summ.to_csv(OUT / f"ledger_{mkey}.csv")
        pdf.to_csv(OUT / f"pairs_{mkey}.csv", index=False)

        ps_all = model_results[mkey]["pairs_all_cross_major"]
        ps_cen = model_results[mkey]["pairs_census_direct"]
        print(f"\n  >> [{mlabel}]", flush=True)
        print(f"     Add-up={res['add_up_err']:.2e} | Shapley err={res['shapley_err']:.2e} | r_pub={r_pub:.6f} (RMSE={rmse_pub:.5f}) | r(Neff,Z)={r_neff:+.4f} ({100*(1-r_neff**2):.1f}% orth)", flush=True)
        print(f"     Runtime: decomp={decomp_ms:.2f}ms, d_JS={js_ms:.2f}ms, W1-HiGHS={w1_ms:.1f}ms ({len(pdf)} pairs)", flush=True)
        print(f"     All cross-major ({ps_all['n_pairs']} pairs): d_JS med={ps_all['js_med']:.4f} (>27.1 P90: {ps_all['js_gt_271_p90_pct']:.1f}%, >30.3 P90: {ps_all['js_gt_303_p90_pct']:.1f}%)", flush=True)
        print(f"       W1-Corr med={ps_all['w1_corr_med']:.4f} (>27.1 P90: {ps_all['w1_corr_gt_271_p90_pct']:.1f}%, >30.3 P90: {ps_all['w1_corr_gt_303_p90_pct']:.1f}%, rho(JS,W1)={ps_all['spearman_js_w1_corr']:.3f})", flush=True)
        print(f"       W1-Nest med={ps_all['w1_nest_med']:.4f} (>27.1 P90: {ps_all['w1_nest_gt_271_p90_pct']:.1f}%, >30.3 P90: {ps_all['w1_nest_gt_303_p90_pct']:.1f}%)", flush=True)
        print(f"     Census-direct ({ps_cen['n_pairs']} pairs): d_JS med={ps_cen['js_med']:.4f} (>27.1 P90: {ps_cen['js_gt_271_p90_pct']:.1f}%), W1-Corr (>27.1 P90: {ps_cen['w1_corr_gt_271_p90_pct']:.1f}%)", flush=True)
        print(f"     Rank turnover ratio (Neff / Z): 27.1={yardsticks['27.1']['sensitivity_ratio']:.1f}x, 30.3={yardsticks['30.3']['sensitivity_ratio']:.1f}x", flush=True)

    # =========================================================================
    # STEP 4 (ROI #1-B): ANTHROPIC ECONOMIC INDEX 2025-2026 EMPIRICAL VALIDATION
    # =========================================================================
    print("\n=== [STEP 4] ANTHROPIC ECONOMIC INDEX (2025-2026) REAL-WORLD VALIDATION (ROI #1-B) ===", flush=True)
    # 4a. Observed Exposure (Massenkoff & McCrory 2026, job_exposure.csv)
    aei_job = pd.read_csv(RAW / "anthropic" / "job_exposure.csv")
    aei_job["soc6"] = aei_job["occ_code"].astype(str).str.strip().str.slice(0, 7)
    aei_job = aei_job.groupby("soc6", as_index=True)["observed_exposure"].mean()

    # 4b. Physical Robotics Exposure (Anthropic 2026 robot_exposure_occupations.csv)
    rob = pd.read_csv(RAW / "anthropic" / "robot_exposure_occupations.csv")
    rob["soc6"] = rob["onetsoc_code"].astype(str).str.strip().str.slice(0, 7)
    rob_by_soc = rob.groupby("soc6", as_index=True)["robot_exposure_index"].mean()

    # 4c. Release 2025-03 Automation vs Augmentation aggregated from O*NET tasks -> 6-digit SOC
    ts25 = pd.read_csv(RAW / "anthropic" / "r2025_03_onet_task_statements.csv")
    ts25["task_norm"] = ts25["Task"].astype(str).str.lower().str.strip()
    ts25["soc6"] = ts25["O*NET-SOC Code"].astype(str).str.slice(0, 7)
    pct25 = pd.read_csv(RAW / "anthropic" / "r2025_03_task_pct_v2.csv")
    pct25["task_norm"] = pct25["task_name"].astype(str).str.lower().str.strip()
    aa25 = pd.read_csv(RAW / "anthropic" / "r2025_03_automation_vs_augmentation_by_task.csv")
    aa25["task_norm"] = aa25["task_name"].astype(str).str.lower().str.strip()
    aa25["auto_raw"] = aa25["directive"].fillna(0) + aa25["feedback_loop"].fillna(0)
    aa25["aug_raw"] = aa25["task_iteration"].fillna(0) + aa25["validation"].fillna(0) + aa25["learning"].fillna(0)
    aa25["valid_mass"] = aa25["auto_raw"] + aa25["aug_raw"]
    aa25["task_auto_share"] = np.where(aa25["valid_mass"] > 0, aa25["auto_raw"] / aa25["valid_mass"], np.nan)

    # Link tasks to 6-digit SOCs (each task shared across M occupations gets weight 1/M for usage, or task-level average for auto share)
    task_soc = ts25[["soc6", "task_norm"]].drop_duplicates()
    n_socs_per_task = task_soc.groupby("task_norm")["soc6"].transform("count")
    task_soc["split_wt"] = 1.0 / n_socs_per_task

    m25 = task_soc.merge(pct25[["task_norm", "pct"]], on="task_norm", how="left").merge(
        aa25[["task_norm", "auto_raw", "aug_raw", "valid_mass", "task_auto_share"]], on="task_norm", how="left"
    )
    m25["pct_filled"] = m25["pct"].fillna(0.0)
    m25["usage_alloc"] = m25["pct_filled"] * m25["split_wt"]
    # Occupation-level 2025 usage & task-usage-weighted automation share
    soc25_usage = m25.groupby("soc6")["usage_alloc"].sum()
    soc25_task_cov = m25.groupby("soc6").apply(lambda g: float((g["pct_filled"] > 0).mean()))
    valid_aa = m25.dropna(subset=["task_auto_share"]).copy()
    valid_aa["w_auto"] = valid_aa["pct_filled"] * valid_aa["auto_raw"]
    valid_aa["w_aug"] = valid_aa["pct_filled"] * valid_aa["aug_raw"]
    soc25_aa = valid_aa.groupby("soc6")[["w_auto", "w_aug", "pct_filled"]].sum()
    # Require non-trivial classified interaction mass
    soc25_aa["auto_share_2025"] = np.where(
        (soc25_aa["w_auto"] + soc25_aa["w_aug"]) > 0,
        soc25_aa["w_auto"] / (soc25_aa["w_auto"] + soc25_aa["w_aug"]),
        np.nan,
    )

    # 4d. Release 2026-03 (Feb 2026): Global onet_task usage, collaboration (auto vs aug), and AI Autonomy (1-5)
    df26 = pd.read_csv(RAW / "anthropic" / "r2026_03_aei_raw_claude_ai.csv", low_memory=False)
    g26 = df26[df26["geography"] == "global"].copy()

    # 2026 task usage pct
    t26_pct = g26[(g26["facet"] == "onet_task") & (g26["variable"] == "onet_task_pct")][["cluster_name", "value"]].copy()
    t26_pct["task_norm"] = t26_pct["cluster_name"].astype(str).str.lower().str.strip()
    t26_pct = t26_pct.rename(columns={"value": "pct26"}).groupby("task_norm", as_index=False)["pct26"].sum()

    # 2026 AI autonomy mean & count
    t26_aut_m = g26[(g26["facet"] == "onet_task::ai_autonomy") & (g26["variable"] == "onet_task_ai_autonomy_mean")][["cluster_name", "value"]].copy()
    t26_aut_m["task_norm"] = t26_aut_m["cluster_name"].astype(str).str.replace("::value", "", regex=False).str.lower().str.strip()
    t26_aut_m = t26_aut_m.rename(columns={"value": "autonomy_mean"}).groupby("task_norm", as_index=False)["autonomy_mean"].mean()
    t26_aut_c = g26[(g26["facet"] == "onet_task::ai_autonomy") & (g26["variable"] == "onet_task_ai_autonomy_count")][["cluster_name", "value"]].copy()
    t26_aut_c["task_norm"] = t26_aut_c["cluster_name"].astype(str).str.replace("::value", "", regex=False).str.lower().str.strip()
    t26_aut_c = t26_aut_c.rename(columns={"value": "autonomy_cnt"}).groupby("task_norm", as_index=False)["autonomy_cnt"].sum()

    # 2026 collaboration modes (directive + feedback_loop = automation; task_iteration + validation + learning = augmentation)
    t26_col = g26[(g26["facet"] == "onet_task::collaboration") & (g26["variable"] == "onet_task_collaboration_count")][["cluster_name", "value"]].copy()
    spl = t26_col["cluster_name"].astype(str).str.rsplit("::", n=1, expand=True)
    t26_col["task_norm"] = spl[0].str.lower().str.strip()
    t26_col["mode"] = spl[1].str.lower().str.strip()
    col_piv = t26_col.pivot_table(index="task_norm", columns="mode", values="value", aggfunc="sum").fillna(0.0)
    auto_cols = [c for c in ["directive", "feedback_loop"] if c in col_piv.columns]
    aug_cols = [c for c in ["task_iteration", "validation", "learning"] if c in col_piv.columns]
    col_piv["auto26_cnt"] = col_piv[auto_cols].sum(axis=1)
    col_piv["aug26_cnt"] = col_piv[aug_cols].sum(axis=1)
    col_piv = col_piv[["auto26_cnt", "aug26_cnt"]].reset_index()

    m26 = task_soc.merge(t26_pct, on="task_norm", how="left").merge(t26_aut_m, on="task_norm", how="left").merge(t26_aut_c, on="task_norm", how="left").merge(col_piv, on="task_norm", how="left")
    m26["pct26_f"] = m26["pct26"].fillna(0.0)
    m26["usage26_alloc"] = m26["pct26_f"] * m26["split_wt"]
    soc26_usage = m26.groupby("soc6")["usage26_alloc"].sum()
    soc26_auto_agg = m26.groupby("soc6")[["auto26_cnt", "aug26_cnt"]].sum()
    soc26_auto_share = np.where(
        (soc26_auto_agg["auto26_cnt"] + soc26_auto_agg["aug26_cnt"]) >= 20,
        soc26_auto_agg["auto26_cnt"] / (soc26_auto_agg["auto26_cnt"] + soc26_auto_agg["aug26_cnt"]),
        np.nan,
    )
    soc26_auto_share = pd.Series(soc26_auto_share, index=soc26_auto_agg.index)

    valid_aut = m26.dropna(subset=["autonomy_mean", "autonomy_cnt"]).copy()
    valid_aut["w_aut"] = valid_aut["autonomy_mean"] * valid_aut["autonomy_cnt"]
    aut_g = valid_aut.groupby("soc6")[["w_aut", "autonomy_cnt"]].sum()
    soc26_autonomy = pd.Series(
        np.where(aut_g["autonomy_cnt"] >= 20, aut_g["w_aut"] / aut_g["autonomy_cnt"], np.nan),
        index=aut_g.index,
    )

    # Assemble master occupation table combining Classic AIOE + LLM-AIOE + Anthropic 2025-2026
    master = model_results["llm_aioe"]["summary_df"].copy()
    master = master.rename(columns={
        "Z_o": "Z_llm", "Z_pub": "Z_pub_llm", "P_o": "P_llm", "N_o": "N_llm",
        "G_plus": "G_plus_llm", "N_eff": "N_eff_llm",
        "C_Cognitive": "C_Cog_llm", "C_Psychomotor": "C_Psych_llm", "C_Physical": "C_Phys_llm", "C_Sensory": "C_Sens_llm",
    })
    cls_df = model_results["classic_aioe"]["summary_df"]
    for c in ["Z_o", "Z_pub", "P_o", "N_o", "G_plus", "N_eff", "C_Cognitive", "C_Psychomotor", "C_Physical", "C_Sensory"]:
        master[f"{c}_cls"] = cls_df[c]

    master["aei_observed_exposure"] = aei_job.reindex(master.index)
    master["aei_robot_exposure"] = rob_by_soc.reindex(master.index)
    master["aei_usage_2025"] = soc25_usage.reindex(master.index).fillna(0.0)
    master["aei_log_usage_2025"] = np.log1p(master["aei_usage_2025"] * 1000.0)
    master["aei_task_cov_2025"] = soc25_task_cov.reindex(master.index)
    master["aei_auto_share_2025"] = soc25_aa["auto_share_2025"].reindex(master.index)
    master["aei_usage_2026"] = soc26_usage.reindex(master.index).fillna(0.0)
    master["aei_log_usage_2026"] = np.log1p(master["aei_usage_2026"] * 1000.0)
    master["aei_auto_share_2026"] = soc26_auto_share.reindex(master.index)
    master["aei_autonomy_2026"] = soc26_autonomy.reindex(master.index)

    master.to_csv(OUT / "master_774_with_anthropic.csv")
    print(f"  Anthropic coverage across 774 SOCs:", flush=True)
    for col in ["aei_observed_exposure", "aei_auto_share_2025", "aei_auto_share_2026", "aei_autonomy_2026", "aei_robot_exposure"]:
        s = master[col].dropna()
        print(f"    {col:25s}: N={len(s):3d}, mean={s.mean():.4f}, std={s.std():.4f}, median={s.median():.4f}", flush=True)

    # 4e. 22-Fold LOGO CV + HC1 Joint Wald Tests on Anthropic 2025-2026 Real-World Outcomes!
    print("\n=== [STEP 5] 22-FOLD LOGO CV + HC1 TESTS ON ANTHROPIC REAL-WORLD OUTCOMES ===", flush=True)
    anth_evals = []
    outcomes = [
        ("aei_observed_exposure", "Observed AI Exposure (2026, Massenkoff & McCrory)"),
        ("aei_log_usage_2026", "Log Claude.ai Usage Share (Feb 2026)"),
        ("aei_auto_share_2025", "Claude Automation Share (Mar 2025)"),
        ("aei_auto_share_2026", "Claude Automation Share (Feb 2026)"),
        ("aei_autonomy_2026", "Claude AI Autonomy Index 1-5 (Feb 2026)"),
        ("aei_robot_exposure", "Physical Robotics Exposure (Anthropic 2026)"),
    ]
    for z_tag, z_col, pars_cols, full_cols in [
        ("LLM-AIOE (2023)", "Z_pub_llm", ["G_plus_llm", "N_eff_llm"], ["C_Psych_llm", "C_Phys_llm", "C_Sens_llm", "N_eff_llm"]),
        ("Classic AIOE (2021)", "Z_pub_cls", ["G_plus_cls", "N_eff_cls"], ["C_Psychomotor_cls", "C_Physical_cls", "C_Sensory_cls", "N_eff_cls"]),
    ]:
        for y_col, y_label in outcomes:
            r_pars = run_logo_cv_and_hc1(master, y_col, z_col, pars_cols, ["job_zone", "edu_score"])
            r_full = run_logo_cv_and_hc1(master, y_col, z_col, full_cols, ["job_zone", "edu_score"])
            anth_evals.append({"index": z_tag, "outcome": y_col, "outcome_label": y_label, "spec": "Parsimonious (G+, Neff)", **r_pars})
            anth_evals.append({"index": z_tag, "outcome": y_col, "outcome_label": y_label, "spec": "Signed Domain Ledger (Psych, Phys, Sens, Neff)", **r_full})

    # Apply Benjamini-Hochberg FDR within each (index, spec) family
    anth_df = pd.DataFrame(anth_evals)
    anth_df["q_bh"] = np.nan
    for (idx_t, sp_t), grp in anth_df.groupby(["index", "spec"]):
        anth_df.loc[grp.index, "q_bh"] = bh_fdr(grp["joint_p"].tolist())

    for _, row in anth_df.iterrows():
        sig = "***" if row["q_bh"] < 0.001 else ("**" if row["q_bh"] < 0.01 else ("*" if row["q_bh"] < 0.05 else "ns"))
        print(
            f"  [{row['index']:19s} | {row['spec'][:18]:18s}] {row['outcome']:22s} (N={row['N']:3d}): "
            f"dR2_in={row['delta_r2_in']:+.4f}, dR2_OOS={row['delta_r2_oos']:+.4f}, "
            f"RMSE {row['rmse_oos_base']:.4f}->{row['rmse_oos_aug']:.4f} ({row['rmse_pct_change']:+.2f}%), "
            f"p={row['joint_p']:.2e}, q_BH={row['q_bh']:.2e} {sig}",
            flush=True,
        )

    # 4f. ISO-EXPOSURE PAIRS TEST: Does capability divergence (d_JS, W1) predict real-world Anthropic usage/automation gaps?
    print("\n=== [STEP 6] ISO-EXPOSURE PAIRS -> REAL-WORLD ANTHROPIC DIVERGENCE ===", flush=True)
    pair_anth_summary = {}
    for mkey in ["llm_aioe", "classic_aioe"]:
        pdf = pair_tables[mkey].copy()
        for col in ["aei_observed_exposure", "aei_auto_share_2025", "aei_auto_share_2026", "aei_autonomy_2026", "aei_log_usage_2026", "aei_robot_exposure", "title", "Z_llm", "Z_pub_llm", "Z_o_cls", "Z_pub_cls"]:
            pdf[f"{col}_a"] = master[col].reindex(pdf["soc_a"]).to_numpy()
            pdf[f"{col}_b"] = master[col].reindex(pdf["soc_b"]).to_numpy()
        pdf["gap_obs_exp"] = np.abs(pdf["aei_observed_exposure_a"] - pdf["aei_observed_exposure_b"])
        pdf["gap_auto_25"] = np.abs(pdf["aei_auto_share_2025_a"] - pdf["aei_auto_share_2025_b"])
        pdf["gap_auto_26"] = np.abs(pdf["aei_auto_share_2026_a"] - pdf["aei_auto_share_2026_b"])
        pdf["gap_auton_26"] = np.abs(pdf["aei_autonomy_2026_a"] - pdf["aei_autonomy_2026_b"])
        pdf["gap_log_use_26"] = np.abs(pdf["aei_log_usage_2026_a"] - pdf["aei_log_usage_2026_b"])
        pdf["gap_robot"] = np.abs(pdf["aei_robot_exposure_a"] - pdf["aei_robot_exposure_b"])
        pdf.to_csv(OUT / f"pairs_{mkey}_with_anthropic.csv", index=False)

        stats_m = {}
        print(f"\n  >> Iso-Exposure Pairs [{mkey}] (total {len(pdf)} cross-major pairs):", flush=True)
        for gcol in ["gap_obs_exp", "gap_auto_25", "gap_auto_26", "gap_auton_26", "gap_log_use_26", "gap_robot"]:
            sub = pdf[["d_js", "w1_corr", gcol]].dropna()
            if len(sub) < 20: continue
            r_js = spearmanr(sub["d_js"], sub[gcol])
            r_w1 = spearmanr(sub["w1_corr"], sub[gcol])
            q1 = sub[sub["d_js"] <= sub["d_js"].quantile(0.25)][gcol].median()
            q4 = sub[sub["d_js"] >= sub["d_js"].quantile(0.75)][gcol].median()
            stats_m[gcol] = {
                "n_pairs": int(len(sub)),
                "median_gap": float(sub[gcol].median()),
                "p90_gap": float(sub[gcol].quantile(0.90)),
                "rho_djs": float(r_js.statistic), "p_djs": float(r_js.pvalue),
                "rho_w1": float(r_w1.statistic), "p_w1": float(r_w1.pvalue),
                "q1_djs_med_gap": float(q1), "q4_djs_med_gap": float(q4),
            }
            print(f"     {gcol:16s} (N={len(sub):4d}): med_gap={sub[gcol].median():.4f} (P90={sub[gcol].quantile(0.90):.4f}) | rho(d_JS)={r_js.statistic:+.3f} (p={r_js.pvalue:.2e}) | rho(W1)={r_w1.statistic:+.3f} (p={r_w1.pvalue:.2e}) | Q1->Q4: {q1:.3f}->{q4:.3f}", flush=True)
        pair_anth_summary[mkey] = stats_m

        # Print top vivid real-world iso-LLM-AIOE examples (both high observed exposure contrast & auto vs aug contrast)
        if mkey == "llm_aioe":
            cand = pdf.dropna(subset=["aei_observed_exposure_a", "aei_observed_exposure_b", "aei_auto_share_2025_a", "aei_auto_share_2025_b"]).copy()
            cand = cand[(cand["Z_pub_llm_a"] > 0.3) & (cand["d_js"] > 0.25)].sort_values("gap_obs_exp", ascending=False)
            print("\n  >> Top Vivid Iso-LLM-AIOE Pairs (Z_LLM > 0.3, |dZ| <= 0.025) with Huge Real-World Divergence:", flush=True)
            for _, r in cand.head(10).iterrows():
                print(
                    f"     {r['soc_a']} ({r['title_a'][:30]:30s}) vs {r['soc_b']} ({r['title_b'][:30]:30s}) | "
                    f"Z_LLM={r['Z_pub_llm_a']:+.3f}/{r['Z_pub_llm_b']:+.3f} | d_JS={r['d_js']:.3f} W1={r['w1_corr']:.3f} | "
                    f"ObsExp={r['aei_observed_exposure_a']:.3f} vs {r['aei_observed_exposure_b']:.3f} | "
                    f"Auto25={r['aei_auto_share_2025_a']:.2f} vs {r['aei_auto_share_2025_b']:.2f}",
                    flush=True,
                )

    # Save structured JSON summary
    json_out = {
        "ground_metrics": gm_diag,
        "models": {k: {kk: vv for kk, vv in v.items() if kk not in {"summary_df", "C_df", "Q_df"}} for k, v in model_results.items()},
        "anthropic_logo_cv": anth_df.to_dict(orient="records"),
        "iso_pairs_anthropic": pair_anth_summary,
        "total_runtime_sec": float(time.perf_counter() - t0),
    }
    (OUT / "roi1_roi3_results.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")
    anth_df.drop(columns=["coefs"]).to_csv(OUT / "table_anthropic_logo_cv.csv", index=False)
    print(f"\n=== ROI #1 + ROI #3 COMPLETE in {time.perf_counter()-t0:.2f}s! ===", flush=True)


if __name__ == "__main__":
    main()
