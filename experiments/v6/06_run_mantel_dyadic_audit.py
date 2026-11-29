import re
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

ROOT = Path(r"d:\Projects\已完成\From Skill Shock to Occupational Reshaping A Generative AI Employment Effect Study Based on Complex Networks and Difference-in-Differences黄若可")
RES = ROOT / "experiments" / "v6" / "results"

p_llm = pd.read_csv(RES / "pairs_llm_aioe_with_anthropic.csv")
p_cls = pd.read_csv(RES / "pairs_classic_aioe_with_anthropic.csv")
m_all = pd.read_csv(RES / "master_774_full_v7_multivendor.csv").set_index("soc6")

# Show all non-SD columns in m_all
print("m_all non-SD cols:", [c for c in m_all.columns if not c.startswith("SD_")])

def run_node_mantel(df_pairs, y_series, z_col_a, z_col_b, n_perm=10000, seed=2026):
    s1 = df_pairs["soc_a"].values
    s2 = df_pairs["soc_b"].values
    y1 = y_series.reindex(s1).values.astype(float)
    y2 = y_series.reindex(s2).values.astype(float)
    d_js = df_pairs["d_js"].values.astype(float)
    w1 = df_pairs["w1_corr"].values.astype(float)
    mask = np.isfinite(y1) & np.isfinite(y2) & np.isfinite(d_js) & np.isfinite(w1)
    s1 = s1[mask]
    s2 = s2[mask]
    obs_gap = np.abs(y1[mask] - y2[mask])
    d_js = d_js[mask]
    w1 = w1[mask]

    # Map unique nodes
    uniq_nodes = np.unique(np.concatenate([s1, s2]))
    node_to_idx = {u: i for i, u in enumerate(uniq_nodes)}
    i1 = np.array([node_to_idx[u] for u in s1], dtype=np.int32)
    i2 = np.array([node_to_idx[u] for u in s2], dtype=np.int32)
    y_nodes = y_series.reindex(uniq_nodes).values.astype(float)

    # Extract Z for each unique node
    z_map = {}
    for a, za in zip(df_pairs["soc_a"].values[mask], df_pairs[z_col_a].values[mask]):
        z_map[a] = za
    for b, zb in zip(df_pairs["soc_b"].values[mask], df_pairs[z_col_b].values[mask]):
        z_map[b] = zb
    z_nodes = np.array([z_map[u] for u in uniq_nodes], dtype=float)
    z_order = np.argsort(z_nodes)
    strata = np.array_split(z_order, 10)  # 10 Z-deciles

    r_js_obs, p_js_asym = spearmanr(d_js, obs_gap)
    r_w1_obs, p_w1_asym = spearmanr(w1, obs_gap)

    dr_js = rankdata(d_js)
    dr_js = (dr_js - dr_js.mean())
    dr_js /= np.linalg.norm(dr_js)

    dr_w1 = rankdata(w1)
    dr_w1 = (dr_w1 - dr_w1.mean())
    dr_w1 /= np.linalg.norm(dr_w1)

    rng = np.random.default_rng(seed)
    c_u_js = c_u_w1 = c_s_js = c_s_w1 = 0
    for _ in range(n_perm):
        # 1) Unconditional node-label Mantel permutation
        yp = rng.permutation(y_nodes)
        gp = np.abs(yp[i1] - yp[i2])
        gr = rankdata(gp)
        gr -= gr.mean()
        gn = np.linalg.norm(gr)
        if gn > 0:
            gr /= gn
            if abs(float(np.dot(dr_js, gr))) >= abs(r_js_obs):
                c_u_js += 1
            if abs(float(np.dot(dr_w1, gr))) >= abs(r_w1_obs):
                c_u_w1 += 1
        # 2) Z-decile-stratified node-label permutation (respecting |Z_o - Z_k| <= 0.025)
        yps = y_nodes.copy()
        for st in strata:
            yps[st] = rng.permutation(y_nodes[st])
        gps = np.abs(yps[i1] - yps[i2])
        grs = rankdata(gps)
        grs -= grs.mean()
        gns = np.linalg.norm(grs)
        if gns > 0:
            grs /= gns
            if abs(float(np.dot(dr_js, grs))) >= abs(r_js_obs):
                c_s_js += 1
            if abs(float(np.dot(dr_w1, grs))) >= abs(r_w1_obs):
                c_s_w1 += 1

    return {
        "pairs": int(len(s1)),
        "nodes": int(len(uniq_nodes)),
        "rho_js": float(r_js_obs),
        "p_js_asym": float(p_js_asym),
        "p_js_mantel": (c_u_js + 1) / (n_perm + 1),
        "p_js_zstrat": (c_s_js + 1) / (n_perm + 1),
        "rho_w1": float(r_w1_obs),
        "p_w1_asym": float(p_w1_asym),
        "p_w1_mantel": (c_u_w1 + 1) / (n_perm + 1),
        "p_w1_zstrat": (c_s_w1 + 1) / (n_perm + 1),
    }

# Locate exact OpenAI beta column
openai_col = [c for c in m_all.columns if "beta" in c.lower() or "openai" in c.lower() or "gpt" in c.lower()]
print("OpenAI candidate cols:", openai_col)

specs = [
    ("Anthropic 2026 Log Usage (LLM)", p_llm, "aei_log_usage_2026", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Anthropic 2025 Auto Share (LLM)", p_llm, "aei_auto_share_2025", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Anthropic 2026 Obs Exp (LLM)", p_llm, "aei_observed_exposure", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Anthropic 2026 AI Autonomy (LLM)", p_llm, "aei_autonomy_2026", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Anthropic 2026 Auto Share (LLM)", p_llm, "aei_auto_share_2026", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Anthropic 2026 Obs Exp (Classic)", p_cls, "aei_observed_exposure", "Z_pub_cls_a", "Z_pub_cls_b"),
    ("Microsoft 2025 AI Action (LLM)", p_llm, "msft_ai_action_score", "Z_pub_llm_a", "Z_pub_llm_b"),
    ("Microsoft 2025 AI Applic (LLM)", p_llm, "msft_ai_applicability", "Z_pub_llm_a", "Z_pub_llm_b"),
]
# Append OpenAI beta if present
for oc in openai_col:
    if "beta" in oc.lower() and "dv" not in oc.lower():
        specs.append((f"OpenAI 2024 {oc} (LLM)", p_llm, oc, "Z_pub_llm_a", "Z_pub_llm_b"))

t0 = time.time()
mantel_results = []
print("\n=== 10,000-PERMUTATION NODE-LABEL MANTEL TEST (TABLE IV PANEL A) ===")
for name, dfp, col, za, zb in specs:
    res = run_node_mantel(dfp, m_all[col], za, zb, n_perm=10000, seed=2026)
    res["name"] = name
    res["col"] = col
    mantel_results.append(res)
    print(
        f"{name:34s} | P={res['pairs']:4d} (N={res['nodes']:3d}) | "
        f"d_JS={res['rho_js']:+.3f} [p_M={res['p_js_mantel']:.4f}, p_Z={res['p_js_zstrat']:.4f}] | "
        f"W1={res['rho_w1']:+.3f} [p_M={res['p_w1_mantel']:.4f}, p_Z={res['p_w1_zstrat']:.4f}]"
    )
print(f"Total Mantel runtime: {time.time() - t0:.2f}s")

# Save Mantel JSON
out_json = Path(r"C:\Users\17729\.gemini\antigravity\brain\8099349b-3fbb-4c53-b27a-093fcb0fba48\scratch\mantel_table4a_results.json")
out_json.write_text(json.dumps(mantel_results, indent=2), encoding="utf-8")

# 2. Check ACS Panel A wage driver (Emp-wt vs Eq-wt)
acs = pd.read_csv(RES / "acs_2019_2022_2024_matched_socs.csv")
print("\n=== ACS PANEL A vs PANEL B SAMPLE & WAGE DIAGNOSTICS ===")
print("ACS cols:", [c for c in acs.columns if any(k in c.lower() for k in ["wage", "emp", "auto", "soc", "title", "sd_llm"])][:25])
# Print correlation of d_ln_wage_post with SD_llm_* and with emp_2022 weight
if "d_ln_wage_post" in acs.columns:
    w_col = [c for c in acs.columns if "emp" in c.lower() and "2022" in c.lower()][0]
    auto_col = [c for c in acs.columns if "auto_share_2026" in c.lower()][0] if any("auto_share_2026" in c.lower() for c in acs.columns) else None
    print(f"Total matched SOCs: {len(acs)}, non-null d_ln_wage_post: {acs['d_ln_wage_post'].notna().sum()}, non-null auto26: {acs[auto_col].notna().sum() if auto_col else 'N/A'}")
    # Top 10 largest employment occupations and their real wage growth
    top10 = acs.nlargest(10, w_col)[["soc6", "title", w_col, "d_ln_wage_post"] + ([auto_col] if auto_col else [])]
    print("\nTop 10 highest-employment SOCs in ACS Panel A:")
    print(top10.to_string(index=False))
    # Compare Emp-wt vs Eq-wt correlations of 10 subdomains with d_ln_wage_post
    sd_cols = [c for c in acs.columns if c.startswith("SD_llm_aioe_")]
    if sd_cols:
        print("\nSubdomain correlations with 2022-24 real wage growth (unweighted vs emp-weighted):")
        sub_df = acs.dropna(subset=["d_ln_wage_post", w_col] + sd_cols)
        wts = sub_df[w_col].values
        y = sub_df["d_ln_wage_post"].values
        for sc in sd_cols:
            x = sub_df[sc].values
            r_eq = np.corrcoef(x, y)[0, 1]
            mx = np.average(x, weights=wts)
            my = np.average(y, weights=wts)
            cov = np.average((x - mx) * (y - my), weights=wts)
            sx = np.sqrt(np.average((x - mx) ** 2, weights=wts))
            sy = np.sqrt(np.average((y - my) ** 2, weights=wts))
            r_emp = cov / (sx * sy)
            print(f"  {sc:30s} | r_eq={r_eq:+.3f} | r_emp={r_emp:+.3f}")

# 3. Audit all Supplementary references in main.tex
main_tex = (ROOT / "paper" / "ieee" / "src" / "main.tex").read_text(encoding="utf-8")
supp_refs = re.findall(r"(?:Supplementary\s+(?:Table|Fig\.|Figure|Proposition|Section|Material)[~ ]?[A-Za-z0-9.\-()]*|(?:Table|Fig\.|Proposition)[~ ]S[0-9]+[a-z0-9()]*)", main_tex)
print(f"\n=== ALL SUPPLEMENTARY REFS IN main.tex ({len(supp_refs)} matches) ===")
for i, m in enumerate(supp_refs, 1):
    print(f"  {i:2d}. {m}")
