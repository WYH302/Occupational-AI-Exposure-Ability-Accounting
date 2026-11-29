"""Download official US Census Bureau 1-Year ACS PUMS (2019, 2022, 2024) directly from
www2.census.gov, compute SHA-256 hashes, stream-aggregate occupation-level employment,
18-25 youth/entry-level share, age cohorts, education, and real wages, and remove large raw ZIPs."""
from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW_ACS = BASE / "data" / "raw" / "acs_pums"
OUT_DIR = BASE / "data" / "processed"
RAW_ACS.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AcademicResearchPipeline/1.0"}
# BLS CPI-U annual averages (1982-84=100) to deflate to constant 2024 USD
CPI_U = {2019: 255.657, 2022: 292.655, 2024: 313.689}
YEARS = [2019, 2022, 2024]

def download_zip(year: int) -> tuple[Path, str, int]:
    url = f"https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_pus.zip"
    zp = RAW_ACS / f"csv_pus_{year}.zip"
    if not zp.exists() or zp.stat().st_size < 100_000_000:
        print(f"[ACS {year}] Downloading {url} ...", flush=True)
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=600) as resp, zp.open("wb") as out:
            dl = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                dl += len(chunk)
                if dl % (100 << 20) == 0:
                    print(f"  [ACS {year}] {dl/1024/1024:.0f} MB ...", flush=True)
    h = hashlib.sha256()
    with zp.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    sz = zp.stat().st_size
    print(f"[ACS {year}] Ready ({sz/1024/1024:.1f} MB), SHA256={h.hexdigest()[:16]}...", flush=True)
    return zp, h.hexdigest(), sz

def aggregate_year(year: int, zp: Path) -> pd.DataFrame:
    """Stream-read psam_pusa.csv & psam_pusb.csv from zip; compute occupation x age-cohort stats."""
    # Employed civilian workers age 18-64: ESR in {1, 2} (civilian employed at work / with job not at work)
    # Full-time year-round wage subsample: WAGP > 0, WKHP >= 35, WKW/WKWN >= 50 (or WKW==1 in 2019+)
    acc: dict[str, list[float]] = {}
    # Fields tracked per 4-digit Census OCCP code:
    # [0] n_raw, [1] emp_total, [2] emp_18_25, [3] emp_26_34, [4] emp_35_54, [5] emp_55_64,
    # [6] emp_ba_plus, [7] w_wage_wt, [8] w_log_real_wage_sum, [9] w_real_wage_sum,
    # [10] w_wage_18_25_wt, [11] w_log_real_wage_18_25_sum
    cpi_mult = CPI_U[2024] / CPI_U[year]

    with zipfile.ZipFile(zp, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv") and "pus" in m.lower()]
        print(f"[ACS {year}] Streaming {csv_members} ...", flush=True)
        for member in csv_members:
            with zf.open(member) as f:
                header = pd.read_csv(f, nrows=0).columns.tolist()
            # Determine available columns (SOCP may also exist directly in Census PUMS!)
            want = [c for c in ["OCCP", "SOCP", "AGEP", "ESR", "PWGTP", "WAGP", "WKHP", "WKWN", "WKW", "SCHL"] if c in header]
            with zf.open(member) as f:
                for chunk in pd.read_csv(f, usecols=want, chunksize=250_000, low_memory=False):
                    # Filter civilian employed, age 18-64
                    esr = pd.to_numeric(chunk["ESR"], errors="coerce")
                    age = pd.to_numeric(chunk["AGEP"], errors="coerce")
                    wt = pd.to_numeric(chunk["PWGTP"], errors="coerce").fillna(0.0)
                    mask = esr.isin([1, 2]) & (age >= 18) & (age <= 64) & (wt > 0)
                    sub = chunk.loc[mask].copy()
                    if sub.empty:
                        continue
                    sub["OCCP_clean"] = sub["OCCP"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(4)
                    sub = sub[sub["OCCP_clean"].str.match(r"^\d{4}$") & (sub["OCCP_clean"] != "0000") & (sub["OCCP_clean"] != "9920")]
                    if sub.empty:
                        continue
                    age_s = pd.to_numeric(sub["AGEP"], errors="coerce").to_numpy()
                    wt_s = pd.to_numeric(sub["PWGTP"], errors="coerce").to_numpy()
                    schl_s = pd.to_numeric(sub["SCHL"], errors="coerce").fillna(0).to_numpy()
                    wagp_s = pd.to_numeric(sub["WAGP"], errors="coerce").fillna(0).to_numpy()
                    wkhp_s = pd.to_numeric(sub["WKHP"], errors="coerce").fillna(0).to_numpy()

                    # Full-time year-round indicator
                    if "WKWN" in sub.columns:
                        wkwn_s = pd.to_numeric(sub["WKWN"], errors="coerce").fillna(0).to_numpy()
                        ftyr = (wagp_s >= 1000) & (wkhp_s >= 35) & (wkwn_s >= 50)
                    elif "WKW" in sub.columns:
                        wkw_s = pd.to_numeric(sub["WKW"], errors="coerce").fillna(0).to_numpy()
                        ftyr = (wagp_s >= 1000) & (wkhp_s >= 35) & (wkw_s == 1)
                    else:
                        ftyr = (wagp_s >= 1000) & (wkhp_s >= 35)

                    real_w = wagp_s * cpi_mult
                    log_rw = np.where(ftyr, np.log(np.maximum(real_w, 1.0)), 0.0)
                    is_18_25 = (age_s >= 18) & (age_s <= 25)
                    is_26_34 = (age_s >= 26) & (age_s <= 34)
                    is_35_54 = (age_s >= 35) & (age_s <= 54)
                    is_55_64 = (age_s >= 55) & (age_s <= 64)
                    is_ba = schl_s >= 21  # Bachelor's degree or higher in ACS SCHL coding

                    df_tmp = pd.DataFrame({
                        "OCCP": sub["OCCP_clean"].to_numpy(),
                        "n_raw": 1.0,
                        "emp_total": wt_s,
                        "emp_18_25": np.where(is_18_25, wt_s, 0.0),
                        "emp_26_34": np.where(is_26_34, wt_s, 0.0),
                        "emp_35_54": np.where(is_35_54, wt_s, 0.0),
                        "emp_55_64": np.where(is_55_64, wt_s, 0.0),
                        "emp_ba_plus": np.where(is_ba, wt_s, 0.0),
                        "w_wage_wt": np.where(ftyr, wt_s, 0.0),
                        "w_log_rw": np.where(ftyr, wt_s * log_rw, 0.0),
                        "w_rw": np.where(ftyr, wt_s * real_w, 0.0),
                        "w_wage_18_25_wt": np.where(ftyr & is_18_25, wt_s, 0.0),
                        "w_log_rw_18_25": np.where(ftyr & is_18_25, wt_s * log_rw, 0.0),
                    })
                    g = df_tmp.groupby("OCCP", as_index=True).sum()
                    for occp, row in g.iterrows():
                        vals = row.to_numpy(dtype=float)
                        if occp in acc:
                            acc[occp] += vals
                        else:
                            acc[occp] = vals.copy()

    cols = ["n_raw", "emp_total", "emp_18_25", "emp_26_34", "emp_35_54", "emp_55_64",
            "emp_ba_plus", "w_wage_wt", "w_log_rw", "w_rw", "w_wage_18_25_wt", "w_log_rw_18_25"]
    out = pd.DataFrame.from_dict(acc, orient="index", columns=cols).reset_index().rename(columns={"index": "OCCP"})
    out["year"] = year
    out["share_18_25"] = out["emp_18_25"] / out["emp_total"]
    out["share_26_34"] = out["emp_26_34"] / out["emp_total"]
    out["share_ba_plus"] = out["emp_ba_plus"] / out["emp_total"]
    out["mean_log_real_wage"] = np.where(out["w_wage_wt"] > 0, out["w_log_rw"] / out["w_wage_wt"], np.nan)
    out["mean_real_wage"] = np.where(out["w_wage_wt"] > 0, out["w_rw"] / out["w_wage_wt"], np.nan)
    out["mean_log_real_wage_18_25"] = np.where(out["w_wage_18_25_wt"] > 0, out["w_log_rw_18_25"] / out["w_wage_18_25_wt"], np.nan)
    print(f"[ACS {year}] Aggregated {len(out)} OCCP codes, total weighted emp = {out['emp_total'].sum()/1e6:.2f}M, raw rows = {int(out['n_raw'].sum()):,}", flush=True)
    return out

manifest = []
frames = []
for yr in YEARS:
    out_csv = OUT_DIR / f"acs_pums_occp_{yr}.csv"
    if out_csv.exists() and out_csv.stat().st_size > 10_000:
        print(f"[ACS {yr}] Using cached {out_csv.name}", flush=True)
        frames.append(pd.read_csv(out_csv, dtype={"OCCP": str}))
        continue
    zp, sha, sz = download_zip(yr)
    manifest.append({"year": yr, "url": f"https://www2.census.gov/programs-surveys/acs/data/pums/{yr}/1-Year/csv_pus.zip", "bytes": sz, "sha256": sha})
    df_yr = aggregate_year(yr, zp)
    df_yr.to_csv(out_csv, index=False)
    frames.append(df_yr)
    # Remove large 550 MB raw zip after verified streaming aggregation to keep workspace clean
    zp.unlink(missing_ok=True)
    print(f"[ACS {yr}] Cleaned up raw zip after saving {out_csv.name}", flush=True)

panel = pd.concat(frames, ignore_index=True)
panel.to_csv(OUT_DIR / "acs_pums_occp_panel_2019_2022_2024.csv", index=False)
if manifest:
    (BASE / "data" / "manifest_acs_pums.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("\n[ACS PUMS DONE] Saved acs_pums_occp_panel_2019_2022_2024.csv!", flush=True)
