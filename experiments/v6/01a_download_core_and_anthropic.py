"""Download all core open public datasets (Felten 2021/2023, O*NET 24.3/27.1/30.3,
Anthropic Economic Index 2025-2026, Census 2018 SOC crosswalk) with SHA-256 provenance."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AcademicResearchPipeline/1.0"}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()

def download_one(item: tuple[str, str, Path]) -> dict:
    label, url, dest = item
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return {"label": label, "path": str(dest.relative_to(BASE)), "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "status": "cached"}
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
            while chunk := resp.read(1 << 18):
                out.write(chunk)
        sz = dest.stat().st_size
        print(f"  [OK] {label:42s} ({sz/1024/1024:6.2f} MB)", flush=True)
        return {"label": label, "url": url, "path": str(dest.relative_to(BASE)), "bytes": sz, "sha256": sha256_file(dest), "status": "downloaded"}
    except Exception as e:
        print(f"  [ERR] {label:42s}: {e}", flush=True)
        return {"label": label, "url": url, "error": str(e), "status": "error"}

GH_BASE = "https://raw.githubusercontent.com/AIOE-Data/AIOE/main"
HF_BASE = "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main"

TASKS: list[tuple[str, str, Path]] = [
    # 1. Felten, Raj & Seamans (2021 + 2023 LLM & ImageGen AIOE)
    ("FRS 2021 AIOE Appendix", f"{GH_BASE}/AIOE_DataAppendix.xlsx", RAW / "frs" / "AIOE_DataAppendix.xlsx"),
    ("FRS 2023 Language Modeling AIOE", f"{GH_BASE}/Language%20Modeling%20AIOE%20and%20AIIE.xlsx", RAW / "frs" / "Language_Modeling_AIOE_and_AIIE.xlsx"),
    ("FRS 2023 Image Generation AIOE", f"{GH_BASE}/Image%20Generation%20AIOE%20and%20AIIE.xlsx", RAW / "frs" / "Image_Generation_AIOE_and_AIIE.xlsx"),
    ("FRS Input abilities_2020.dta", f"{GH_BASE}/Input/abilities_2020.dta", RAW / "frs" / "abilities_2020.dta"),
    ("FRS Input application_list.dta", f"{GH_BASE}/Input/application_list.dta", RAW / "frs" / "application_list.dta"),
    ("FRS Input mturk_mapping_matrix.dta", f"{GH_BASE}/Input/mturk_mapping_matrix.dta", RAW / "frs" / "mturk_mapping_matrix.dta"),
    ("FRS Input occ_title_2020.dta", f"{GH_BASE}/Input/occ_title_2020.dta", RAW / "frs" / "occ_title_2020.dta"),
    ("FRS Input construction.do", f"{GH_BASE}/Input/AIOE%2C%20AIIE%2C%20and%20AIGE%20Construction.do", RAW / "frs" / "AIOE_Construction.do"),
    ("FRS GenAI Master.do", f"{GH_BASE}/Generative%20AI/Generative%20AI%20Master.do", RAW / "frs" / "Generative_AI_Master.do"),
    ("FRS GenAI application_variations.dta", f"{GH_BASE}/Generative%20AI/application_variations.dta", RAW / "frs" / "application_variations.dta"),

    # 2. O*NET 24.3, 27.1, 30.3 official Excel releases
    ("O*NET 24.3 Excel ZIP", "https://www.onetcenter.org/dl_files/database/db_24_3_excel.zip", RAW / "onet" / "db_24_3_excel.zip"),
    ("O*NET 27.1 Excel ZIP", "https://www.onetcenter.org/dl_files/database/db_27_1_excel.zip", RAW / "onet" / "db_27_1_excel.zip"),
    ("O*NET 30.3 Excel ZIP", "https://www.onetcenter.org/dl_files/database/db_30_3_excel.zip", RAW / "onet" / "db_30_3_excel.zip"),

    # 3. Census 2018 Occupation-to-SOC Crosswalk
    ("Census 2018 Occ-SOC Crosswalk", "https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/2018-occupation-code-list-and-crosswalk.xlsx", RAW / "census" / "2018-occupation-code-list-and-crosswalk.xlsx"),

    # 4. Anthropic Economic Index (2025-2026 releases)
    ("AEI 2026 labor_market job_exposure", f"{HF_BASE}/labor_market_impacts/job_exposure.csv", RAW / "anthropic" / "job_exposure.csv"),
    ("AEI 2026 labor_market task_penetration", f"{HF_BASE}/labor_market_impacts/task_penetration.csv", RAW / "anthropic" / "task_penetration.csv"),
    ("AEI 2025-02 onet_task_mappings", f"{HF_BASE}/release_2025_02_10/onet_task_mappings.csv", RAW / "anthropic" / "r2025_02_onet_task_mappings.csv"),
    ("AEI 2025-02 onet_task_statements", f"{HF_BASE}/release_2025_02_10/onet_task_statements.csv", RAW / "anthropic" / "r2025_02_onet_task_statements.csv"),
    ("AEI 2025-02 bls_employment_may_2023", f"{HF_BASE}/release_2025_02_10/bls_employment_may_2023.csv", RAW / "anthropic" / "r2025_02_bls_employment_may_2023.csv"),
    ("AEI 2025-02 wage_data", f"{HF_BASE}/release_2025_02_10/wage_data.csv", RAW / "anthropic" / "r2025_02_wage_data.csv"),
    ("AEI 2025-03 auto_vs_aug_by_task", f"{HF_BASE}/release_2025_03_27/automation_vs_augmentation_by_task.csv", RAW / "anthropic" / "r2025_03_automation_vs_augmentation_by_task.csv"),
    ("AEI 2025-03 task_pct_v2", f"{HF_BASE}/release_2025_03_27/task_pct_v2.csv", RAW / "anthropic" / "r2025_03_task_pct_v2.csv"),
    ("AEI 2025-03 onet_task_statements", f"{HF_BASE}/release_2025_03_27/onet_task_statements.csv", RAW / "anthropic" / "r2025_03_onet_task_statements.csv"),
    ("AEI 2025-09 enriched_claude_ai", f"{HF_BASE}/release_2025_09_15/data/output/aei_enriched_claude_ai_2025-08-04_to_2025-08-11.csv", RAW / "anthropic" / "r2025_09_aei_enriched_claude_ai.csv"),
    ("AEI 2026-03 raw_claude_ai", f"{HF_BASE}/release_2026_03_24/data/aei_raw_claude_ai_2026-02-05_to_2026-02-12.csv", RAW / "anthropic" / "r2026_03_aei_raw_claude_ai.csv"),
    ("AEI 2026-03 data_documentation", f"{HF_BASE}/release_2026_03_24/data_documentation.md", RAW / "anthropic" / "r2026_03_data_documentation.md"),
    ("AEI 2026-06 data_documentation", f"{HF_BASE}/release_2026_06_26/data_documentation.md", RAW / "anthropic" / "r2026_06_data_documentation.md"),
    ("AEI robot_exposure_occupations", f"{HF_BASE}/robot_exposure/robot_exposure_occupations.csv", RAW / "anthropic" / "robot_exposure_occupations.csv"),
]

print(f"Downloading {len(TASKS)} core public files...", flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    results = list(ex.map(download_one, TASKS))

# Extract required O*NET Excel sheets from each ZIP
NEEDED_SUBSTR = ("Abilities.xlsx", "Job Zones.xlsx", "Education", "Occupation Data.xlsx")
for ver in ["24_3", "27_1", "30_3"]:
    zp = RAW / "onet" / f"db_{ver}_excel.zip"
    out_dir = RAW / "onet" / f"db_{ver}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if zp.exists():
        with zipfile.ZipFile(zp, "r") as zf:
            for member in zf.namelist():
                bn = os.path.basename(member)
                if bn and any(bn.startswith(s) or bn == s for s in ("Abilities.xlsx", "Job Zones.xlsx", "Education", "Occupation Data.xlsx")) and bn.endswith(".xlsx"):
                    target = out_dir / bn
                    if not target.exists():
                        with zf.open(member) as src, target.open("wb") as dst:
                            dst.write(src.read())
                        print(f"  [EXTRACT] db_{ver}/{bn}", flush=True)

manifest_path = BASE / "data" / "manifest_core.json"
manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
errs = [r for r in results if r.get("status") == "error"]
print(f"\nCore download complete: {len(results)-len(errs)}/{len(results)} OK, {len(errs)} errors.", flush=True)
if errs:
    print("ERRORS:", json.dumps(errs, indent=2), flush=True)
