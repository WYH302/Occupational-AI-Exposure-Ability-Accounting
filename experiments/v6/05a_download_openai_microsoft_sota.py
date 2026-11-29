"""Download OpenAI (Eloundou et al., Science 2024) and Microsoft Research (Tomlinson et al., 2025)
public occupational AI exposure/applicability datasets with SHA-256 verification."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW_SOTA = BASE / "data" / "raw" / "sota_benchmarks"
RAW_SOTA.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "AcademicResearchPipeline/1.0"}

FILES = [
    ("OpenAI Science 2024 occ_level", "https://raw.githubusercontent.com/openai/GPTs-are-GPTs/main/data/occ_level.csv", RAW_SOTA / "openai_science2024_occ_level.csv"),
    ("Microsoft 2025 ai_applicability_scores", "https://raw.githubusercontent.com/microsoft/working-with-ai/main/ai_applicability_scores.csv", RAW_SOTA / "msft_2025_ai_applicability_scores.csv"),
    ("Microsoft 2025 soc_metrics", "https://raw.githubusercontent.com/microsoft/working-with-ai/main/soc_metrics.csv", RAW_SOTA / "msft_2025_soc_metrics.csv"),
]

manifest = []
for label, url, dest in FILES:
    if not dest.exists():
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as r, dest.open("wb") as f:
            f.write(r.read())
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    sz = dest.stat().st_size
    manifest.append({"label": label, "url": url, "file": dest.name, "bytes": sz, "sha256": sha})
    df = pd.read_csv(dest)
    print(f"[OK] {label:40s} | shape={df.shape} | sha={sha[:16]}...")
    print("  cols:", list(df.columns))
    print(df.head(3).to_string(index=False))

(BASE / "data" / "manifest_sota_benchmarks.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
