"""Reproduce the whole Part 1 workflow in order."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).parent
for s in ["01_prepare_data.py", "02_eda.py", "03_temporal_spatial.py", "temporal_features.py",
          "04_make_splits.py", "05_run_cv.py", "06_aggregate_results.py", "07_leakage_checks.py"]:
    print("==", s, flush=True)
    subprocess.run([sys.executable, str(here / s)], check=True)
