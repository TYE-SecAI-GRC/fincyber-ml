"""Run the whole pipeline in order.

    python run_all.py            full run (config.yaml: 5 seeds, tuning) - can take many hours
    python run_all.py --quick    quick first pass (config_quick.yaml: 1 seed, small models, no tuning)

Steps whose data are missing are skipped with a message instead of crashing."""
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
quick = "--quick" in sys.argv
cfg_path = ROOT / ("config_quick.yaml" if quick else "config.yaml")
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

ids_csv = ROOT / cfg["paths"]["lycos18_csv"]
baf_dir = ROOT / cfg["paths"]["baf_dir"]
has_ids = ids_csv.exists()
has_baf = any((baf_dir / f"{cfg['baf']['base_file']}.{e}").exists() for e in ("csv", "parquet")) and \
          any((baf_dir / f"{cfg['baf']['drift_variant']}.{e}").exists() for e in ("csv", "parquet"))

print(f"Config: {cfg_path.name}")
print(f"IDS data  ({ids_csv}): {'found' if has_ids else 'NOT FOUND - RQ1 skipped'}")
print(f"BAF data  ({baf_dir}): {'found' if has_baf else 'NOT FOUND (need Base and ' + cfg['baf']['drift_variant'] + ') - RQ2 skipped'}")
if not (has_ids or has_baf):
    sys.exit("\nNo data found. Put the files in the folders above (see README.md, section 1) and run again.")

c = str(cfg_path)
steps = []
if has_ids:
    steps += [["ids_prepare.py", c], ["ids_loao.py", "--config", c] + (["--no-tune"] if quick else [])]
if has_baf:
    steps += [["baf_drift.py", "--config", c] + (["--attack-sample", "300"] if quick else [])]
mon = ["monitoring.py", "--config", c] + ([] if has_ids else ["--skip-ids"]) + ([] if has_baf else ["--skip-baf"])
steps += [mon, ["make_figures.py", c]]

for step in steps:
    print("\n=== running", " ".join(Path(s).name for s in step), "===", flush=True)
    subprocess.run([sys.executable] + step, cwd=SRC, check=True)
print(f"\nDone. Results are in the '{cfg['paths']['results']}' folder (send that whole folder).")
