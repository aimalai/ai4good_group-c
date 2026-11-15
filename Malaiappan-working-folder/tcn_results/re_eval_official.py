import json
from pathlib import Path
from forest_disturbance.config import load_config, save_config

run_dir = Path("runs/temporal_gr_tcn_hierarchical_3ep_20261115-075528")
base_cfg = load_config("configs/statistical_mlp.yaml", [])

# 1. Update the run's saved config.yaml with the official evaluation block
run_cfg = load_config(str(run_dir / "config.yaml"), [])
run_cfg["evaluation"] = base_cfg["evaluation"]
save_config(run_cfg, run_dir / "config.yaml")

# 2. Also fix Malaiappan-working-folder/configs/temporal_tcn.yaml for future runs
tcn_cfg_path = Path("Malaiappan-working-folder/configs/temporal_tcn.yaml")
tcn_cfg = load_config(str(tcn_cfg_path), [])
tcn_cfg["evaluation"] = base_cfg["evaluation"]
save_config(tcn_cfg, tcn_cfg_path)

print("Updated config.yaml with official statistical_mlp.yaml evaluation thresholds!")
