import json
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
local_dir = Path(__file__).resolve().parent
run_dir = repo_root / "runs/temporal_gr_tcn_hierarchical_3ep_20261115-075528/predictions"
target_dir = local_dir if (local_dir / "epoch_001_evaluation.json").exists() else run_dir

classes = ["Clear Cut", "Thinning", "Salvage", "Wildfire", "Wind", "Biotic"]
horizons = [14, 30, 60, 365]

for ep in ["epoch_000", "epoch_001", "epoch_002"]:
    eval_file = target_dir / f"{ep}_evaluation.json"
    if not eval_file.exists():
        continue
    data = json.loads(eval_file.read_text())["operational"]

    print(f"\n=======================================================")
    print(f"  {ep.upper()} PER-CLASS OPERATIONAL F1 BREAKDOWN")
    print(f"=======================================================")
    print(f"| {'Class':<12} | {'14d F1':>8} | {'30d F1':>8} | {'60d F1':>8} | {'365d F1':>8} |")
    print(f"|{'-'*14}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|")

    for cls in classes:
        vals = [data[f"{h}d"]["per_class"][cls]["f1"] for h in horizons]
        print(f"| {cls:<12} | {vals[0]:8.3f} | {vals[1]:8.3f} | {vals[2]:8.3f} | {vals[3]:8.3f} |")

    mac_vals = [data[f"{h}d"]["macro"]["f1"] for h in horizons]
    bin_vals = [data[f"{h}d"]["binary"]["f1"] for h in horizons]

    print(f"|{'-'*14}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|")
    print(f"| {'Macro F1':<12} | {mac_vals[0]:8.3f} | {mac_vals[1]:8.3f} | {mac_vals[2]:8.3f} | {mac_vals[3]:8.3f} |")
    print(f"| {'Binary F1':<12} | {bin_vals[0]:8.3f} | {bin_vals[1]:8.3f} | {bin_vals[2]:8.3f} | {bin_vals[3]:8.3f} |")
