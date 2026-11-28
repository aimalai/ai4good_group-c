#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLATION_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ABLATION_DIR/../.." && pwd)"

cd "$REPO_ROOT"
export DISFOR_DATA_ROOT="${DISFOR_DATA_ROOT:-/zfs/ai4good/datasets/forest_disturbance}"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PY_CMD=(python)
else
  PY_CMD=(uv run python)
fi

RUNS_ROOT="$ABLATION_DIR/runs"
RUN_NAME="ablation_ltae_s2_only_10ep"
mkdir -p "$RUNS_ROOT"

START_ALL=$SECONDS

echo
echo "============================================================"
echo " L-TAE S2-ONLY ABLATION -- FULL 10-EPOCH MATCHED RUN"
echo " Mirrors Dual L-TAE S1+S2 on Fold 0 (S1 branch removed)"
echo " Output root: $RUNS_ROOT"
echo "============================================================"
echo

"${PY_CMD[@]}" \
  "$ABLATION_DIR/scripts/train_ltae_s2_only.py" \
  data.reader=pixel_cache \
  data.image_size=1 \
  data.sensors='[s2]' \
  data.target_sensors='[s2]' \
  data.normalization=null \
  data.fold=0 \
  data.batch_size=16 \
  data.num_workers=8 \
  data.sampling_alpha=0.5 \
  optimizer.lr=0.0003 \
  optimizer.weight_decay=0.01 \
  trainer.max_epochs=10 \
  trainer.limit_train_batches=1.0 \
  trainer.precision=bf16-mixed \
  logger.kind=csv \
  output_root="$RUNS_ROOT" \
  run_name="$RUN_NAME"

"${PY_CMD[@]}" - "$ABLATION_DIR" "$RUNS_ROOT" "$RUN_NAME" <<'PY'
import csv
import glob
import json
import sys
from pathlib import Path

ablation_dir = Path(sys.argv[1])
runs_root = Path(sys.argv[2])
run_name = sys.argv[3]

paths = sorted(glob.glob(str(runs_root / f"{run_name}_*")))
if not paths:
    raise RuntimeError(f"No run folder found matching {runs_root}/{run_name}_*")
run_dir = Path(paths[-1])

metric_files = sorted((run_dir / "predictions").glob("epoch_*_metrics.json"))
if not metric_files:
    raise RuntimeError(f"No epoch metrics found in {run_dir / 'predictions'}")

series = [
    (int(f.stem.split("_")[1]), json.loads(f.read_text()))
    for f in metric_files
]
final_ep, final_m = series[-1]
best_ep, best_m = max(
    series,
    key=lambda row: float(row[1].get("operational/macro_f1_60d", float("-inf"))),
)

# Recorded matched Fold 0 final-epoch results from RESULTS.md
ref = {
    "Binary 14d":  (0.117, 0.170, 0.207, 0.223),
    "Binary 30d":  (0.178, 0.239, 0.307, 0.330),
    "Binary 60d":  (0.352, 0.371, 0.458, 0.500),
    "Binary 365d": (0.627, 0.557, 0.679, 0.680),
    "Macro 14d":   (0.125, 0.173, 0.222, 0.192),
    "Macro 30d":   (0.173, 0.231, 0.315, 0.309),
    "Macro 60d":   (0.314, 0.386, 0.425, 0.473),
    "Macro 365d":  (0.504, 0.540, 0.579, 0.616),
}
keys = [
    ("Binary 14d",  "operational/binary_f1_14d"),
    ("Binary 30d",  "operational/binary_f1_30d"),
    ("Binary 60d",  "operational/binary_f1_60d"),
    ("Binary 365d", "operational/binary_f1_365d"),
    ("Macro 14d",   "operational/macro_f1_14d"),
    ("Macro 30d",   "operational/macro_f1_30d"),
    ("Macro 60d",   "operational/macro_f1_60d"),
    ("Macro 365d",  "operational/macro_f1_365d"),
]

csv_path = ablation_dir / "comparison_s2_ablation.csv"
md_path = ablation_dir / "RESULTS_s2_ablation.md"

rows_out = []
for label, key in keys:
    b, ts2, tfuse, dltae = ref[label]
    s2_only = float(final_m.get(key, float("nan")))
    s1_gain = dltae - s2_only
    rows_out.append((label, b, ts2, tfuse, s2_only, dltae, s1_gain))

with csv_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["metric", "baseline", "tessera_s2", "tessera_s1s2", "ltae_s2_only", "dual_ltae_s1s2", "s1_gain_dual_minus_s2"])
    w.writerows(rows_out)

lines = [
    "# L-TAE S2-Only Ablation — Matched Fold 0 Result",
    "",
    f"- Run folder: `{run_dir}`",
    f"- Final epoch: {final_ep}",
    f"- Best Macro F1 @ 60d: epoch {best_ep}, Macro60={best_m['operational/macro_f1_60d']:.3f}, Binary60={best_m['operational/binary_f1_60d']:.3f}",
    "",
    "| Metric | Baseline | TESSERA S2 | TESSERA S1+S2 | L-TAE S2-only | Dual L-TAE S1+S2 | S1 Gain (Dual - S2) |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for label, b, ts2, tfuse, s2_only, dltae, s1_gain in rows_out:
    lines.append(f"| {label} | {b:.3f} | {ts2:.3f} | {tfuse:.3f} | **{s2_only:.3f}** | {dltae:.3f} | {s1_gain:+.3f} |")

md_path.write_text("\n".join(lines) + "\n")

print("\n" + "=" * 86)
print(" L-TAE S2-ONLY ABLATION vs DUAL L-TAE S1+S2 (FOLD 0, FINAL EPOCH)")
print("=" * 86)
print(f"{'Metric':<13}{'Baseline':>10}{'TESS S2':>10}{'TESS S1+S2':>12}{'LTAE S2':>11}{'Dual LTAE':>12}{'S1 Gain':>10}")
print("-" * 86)
for label, b, ts2, tfuse, s2_only, dltae, s1_gain in rows_out:
    print(f"{label:<13}{b:>10.3f}{ts2:>10.3f}{tfuse:>12.3f}{s2_only:>11.3f}{dltae:>12.3f}{s1_gain:>+10.3f}")
print("-" * 86)
print(f"Best Macro60 epoch: {best_ep} (Macro60={best_m['operational/macro_f1_60d']:.3f}, Binary60={best_m['operational/binary_f1_60d']:.3f})")
print(f"Saved: {csv_path}")
print(f"Saved: {md_path}")
PY

echo
echo "TOTAL WALL TIME: $(( (SECONDS-START_ALL)/60 )) minutes"
echo "S2-ONLY L-TAE ABLATION COMPLETE"
