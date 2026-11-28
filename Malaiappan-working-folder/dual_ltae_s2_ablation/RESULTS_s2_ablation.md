# L-TAE S2-Only Ablation — Matched Fold 0 Result

- Run folder: `/zfs/ai4good/groups/forest-disturbances/Malaiappan-working-folder/dual_ltae_s2_ablation/runs/ablation_ltae_s2_only_10ep_20261127-234246`
- Final epoch: 9
- Best Macro F1 @ 60d: epoch 8, Macro60=0.439, Binary60=0.450

| Metric | Baseline | TESSERA S2 | TESSERA S1+S2 | L-TAE S2-only | Dual L-TAE S1+S2 | S1 Gain (Dual - S2) |
|---|---:|---:|---:|---:|---:|---:|
| Binary 14d | 0.117 | 0.170 | 0.207 | **0.210** | 0.223 | +0.013 |
| Binary 30d | 0.178 | 0.239 | 0.307 | **0.300** | 0.330 | +0.030 |
| Binary 60d | 0.352 | 0.371 | 0.458 | **0.451** | 0.500 | +0.049 |
| Binary 365d | 0.627 | 0.557 | 0.679 | **0.658** | 0.680 | +0.022 |
| Macro 14d | 0.125 | 0.173 | 0.222 | **0.194** | 0.192 | -0.002 |
| Macro 30d | 0.173 | 0.231 | 0.315 | **0.284** | 0.309 | +0.025 |
| Macro 60d | 0.314 | 0.386 | 0.425 | **0.425** | 0.473 | +0.048 |
| Macro 365d | 0.504 | 0.540 | 0.579 | **0.567** | 0.616 | +0.049 |
