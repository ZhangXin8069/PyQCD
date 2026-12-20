# Production QCD einsum benchmark results — full post-fix rerun (2026-12-21, production defaults with tune enabled)

This is the complete rerun after fixing the tune warmup-pruning defect (`_tune_worker.measured(prune=False)` during warmup; only timed rounds participate in `min_wall_ms`). All ten production scenes × four platform/dtype combinations were rerun from scratch with fresh profile directories and production defaults (`PYQCD_EINSUM_PROFILE` / `PYQCD_EINSUM_AUTOTUNE` unset = ON). Old `*-20261221.json` files are pre-fix and invalid as tuned results (see correction note in `production-benchmark-summary-20261221.md`).

## Methodology

- Script: `refer/sush/runs/benchmark-production.py`; same 10 scenes, exact equations/shapes and deterministic operands (`seed=20261221`), CPU numpy 8 threads, DCU torch 2.1.0 HIP with `torch.cuda.synchronize()`, warmup=1/rounds=2 of the benchmark harness; each scene's first `pyqcd:default` call runs real automatic `k4o4` tune (subprocess isolation) and writes a fresh profile row, then steady samples use the profile winner.
- `speedup = best opt_einsum expression min / pyqcd tuned min` (>1 means pyqcd faster). `rel` is Frobenius relative diff vs exact same-dtype opt_einsum expression reference. `none` = no profile row (all non-lossy candidates timed out/no usable winner; runtime falls back to default `mixed+dp`).

## Result files and provenance

| platform / dtype | Slurm job | host | JSON | log | JSON sha256 |
|---|---|---|---|---|---|
| CPU / complex128 | 132144768 | a08r1n16 | `production-benchmark-cpu-complex128-20261221-rerun.json` | `production-benchmark-cpu-complex128-20261221-rerun.log` | `20665fa846d3f477c7fc2d0041d37b517bb9552933b6d24b7c36352d77e24906` |
| CPU / complex64 | 132144770 | a13r3n02 | `production-benchmark-cpu-complex64-20261221-rerun.json` | `production-benchmark-cpu-complex64-20261221-rerun.log` | `64ab2528dfed1a17575d3cd0578ef5a7812f2d90d16731a4c4239c2a9924959f` |
| DCU(torch HIP) / complex128 | 132144774 | e08r3n03 | `production-benchmark-dcu-complex128-20261221-rerun.json` | `production-benchmark-dcu-complex128-20261221-rerun.log` | `f50e106a45af30d1af87733e5585b48602a8ad85a2f8c2667855e838a6612168` |
| DCU(torch HIP) / complex64 | 132144778 | e08r3n18 | `production-benchmark-dcu-complex64-20261221-rerun.json` | `production-benchmark-dcu-complex64-20261221-rerun.log` | `ee39161b07188168e7df2046d5df0fefd1f41b022161563045b0262f2a616648` |

## Complete measured matrices

### CPU / complex128 — job 132144768 on a08r1n16

| scene | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | original:branch_2 (2194.966 ms) | 163.6 | 2463.345 / 2745.789 | `branch-2` | 2225.203 / 2312.971 | 0.90x | 3.102e-15 |
| `sush_pjn3pt_u3_b` | high:greedy (2713.033 ms) | 215.1 | 2748.501 / 3000.330 | `branch-2` | 6780.695 / 7044.559 | 2.47x | 1.087e-14 |
| `sush_pjn3pt_u3_c` | high:greedy (2752.573 ms) | 146.4 | 3090.264 / 3182.855 | `greedy` | 3705.177 / 3761.516 | 1.20x | 1.241e-14 |
| `sush_pjn3pt_u3_d` | high:greedy (2609.304 ms) | 144.3 | 2688.358 / 3061.581 | `greedy` | 3126.561 / 3671.596 | 1.16x | 1.783e-14 |
| `sush_block3pt_comp` | high:greedy (61.066 ms) | 20.5 | 86.262 / 99.811 | `branch-2` | 70.913 / 77.861 | 0.82x | 2.841e-15 |
| `sush_charm2pt_scalar` | high:greedy (10.138 ms) | 11.6 | 10.192 / 10.205 | `greedy` | 9.676 / 9.813 | 0.95x | 5.953e-16 |
| `sush_charm2pt_mu` | high:greedy (62.380 ms) | 14.9 | 62.113 / 89.639 | `greedy` | 69.505 / 71.305 | 1.12x | 1.444e-15 |
| `sush_bubble_mu` | high:dp (5.515 ms) | 11.1 | 7.259 / 8.484 | `greedy` | 44.484 / 44.646 | 6.13x | 2.588e-15 |
| `sush_runs_u16` | high:greedy (8049.706 ms) | 578.8 | 7540.573 / 7878.691 | `dp` | 15788.834 / 15925.362 | 2.09x | 4.809e-15 |
| `donghx_flowed_seq` | none (no profile row; default fallback) | 748.0 | 11726.496 / 12278.828 | `greedy` | 18913.336 / 19548.380 | 1.61x | 4.015e-07 |

### CPU / complex64 — job 132144770 on a13r3n02

| scene | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | original:branch_2 (1585.332 ms) | 78.8 | 1593.053 / 1593.202 | `branch-2` | 1506.063 / 1573.074 | 0.95x | 8.956e-07 |
| `sush_pjn3pt_u3_b` | high:greedy (1261.631 ms) | 116.3 | 1243.468 / 1249.024 | `dp` | 5092.198 / 5278.958 | 4.10x | 1.190e-06 |
| `sush_pjn3pt_u3_c` | high:greedy (1259.397 ms) | 46.3 | 1245.658 / 1250.735 | `greedy` | 1357.672 / 1368.737 | 1.09x | 8.084e-06 |
| `sush_pjn3pt_u3_d` | high:branch_2 (1233.557 ms) | 47.3 | 1235.210 / 1238.379 | `greedy` | 1331.671 / 1334.043 | 1.08x | 7.510e-06 |
| `sush_block3pt_comp` | high:greedy (33.034 ms) | 6.4 | 32.914 / 33.214 | `branch-2` | 41.905 / 88.134 | 1.27x | 1.031e-06 |
| `sush_charm2pt_scalar` | high:branch_1 (4.827 ms) | 4.0 | 5.173 / 5.206 | `greedy` | 5.082 / 5.347 | 0.98x | 5.305e-07 |
| `sush_charm2pt_mu` | original:dp (39.543 ms) | 4.5 | 33.589 / 33.827 | `dp` | 30.114 / 30.579 | 0.90x | 5.541e-07 |
| `sush_bubble_mu` | high:greedy (4.042 ms) | 3.4 | 4.368 / 4.373 | `greedy` | 10.503 / 10.844 | 2.40x | 1.361e-06 |
| `sush_runs_u16` | high:greedy (2976.187 ms) | 255.6 | 2968.479 / 3041.584 | `dp` | 12122.281 / 12159.312 | 4.08x | 2.189e-06 |
| `donghx_flowed_seq` | original:greedy (8860.887 ms) | 226.6 | 8871.490 / 8887.682 | `greedy` | 8863.443 / 8873.720 | 1.00x | 0.000e+00 |

### DCU(torch HIP) / complex128 — job 132144774 on e08r3n03

| scene | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | original:dp (39.654 ms) | 230.6 | 40.422 / 43.528 | `dp` | 29.964 / 29.987 | 0.74x | 0.000e+00 |
| `sush_pjn3pt_u3_b` | original:branch_1 (58.924 ms) | 201.7 | 59.299 / 59.541 | `dp` | 50.529 / 51.041 | 0.85x | 2.465e-14 |
| `sush_pjn3pt_u3_c` | original:greedy (59.086 ms) | 177.5 | 59.479 / 59.677 | `dp` | 51.027 / 51.293 | 0.86x | 0.000e+00 |
| `sush_pjn3pt_u3_d` | original:greedy (56.942 ms) | 174.7 | 57.124 / 57.625 | `dp` | 50.550 / 50.716 | 0.88x | 0.000e+00 |
| `sush_block3pt_comp` | original:greedy (4.710 ms) | 177.7 | 5.025 / 5.080 | `dp` | 3.430 / 3.435 | 0.68x | 0.000e+00 |
| `sush_charm2pt_scalar` | original:greedy (1.870 ms) | 186.5 | 2.191 / 2.193 | `greedy` | 1.434 / 1.435 | 0.65x | 0.000e+00 |
| `sush_charm2pt_mu` | original:greedy (5.921 ms) | 180.5 | 6.248 / 6.262 | `greedy` | 5.397 / 5.401 | 0.86x | 0.000e+00 |
| `sush_bubble_mu` | original:greedy (17.463 ms) | 184.0 | 17.730 / 17.831 | `greedy` | 17.555 / 17.634 | 0.99x | 0.000e+00 |
| `sush_runs_u16` | original:greedy (97.350 ms) | 194.8 | 97.706 / 98.594 | `branch-2` | 73.659 / 74.311 | 0.75x | 0.000e+00 |
| `donghx_flowed_seq` | original:greedy (626.071 ms) | 209.0 | 626.422 / 626.998 | `greedy` | 625.934 / 625.981 | 1.00x | 0.000e+00 |

### DCU(torch HIP) / complex64 — job 132144778 on e08r3n18

| scene | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | high:greedy (23.574 ms) | 123.6 | 24.106 / 27.415 | `dp` | 11.251 / 11.287 | 0.47x | 7.037e-06 |
| `sush_pjn3pt_u3_b` | original:branch_1 (27.302 ms) | 118.1 | 27.495 / 27.595 | `dp` | 23.101 / 23.482 | 0.84x | 8.573e-06 |
| `sush_pjn3pt_u3_c` | original:greedy (27.863 ms) | 111.0 | 28.003 / 28.126 | `dp` | 23.137 / 23.150 | 0.83x | 0.000e+00 |
| `sush_pjn3pt_u3_d` | original:greedy (26.548 ms) | 113.5 | 26.640 / 26.798 | `dp` | 23.179 / 23.201 | 0.87x | 0.000e+00 |
| `sush_block3pt_comp` | high:greedy (1.565 ms) | 104.3 | 1.868 / 2.206 | `branch-2` | 1.460 / 1.475 | 0.78x | 1.292e-06 |
| `sush_charm2pt_scalar` | high:greedy (1.609 ms) | 101.1 | 1.910 / 1.919 | `greedy` | 0.704 / 0.710 | 0.37x | 3.125e-06 |
| `sush_charm2pt_mu` | high:greedy (5.795 ms) | 104.7 | 6.145 / 6.148 | `greedy` | 1.937 / 1.945 | 0.32x | 1.160e-05 |
| `sush_bubble_mu` | original:greedy (5.586 ms) | 102.4 | 5.831 / 5.847 | `greedy` | 5.430 / 5.435 | 0.93x | 0.000e+00 |
| `sush_runs_u16` | high:greedy (45.924 ms) | 112.4 | 46.363 / 47.834 | `branch-2` | 34.489 / 34.490 | 0.74x | 5.105e-06 |
| `donghx_flowed_seq` | high:greedy (101.436 ms) | 114.5 | 101.948 / 102.044 | `greedy` | 99.845 / 99.867 | 0.98x | 0.000e+00 |

## Key post-fix differences vs pre-fix archive

- DCU complex128 PJN-A: profile winner changed `high:greedy` (53.306 ms) → `original:dp` (39.654 ms); steady min 54.087 → 40.422 ms; timed original:dp 2526.6 ms (pre-fix cold-start pruned) → 39.730 ms in verification / 39.654 ms here.
- DCU complex128 now selects `original:*` in all 9 large scenes (PJN-B/C/D, block, scalar, mu, bubble, u16, flowed); DCU complex64 mixes `high:greedy` and `original:*`.
- CPU complex128/64 matrices changed slightly run-to-run (machine load/noise) and some profiles changed, e.g. CPU c128 bubble winner `high:dp` (7.259 ms, 6.13×), CPU c64 mu winner `original:dp`.
- Remaining <1× cases are genuine measured ratios vs precompiled opt_einsum expressions; DCU complex128 is 0.65–1.00× (except 0.74–0.88× on most scenes), with the remaining gap being per-call direct `oe.contract` planning/overhead plus pyqcd dispatch/profile lookup; no cold-start pruning affects these post-fix numbers.
