# Production QCD einsum benchmark results (2026-12-21, production defaults with tune enabled)

> **CORRECTION 2026-12-21**: The DCU tuned results below were produced BEFORE fixing a tune
> warmup-pruning bug: every subprocess candidate pays ~2.2–2.5 s first-call device init, and
> the old tuner applied `min_wall_ms` pruning during warmup, so every candidate after the
> first eligible `high:greedy` group was pruned on its cold-start call and never timed.
> Example: `original:dp` was recorded as 2526.6 ms (pruned) in the old DCU PJN-A log; after
> the warmup-prune fix (job 132143382, host e08r3n07, `production-benchmark-dcu-complex128-verify-warmupfix-20261221.{json,log}` in this
> directory) the same candidate measured **39.730 ms (ok)** and became the profile winner,
> with `pyqcd:default` steady min 41.316 ms vs old 54.087 ms; `high:branch_1/2/dp` measured
> 60.09/59.93/60.11 ms (old log: 2575–3346 ms cold-start pruned). Old DCU table rows are
> therefore INVALID as tuned results; a full post-fix rerun is required. CPU rows may also
> be affected for small scenes and should be rechecked.
>
> **FULL POST-FIX RERUN COMPLETE**: see `production-benchmark-summary-20261221-rerun.md` and
> `production-benchmark-{cpu,dcu}-{complex128,complex64}-20261221-rerun.{json,log}`
> (jobs 132144768, 132144770, 132144774, 132144778; 10/10 scenes each on CPU/DCU × c128/c64).


All numbers are real measurements produced by the Slurm jobs listed below; raw per-sample timings, host metadata, planner costs, exact shapes, commands and tuned profile rows are in the corresponding JSON files; raw stdout/stderr is in the matching `.log` files in this directory. Profile tables and per-scene record snapshots written by the auto-tune pass are in the matching `*-profiles/` directories. Nothing was estimated or copied from another machine.

## Script and methodology

- Script: `refer/sush/runs/benchmark-production.py` (sha256 `4a922af5237925a618aa852c03d7cdb653e4a10c6494114e1bbbff5f7023a956`).
- **Production defaults are used**: `PYQCD_EINSUM_PROFILE` and `PYQCD_EINSUM_AUTOTUNE` are unset (both default ON); each run uses a fresh `PYQCD_EINSUM_PROFILE_DIR`. The first `pyqcd:default` call per scene therefore performs the real automatic `tune` (default mode `k4o4`, subprocess isolation, default warmup/rounds/timeout), writes `pyqcd.einsum.profile.csv`, and re-executes through the chosen profile row; later calls hit that row. The first call duration (including tune) is reported separately as `first call (+tune)`; steady timings are the round-robin samples after warmup/tune.
- `pyqcd:default`: `pyqcd.einsum.contract(eq, *ops)` with no `profile=False`, no forced kernel/optimizer (`tune=false` runtime default route is `mixed + optimize=dp` before/without a profile row; once auto-tune writes a row, the profile winner is used).
- `opt_einsum:expression:<order>`: precompiled `opt_einsum.contract_expression(...)` for every distinct greedy/dp/branch-2 planner path whose planner FLOP cost is within 3x of the cheapest path; planning happens before timing (planning seconds and all planner costs are recorded in JSON). Identical paths are deduplicated; paths >3x planner cost are recorded as excluded.
- Operands are deterministic (`numpy.random.default_rng(20261221)`, real+imag standard normal /10) and reused by every candidate; after the first tune/warmup call, timed samples are 2 interleaved rounds. CPU uses numpy (8 threads); DCU uses torch 2.1.0 HIP with `torch.cuda.synchronize()` before/after every call. Accuracy is Frobenius relative diff against an exact same-dtype opt_einsum expression result.
- Production scenes: exact equations and tensor shapes taken from the referenced sush/donghx production code; provenance is stored in each scene JSON.

## Result files

| platform / dtype | Slurm job(s) | host(s) | JSON | log(s) | JSON sha256 |
|---|---|---|---|---|---|
| CPU / complex128 | 132131077 | a02r3n02 | `production-benchmark-cpu-complex128-20261221.json` | `production-benchmark-cpu-complex128-20261221.log` | `58792c0afb55cd02b0c9ee45222fff7a785db25e8d6b22abdb36a5effec2fc56` |
| CPU / complex64 | 132131809 | a13r3n02 | `production-benchmark-cpu-complex64-20261221.json` | `production-benchmark-cpu-complex64-20261221.log` | `3f860633c56658febb87818eb33a1317a96d19ff2f7808404de851c897a863cc` |
| DCU(torch HIP) / complex128 | 132131083, 132139319 | e08r3n18, j09r1n02 | `production-benchmark-dcu-complex128-20261221.json` | `production-benchmark-dcu-complex128-20261221.log`, `production-benchmark-dcu-complex128-flowed-20261221.log` | `c9b26d120500d021dede3f06807a1786a23203f15a20f5b957133a1dcfa002af` |
| DCU(torch HIP) / complex64 | 132138496 | e10r3n12 | `production-benchmark-dcu-complex64-20261221.json` | `production-benchmark-dcu-complex64-20261221.log` | `a2f6411166106391770359efa2f7d336d57818e309358aee100efc3bc3dc7f89` |

## Measured tuned production results

`tuned profile` is the actual `pyqcd.einsum.profile.csv` winner for that exact key (kernel:optimize); `first call (+tune)` is the first call wall time including the automatic tune; `pyqcd tuned min/med` is the steady-state minimum/median after the profile hit. `speedup = best opt_einsum expression min / pyqcd tuned min` (>1 means pyqcd faster). `rel` is pyqcd tuned vs exact same-dtype opt_einsum reference.

### CPU / complex128 — job(s) 132131077 on a02r3n02

| scene | ops / input MiB | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | 11 / 92.8 | original:branch_2 (2413.571 ms) | 115.4 | 2357.395 / 2402.957 | `branch-2` | 2400.712 / 2404.166 | 1.02x | 3.102e-15 |
| `sush_pjn3pt_u3_b` | 11 / 92.8 | high:greedy (2766.368 ms) | 181.6 | 3038.430 / 3131.610 | `dp` | 6404.792 / 6487.015 | 2.11x | 1.087e-14 |
| `sush_pjn3pt_u3_c` | 11 / 92.8 | high:greedy (2780.219 ms) | 113.2 | 2820.701 / 2978.114 | `greedy` | 3613.342 / 3617.569 | 1.28x | 1.241e-14 |
| `sush_pjn3pt_u3_d` | 11 / 92.8 | high:greedy (2809.703 ms) | 111.5 | 2771.088 / 2909.342 | `greedy` | 3438.408 / 3532.233 | 1.24x | 1.783e-14 |
| `sush_block3pt_comp` | 9 / 27.3 | high:greedy (63.344 ms) | 11.6 | 71.032 / 93.066 | `branch-2` | 72.355 / 75.191 | 1.02x | 2.841e-15 |
| `sush_charm2pt_scalar` | 6 / 5.2 | high:greedy (10.057 ms) | 8.7 | 12.540 / 15.974 | `greedy` | 11.722 / 11.975 | 0.93x | 5.953e-16 |
| `sush_charm2pt_mu` | 6 / 22.1 | high:greedy (70.141 ms) | 11.1 | 69.596 / 72.748 | `dp` | 70.371 / 72.036 | 1.01x | 1.444e-15 |
| `sush_bubble_mu` | 3 / 41.5 | high:greedy (7.605 ms) | 8.3 | 8.192 / 10.549 | `greedy` | 46.479 / 54.485 | 5.67x | 2.588e-15 |
| `sush_runs_u16` | 16 / 45.6 | high:greedy (7643.429 ms) | 443.7 | 7105.273 / 7610.053 | `dp` | 15723.772 / 16389.280 | 2.21x | 4.809e-15 |
| `donghx_flowed_seq` | 2 / 732.4 | none (no profile row; default fallback) | 588.6 | 12227.404 / 12431.719 | `greedy` | 20084.480 / 20277.600 | 1.64x | 4.015e-07 |

### CPU / complex64 — job(s) 132131809 on a13r3n02

| scene | ops / input MiB | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | 11 / 46.4 | original:branch_2 (1621.114 ms) | 48.0 | 1593.292 / 1611.264 | `branch-2` | 1563.739 / 1580.040 | 0.98x | 8.956e-07 |
| `sush_pjn3pt_u3_b` | 11 / 46.4 | high:greedy (1260.798 ms) | 105.5 | 1367.700 / 1665.432 | `dp` | 5392.667 / 5422.806 | 3.94x | 1.190e-06 |
| `sush_pjn3pt_u3_c` | 11 / 46.4 | high:branch_1 (1276.081 ms) | 35.5 | 1270.004 / 1297.464 | `greedy` | 1398.670 / 1410.547 | 1.10x | 8.084e-06 |
| `sush_pjn3pt_u3_d` | 11 / 46.4 | high:greedy (1248.701 ms) | 29.8 | 1264.596 / 1276.980 | `greedy` | 1353.397 / 1421.404 | 1.07x | 7.510e-06 |
| `sush_block3pt_comp` | 9 / 13.7 | high:greedy (32.418 ms) | 6.4 | 42.295 / 42.632 | `branch-2` | 42.125 / 43.551 | 1.00x | 1.031e-06 |
| `sush_charm2pt_scalar` | 6 / 2.6 | high:greedy (5.742 ms) | 5.2 | 5.133 / 5.203 | `greedy` | 5.007 / 5.255 | 0.98x | 5.305e-07 |
| `sush_charm2pt_mu` | 6 / 11.1 | high:greedy (33.626 ms) | 4.5 | 33.120 / 33.397 | `dp` | 30.807 / 31.098 | 0.93x | 9.560e-07 |
| `sush_bubble_mu` | 3 / 20.8 | high:greedy (4.073 ms) | 3.4 | 4.401 / 4.411 | `greedy` | 10.339 / 10.578 | 2.35x | 1.361e-06 |
| `sush_runs_u16` | 16 / 22.8 | high:greedy (2970.151 ms) | 180.2 | 3035.295 / 3106.057 | `dp` | 13733.071 / 13800.170 | 4.52x | 2.189e-06 |
| `donghx_flowed_seq` | 2 / 366.2 | original:branch_1 (8974.355 ms) | 160.0 | 8906.219 / 9065.465 | `greedy` | 8917.936 / 8920.973 | 1.00x | 0.000e+00 |

### DCU(torch HIP) / complex128 — job(s) 132131083, 132139319 on e08r3n18, j09r1n02

| scene | ops / input MiB | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | 11 / 92.8 | high:greedy (53.306 ms) | 317.3 | 54.087 / 57.310 | `dp` | 29.701 / 29.817 | 0.55x | 2.278e-14 |
| `sush_pjn3pt_u3_b` | 11 / 92.8 | high:greedy (89.336 ms) | 440.6 | 89.824 / 89.951 | `dp` | 48.335 / 50.690 | 0.54x | 2.249e-14 |
| `sush_pjn3pt_u3_c` | 11 / 92.8 | high:greedy (88.672 ms) | 265.2 | 89.538 / 89.622 | `dp` | 50.630 / 50.675 | 0.57x | 2.795e-14 |
| `sush_pjn3pt_u3_d` | 11 / 92.8 | high:greedy (84.988 ms) | 533.8 | 85.563 / 85.863 | `dp` | 48.482 / 48.513 | 0.57x | 2.434e-14 |
| `sush_block3pt_comp` | 9 / 27.3 | high:greedy (11.497 ms) | 226.8 | 12.087 / 12.376 | `dp` | 3.433 / 3.446 | 0.28x | 2.540e-15 |
| `sush_charm2pt_scalar` | 6 / 5.2 | high:greedy (20.157 ms) | 401.7 | 20.451 / 20.472 | `greedy` | 1.443 / 1.553 | 0.07x | 1.177e-14 |
| `sush_charm2pt_mu` | 6 / 22.1 | high:greedy (79.942 ms) | 238.5 | 80.326 / 80.753 | `greedy` | 5.447 / 5.466 | 0.07x | 1.542e-14 |
| `sush_bubble_mu` | 3 / 41.5 | high:greedy (51.989 ms) | 261.6 | 52.480 / 52.658 | `greedy` | 17.189 / 17.286 | 0.33x | 2.282e-14 |
| `sush_runs_u16` | 16 / 45.6 | high:greedy (107.282 ms) | 243.5 | 107.726 / 107.840 | `branch-2` | 73.160 / 73.988 | 0.68x | 9.973e-15 |
| `donghx_flowed_seq` | 2 / 732.4 | original:greedy (625.088 ms) | 210.2 | 625.829 / 629.055 | `greedy` | 625.009 / 625.020 | 1.00x | 0.000e+00 |

### DCU(torch HIP) / complex64 — job(s) 132138496 on e10r3n12

| scene | ops / input MiB | tuned profile | first call (+tune) s | pyqcd tuned min / med ms | opt_einsum best | opt min / med ms | speedup | rel |
|---|---:|---|---:|---:|---|---:|---:|---:|
| `sush_pjn3pt_u3_a` | 11 / 46.4 | high:greedy (23.768 ms) | 129.5 | 24.157 / 27.478 | `dp` | 11.216 / 11.537 | 0.46x | 7.037e-06 |
| `sush_pjn3pt_u3_b` | 11 / 46.4 | high:greedy (70.822 ms) | 112.3 | 71.402 / 71.433 | `dp` | 23.135 / 23.144 | 0.32x | 6.576e-06 |
| `sush_pjn3pt_u3_c` | 11 / 46.4 | high:greedy (70.901 ms) | 118.0 | 71.163 / 71.319 | `dp` | 23.238 / 23.253 | 0.33x | 8.262e-06 |
| `sush_pjn3pt_u3_d` | 11 / 46.4 | high:greedy (68.134 ms) | 127.2 | 68.967 / 69.186 | `dp` | 23.244 / 23.255 | 0.34x | 9.669e-06 |
| `sush_block3pt_comp` | 9 / 13.7 | high:greedy (1.550 ms) | 109.0 | 1.830 / 1.872 | `branch-2` | 1.459 / 1.468 | 0.80x | 1.292e-06 |
| `sush_charm2pt_scalar` | 6 / 2.6 | high:greedy (1.601 ms) | 117.0 | 1.920 / 1.978 | `greedy` | 0.694 / 0.704 | 0.36x | 3.125e-06 |
| `sush_charm2pt_mu` | 6 / 11.1 | high:greedy (5.821 ms) | 113.6 | 6.112 / 6.113 | `greedy` | 1.923 / 1.953 | 0.31x | 1.160e-05 |
| `sush_bubble_mu` | 3 / 20.8 | high:greedy (52.434 ms) | 120.7 | 52.248 / 52.456 | `greedy` | 5.350 / 5.397 | 0.10x | 4.337e-06 |
| `sush_runs_u16` | 16 / 22.8 | high:greedy (46.180 ms) | 114.8 | 46.545 / 46.956 | `branch-2` | 34.631 / 34.896 | 0.74x | 5.105e-06 |
| `donghx_flowed_seq` | 2 / 366.2 | high:greedy (102.040 ms) | 116.9 | 102.223 / 102.668 | `greedy` | 100.288 / 100.290 | 0.98x | 0.000e+00 |

## Scene provenance

| scene | equation | provenance |
|---|---|---|
| `sush_pjn3pt_u3_a` | `eifj,okpl,ambn,cgdh,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL` | refer/sush/_distillation/contraction.PJN.3pt.numpy.py:151 (beta6.308_mu-0.2510_ms-0.2170_L32x64; Nev_src=100, Nev_link=400, Mom block of 3 momenta, link_max=0, 4x4 gamma matrices) |
| `sush_pjn3pt_u3_b` | `eifj,okpl,agbh,cmdn,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL` | refer/sush/_distillation/contraction.PJN.3pt.numpy.py:159 (same L32x64 production shapes; second Wick contraction variant) |
| `sush_pjn3pt_u3_c` | `ekfl,oipj,ambn,cgdh,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL` | refer/sush/_distillation/contraction.PJN.3pt.numpy.py:167 (same L32x64 production shapes; third Wick contraction variant) |
| `sush_pjn3pt_u3_d` | `ekfl,oipj,agbh,cmdn,ce,Gmo,gi,bdf,MLnp,Mhjl,ka->MGL` | refer/sush/_distillation/contraction.PJN.3pt.numpy.py:175 (same L32x64 production shapes; fourth Wick contraction variant) |
| `sush_block3pt_comp` | `manb,gehf,codp,bd,Mfn,Mph,ac,MGem,MGog->MG` | refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:231 (Nev_src=100, Nev_curr=400, Nev block M=50, L32x64 production) |
| `sush_charm2pt_scalar` | `manb,cedf,bd,fn,ac,em->` | refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:169 (Nev_src=100, 4x4 gamma matrices, scalar 2pt contraction) |
| `sush_charm2pt_mu` | `manb,cedf,bd,Mfn,ac,MFem->MF` | refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:183 (Nev_curr=400, Nev_src=100, 1 momentum in Mom_link, 4 currents) |
| `sush_bubble_mu` | `menf,Mfn,MKem->MK` | refer/sush/_distillation/contraction.block.numpy.32x64.compensation.copy.py:191 (Nev_curr=400, 1 momentum in Mom_link, 4 currents) |
| `sush_runs_u16` | `ekfl,oupv,iwjx,ambn,cgdh,qsrt,ce,Gmo,Ggi,kq,su,Kbdf,Nnp,Nhj,Mlr,Mtvx->awGKNM` | refer/sush/runs/benchmark-cpu*.py and benchmark-gpu*.py (16-operand user-supplied production contraction; exact shapes) |
| `donghx_flowed_seq` | `tSLnp,tambn->SLpamb` | refer/donghx/_Gradient_Flow_GluonPDF/compare_windows.py:86 and benchmark_gpu.py:97-105 (NE=200, NV=400, L=21, 6 time slices, vertices (t,2,21,400,400), sequential (t,4,4,200,400)) |

Notes: the `opt_einsum` column is the fastest among precompiled non-dominated paths (all planner costs, excluded >3x planners, exact per-round samples, warmup/tune times, host/Python/package versions and commands are in the JSON files). When a tune run produced no usable non-lossy profile winner (e.g. all high/original calls exceeded the default 15 s timeout in one scene), the table records `none (no profile row; default fallback)` rather than inventing a winner. DCU measurements use torch 2.1.0 HIP/ROCm (not CuPy).
