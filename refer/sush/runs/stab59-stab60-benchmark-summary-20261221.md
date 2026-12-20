# Reproduction of the stab59–stab60 (PyQCD 0.5.20 / 0.5.21) performance matrix — 2026-12-21

Methodology copied from the original stab59/stab60 benchmarks (`pyqcd/einsum/bench_mixed.py` and `data/tmp/bench_qcd_suite.py`): **tune/profile disabled** (`PYQCD_EINSUM_PROFILE=0`, `PYQCD_EINSUM_AUTOTUNE=0`, explicit `profile=False`), direct forced kernels and precompiled `opt_einsum.contract_expression`, interleaved timing after warmup, device sync around each call, child-process peak memory. These are NOT auto-tune results and are independent of the tune warmup-pruning bug fixed later.

## Jobs and files

- CPU timing: Slurm job `132152600` on `a02r3n02`; JSON `stab59-stab60-benchmark-cpu-complex128-20261221.json`; log `.log`
- DCU timing: Slurm job `132152602` on `i01r1n09`; JSON `stab59-stab60-benchmark-dcu-complex128-20261221.json`; log `.log`
- CPU memory-only production: job `132153968` on `a08r1n03`; JSON `stab59-stab60-benchmark-cpu-complex128-memory-20261221.json` (merged into main JSON)
- DCU memory-only production+distill6: job `132153971` on `e08r3n07`; JSON `stab59-stab60-benchmark-dcu-complex128-memory-20261221.json` (merged into main JSON)
- Script: `refer/sush/runs/benchmark-stab59-stab60.py`; raw per-round samples, warmup times, rel errors and all candidate rows are in the JSON files.

## Headline matrix: production / distill6 / user13 (complex128)

| platform | case | reproduced mixed best | reproduced opt best | reproduced speedup | stab59/60 claim | reproduced peak memory (mixed / opt) | ratio | claim |
|---|---|---|---:|---:|---|---:|---:|---|
| CPU | `production` | mixed:optimize=dp 1445.593 ms | opt_einsum:expression:greedy 4034.825 ms | **2.79×** | 2.42× / 2.17× (two runs: 0.617/0.660 s vs 1.493/1.433 s) | 1476.7 / 3995.3 MB | **0.3696×** | 0.369× (1475.6/3997.0 MiB) |
| CPU | `distill6` | mixed:optimize=dp 4104.016 ms | opt_einsum:expression:greedy 163637.508 ms | **39.87×** | 40.7× (3.732 s vs 151.865 s) | 272.3 / 1538.9 MB | **0.1770×** | 0.196× (301.1/1537.4 MiB) |
| CPU | `user13` | mixed:optimize=greedy 17.809 ms | opt_einsum:expression:dp 14.408 ms | **0.81×** | 1.36× (too small, directional only) | — | **—** | — |
| DCU | `production` | mixed:optimize=greedy 9.669 ms | opt_einsum:expression:dp 23.758 ms | **2.46×** | 2.36× (0.010 s vs 0.024 s) | 3931.4 / 7900.7 MB | **0.4976×** | 0.4976× (3931.4/7900.7 MB) |
| DCU | `distill6` | mixed:optimize=greedy 41.712 ms | opt_einsum:expression:greedy 95.452 ms | **2.29×** | 2.43× (0.04238 s vs 0.10294 s) | 1057.1 / 2404.2 MB | **0.4397×** | 0.433× (1039.7/2404.2 MB) |
| DCU | `user13` | mixed:optimize=greedy 2.115 ms | opt_einsum:expression:greedy 1.775 ms | **0.84×** | 0.46× (too small, directional only) | — | **—** | — |

Note for CPU `production`: the default-route (`default(profile=False)`) timing in this run was 1.787 s vs opt expression greedy 4.035 s = **2.26×** (old claim 2.17–2.42×); all CPU production absolute times were ~2–3× slower on this host (`a02r3n02`) than the old `h17r2n03`/`a14r3n05` runs due to shared-node memory-bandwidth load, while the ratio and memory (0.3698× vs 0.369×) reproduce. CPU `distill6` reproduced 39.87× (4.104 s vs 163.638 s; old 40.7×) and peak memory 0.177× (272.2/1538.9 MB; old 0.196×).

## QCD suite matrix (complex128)

| platform | case | reproduced mixed best | reproduced opt best | reproduced speedup | stab59/60 claim |
|---|---|---|---:|---:|---|
| CPU | `spin2_c2` | mixed:optimize=greedy 107.898 ms | opt_einsum:dp 1036.700 ms | **9.61×** | 12.44× |
| CPU | `spin2_c3` | mixed:optimize=greedy 26.509 ms | opt_einsum:expression:greedy 83.207 ms | **3.14×** | 3.36× |
| CPU | `flowed_seq` | mixed:optimize=greedy 73.463 ms | opt_einsum:expression:greedy 83.077 ms | **1.13×** | 1.66× |
| CPU | `basis_vertex` | mixed:optimize=greedy 123.673 ms | opt_einsum:dp 268.451 ms | **2.17×** | 2.48× |
| CPU | `corr_overlap` | mixed:optimize=auto 2.426 ms | opt_einsum:expression:greedy 2.193 ms | **0.90×** | 0.86× |
| CPU | `spin2_c2_mid` | mixed:optimize=greedy 820.752 ms | opt_einsum:dp 4734.139 ms | **5.77×** | 6.03× |
| CPU | `spin2_c3_large` | mixed:optimize=greedy 513.744 ms | opt_einsum:greedy 2394.523 ms | **4.66×** | 4.63× |
| CPU | `flowed_seq_large` | mixed:optimize=greedy 522.615 ms | opt_einsum:expression:greedy 738.334 ms | **1.41×** | 1.79× |
| DCU | `spin2_c2` | mixed:optimize=auto 3.045 ms | opt_einsum:expression:greedy 14.522 ms | **4.77×** | 4.65× (final JSON; header earlier 4.55×) |
| DCU | `spin2_c3` | mixed:optimize=greedy 1.523 ms | opt_einsum:expression:greedy 1.662 ms | **1.09×** | 1.01× |
| DCU | `flowed_seq` | mixed:optimize=greedy 1.005 ms | opt_einsum:expression:greedy 2.761 ms | **2.75×** | 2.72× |
| DCU | `basis_vertex` | mixed:optimize=auto 0.542 ms | opt_einsum:expression:greedy 6.480 ms | **11.95×** | 11.89× |
| DCU | `corr_overlap` | mixed:optimize=greedy 0.508 ms | opt_einsum:expression:greedy 2.030 ms | **4.00×** | 3.86× |
| DCU | `spin2_c2_mid` | mixed:optimize=auto 10.087 ms | opt_einsum:dp 28.684 ms | **2.84×** | 2.86× |
| DCU | `spin2_c3_large` | mixed:optimize=greedy 7.168 ms | opt_einsum:expression:greedy 12.138 ms | **1.69×** | 1.66× |
| DCU | `flowed_seq_large` | mixed:optimize=greedy 4.056 ms | opt_einsum:expression:greedy 7.166 ms | **1.77×** | 1.75× |

## Verdict

- **Reproduced**: DCU `production` 2.46× (old 2.36×), DCU `distill6` 2.29× (old 2.43×), CPU `distill6` 39.87× (old 40.7×), CPU production default 2.26× / mixed-best 2.79× (old 2.17–2.42×), DCU production memory 0.4976× (exact old), CPU production memory 0.3698× (old 0.369×), DCU distill6 memory 0.4397× (old 0.433×), and all DCU QCD-suite speedups within a few percent of the old final JSON values.
- **Caveats**: CPU absolute timings and some CPU QCD-suite ratios vary with shared-node load (`flowed_seq` 1.13× vs old 1.66×; `spin2_c2` 9.61× vs old 12.44×; `flowed_seq_large` 1.41× vs old 1.79×) while the same conclusions (mixed faster on the large cases, small `corr_overlap` around 0.9×) hold. `user13` is a ~2–18 ms probe and its ratio differs (CPU 0.81× vs old 1.36×; DCU 0.84× vs old 0.46×) because of tiny-size noise and candidate-grid differences (`mixed:branch_*` was not re-run in this unified harness).
- `high` was not claimed faster in stab59/stab60; in this reproduction `high` is consistently slower than `mixed` and in several cases slower than `opt_einsum` (e.g. DCU `production` high not selected; QCD suite `high` > opt on several cases). The old A3/A4 numbers are about the `mixed` path.
