#!/bin/bash
#SBATCH --job-name=C24-conn-e60
#SBATCH --partition=na100-ins
#SBATCH --reservation=sush_259
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-smx-80gb:1
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-99
#SBATCH --chdir=/public/home/sush/distillation/pion_form_factor
#SBATCH --output=/public/home/sush/distillation/pion_form_factor/sbatch_log/C24P29.connected.na100-ins.%A_%a.out

# To check access on an allocated node, use sbatch --array=0 --time=00:02:00
# submit.C24P29.connected.na100-ins.sh --probe-only

set -euo pipefail

task=${SLURM_ARRAY_TASK_ID:?Use sbatch to submit this script}
(( task >= 0 && task < 100 ))
low_conf=$((10000 + 200 * task))
high_conf=$((30000 + 200 * task))
beegfs_root=/beegfs/group-bak/lqcd/sush/perambulators
nexdata_root=/nexdata/project/lqcd/sush/perambulators
ensemble=beta6.20_mu-0.2770_ms-0.2400_L24x72
peram_tag='e50_s[100, 200, 300, 500, 800]_[20, 20, 20, 20, 20]_[10, 10, 10, 10, 10]_BI_n500_V1_stout_smear_20_0.12.npy'
sample="$beegfs_root/$ensemble/light/$low_conf/t000_$peram_tag"

if timeout 30 dd if="$sample" bs=6 count=1 iflag=fullblock status=none |
        cmp -s - <(printf '\223NUMPY'); then
    beegfs_readable=1
    printf 'BeeGFS readable on %s: %s\n' "$(hostname)" "$sample"
else
    beegfs_readable=0
    printf 'BeeGFS read failed on %s: %s\n' "$(hostname)" "$sample"
fi

case "${1:-}" in
    --probe-only) exit 0 ;;
    '') ;;
    *) printf 'Usage: sbatch %s [--probe-only]\n' "$0" >&2; exit 2 ;;
esac

cupy_env=/public/home/sush/anaconda3/envs/cupy3.10
cuda_toolkit=/public/spack/opt/spack/linux-centos7-cascadelake/gcc-10.3.0/cuda-11.8.0-tow4ykoehrnpxedkp2r5ku2akrgmlqsv
mpich_lib=/public/home/sush/mpi/mpich-4.2.0/mpich_install/lib
export CUDA_PATH="$cuda_toolkit"
export LD_LIBRARY_PATH="$mpich_lib:$cuda_toolkit/targets/x86_64-linux/lib:$cupy_env/lib:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" UCX_TLS=self
unset PYTHONHOME PYTHONPATH

scratch=$(mktemp -d "$PWD/.C24P29-connected-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" CUPY_CACHE_DIR="$scratch/cupy" MPLCONFIGDIR="$scratch/matplotlib"

run_connected() {
    local conf=$1 peram_root=$2
    printf '%s config=%s peram_root=%s\n' "$(date -Is)" "$conf" "$peram_root"
    C24P29_PERAM_ROOT="$peram_root" srun --mpi=none --ntasks=1 --cpu-bind=cores \
        "$cupy_env/bin/python" -u - "$conf" <<'PYTHON'
from pathlib import Path
import sys

import cupy

program = Path("contraction.block.cupy.compensation.C24P29.py").resolve()
sys.path.insert(0, str(program.parent))
sys.path.insert(0, str(program.parent.parent))
import function_contraction as fc


def get_single_rank_data(data, mdtype, root=0, axis=0):
    # Match the multi-rank Gather convention, which prepends the rank axis.
    if root != 0:
        raise ValueError(f"Unexpected MPI root {root} for a single rank")
    if mdtype == "Gather":
        return data[None, ...]
    if mdtype in ("TScatter", "TGather", "Bcast"):
        return data
    raise ValueError(f"Unsupported single-rank operation {mdtype!r}")


if fc.getMPISize() != 1 or cupy.cuda.runtime.getDeviceCount() != 1:
    raise RuntimeError("This launcher requires one MPI rank and one visible GPU")

# Adapt initialization and output in memory. The contraction equations, weights
# and input files are used as written in the original Python program.
code = program.read_text()
gamma_call = "    indices, matrices, _, _ = PFF_Mom_to_gamma_new(directions, allow_t=False)"
gpu_vertex = "eigen = corr_eigvecs(Nx = Nx, backend = backend.__name__)"
momentum_group = "    mom_groups.append((mom_slice, indices, matrices))"
edits = {
    "grid_size = [1, 1, 1, 24]": "grid_size = [1, 1, 1, 1]",
    gamma_call: "    set_backend('numpy')\n" + gamma_call
                + "\n    set_backend('cupy')\n    matrices = backend.asarray(matrices)",
    gpu_vertex: gpu_vertex + "\nweight_2 = backend.asarray(weight_2)",
    momentum_group: (
        "    # Bound the single-GPU workspace while preserving the momentum order.\n"
        "    for start in range(0, len(directions), 2):\n"
        "        stop = min(start + 2, len(directions))\n"
        "        sub_slice = slice(mom_slice.start + start, mom_slice.start + stop)\n"
        "        mom_groups.append((sub_slice, indices[start:stop], matrices[start:stop]))"
    ),
    "/pion_form_factor/result_compensation/": "/pion_form_factor/result_compensation_cupy/",
}
for original, replacement in edits.items():
    if code.count(original) != 1:
        raise RuntimeError(f"Unexpected program version, check {original!r}")
    code = code.replace(original, replacement, 1)

fc.get_mpi_data = get_single_rank_data
sys.argv = [str(program), sys.argv[1]]
exec(compile(code, str(program), "exec"), {"__name__": "__main__", "__file__": str(program)})
PYTHON
}

run_connected "$high_conf" "$nexdata_root"
if (( beegfs_readable )); then
    run_connected "$low_conf" "$beegfs_root"
fi
