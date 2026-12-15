#!/bin/bash
# SC 集群 PyQCD 作业模板（kshctest = CPU / kshdtest01 = DCU）
#
# 用法：
#   sbatch --partition=kshctest --nodes=1 --ntasks=1 --cpus-per-task=8 \
#          --time=01:00:00 -o data/tmp/cpu-%j.log scnq_job_template.sh cpu
#   sbatch --partition=kshdtest01 --nodes=1 --ntasks=1 --cpus-per-task=8 \
#          --gres=dcu:1 --time=00:40:00 -o data/tmp/dcu-%j.log scnq_job_template.sh dcu
set -u

MODE=${1:-cpu}
REPO=${REPO:-$HOME/PyQCD}
cd "$REPO" || exit 2

# sbatch 不读 ~/.bashrc：显式激活 conda。
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate base

if [ "$MODE" = "dcu" ]; then
    # env.sh 提供 DTK / CUDA 兼容层 / openssl-1.1 / conda lib
    source "$HOME/env.sh" >/dev/null 2>&1
    TORCH_LIB=$HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/lib
    export LD_LIBRARY_PATH=$TORCH_LIB:${LD_LIBRARY_PATH:-}
    PY=$HOME/quda-build/venv-torch/bin/python
    "$PY" -c "import torch; assert torch.version.hip; print('torch', torch.__version__)" || exit 3
else
    PY=python
fi

export PYQCD_EINSUM_NOTICE=0
export PYQCD_EINSUM_AUTOTUNE=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}

echo "host=$(hostname) mode=$MODE py=$PY nproc=$(nproc) omp=$OMP_NUM_THREADS"
"$PY" -c "import pyqcd.einsum as pe; print('native', pe.build_info().get('native_available'))"

# 在这里替换成实际任务；bench_mixed 是最常用的一档。
"$PY" -m pyqcd.einsum.bench_mixed --case user13 --backend "$( [ "$MODE" = dcu ] && echo torch || echo numpy )" \
      --rounds 3 --json "data/tmp/bench_${MODE}_%j.json"
echo DONE
