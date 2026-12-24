#!/bin/bash -l
#SBATCH --job-name=C24_650e60
#SBATCH --partition=a192c1t
#SBATCH --nodelist=cpu072
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-99
#SBATCH --chdir=/public/home/sush/distillation/pion_form_factor
#SBATCH --output=/public/home/sush/distillation/pion_form_factor/sbatch_log/C24P29.cpu072.%A_%a.out

set -e
module purge
module load hpcx-ompi/2.18.1
set -uo pipefail

# 使用 C12P12 的 Python、NumPy 和 mpi4py。末尾补充同版本 Python 的 pandas 和 pytz。
envdir=/public/home/sush/anaconda3/envs/C12P12
export PATH="$envdir/bin:$PATH"
export LD_LIBRARY_PATH="$envdir/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$envdir/lib/python3.12/site-packages:/public/home/sush/anaconda3/envs/sm90/lib/python3.12/site-packages"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD"
export C24P29_PERAM_ROOT=/nexdata/project/lqcd/sush/perambulators

# 每两个相邻组态共用一对任务，偶数任务跑 bubble，奇数任务跑 connected。
# 每个程序内部一次处理四个动量壳，connected 只算 tsep=18。
task=$SLURM_ARRAY_TASK_ID
first=$((30000 + 400 * (task / 2)))
if (( task % 2 == 0 )); then
    program=mpi.gen
    label=bubble
else
    program=compensation
    label=tsep18
fi

# 单节点回环通信，使用 Slurm 分配的 CPU 集合，避免 Open MPI 二次绑核。
exe="contraction.block.numpy.$program.C24P29.py"
echo "$(date) node=$(hostname) task=$task $label mpi=$(command -v mpirun)"
for conf in "$first" "$((first + 200))"; do
    log="output/C24P29.exact60.$label.$conf.${SLURM_ARRAY_JOB_ID}_$task.log"
    echo "$(date) start $conf $label $log"
    mpirun -np 24 --bind-to none --mca coll basic,self,libnbc,tuned --mca pml ob1 --mca btl self,tcp --mca btl_tcp_if_include lo \
        "$envdir/bin/python" -u "$exe" "$conf" > "$log" 2>&1
    echo "$(date) done $conf $label"
done
