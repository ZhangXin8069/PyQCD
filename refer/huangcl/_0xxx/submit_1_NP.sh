#!/bin/bash
#SBATCH --job-name=test_mom_smear
#SBATCH --partition=gpu-debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=24G
#SBATCH --output=_submit.log
#SBATCH --error=_submit.log

set -euo pipefail

# 运行 c32p29 组态 11000 的 1_NP GPU 作业, 程序输出写入组态 log.

func_dir="/public/home/huangcl/06_deuteron_gluon_pdf/spt02_momsmear"
conf_short=c32p29
conf_id=11000
dir=x
mom=4
xp=cupy
conf_dir="${func_dir}/02_conf_info/${conf_short}/${conf_id}"
log_file="${conf_dir}/P${dir}$((2 * mom))_conf${conf_id}.log"

mkdir -p "${conf_dir}"
exec >> "${log_file}" 2>&1

printf '\n\n\n\n\n'
echo "===== start $(date '+%F %T') host=$(hostname) partition=${SLURM_JOB_PARTITION:-NA} job=${SLURM_JOB_ID:-NA} ====="
echo "conf_short=${conf_short} conf_id=${conf_id} dir=${dir} mom=${mom} xp=${xp}"
echo "log_file=${log_file}"

source /public/home/huangcl/act_venv3_10.sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "${func_dir}"
mpirun -n 1 python -u "${func_dir}/1_NP_corr_cg5gt.py" "${conf_short}" "${conf_id}" "${dir}" "${mom}" "${xp}"
echo "===== end $(date '+%F %T') ====="
