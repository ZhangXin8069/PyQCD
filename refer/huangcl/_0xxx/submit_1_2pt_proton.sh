#!/bin/bash
#SBATCH --job-name=proton_2pt
#SBATCH --partition=gpu-debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=24G
#SBATCH --output=/public/home/huangcl/06_deuteron_gluon_pdf/spt03_proton/proton_2pt_%j.log
#SBATCH --error=/public/home/huangcl/06_deuteron_gluon_pdf/spt03_proton/proton_2pt_%j.log

set -euo pipefail

project_dir="/public/home/huangcl/06_deuteron_gluon_pdf/spt03_proton"
mkdir -p "${project_dir}/test"
source /public/home/huangcl/act_venv3_10.sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "${project_dir}"
mpirun -n 1 python -u "${project_dir}/1_2pt_proton.py"
