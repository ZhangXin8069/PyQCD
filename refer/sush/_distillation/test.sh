#!/bin/bash

#SBATCH --job-name=Pi_ENV
#SBATCH --array=0
#SBATCH --nodes=1

#SBATCH --error=test_pion_3pt_error
#SBATCH --output=test_pion_3pt_output

##SBATCH --partition=na800-pcie
#SBATCH --partition=a192c1t
##SBATCH --partition=cpu6248R,i72c512g,cpueicc
##SBATCH --partition=cpu-short
##SBATCH --partition=gpu-debug

#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:0

##SBATCH --partition=gpu-debug
##SBATCH --nodes=1
##SBATCH --gpus=1
##SBATCH --cpus-per-task=2
##SBATCH --gres=gpu:1

##SBATCH --begin=now+7hour
##SBATCH --time="2-00:00:00"
##SBATCH --time="4:00:00"
##SBATCH --time="30:00"

#SBATCH -w cpu070

##SBATCH -x cpu054,cpu057,cpu060
##SBATCH --exclusive

# 禁用不需要的传输方式
export UCX_TLS=rc,shm  # 仅使用InfiniBand和共享内存

source /public/home/sush/envs/C12P12
python /public/home/sush/distillation/pion_form_factor/test.py > test.log 2>&1
