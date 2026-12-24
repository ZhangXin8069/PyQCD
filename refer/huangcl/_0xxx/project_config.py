#!/usr/bin/env python3
"""当前项目的参数和路径配置.

选用的组态和计算的 dt.
distillation 计算时使用组态的全部 eigen vector, 本征矢数目由 vvv 的形状自动得到.
"""

import sys


sys.path.append(str("/public/home/huangcl/06_deuteron_gluon_pdf/98_tools"))
from distillation_tools import (  # noqa: E402  # type: ignore
    get_eigvec_dir,
    get_momsmear_info,
)

# 正式计算: 结果写到收缩数据根目录下.
RESULT_ROOT = "/public/home/huangcl/00_data/00_NP_2pt/cg5gt"

# 测试计算: 结果写在 py_dir/../test 下.
# from pathlib import Path  # noqa: E402
# RESULT_ROOT = str(Path(__file__).resolve().parents[1] / "test")

RUN_CONFIG = {
    "c24p29": {
        "N_dt": 24,
    },
    "c32p29": {
        "N_dt": 24,
    },
}


def get_project_config(conf_short, conf_id, dir, mom):
    """
    根据 conf_short, conf_id 和核子动量方向和大小返回项目参数及完整路径.

    参数:
    -----
    conf_short: 组态短名.
    conf_id: 组态编号.
    dir: 核子动量方向, 取 "x", "y" 或 "z".
    mom: 核子动量大小 (带符号), 只有 dir 方向的分量非零.

    输出:
    -----
    project_config: 包含 N_dt, eigvec_dir, result_dir, p_nucl, smear_momentum, peram_dir.

    说明: 核子动量只有 dir 方向的分量非零, 其符号由 mom 的正负决定; 涂抹动量大小
    固定为组态的 mom_smear_size, 方向与核子动量相反; 涂抹 peram 子目录名和结果目录
    标记由 convert_mom_smear_convention 按方向, 符号和大小统一生成.
    """

    run_config = RUN_CONFIG[conf_short]

    # 核子动量只有 dir 方向的分量非零, 其符号由 mom 的正负决定.
    axis_names = ("x", "y", "z")
    if dir not in axis_names:
        raise ValueError(f"unknown dir: {dir}")
    axis = axis_names.index(dir)
    p_nucl = [mom if i == axis else 0 for i in range(3)]

    mom_sign = 1 if mom > 0 else -1

    eigvec_dir = get_eigvec_dir(conf_short, conf_id)
    peram_dir, result_subdir, smear_momentum = get_momsmear_info(
        conf_short, conf_id, dir, mom_sign
    )
    result_dir = f"{RESULT_ROOT}/{result_subdir}/{conf_short}/{conf_id}"

    return {
        "N_dt": run_config["N_dt"],
        "eigvec_dir": eigvec_dir,
        "result_dir": result_dir,
        "p_nucl": p_nucl,
        "smear_momentum": smear_momentum,
        "peram_dir": peram_dir,
    }
