#!/public/home/huangcl/.venv/bin/python

# test3a
"""基于 ratio 计算 feyn-hell 变换并保存结果."""


import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from output_tools import save_npy  # noqa: E402  # type: ignore
from feyn_hell_tools import calc_fh  # noqa: E402  # type: ignore
from fit_ranges import FH_NEX  # noqa: E402  # type: ignore


@dataclass
class CalcConfig:
    """fh 变换相关的配置和路径."""
    conf_short: str
    p: int                  # 动量大小 (正值)
    max_nex: int            # nex 的最大值, 计算 all nex in [0, max_nex]
    ratio_path: Path        # ratio 数据文件路径
    fh_dir: Path            # fh 结果保存目录


def init() -> list[CalcConfig]:
    """
    初始化 fh 变换分析的参数和路径.

    输出:
    -----
    Calc_list: 各动量对应的 CalcConfig 实例列表.
    """
    # CONF_SHORT = "c24p29"
    # CONF_SHORT = "c32p29"
    # CONF_SHORT = "e32p29"
    # CONF_SHORT = "f32p30"
    CONF_SHORT = "h48p32"
    MOM_LIST = [0]
    # MOM_LIST = [0, 2, 3, 4]

    Calc_list = []
    for mom in MOM_LIST:
        max_nex = FH_NEX[CONF_SHORT][mom]
        Calc_list.append(CalcConfig(
            conf_short=CONF_SHORT,
            p=mom,
            max_nex=max_nex,
            ratio_path=(here.parents[1] / "07_self_ratio_v2" / "01_data"
                        / CONF_SHORT / f"P{mom}" / "ratio.npy"),
            fh_dir=(here.parent / "01_data" / CONF_SHORT / f"P{mom}"),
        ))
    return Calc_list


if __name__ == "__main__":
    t_total_begin = time.perf_counter()
    Calc_list = init()
    pf = importlib.import_module("4_plot_fh")

    for Calc in Calc_list:
        print(f"conf_short: {Calc.conf_short}, P: {Calc.p}, "
              f"max_nex: {Calc.max_nex}")

        # para: sample, dt, dtau, z
        ratio = np.load(Calc.ratio_path)
        print(f"loaded ratio: {Calc.ratio_path}, shape={ratio.shape}")

        # para: sample, nex, dt, z
        all_fh = np.stack(
            [calc_fh(ratio, nex) for nex in range(Calc.max_nex + 1)], axis=1)

        save_npy(Calc.fh_dir / "fh.npy", all_fh, name="fh")
        pf.plot_fh(Calc.conf_short, Calc.p)
        pf.plot_fh_all_z(Calc.conf_short, Calc.p)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
