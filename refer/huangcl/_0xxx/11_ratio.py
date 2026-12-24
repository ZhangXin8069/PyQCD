#!/public/home/huangcl/.venv/bin/python
"""从已保存的 3pt_disc 和 2pt 计算指定 zt 的 ratio 并画图.

输入:
    07_self_ratio_v2/01_data/<conf_short>/P<P>/corr.npz, keys: 3pt_disc, 2pt.

输出:
    当前文件夹/01_data/<conf_short>/P<P>/ratio_zt<zt>.npy.
    当前文件夹/02_fig/<conf_short>/P<P>/ratio_zt<zt>_<conf_short>_P<P>_z<z>.png.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
project_dir = here.parents[1]
sys.path.insert(0, str(project_dir / "98_tools"))
from analysis_tools import calc_momentum_GeV  # noqa: E402  # type: ignore
from output_tools import save_npy  # noqa: E402  # type: ignore
from ratio_tools import (  # noqa: E402  # type: ignore
    calc_c3_divide_c2, plot_ratio_per_z,
)


@dataclass
class RatioConfig:
    """ratio 与画图参数."""
    conf_short: str
    p: int
    z_turn: int
    dt_list: list[int]
    z_list: list[int]
    xlim: list[float]
    ylim: list[float]
    data_dir: Path
    output_data_dir: Path
    fig_dir: Path


def init() -> list[RatioConfig]:
    """
    初始化运行参数.

    输出:
    -----
    Calc: ratio 与画图参数.
    """
    CONF_SHORT = "e32p29"
    MOM = [0, 2, 3, 4]
    PARAMS = {
        "c32p29": {
            0: {"z_turn": 6, "dt_list": list(range(5, 10))},
            2: {"z_turn": 7, "dt_list": list(range(5, 10))},
            3: {"z_turn": 7, "dt_list": list(range(5, 10))},
            4: {"z_turn": 8, "dt_list": list(range(5, 10))},
        },
        "e32p29": {
            0: {"z_turn": 6, "dt_list": list(range(5, 10))},
            2: {"z_turn": 6, "dt_list": list(range(5, 10))},
            3: {"z_turn": 6, "dt_list": list(range(5, 10))},
            4: {"z_turn": 6, "dt_list": list(range(5, 10))},
        },
        "f32p30": {
            0: {"z_turn": 4, "dt_list": list(range(5, 10))},
            2: {"z_turn": 7, "dt_list": list(range(5, 10))},
            3: {"z_turn": 7, "dt_list": list(range(5, 10))},
            4: {"z_turn": 7, "dt_list": list(range(7, 13))},
        },
        "h48p32": {
            0: {"z_turn": 4, "dt_list": list(range(5, 10))},
            2: {"z_turn": 7, "dt_list": list(range(5, 10))},
            3: {"z_turn": 7, "dt_list": list(range(9, 19))},
            4: {"z_turn": 7, "dt_list": list(range(9, 19))},
        },
    }

    YLIM = [-0.1, 0.6]
    # YLIM = [None, None]
    Z_LIST = [0, 1, 2, 3, 4, 5]
    XLIM = [-7, 7]

    return [
        RatioConfig(
            conf_short=CONF_SHORT,
            p=mom,
            z_turn=PARAMS[CONF_SHORT][mom]["z_turn"],
            dt_list=PARAMS[CONF_SHORT][mom]["dt_list"],
            z_list=Z_LIST,
            xlim=XLIM,
            ylim=YLIM,
            data_dir=(project_dir / "07_self_ratio_v2" / "01_data"
                      / CONF_SHORT / f"P{mom}"),
            output_data_dir=here.parent / "01_data" / CONF_SHORT / f"P{mom}",
            fig_dir=here.parent / "02_fig" / CONF_SHORT / f"P{mom}",
        )
        for mom in MOM
    ]


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    for Calc in init():
        print("conf_short:", Calc.conf_short)
        print("P:", Calc.p)
        print("z_turn:", Calc.z_turn)
        print("data dir:", Calc.data_dir)
        print("output data dir:", Calc.output_data_dir)

        data_path = Calc.data_dir / "corr.npz"
        print(f"loading 3pt_disc and 2pt from: {data_path}")
        with np.load(data_path) as data:
            corr3_disc = data["3pt_disc"]
            corr2 = data["2pt"]

        ratio = calc_c3_divide_c2(corr3_disc, corr2)
        ylabel = f"3pt ratio (z_turn={Calc.z_turn})"

        prefix = f"ratio_zt{Calc.z_turn}"
        save_npy(Calc.output_data_dir / f"{prefix}.npy", ratio, name=prefix)

        p_gev = calc_momentum_GeV(Calc.p, Calc.conf_short)
        for _z in Calc.z_list:
            ratio_z = ratio[:, :, :, _z]
            title = (
                f"{prefix}, z={_z}, |P|={p_gev:.3g}GeV, {Calc.conf_short}")
            fig_path = Calc.fig_dir / (
                f"{prefix}_{Calc.conf_short}_P{Calc.p}_z{_z}.png")
            plot_ratio_per_z(
                ratio_z, fig_path, title, ylabel,
                Calc.xlim, Calc.ylim, Calc.dt_list)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
