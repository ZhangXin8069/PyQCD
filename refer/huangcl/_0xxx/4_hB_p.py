#!/public/home/huangcl/.venv/bin/python
"""比较同一组态不同动量和 zt 的 hB.

输入:
    - 01_data/<conf_short>/P<P>/zt<zt>/hB.npy (para: sample, z)
输出:
    - 01_data/<conf_short>/hB.npz, 字段名为动量值 (para: sample, z)
    - 02_fig_rep/<conf_short>/hB_p_<conf_short>.png
"""

import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar  # noqa: E402  # type: ignore
from output_tools import save_npz  # noqa: E402  # type: ignore
from fh_params import FH_PARAMS  # noqa: E402  # type: ignore


def init() -> tuple[str, list[list[int]]]:
    """初始化组态和动量、zt 组合.

    输出:
    -----
    conf_short: 组态短名.
    p_zt_list: 动量和 zt 组合列表.
    """

    CONF_SHORT = "c24p29"
    # CONF_SHORT = "c32p29"
    # CONF_SHORT = "e32p29"
    # CONF_SHORT = "f32p30"
    # CONF_SHORT = "h48p32"

    return CONF_SHORT, [
        [mom, params["z_turn"]]
        for mom, params in FH_PARAMS[CONF_SHORT].items()
    ]


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    conf_short, p_zt_list = init()
    hB_data = {}
    hB_dict = {}
    for mom, zt in p_zt_list:
        data_path = (
            here.parent / "01_data" / conf_short / f"P{mom}"
            / f"zt{zt}" / "hB.npy")
        # para: sample, z
        hB = np.load(data_path)
        hB_dict[mom] = hB
        z = np.arange(hB.shape[1], dtype=float)
        mom_gev = calc_momentum_GeV(mom, conf_short)
        hB_data[f"P={mom_gev:.2f} GeV"] = (
            z, hB.mean(axis=0), sem(hB))
        print(f"loaded hB: {data_path}, shape={hB.shape}")

    hB_path = here.parent / "01_data" / conf_short / "hB.npz"
    save_npz(
        hB_path, name="hB", **{str(mom): hB for mom, hB in hB_dict.items()})

    fig_dir = here.parent / "02_fig_rep" / conf_short
    figure_path = fig_dir / f"hB_p_{conf_short}.png"
    plot_errbar(
        hB_data, figure_path,
        xlabel="z/a", ylabel="hB",
        xlim=[-0.5, 17.5], ylim=[-0.05, 0.6],
        show_xgrid=True, show_ygrid=True, x_offset=0.15,
        title=f"bare matrix, {conf_short}",
    )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
