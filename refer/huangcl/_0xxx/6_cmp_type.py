#!/public/home/huangcl/.venv/bin/python
"""比较不同 ratio type 的 hB 和拟合 chi2/dof.

输入:
    - 01_data/<conf_short>/P<P>/type<TYPE>/hB.npy
    - 01_data/<conf_short>/P<P>/type<TYPE>/fit_ymean.npz
输出:
    - 02_fig_rep/<conf_short>/P<P>/hB_z_<conf_short>_P<P>.png
    - 02_fig_rep/<conf_short>/P<P>/hB_sem_z_<conf_short>_P<P>.png
    - 02_fig_rep/<conf_short>/P<P>/chi2dof_z_<conf_short>_P<P>.png
"""

import importlib
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from analysis_tools import sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar, plot_scatter  # noqa: E402  # type: ignore


def init() -> tuple[str, int, list[int]]:
    """初始化比较参数.

    输出:
    -----
    conf_short: 组态短名.
    mom: 动量大小.
    typelist: 需要比较的 ratio type 列表.
    """

    CONF_SHORT = "c32p29"
    MOM = 4
    TYPELIST = [0, 1, 2]

    return CONF_SHORT, MOM, TYPELIST


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    conf_short, mom, typelist = init()
    pf = importlib.import_module("4_plot_fh")
    Plot = pf.init(conf_short, mom, typelist[0])

    hB_data = {}
    hB_sem_data = {}
    chi2_data = {}
    for ratio_type in typelist:
        if ratio_type == 2:
            data_dir = (
                here.parents[1] / "08_fh_sr_v2" / "01_data" / conf_short
                / f"P{mom}" / "zt8")
        else:
            data_dir = (
                here.parent / "01_data" / conf_short / f"P{mom}"
                / f"type{ratio_type}")
        hB_path = data_dir / "hB.npy"
        fit_path = data_dir / "fit_ymean.npz"

        # para: sample, z
        hB = np.load(hB_path)
        # para: z
        hB_z = np.arange(hB.shape[1], dtype=float)
        hB_sem_data[f"type{ratio_type}"] = sem(hB)
        hB_data[f"type{ratio_type}"] = (
            hB_z, hB.mean(axis=0), sem(hB))

        # para: z
        fit_ymean = np.load(fit_path)
        chi2dof = fit_ymean["chi2dof"]
        chi2_z = np.arange(chi2dof.shape[0], dtype=float)
        chi2_data[f"type{ratio_type}"] = chi2dof

        print(f"loaded hB: {hB_path}, shape={hB.shape}")
        print(f"loaded fit result: {fit_path}")

    fig_dir = Plot.hB_dir.parent.parent
    pf.plot_errbar(
        hB_data, fig_dir / f"hB_z_{conf_short}_P{mom}.png",
        xlabel="z/a", ylabel="hB",
        xlim=Plot.z_xlim, ylim=Plot.c0_ylim,
        show_xgrid=True, show_ygrid=True,
        title=pf.make_fig_title("bare matrix", conf_short, p=mom),
    )
    pf.plot_scatter(
        hB_z, hB_sem_data,
        fig_dir / f"hB_sem_z_{conf_short}_P{mom}.png",
        xlabel="z/a", ylabel="sem(hB)",
        xlim=Plot.z_xlim, show_grid=True,
        title=pf.make_fig_title("hB SEM", conf_short, p=mom),
    )
    pf.plot_scatter(
        chi2_z, chi2_data,
        fig_dir / f"chi2dof_z_{conf_short}_P{mom}.png",
        xlabel="z/a", ylabel="chi2/dof",
        xlim=Plot.z_xlim, ylim=[0, 2], show_grid=True,
        show_hline=True, hline_y=1,
        title=pf.make_fig_title("chi2/dof", conf_short, p=mom),
    )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
