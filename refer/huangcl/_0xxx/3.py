#!/public/home/huangcl/.venv3_10/bin/python
"""用 test08 的 z=0 拟合结果和 09_fh_aic 的其他 z 结果恢复 c24p29 p=2,3,4 的 hB, 并画在同一张图."""

import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
project_dir = here.parents[1]
sys.path.insert(0, str(project_dir / "98_tools"))
from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar1  # noqa: E402  # type: ignore
from output_tools import save_npy  # noqa: E402  # type: ignore

# 用户可修改参数.
CONF_SHORT = "c24p29"
P_LIST = [2, 3, 4]
P_ZTURN = {2: 7, 3: 7, 4: 7}
XLIM = [-0.5, 17.5]
YLIM = [-0.05, 0.6]


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    fh_data_dir = project_dir / "09_fh_aic" / "01_data" / CONF_SHORT
    hB_dict = {}
    for _p in P_LIST:
        z0_fit_path = (
            here.parent / "01_data" / CONF_SHORT / f"P{_p}" / "fit.npz")
        hB_out_path = (
            here.parent / "01_data" / CONF_SHORT / f"P{_p}" / "hB.npy")
        hB_old_path = (
            fh_data_dir / f"P{_p}" / f"zt{P_ZTURN[_p]}" / "hB.npy")

        with np.load(z0_fit_path) as data:
            # para: sample
            new_z0 = data["c0"]

        # para: sample, z
        hB_old = np.load(hB_old_path)

        # para: sample
        old_z0 = hB_old[:, 0]

        # 用这里的新 z0 替换 09_fh_aic 原来的 z0.
        # para: sample, z
        hB_new = hB_old / old_z0[:, np.newaxis] * new_z0[:, np.newaxis]
        hB_dict[_p] = hB_new
        save_npy(hB_out_path, hB_new, name="hB")

    raw_data = {}
    for _idx, _p in enumerate(P_LIST):
        # para: sample, z
        _hB = hB_dict[_p]

        # para: z
        _z = np.arange(_hB.shape[1], dtype=float)
        _p_gev = calc_momentum_GeV(_p, CONF_SHORT)
        raw_data[f"P={_p_gev:.2f} GeV"] = (
            _z, _hB.mean(axis=0), sem(_hB), _idx)

    fig_path = (
        here.parent / "02_fig" / CONF_SHORT / f"hB_p_{CONF_SHORT}.png")
    plot_errbar1(
        raw_data, fig_path,
        xlabel="z/a", ylabel="hB",
        xlim=XLIM, ylim=YLIM,
        show_xgrid=True, show_ygrid=True,
        x_offset=0.15,
        title=f"bare matrix, {CONF_SHORT}",
    )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
