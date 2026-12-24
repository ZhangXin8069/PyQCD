#!/public/home/huangcl/.venv/bin/python
"""比较 3pt/2pt 与 self ratio 的 hB-z 结果.

输入:
    当前目录和 test03_aic/01_data/h48p32/hB.npz, 字段 3 和 4.

输出:
    02_fig_rep/h48p32/hB_compare_P<P>_h48p32.png.
    02_fig_rep/h48p32/hB_ratio_P<P>_h48p32.png.
"""

import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from analysis_tools import sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar  # noqa: E402  # type: ignore


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    CONF_SHORT = "e32p29"
    MOM_LIST = [0, 2, 3, 4]
    LABELS = [
        ("3pt/2pt", here.parent / "01_data" / CONF_SHORT / "hB.npz"),
        ("self ratio", here.parents[1] / "test03_aic" / "01_data"
         / CONF_SHORT / "hB.npz"),
    ]
    FIG_DIR = here.parent / "02_fig_rep" / CONF_SHORT

    for mom in MOM_LIST:
        hB_data = {}
        hB_ratio_data = {}
        for label, data_path in LABELS:
            with np.load(data_path) as data:
                # para: sample, z
                hB = data[str(mom)]
            z = np.arange(hB.shape[1], dtype=float)
            hB_data[label] = (z, hB.mean(axis=0), sem(hB))
            # para: sample, z
            hB_ratio = hB / hB[:, :1]
            hB_ratio_data[label] = (
                z, hB_ratio.mean(axis=0), sem(hB_ratio))
            print(f"loaded {label} hB P{mom}: {data_path}, shape={hB.shape}")

        figure_path = FIG_DIR / f"hB_compare_P{mom}_{CONF_SHORT}.png"
        plot_errbar(
            hB_data, figure_path,
            xlabel="z/a", ylabel="hB",
            xlim=[-0.5, 17.5], ylim=[-0.05, 0.6],
            show_xgrid=True, show_ygrid=True, x_offset=0.15,
            title=f"hB comparison, P={mom}, {CONF_SHORT}",
        )

        ratio_figure_path = FIG_DIR / f"hB_ratio_P{mom}_{CONF_SHORT}.png"
        plot_errbar(
            hB_ratio_data, ratio_figure_path,
            xlabel="z/a", ylabel="hB(z)/hB(0)",
            xlim=[-0.5, 17.5], ylim=[-0.05, 1.05],
            show_xgrid=True, show_ygrid=True, x_offset=0.15,
            title=f"normalized hB comparison, P={mom}, {CONF_SHORT}",
        )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
