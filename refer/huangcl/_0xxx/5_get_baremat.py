#!/public/home/huangcl/.venv/bin/python
"""根据拟合比值逐样本恢复 Feynman-Hellmann 裸矩阵元.

输入:
    - 01_data/<conf_short>/P<P>/type<TYPE>/fit.npz
输出:
    - 01_data/<conf_short>/P<P>/type<TYPE>/hB.npy (para: sample, z)
    - 02_fig_rep/<conf_short>/P<P>/type<TYPE>/cmp/hB_z_<conf_short>_P<P>.png
"""

import importlib
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
sys.path.append("/public/home/huangcl/07_pion_gluon_pdf/98_tools")

from analysis_tools import sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar  # noqa: E402  # type: ignore


def init() -> tuple[str, int, list[int]]:
    """初始化组态、动量和需要处理的 ratio 类型.

    输出:
    -----
    conf_short: 组态短名.
    mom: 动量大小.
    types: ratio 类型列表.
    """

    CONF_SHORT = "c32p29"
    MOM = 3
    TYPES = 0

    return CONF_SHORT, MOM, TYPES


def get_baremat(fit_path: Path, output_path: Path, ratio_type: int) -> np.ndarray:
    """从逐样本拟合结果恢复 h_B(z) 并保存.

    参数:
    -----
    fit_path: fit.npz 路径, 包含 para: sample, z 的 c0.
    output_path: hB.npy 保存路径.
    ratio_type: ratio 类型, 0 表示直接使用 c0, 1 或 2 表示比值类型.

    输出:
    -----
    hB: para: sample, z.
    """

    # para: sample, z
    ratio = np.load(fit_path)["c0"]
    if ratio_type == 0:
        hB = ratio.copy()
    else:
        # para: sample, z
        hB = np.empty_like(ratio)
        hB[:, 0] = ratio[:, 0]
        for _z in range(1, ratio.shape[1]):
            if ratio_type == 1:
                hB[:, _z] = ratio[:, _z] * hB[:, 0]
            elif ratio_type == 2:
                hB[:, _z] = ratio[:, _z] * hB[:, _z - 1]
            else:
                raise ValueError(f"unsupported ratio_type: {ratio_type}")

    np.save(output_path, hB)
    print(f"saved hB: {output_path}, shape={hB.shape}")
    return hB


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    conf_short, mom, ratio_type = init()
    data_dir = here.parent / "01_data" / \
        conf_short / f"P{mom}" / f"type{ratio_type}"
    fit_path = data_dir / "fit.npz"
    output_path = data_dir / "hB.npy"
    # para: sample, z
    hB = get_baremat(fit_path, output_path, ratio_type)

    # 画图
    pf = importlib.import_module("4_plot_fh")
    Plot = pf.init(conf_short, mom, ratio_type)
    # para: z
    z = np.arange(hB.shape[1], dtype=float)
    y_data = {
        "hB": (z, hB.mean(axis=0), sem(hB)),
    }
    figure_path = Plot.hB_dir / f"hB_z_{conf_short}_P{mom}.png"
    plot_errbar(
        y_data, figure_path,
        xlabel="z/a", ylabel="hB",
        xlim=Plot.z_xlim, ylim=Plot.c0_ylim,
        show_xgrid=True, show_ygrid=True,
        title=pf.make_fig_title("bare matrix", conf_short, p=mom),
    )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
