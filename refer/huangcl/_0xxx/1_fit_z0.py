#!/public/home/huangcl/.venv3_10/bin/python
"""读取 07_self_ratio_v2 的 ratio, 拟合指定组态/各动量的 z=0 ratio 并画图.

输入:
    命令行参数: conf_short 和 p (由 11_submit.sh 传入).
    07_self_ratio_v2/01_data/<conf_short>/P<P>/ratio.npy.

输出:
    01_data/<conf_short>/P<P>/fit_z0.npz.
    02_fig_rep/<conf_short>/P<P>/ratio_z0_fit_<conf_short>_P<P>.png.
    02_fig_rep/<conf_short>/P<P>/_fit_z0.txt.
"""

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
project_dir = here.parents[1]
sys.path.insert(0, str(project_dir / "98_tools"))
sys.path.insert(0, str(here.parent))
from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import plot_errbar1  # noqa: E402  # type: ignore
from fit_tools import calc_cov, cov_svdcut, fit_aic  # noqa: E402  # type: ignore
from output_tools import (  # noqa: E402  # type: ignore
    format_mean_err, save_npz, save_txt,
)
from z0_params import Z0_PARAMS  # noqa: E402  # type: ignore


@dataclass
class FitZ0Config:
    """z=0 ratio 拟合配置."""
    conf_short: str
    p: int
    fit_dt: tuple[int, int]
    plot_dt: list[int]
    svdcut: float
    nex: list[int]
    min_tsep_num: int
    p0: dict
    rol: dict
    max_workers: int
    xlim: list[float]
    ylim: list[float]
    x_offset: float
    input_path: Path
    data_dir: Path
    fig_dir: Path


def init() -> FitZ0Config:
    """
    初始化 z=0 ratio 拟合参数和路径.

    输出:
    -----
    Fit: z=0 ratio 拟合配置.
    """

    CONF_SHORT = sys.argv[1]
    P = int(sys.argv[2])
    SVDCUT = 0
    MIN_TSEP_NUM = 3
    MAX_WORKERS = int(
        os.environ.get("MAX_WORKERS")
        or os.environ.get("SLURM_CPUS_PER_TASK")
        or "1")
    P0 = {"c0": 0.4, "c1": -0.5, "dE": 1.0}
    ROL = {"c0": 1e3, "c1": 1e3, "dE": 1e3}
    XLIM = [-7, 7]
    YLIM = [-0.1, 1.1]
    X_OFFSET = 0.05

    z0_params = Z0_PARAMS[CONF_SHORT][P]
    plot_dt_start, plot_dt_end = z0_params["plot_dt"]
    return FitZ0Config(
        conf_short=CONF_SHORT,
        p=P,
        fit_dt=z0_params["fit_dt"],
        plot_dt=list(range(plot_dt_start, plot_dt_end + 1)),
        svdcut=SVDCUT,
        nex=z0_params["nex"],
        min_tsep_num=MIN_TSEP_NUM,
        p0=P0,
        rol=ROL,
        max_workers=MAX_WORKERS,
        xlim=XLIM,
        ylim=YLIM,
        x_offset=X_OFFSET,
        input_path=(
            project_dir / "07_self_ratio_v2" / "01_data"
            / CONF_SHORT / f"P{P}" / "ratio.npy"
        ),
        data_dir=here.parent / "01_data" / CONF_SHORT / f"P{P}",
        fig_dir=here.parent / "02_fig_rep" / CONF_SHORT / f"P{P}",
    )


def model(x, p):
    """z=0 ratio 模型."""
    dt = x[0]
    dtau = x[1]
    return (
        p["c0"]
        + p["c1"] * np.exp(-p["dE"] * dtau)
        + p["c1"] * np.exp(-p["dE"] * (dt - dtau))
    )


def calc_fit_idx_list(
    dt_start: int, dt_end: int, nex: list[int], min_tsep_num: int
) -> tuple[list[int], list[int], list[tuple[int, int, int]], list[np.ndarray]]:
    """
    确定拟合数据点, 候选区间和每个候选的数据下标.

    参数:
    -----
    dt_start: 起始 tsep.
    dt_end: 结束 tsep, 包含端点.
    nex: 每个候选使用的 nex 列表.
    min_tsep_num: 每个候选最少包含的 tsep 点数.

    输出:
    -----
    dt_vals: 全部拟合数据点的 dt.
    dtau_vals: 全部拟合数据点的 dtau.
    candidate_list: 每个候选的 (nex, t_start, t_end).
    data_idx_list: 每个候选在全部拟合数据点中的下标.
    """

    if dt_end - dt_start + 1 < min_tsep_num:
        raise ValueError(
            f"fit_dt=[{dt_start}, {dt_end}] has fewer than "
            f"{min_tsep_num} tsep values")

    nex_min = min(nex)

    # 确定 tsep 范围
    tsep_ranges = [
        (_t_start, _t_start + _n_tsep - 1)
        for _n_tsep in range(min_tsep_num, dt_end - dt_start + 2)
        for _t_start in range(dt_start, dt_end - _n_tsep + 2)
    ]
    dt_vals = []
    dtau_vals = []
    for _dt in range(dt_start, dt_end + 1):
        for _dtau in range(nex_min, _dt - nex_min + 1):
            dt_vals.append(_dt)
            dtau_vals.append(_dtau)

    # tsep 与 nex 结合
    dt_arr = np.asarray(dt_vals, dtype=int)
    dtau_arr = np.asarray(dtau_vals, dtype=int)
    candidate_list = [
        (_nex, _t_start, _t_end)
        for _nex in nex
        for _t_start, _t_end in tsep_ranges
    ]
    data_idx_list = [
        np.flatnonzero(
            (dt_arr >= _t_start) & (dt_arr <= _t_end)
            & (dtau_arr >= _nex) & (dtau_arr <= dt_arr - _nex)
        )
        for _nex, _t_start, _t_end in candidate_list
    ]
    return dt_vals, dtau_vals, candidate_list, data_idx_list


def plot_ratio_fit(
    ratio_z0: np.ndarray,
    fit_result: dict,
    Fit: FitZ0Config,
) -> None:
    """
    绘制 z=0 ratio 数据点, 拟合曲线及 c0 色带.

    参数:
    -----
    ratio_z0: z=0 ratio, para: sample, dt, dtau.
    fit_result: 拟合参数, para: key, sample.
    Fit: z=0 拟合配置, 含路径和绘图参数.
    """

    dt_start, dt_end = Fit.fit_dt
    plot_dt = Fit.plot_dt
    nex_min = min(Fit.nex)

    # 原始 ratio 误差棒, 按画图 dt 列表绘制.
    # para: dt, dtau
    ratio_mean = ratio_z0.mean(axis=0)

    # para: dt, dtau
    ratio_err = sem(ratio_z0)
    plot_color = {
        _dt: _idx for _idx, _dt in enumerate(plot_dt)}
    raw_data = {}
    for _dt in plot_dt:
        tau_vals = np.arange(_dt + 1)
        x_vals = tau_vals - _dt / 2.0
        raw_data[f"tsep={_dt}"] = (
            x_vals, ratio_mean[_dt, tau_vals], ratio_err[_dt, tau_vals],
            plot_color[_dt],
        )
    # 与 c0 色带对齐的占位项.
    raw_data[None] = None

    # 拟合曲线色带, 只画 plot_dt 中且参与拟合的 dt; 标签以下划线开头, 不进入 legend.
    band_data = {}
    for _dt in plot_dt:
        if not dt_start <= _dt <= dt_end:
            band_data[f"_fit_tsep={_dt}"] = None
            continue
        dtau = np.linspace(nex_min, _dt - nex_min, 200)

        # para: x_idx (curve_x); para: sample, x_idx (curve_samples)
        curve_samples = model(
            np.stack([np.full_like(dtau, _dt), dtau]),
            {_name: _values[:, None]
             for _name, _values in fit_result.items()},
        )
        curve_x = dtau - _dt / 2.0
        band_data[f"_fit_tsep={_dt}"] = (
            curve_x, curve_samples.mean(axis=0), sem(curve_samples),
            plot_color[_dt],
        )

    c0_mean = fit_result["c0"].mean()
    c0_err = sem(fit_result["c0"])
    # c0 灰色带横跨 x 轴, color_idx=20 为 PLOT_COLORS 中的灰色.
    band_data[f"c0: {format_mean_err(c0_mean, c0_err)}"] = (
        np.asarray([-10.0, 10.0], dtype=float),
        np.full(2, c0_mean),
        np.full(2, c0_err),
        -1,
    )

    p_gev = calc_momentum_GeV(Fit.p, Fit.conf_short)
    title = (
        f"z=0, |P|={p_gev:.3g}GeV, {Fit.conf_short}, "
        f"dt=[{dt_start}, {dt_end}], nex={Fit.nex}"
    )
    fig_path = Fit.fig_dir / f"ratio_z0_fit_{Fit.conf_short}_P{Fit.p}.png"
    plot_errbar1(
        raw_data, fig_path,
        xlabel="t_ins - t_sep/2",
        ylabel="C3 / C2",
        xlim=Fit.xlim, ylim=Fit.ylim, title=title,
        x_offset=Fit.x_offset,
        band_data=band_data,
        band_x_offset=Fit.x_offset,
        show_ygrid=True,
    )


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    Fit = init()
    dt_start, dt_end = Fit.fit_dt
    print(f"\nconf_short: {Fit.conf_short}, P: {Fit.p}")

    print(f"loading ratio from: {Fit.input_path}")
    ratio = np.load(Fit.input_path)

    # z=0 的 C3_disc / C2, 只处理 z=0.
    # para: sample, dt, dtau
    ratio_z0 = ratio[:, :, :, 0]

    dt_vals, dtau_vals, candidate_list, data_idx_list = calc_fit_idx_list(
        dt_start, dt_end, Fit.nex, Fit.min_tsep_num)

    # para: x_i, data_idx
    x = np.asarray([dt_vals, dtau_vals], dtype=float)

    # para: sample, data_idx
    y = np.stack([
        ratio_z0[:, _dt, _dtau]
        for _dt, _dtau in zip(dt_vals, dtau_vals)
    ], axis=1)

    # para: data_idx, data_idx
    cov = cov_svdcut(calc_cov(y), Fit.svdcut)

    print(f"n_candidate = {len(candidate_list)}, n_data = {x.shape[1]}, "
          f"max_workers = {Fit.max_workers}")
    fit_result, aic_info = fit_aic(
        x, y, cov, data_idx_list,
        func=model, p0=Fit.p0, rol=Fit.rol,
        solver="lsqfit",
        max_workers=Fit.max_workers,
    )
    print(aic_info)

    save_npz(
        Fit.data_dir / "fit_z0.npz", name="fit_z0",
        c0=fit_result["c0"], c1=fit_result["c1"], dE=fit_result["dE"],
    )

    report_lines = [
        f"conf_short: {Fit.conf_short}, P: {Fit.p}, ratio: z=0",
        f"fit_dt: [{dt_start}, {dt_end}], nex: {Fit.nex}, "
        f"min_tsep_num: {Fit.min_tsep_num}, svdcut: {Fit.svdcut}",
        "candidates:",
    ]
    for _fitidx, (_nex, _t_start, _t_end) in enumerate(candidate_list):
        report_lines.append(
            f"  fitidx={_fitidx}: nex={_nex}, "
            f"tsep=[{_t_start}, {_t_end}], "
            f"n_data={data_idx_list[_fitidx].size}"
        )
    report_lines.extend(["", aic_info])
    save_txt(Fit.fig_dir / "_fit_z0.txt", "\n".join(report_lines) + "\n",
             name="fit report")

    plot_ratio_fit(ratio_z0, fit_result, Fit)

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
