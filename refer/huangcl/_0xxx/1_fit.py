#!/public/home/huangcl/.venv3_10/bin/python
"""读取 07_self_ratio_v2 的 3pt 和 2pt, 计算指定组态/各动量的 z=0 ratio 并拟合画图."""

import os
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve()
project_dir = here.parents[1]
sys.path.insert(0, str(project_dir / "98_tools"))
sys.path.insert(0, str(here.parent))
from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import calc_curve_band, plot_errbar1  # noqa: E402  # type: ignore
from fit_tools import calc_cov, cov_svdcut, fit_aic  # noqa: E402  # type: ignore
from output_tools import (  # noqa: E402  # type: ignore
    format_mean_err, save_npy, save_npz, save_txt,
)

# 用户可修改参数.
CONF_SHORT = "c24p29"
P_LIST = [4]
SVDCUT = 1e-10
PLOT_DT_LIST = {
    2: [7, 8, 9, 10, 11, 12, 13, 14, 15],
    3: [6, 7, 8, 9, 10, 11],
    4: [4, 5, 6, 7, 8, 9],
}
DT_RANGE = {
    2: (9, 14),
    3: (7, 10),
    4: (6, 8),
}
NEX_LIST = [2]
MIN_TSEP_NUM = 3
MAX_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK") or "1")
P0 = {"c0": 0.4, "c1": -1.0, "dE": 1.0}
ROL = {"c0": 1000, "c1": 1000, "dE": 1000}
XLIM = [-7, 7]
YLIM = [-0.1, 1.1]
X_OFFSET = 0.05


def model(X, p):
    """c2 = c1 的拟合模型."""
    dt = X[0]
    dtau = X[1]
    return (
        p["c0"]
        + p["c1"] * np.exp(-p["dE"] * dtau)
        + p["c1"] * np.exp(-p["dE"] * (dt - dtau))
    )


def model_curve(x, p, dt):
    """固定 dt 时, 以 dtau - dt/2 为横坐标的模型曲线."""
    dtau = x + dt / 2.0
    return (
        p["c0"]
        + p["c1"] * np.exp(-p["dE"] * dtau)
        + p["c1"] * np.exp(-p["dE"] * (dt - dtau))
    )


def calc_tsep_ranges(
    dt_start: int, dt_end: int, min_tsep_num: int
) -> list[tuple[int, int]]:
    """
    枚举 [dt_start, dt_end] 内长度不少于 min_tsep_num 的连续 tsep 区间.

    参数:
    -----
    dt_start: 起始 tsep.
    dt_end: 结束 tsep, 包含端点.
    min_tsep_num: 区间内最少的 tsep 个数.

    输出:
    -----
    tsep_ranges: 每个元素为 (t_start, t_end), 端点均包含.
    """

    tsep_ranges = []
    for n_tsep in range(min_tsep_num, dt_end - dt_start + 2):
        for t_start in range(dt_start, dt_end - n_tsep + 2):
            tsep_ranges.append((t_start, t_start + n_tsep - 1))
    return tsep_ranges


if __name__ == "__main__":
    t_total_begin = time.perf_counter()

    for _p in P_LIST:
        print(f"\nconf_short: {CONF_SHORT}, P: {_p}")
        input_path = (
            project_dir / "07_self_ratio_v2" / "01_data"
            / CONF_SHORT / f"P{_p}" / "corr.npz"
        )
        data_dir = here.parent / "01_data" / CONF_SHORT / f"P{_p}"
        fig_dir = here.parent / "02_fig" / CONF_SHORT / f"P{_p}"
        plot_dt_list = PLOT_DT_LIST[_p]
        dt_start, dt_end = DT_RANGE[_p]
        nex_min = min(NEX_LIST)
        tsep_ranges = calc_tsep_ranges(dt_start, dt_end, MIN_TSEP_NUM)
        if len(tsep_ranges) == 0:
            raise ValueError(
                f"DT_RANGE[{_p}]={DT_RANGE[_p]} has fewer than "
                f"{MIN_TSEP_NUM} tsep values")

        # 每个 tsep 加相同的小偏移, 使误差棒和拟合色带对齐.
        _offset_vals = np.linspace(
            -(len(plot_dt_list) - 1) * X_OFFSET / 2.0,
            (len(plot_dt_list) - 1) * X_OFFSET / 2.0,
            len(plot_dt_list),
        )
        plot_offset = dict(zip(plot_dt_list, _offset_vals))

        print(f"loading 3pt_disc and 2pt from: {input_path}")
        with np.load(input_path) as data:
            # para: sample, dt, dtau, z
            corr3_disc = data["3pt_disc"]

            # para: sample, dt
            corr2 = data["2pt"]

        # z=0 的 C3_disc / C2, 只处理 z=0.
        # para: sample, dt, dtau
        ratio = corr3_disc[:, :, :, 0] / corr2[:, :, np.newaxis]
        save_npy(data_dir / "ratio_z0.npy", ratio, name="ratio_z0")

        dt_vals = []
        dtau_vals = []
        for _dt in range(dt_start, dt_end + 1):
            for _dtau in range(nex_min, _dt - nex_min + 1):
                dt_vals.append(_dt)
                dtau_vals.append(_dtau)

        # para: x_i, data_idx
        X = np.asarray([dt_vals, dtau_vals], dtype=float)

        # para: sample, data_idx
        y = np.stack([
            ratio[:, _dt, _dtau]
            for _dt, _dtau in zip(dt_vals, dtau_vals)
        ], axis=1)

        # para: data_idx, data_idx
        cov = cov_svdcut(calc_cov(y), SVDCUT)

        # 候选区间为 nex 与连续 tsep 子区间的组合, 每个候选使用对应 dtau 范围.
        candidate_list = [
            (_nex, _t_start, _t_end)
            for _nex in NEX_LIST
            for _t_start, _t_end in tsep_ranges
        ]

        dt_arr = np.asarray(dt_vals, dtype=int)
        dtau_arr = np.asarray(dtau_vals, dtype=int)
        data_idx_list = []
        for _nex, _t_start, _t_end in candidate_list:
            _data_idx = np.flatnonzero(
                (dt_arr >= _t_start) & (dt_arr <= _t_end)
                & (dtau_arr >= _nex) & (dtau_arr <= dt_arr - _nex)
            )
            data_idx_list.append(_data_idx)

        print(f"n_candidate = {len(candidate_list)}, n_data = {X.shape[1]}, "
              f"max_workers = {MAX_WORKERS}")
        fit_result, aic_info = fit_aic(
            X, y, cov, data_idx_list,
            func=model, p0=P0, rol=ROL,
            solver="lsqfit",
            max_workers=MAX_WORKERS,
        )
        print(aic_info)

        c0_mean = fit_result["c0"].mean()
        c0_err = sem(fit_result["c0"])

        save_npz(
            data_dir / "fit.npz", name="fit",
            c0=fit_result["c0"], c1=fit_result["c1"], dE=fit_result["dE"],
        )

        report_lines = [
            f"conf_short: {CONF_SHORT}, P: {_p}, ratio: z=0",
            f"dt_range: [{dt_start}, {dt_end}], nex_list: {NEX_LIST}, "
            f"min_tsep_num: {MIN_TSEP_NUM}, svdcut: {SVDCUT}",
            "candidates:",
        ]
        for _fitidx, (_nex, _t_start, _t_end) in enumerate(candidate_list):
            report_lines.append(
                f"  fitidx={_fitidx}: nex={_nex}, "
                f"tsep=[{_t_start}, {_t_end}], "
                f"n_data={data_idx_list[_fitidx].size}"
            )
        report_lines.extend(["", aic_info])
        save_txt(fig_dir / "_fit.txt", "\n".join(report_lines) + "\n",
                 name="fit report")

        # 原始 ratio 误差棒, 按画图 dt 列表绘制.
        # para: dt, dtau
        ratio_mean = ratio.mean(axis=0)

        # para: dt, dtau
        ratio_err = sem(ratio)
        plot_color = {
            _dt: _idx % 10 for _idx, _dt in enumerate(plot_dt_list)}
        raw_data = {}
        for _dt in plot_dt_list:
            tau_vals = np.arange(_dt + 1)
            x_vals = tau_vals - _dt / 2.0 + plot_offset[_dt]
            raw_data[f"tsep={_dt}"] = (
                x_vals, ratio_mean[_dt, tau_vals], ratio_err[_dt, tau_vals],
                plot_color[_dt],
            )

        # 拟合曲线色带, 只画 plot_dt_list 中且参与拟合的 dt; 标签以下划线开头, 不进入 legend.
        band_data = {}
        for _dt in plot_dt_list:
            if not dt_start <= _dt <= dt_end:
                continue
            x_min = nex_min - _dt / 2.0
            x_max = (_dt - nex_min) - _dt / 2.0

            # para: x_idx (curve_x); para: sample, x_idx (curve_samples)
            curve_x, curve_samples = calc_curve_band(
                model_curve, fit_result, (x_min, x_max), model_args=(_dt,),
            )
            curve_x = curve_x + plot_offset[_dt]
            band_data[f"_fit_tsep={_dt}"] = (
                curve_x, curve_samples.mean(axis=0), sem(curve_samples),
                plot_color[_dt],
            )

        # c0 灰色带横跨 x 轴, color_idx=10 为 PLOT_COLORS 中的灰色.
        band_data[f"c0: {format_mean_err(c0_mean, c0_err)}"] = (
            np.asarray(XLIM, dtype=float),
            np.full(2, c0_mean),
            np.full(2, c0_err),
            10,
        )

        p_gev = calc_momentum_GeV(_p, CONF_SHORT)
        title = (
            f"z=0, |P|={p_gev:.3g}GeV, {CONF_SHORT}, "
            f"dt=[{dt_start}, {dt_end}], nex={NEX_LIST}, "
            f"n_candidate={len(candidate_list)}"
        )
        fig_path = fig_dir / f"ratio_z0_fit_{CONF_SHORT}_P{_p}.png"
        # 偏移已加到各 tsep 的 x 坐标, 这里不再二次偏移.
        plot_errbar1(
            raw_data, fig_path,
            xlabel="t_ins - t_sep/2",
            ylabel="C3 / C2",
            xlim=XLIM, ylim=YLIM, title=title,
            x_offset=0.0,
            band_data=band_data,
            band_x_offset=0.0,
            show_ygrid=True,
        )

    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s, "
          f"date={time.strftime('%Y-%m-%d %H:%M:%S')}")
