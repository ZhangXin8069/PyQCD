#!/public/home/huangcl/.venv3_10/bin/python
"""比较 zr, zr_proton 和参考 Z_R 的 Z_R-z 均值与 sem 色带.

输入:
    01_data/zr.npz: 你的 2998 组 Z_R 拟合参数样本.
    01_data/zr_proton.npz: 质子数据的 2998 组拟合参数样本.
    /public/group/imp/zengch/LQCD/renorma/result/ZR_fit_result/
        ZR_a5_FeynmenHellman_new_mu2.0.csv: 参考逐样本参数.
输出:
    03_fig_rep/proton/zr_vs_zr_proton.png.
    03_fig_rep/proton/zr_proton_vs_ref_zr.png.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "98_tools"))
from analysis_tools import sem  # noqa: E402  # type: ignore
from figure_tools import (  # noqa: E402  # type: ignore
    FIG_DPI,
    LABEL_FONT_SIZE,
    LEGEND_FONT_SIZE,
    PLOT_COLORS,
    TICK_FONT_SIZE,
    TITLE_FONT_SIZE,
)
from output_tools import save_fig  # noqa: E402  # type: ignore
from snsc_params import get_conf  # noqa: E402  # type: ignore

sys.path.insert(0, str(here))
from renormal_tools import HBAR_C, log_zr  # noqa: E402  # type: ignore


@dataclass(frozen=True)
class BandConfig:
    """Z_R 比较图配置."""

    conf_short: tuple[str, ...]
    z_min: float
    z_max: float
    ylim: tuple[float, float]
    n_point: int
    fig_dir: Path
    zr_path: Path
    zr_proton_path: Path
    ref_path: Path
    exclude_sample_ids: tuple[int, ...]


def init() -> BandConfig:
    """初始化数据路径、组态和绘图范围."""
    return BandConfig(
        conf_short=("c24p29", "f32p30", "e32p29", "h48p32"),
        z_min=0.15,
        z_max=0.50,
        ylim=(0.0, 0.85),
        n_point=200,
        fig_dir=here / "03_fig_rep" / "proton",
        zr_path=here / "01_data" / "zr.npz",
        zr_proton_path=here / "01_data" / "zr_proton.npz",
        ref_path=Path(
            "/public/group/imp/zengch/LQCD/renorma/result/ZR_fit_result/ZR_a5_FeynmenHellman_20261216_mu2.0.csv"),
        exclude_sample_ids=(684, 1102),
    )


def validate_samples(samples: dict[str, np.ndarray],
                     n_sample: int = 2998) -> None:
    """检查样本数量和参数有效性."""
    if samples["k"].size != n_sample:
        raise RuntimeError(
            f"expected {n_sample} samples, got {samples['k'].size}")
    for name, values in samples.items():
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"nonfinite parameter: {name}")
    if np.any(samples["Lambda_QCD"] <= 0):
        raise RuntimeError("Lambda_QCD must be positive")


def load_npz_samples(file_path: Path) -> dict[str, np.ndarray]:
    """读取逐样本 Z_R 拟合参数."""
    with np.load(file_path, allow_pickle=False) as data:
        samples = {
            name: data[name].astype(float)
            for name in ("k", "Lambda_QCD", "d", "m0")
        }
    validate_samples(samples)
    return samples


def load_ref_samples(
        file_path: Path,
        exclude_sample_ids: tuple[int, ...]) -> dict[str, np.ndarray]:
    """读取参考逐样本参数, 剔除指定 sample_i 后保留 2998 个样本."""
    data = pd.read_csv(file_path)
    all_ids = np.sort(data["sample_i"].to_numpy())
    expected_ids = all_ids[~np.isin(all_ids, exclude_sample_ids)]
    keep = ~data["sample_i"].isin(exclude_sample_ids)
    data = data.loc[keep].sort_values("sample_i")
    if not np.array_equal(data["sample_i"].to_numpy(), expected_ids):
        raise RuntimeError(
            "reference sample IDs do not match expected 2998 samples")
    samples = {
        "Lambda_QCD": data["lambda_QCD"].to_numpy(dtype=float),
        "k": data["k"].to_numpy(dtype=float),
        "d": data["d"].to_numpy(dtype=float),
        "m0": data["m0"].to_numpy(dtype=float),
    }
    validate_samples(samples)
    return samples


def calc_zr_band(z_fm: np.ndarray, a_fm: float,
                 samples: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """逐样本计算 Z_R, 返回均值和 sem 色带."""
    with np.errstate(invalid="ignore", divide="ignore"):
        log_zr_samples = log_zr(
            z_fm[None, :] / HBAR_C,
            a_fm / HBAR_C,
            samples["k"][:, None],
            np.log(samples["Lambda_QCD"])[:, None],
            samples["m0"][:, None],
            samples["d"][:, None],
        )
    if not np.all(np.isfinite(log_zr_samples)):
        raise RuntimeError("nonfinite Z_R values")
    zr_samples = np.exp(log_zr_samples)
    return zr_samples.mean(axis=0), sem(zr_samples)


def plot_comparison(
        fig_path: Path, z_fm: np.ndarray, conf_short: tuple[str, ...],
        a_fm_by_conf: dict[str, float],
        band_a: dict[str, tuple[np.ndarray, np.ndarray]],
        band_b: dict[str, tuple[np.ndarray, np.ndarray]],
        label_a: str, label_b: str, color_a: str, color_b: str,
        z_min: float, z_max: float, ylim: tuple[float, float]) -> None:
    """画 2x2 子图比较两套参数的 Z_R 均值和 sem 色带."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=FIG_DPI)
    for ax, conf in zip(axes.ravel(), conf_short):
        a_mean, a_err = band_a[conf]
        b_mean, b_err = band_b[conf]
        ax.fill_between(
            z_fm, a_mean - a_err, a_mean + a_err,
            color=color_a, alpha=0.25, linewidth=0)
        ax.plot(z_fm, a_mean, color=color_a, label=label_a)
        ax.fill_between(
            z_fm, b_mean - b_err, b_mean + b_err,
            color=color_b, alpha=0.25, linewidth=0)
        ax.plot(z_fm, b_mean, color=color_b, label=label_b)
        a_fm = a_fm_by_conf[conf]
        ax.set_title(
            f"{conf}, $a={a_fm:.5f}$ fm", fontsize=TITLE_FONT_SIZE)
        ax.set_xlabel(r"$z$ (fm)", fontsize=LABEL_FONT_SIZE)
        ax.set_ylabel(r"$Z_R(z,1/a)$", fontsize=LABEL_FONT_SIZE)
        ax.set_xlim(z_min, z_max)
        ax.set_ylim(ylim[0], ylim[1])
        ax.tick_params(axis="both", labelsize=TICK_FONT_SIZE)
        ax.set_axisbelow(True)
        ax.grid(True, color="0.92", linestyle="--", linewidth=0.6)
        ax.legend(loc="best", fontsize=LEGEND_FONT_SIZE)
    fig.suptitle(f"{label_a} vs {label_b}", fontsize=TITLE_FONT_SIZE)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    save_fig(fig_path, fig)
    plt.close(fig)


if __name__ == "__main__":
    t_total_begin = time.perf_counter()
    Plot = init()
    zr_samples = load_npz_samples(Plot.zr_path)
    zr_proton_samples = load_npz_samples(Plot.zr_proton_path)
    ref_samples = load_ref_samples(
        Plot.ref_path, Plot.exclude_sample_ids)
    print(
        f"sample counts: zr={zr_samples['k'].size}, "
        f"zr_proton={zr_proton_samples['k'].size}, "
        f"ref_zr={ref_samples['k'].size}")

    z_fm = np.linspace(Plot.z_min, Plot.z_max, Plot.n_point)
    a_fm_by_conf = {
        conf: get_conf(conf)["lattice_spacing"]
        for conf in Plot.conf_short
    }
    for conf in Plot.conf_short:
        print(f"{conf}: a={a_fm_by_conf[conf]:.5f} fm")

    datasets = {
        "zr_pion": zr_samples,
        "zr_proton": zr_proton_samples,
        "ref_zr": ref_samples,
    }
    bands = {}
    for label, samples in datasets.items():
        bands[label] = {}
        for conf in Plot.conf_short:
            bands[label][conf] = calc_zr_band(
                z_fm, a_fm_by_conf[conf], samples)

    plot_comparison(
        Plot.fig_dir / "zr_vs_zr_proton.png", z_fm, Plot.conf_short,
        a_fm_by_conf, bands["zr_pion"], bands["zr_proton"],
        "zr_pion", "zr_proton", PLOT_COLORS[3], PLOT_COLORS[2],
        Plot.z_min, Plot.z_max, Plot.ylim)
    plot_comparison(
        Plot.fig_dir / "zr_proton_vs_ref_zr.png", z_fm, Plot.conf_short,
        a_fm_by_conf, bands["zr_proton"], bands["ref_zr"],
        "zr_proton", "ref_zr", PLOT_COLORS[2], PLOT_COLORS[0],
        Plot.z_min, Plot.z_max, Plot.ylim)
    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
