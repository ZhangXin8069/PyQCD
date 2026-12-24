"""大 lambda 外推的通用工具包.

包含 07/10 hybrid 重整化 hR 数据读取, Eq. (9) 模型, 逐 bootstrap 关联拟合和绘图.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "98_tools"))
from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from figure_tools import (  # noqa: E402  # type: ignore
    calc_curve_band,
    plot_errbar1,
)
from fit_tools import calc_cov, fit  # noqa: E402  # type: ignore

XLIM = (-0.5, 14.0)
YLIM = (-0.6, 1.1)


def load_hR(hR_path: Path, p: int) -> tuple[np.ndarray, np.ndarray]:
    """
    读取指定动量的 hybrid 重整化 hR 数据.

    参数:
    -----
    hR_path: hR_norm<conf>.npz 文件路径.
    p: 格点动量整数.

    输出:
    -----
    lambda_: 格点 lambda, para: lam_idx.
    hR: 逐 bootstrap 的 hR, para: sample, lam_idx.
    """
    with np.load(hR_path) as data:
        # para: lam_idx
        lambda_ = np.asarray(data[f"p{p}_lambda"], dtype=float)
        # para: sample, lam_idx
        hR = np.asarray(data[f"p{p}_hRnorm"], dtype=float)
    return lambda_, hR


def model_hR(lambda_: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """
    计算大 lambda 外推模型: hR^n(lam) = l1 * lam^(-a1) * exp(-lam/lam0).

    参数:
    -----
    lambda_: lambda 数组.
    p: 模型参数, 含 l1, a1, lambda0.

    输出:
    -----
    hR: 模型预言值.
    """
    return p["l1"] * (lambda_ ** (-p["a1"])) * np.exp(-lambda_ / p["lambda0"])


def fit_hR_extrap(
    lambda_: np.ndarray,
    hR: np.ndarray,
    fit_range: tuple[float, float],
    p0: dict[str, float],
) -> dict[str, np.ndarray | float | int]:
    """
    在拟合区间内用关联 least-squares 逐 bootstrap 拟合 Eq. (9).

    参数:
    -----
    lambda_: 格点 lambda, para: lam_idx.
    hR: 逐 bootstrap 的 hR, para: sample, lam_idx.
    fit_range: 拟合区间 (lambda_lo, lambda_hi).
    p0: 拟合参数初值, 含 l1, a1, lambda0.

    输出:
    -----
    fit_result: 逐样本 l1, a1, lambda0 及均值拟合 chi2, dof.
    """
    mask = (lambda_ >= fit_range[0]) & (lambda_ <= fit_range[1])
    lambda_fit = lambda_[mask]
    hR_fit = hR[:, mask]
    cov = calc_cov(hR_fit)
    x = lambda_fit[None, :]
    fit_result, chi2, dof, _ = fit(
        x,
        hR_fit,
        cov,
        func=lambda x_, p: model_hR(x_[0], p),
        p0=p0,
        nonlinear_solver="least_squares",
    )
    fit_result["chi2"] = chi2
    fit_result["dof"] = dof
    return fit_result


def plot_hR_fit(
    conf_short: str,
    p: int,
    lambda_: np.ndarray,
    hR: np.ndarray,
    fit_result: dict[str, np.ndarray | float | int],
    fit_range: tuple[float, float],
    save_path: Path,
) -> None:
    """
    绘制原始 hR 数据和覆盖 0 到 XLIM 右端的 Eq. (9) 拟合结果.

    参数:
    -----
    conf_short: 组态短标识.
    p: 格点动量整数.
    lambda_: 格点 lambda, para: lam_idx.
    hR: 逐 bootstrap 的 hR, para: sample, lam_idx.
    fit_result: 逐样本拟合参数及 chi2, dof.
    fit_range: 拟合区间 (lambda_lo, lambda_hi).
    save_path: 图片保存路径.
    """
    l1_values = np.asarray(fit_result["l1"], dtype=float)
    a1_values = np.asarray(fit_result["a1"], dtype=float)
    lambda0_values = np.asarray(fit_result["lambda0"], dtype=float)

    x_model, hR_model_samples = calc_curve_band(
        model_hR,
        {
            "l1": l1_values,
            "a1": a1_values,
            "lambda0": lambda0_values,
        },
        (0.5, XLIM[1]),
        n_point=300,
    )
    hR_model_mean = hR_model_samples.mean(axis=0)
    hR_model_err = sem(hR_model_samples)

    hR_mean = hR.mean(axis=0)
    hR_err = sem(hR)

    l1_text = rf"{l1_values.mean():.2f}\pm{sem(l1_values):.2f}"
    a1_text = rf"{a1_values.mean():.2f}\pm{sem(a1_values):.2f}"
    lambda0_text = (
        rf"{lambda0_values.mean():.2f}\pm{sem(lambda0_values):.2f}")
    chi2 = float(fit_result["chi2"])
    dof = int(fit_result["dof"])
    if dof > 0:
        chi2_text = (
            r"$\chi^2/{\rm dof}="
            f"{chi2:.2f}/{dof}={chi2 / dof:.2f}$"
        )
    else:
        chi2_text = (
            r"$\chi^2/{\rm dof}="
            f"{chi2:.2f}/{dof}$"
        )
    text = "\n".join([
        rf"$l_1={l1_text}$",
        rf"$a_1={a1_text}$",
        rf"$\lambda_0={lambda0_text}$",
        chi2_text,
    ])

    fit_range_x = np.array([fit_range[0], fit_range[1]])
    fit_range_mean = np.full(2, 0.5 * (YLIM[0] + YLIM[1]))
    fit_range_err = np.full(2, 0.5 * (YLIM[1] - YLIM[0]))
    band_data = {
        "fit range": (
            fit_range_x, fit_range_mean, fit_range_err, -1,
        ),
        "model": (x_model, hR_model_mean, hR_model_err, 6),
    }
    raw_data = {
        "lattice data": (lambda_, hR_mean, hR_err, 0),
    }

    p_gev = calc_momentum_GeV(p, conf_short)
    plot_errbar1(
        raw_data,
        save_path,
        xlabel=r"$\lambda=zP_z$",
        ylabel=r"$h_R^n(\lambda)$",
        xlim=[XLIM[0], XLIM[1]],
        ylim=[YLIM[0], YLIM[1]],
        title=f"{conf_short}, $p={p_gev:.2f}$ GeV",
        x_offset=0.0,
        show_xgrid=True,
        show_ygrid=True,
        band_data=band_data,
        band_x_offset=0.0,
        text=text,
        text_loc="upper right",
        legend_loc="lower left",
    )
