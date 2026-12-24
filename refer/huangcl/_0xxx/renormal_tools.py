"""胶子 Z_R 自重整化拟合工具.

主要功能:
    get_norm_hb: 读取任意动量 hB, 剔除样本并逐样本归一化.
    get_interpolated_data: 读取 P0 hB 并插值到公共 z 网格.
    calc_hpert: 计算胶子一圈短距系数 hpert.
    log_zr: 按胶子 Eq. (6) 计算 ln Z_R.
    prepare_fit_data: 组装拟合输入, 返回对角协方差.
    model: 构造短距微扰项与长距共享项组成的联合模型.
    fit_data: 完成 Z_R 分段联合拟合, 返回参数和拟合优度.
    calc_sample_chi2: 根据拟合结果逐样本计算数据 chi2.
    plot_result: 绘制 hB/Z_R 和拟合结果.
    load_zr_data: 读取 Z_R 拟合样本.
    calc_hybrid_renormalization: 按 Eq. (5) 计算逐样本 hybrid 重整化矩阵元.
    plot_hybrid_result: 绘制 hybrid 重整化 h_R 对 lambda 的误差棒图.
"""

import ctypes
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "98_tools"))
from analysis_tools import calc_momentum_GeV, sem  # noqa: E402  # type: ignore
from fit_tools import calc_chi2, calc_cov, cov_svdcut, fit  # noqa: E402  # type: ignore
from figure_tools import plot_errbar, plot_errbar1  # noqa: E402  # type: ignore
from output_tools import format_mean_err  # noqa: E402  # type: ignore
from snsc_params import get_conf  # noqa: E402  # type: ignore


HBAR_C = 0.1973
NF = 3.0
CA = 3.0
B0 = 11.0 - 2.0 * NF / 3.0
MU = 2.0
EXCLUDE_SAMPLE_IDS = [684]


def get_norm_hb(conf_short: tuple[str, ...], p: int,
                data_dir: Path) -> dict[str, np.ndarray]:
    """
    读取任意动量的 hB 数据, 剔除指定样本并逐样本归一化.

    参数:
    -----
    conf_short: 组态简称.
    p: 动量.
    data_dir: 数据目录.

    输出:
    -----
    hb_by_conf: 归一化 hB 数据, para: [conf], sample, z.
    """
    hb_by_conf = {}
    print(f"Excluded common bootstrap samples: {list(EXCLUDE_SAMPLE_IDS)}")
    for conf in conf_short:
        with np.load(data_dir / conf / "hB.npz") as data:
            # para: sample, z
            hb = data[str(p)][:, :18]
        hb = np.delete(hb, EXCLUDE_SAMPLE_IDS, axis=0)
        # para: sample, z
        hb_norm = hb / hb[:, :1]
        hb_by_conf[conf] = hb_norm
    return hb_by_conf


def get_interpolated_data(conf_short: tuple[str, ...], data_dir: Path,
                          z0: float, z2: float,
                          z_step: float) -> tuple[dict, np.ndarray]:
    """
    读取 P0 hB 数据并插值到公共物理距离网格.

    参数:
    -----
    conf_short: 组态简称.
    data_dir: 数据目录.
    z0: z 网格起点.
    z2: z 网格终点.
    z_step: z 网格步长.

    输出:
    -----
    hb_by_conf: 插值后的归一化 hB 数据和格距信息, hb_interp para: sample, z_idx.
    z_interp: 物理距离, para: z_idx.
    """
    z_interp = np.round(np.arange(z0, z2 + z_step / 2, z_step), 8)
    hb_norm_by_conf = get_norm_hb(conf_short, 0, data_dir)
    hb_by_conf = {}
    for conf, hb_norm in hb_norm_by_conf.items():
        a_fm = get_conf(conf)["lattice_spacing"]
        # para: z
        z_native = np.arange(hb_norm.shape[1]) * a_fm
        # para: sample, z
        hb_interp = np.array([np.interp(z_interp, z_native, row)
                              for row in hb_norm])
        hb_by_conf[conf] = {"a_fm": a_fm, "hb_interp": hb_interp}
    return hb_by_conf, z_interp


def calc_hpert(z_fit: np.ndarray) -> tuple[float, np.ndarray]:
    """
    计算强耦合常数和胶子一圈短距系数.

    参数:
    -----
    z_fit: 物理距离, para: z_idx.

    输出:
    -----
    alpha_s: 强耦合常数.
    hpert: 短距系数, para: z_idx.
    """
    ctypes.CDLL(
        str(Path(sys.prefix) / "lib" / "libLHAPDF.so"),
        mode=ctypes.RTLD_GLOBAL,
    )
    import lhapdf

    lhapdf.setVerbosity(0)
    alpha_s = lhapdf.mkPDF(
        "NNPDF31_nnlo_as_0118", 0).alphasQ(MU)
    print(f"alpha_s({MU:g} GeV) = {alpha_s:.3f}")
    z_gev = z_fit / HBAR_C

    # old hpert
    # hpert = 1.0 + alpha_s * CA / (4.0 * np.pi) * (
    #     5.0 / 3.0 * np.log(z_gev**2 * MU**2 *
    #                        np.exp(2.0 * np.euler_gamma) / 4.0) + 3.0
    # )

    # new hpert
    hpert = 1.0 + alpha_s * CA / (12.0 * np.pi) * (
        5.0 * np.log(z_gev**2 * MU**2 *
                     np.exp(2.0 * np.euler_gamma) / 4.0) + 16.0
    )
    return alpha_s, hpert


def log_zr(z: np.ndarray, a: np.ndarray, k: float, log_lambda: float,
           m0: float, d: float) -> np.ndarray:
    """
    计算 ln Z_R.

    参数:
    -----
    z: 物理距离, 单位 GeV^{-1}, para: z_idx.
    a: 晶格间距, 单位 GeV^{-1}.
    k: 拟合参数.
    log_lambda: 拟合参数 ln(Lambda_QCD / GeV).
    m0: 拟合参数, 单位 GeV.
    d: 拟合参数.

    输出:
    -----
    log_zr: ln Z_R, para: z_idx.
    """
    log_a = np.log(a) + log_lambda
    return (
        (k / (a * log_a) + m0) * z
        + 5.0 * CA / (3.0 * B0) * (np.log(-log_a) -
                                   np.log(np.log(MU) - log_lambda))
        + np.log(1.0 + d / log_a)
    )


def prepare_fit_data(
        hb_by_conf: dict, z_fit: np.ndarray,
        z_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    组装拟合输入和协方差矩阵.

    参数:
    -----
    hb_by_conf: 插值后的归一化 hB 数据, para: [conf], sample, z_idx.
    z_fit: 拟合 z 网格, para: z_idx.
    z_idx: 拟合窗口索引.

    输出:
    -----
    x: 模型自变量 (z, a), 单位 GeV^{-1}, para: x_i, data_idx.
    y: ln hB 数据, para: sample, data_idx.
    cov: 对角协方差矩阵, para: data_idx, data_idx.
    """
    for idx, z in enumerate(z_fit):
        bad_confs = [
            conf for conf, item in hb_by_conf.items()
            if np.any(~np.isfinite(item["hb_interp"][:, z_idx[idx]]) |
                      (item["hb_interp"][:, z_idx[idx]] <= 0))
        ]
        if bad_confs:
            print(f"Invalid log data: z={z:.3f} fm, "
                  f"conf={', '.join(bad_confs)}")
            raise RuntimeError("hB cannot be used for log fitting")

    n_ensemble = len(hb_by_conf)
    n_sample = next(iter(hb_by_conf.values()))["hb_interp"].shape[0]
    n_z = z_idx.size

    # para: sample, ensemble_idx, z_idx
    y_parts = np.empty((n_sample, n_ensemble, n_z))
    for ensemble_idx, item in enumerate(hb_by_conf.values()):
        # para: sample, z_idx
        hb_fit = item["hb_interp"]
        y_parts[:, ensemble_idx, :] = np.log(hb_fit[:, z_idx])

    # para: sample, data_idx
    y = y_parts.reshape(n_sample, -1)

    # para: ensemble_idx, z_idx, z_idx
    cov_parts = np.empty((n_ensemble, n_z, n_z))
    for ensemble_idx in range(n_ensemble):
        cov_parts[ensemble_idx] = calc_cov(y_parts[:, ensemble_idx, :])

    # para: data_idx, data_idx
    cov = block_diag(*cov_parts)
    cov = cov_svdcut(cov, -1)

    # para: x_i, ensemble_idx, z_idx
    x_parts = np.empty((2, n_ensemble, n_z))
    for ensemble_idx, item in enumerate(hb_by_conf.values()):
        for fit_z_idx, z in enumerate(z_fit):
            x_parts[0, ensemble_idx, fit_z_idx] = z / HBAR_C
            x_parts[1, ensemble_idx, fit_z_idx] = item["a_fm"] / HBAR_C

    # para: x_i, data_idx
    x = x_parts.reshape(2, -1)
    return x, y, cov


def model(X: np.ndarray, p: dict, short: np.ndarray,
          hpert: np.ndarray, z_long: np.ndarray) -> np.ndarray:
    """
    构造短距微扰项与长距共享项组成的联合模型.

    参数:
    -----
    X: 模型自变量 (z, a), 单位 GeV^{-1}, para: x_i, data_idx.
    p: 拟合参数.
    short: 短距分支掩码, para: z_idx.
    hpert: 短距系数, para: z_idx.
    z_long: 长距 z 网格, para: z_idx.

    输出:
    -----
    log_model: ln hB 模型值, para: data_idx.
    """
    # para: ensemble_idx, z_idx
    z_gev = X[0].reshape(-1, short.size)
    # para: ensemble_idx, z_idx
    a_gev = X[1].reshape(-1, short.size)
    # para: z_idx
    g = np.array([p[f"g_{idx}"] for idx in range(len(z_long))])
    # para: z_idx
    branch = np.concatenate((
        np.log(hpert[short]),
        g - p["m0"] * z_long / HBAR_C,
    ))
    # para: ensemble_idx, z_idx
    log_model = log_zr(
        z_gev, a_gev, p["k"], p["logLambda"], p["m0"], p["d"]) + branch
    # para: data_idx
    return log_model.ravel()


def fit_data(hb_by_conf: dict, z_fit: np.ndarray, z1: float,
             hpert: np.ndarray, z0: float, z2: float,
             fit_p0: dict[str, float],
             fit_rol: dict[str, float]) -> dict:
    """
    完成 Z_R 分段联合拟合.

    参数:
    -----
    hb_by_conf: 插值后的归一化 hB 数据, para: [conf], sample, z_idx.
    z_fit: 完整 z 网格, para: z_idx.
    z1: 分段点.
    hpert: 短距系数, para: z_idx.
    z0: 拟合窗口起点.
    z2: 拟合窗口终点.
    fit_p0: 拟合参数初值.
    fit_rol: 拟合参数约束半径.

    输出:
    -----
    fit_result: 拟合结果, para: [key], sample.
    """
    # para: z_idx
    z_idx = np.arange(
        np.searchsorted(z_fit, z0, side="left"),
        np.searchsorted(z_fit, z2, side="right"),
    )
    z_fit = z_fit[z_idx]
    hpert = hpert[z_idx]
    x, y, cov = prepare_fit_data(hb_by_conf, z_fit, z_idx)
    # para: z_idx
    short = (z_fit <= z1)
    z_long = z_fit[~short]
    p0 = dict(fit_p0)
    rol = {name: fit_rol[name] for name in p0}
    for idx in range(len(z_long)):
        p0[f"g_{idx}"] = 1.2
        rol[f"g_{idx}"] = fit_rol["g"]

    fit_func = partial(
        model,
        short=short,
        hpert=hpert,
        z_long=z_long,
    )
    # para: x_i, data_idx
    fit_params, chi2, dof, _ = fit(
        x, y, cov, func=fit_func, p0=p0, rol=rol,
        nonlinear_solver="lsqfit")

    # para: sample
    k_fit = fit_params["k"]
    log_lambda_fit = fit_params["logLambda"]
    d_fit = fit_params["d"]
    m0_fit = fit_params["m0"]
    lambda_fit = np.exp(log_lambda_fit)
    fit_stat = {
        "k": format_mean_err(k_fit.mean(), sem(k_fit)),
        "Lambda_QCD [GeV]": format_mean_err(
            lambda_fit.mean(), sem(lambda_fit)),
        "d": format_mean_err(d_fit.mean(), sem(d_fit)),
        "m0 [GeV]": format_mean_err(m0_fit.mean(), sem(m0_fit)),
        "chi2/dof": f"{chi2:.2f}/{dof}={chi2 / dof:.2f}",
    }
    for name, value in fit_stat.items():
        print(f"{name}: {value}")

    fit_result = {
        "k": k_fit,
        "Lambda_QCD": lambda_fit,
        "d": d_fit,
        "m0": m0_fit,
        "chi2": chi2,
        "dof": dof,
    }
    for idx in range(len(z_long)):
        fit_result[f"g_{idx}"] = fit_params[f"g_{idx}"]
    return fit_result


def calc_sample_chi2(
        hb_by_conf: dict, fit_result: dict,
        z_fit: np.ndarray, z1: float, hpert: np.ndarray,
        z0: float, z2: float) -> np.ndarray:
    """
    根据拟合结果逐样本重新计算数据 chi2.

    参数:
    -----
    hb_by_conf: 插值后的归一化 hB 数据, para: [conf], sample, z_idx.
    fit_result: 拟合结果, para: [key], sample.
    z_fit: 完整 z 网格, para: z_idx.
    z1: 分段点.
    hpert: 短距系数, para: z_idx.
    z0: 拟合窗口起点.
    z2: 拟合窗口终点.

    输出:
    -----
    chi2: 每个样本的数据 chi2, para: sample.
    """
    z_idx = np.arange(
        np.searchsorted(z_fit, z0, side="left"),
        np.searchsorted(z_fit, z2, side="right"),
    )
    z_fit = z_fit[z_idx]
    hpert = hpert[z_idx]
    x, y, cov = prepare_fit_data(hb_by_conf, z_fit, z_idx)
    short = (z_fit <= z1)
    z_long = z_fit[~short]

    n_sample = y.shape[0]
    chi2 = np.empty(n_sample)
    for sample_idx in range(n_sample):
        p = {
            "k": fit_result["k"][sample_idx],
            "logLambda": np.log(fit_result["Lambda_QCD"][sample_idx]),
            "m0": fit_result["m0"][sample_idx],
            "d": fit_result["d"][sample_idx],
        }
        for idx in range(len(z_long)):
            p[f"g_{idx}"] = fit_result[f"g_{idx}"][sample_idx]
        y_fit = model(x, p, short, hpert, z_long)
        chi2[sample_idx] = calc_chi2(y[sample_idx], y_fit, cov)
    return chi2


def plot_result(hb_by_conf: dict, fit_result: dict, z_fit: np.ndarray,
                hpert: np.ndarray, z0: float, z1: float, z2: float,
                z_step: float, fig_dir: Path) -> None:
    """
    绘制 hB/Z_R 和拟合结果并保存图片.

    参数:
    -----
    hb_by_conf: 插值后的归一化 hB 数据, para: [conf], sample, z_idx.
    fit_result: 拟合结果, para: [key], sample.
    z_fit: 完整 z 网格, para: z_idx.
    hpert: 短距系数, para: z_idx.
    z0: 绘图和拟合窗口起点.
    z1: 分段点.
    z2: 绘图和拟合窗口终点.
    z_step: z 网格步长.
    fig_dir: 图片输出目录.
    """
    k_fit = fit_result["k"][:, None]
    log_lambda_fit = np.log(fit_result["Lambda_QCD"])[:, None]
    d_fit = fit_result["d"][:, None]
    m0_fit = fit_result["m0"][:, None]
    z_start = np.searchsorted(z_fit, z0, side="left")
    z_stop = np.searchsorted(z_fit, z2, side="right")
    z_fit_used = z_fit[z_start:z_stop]
    z_long = z_fit_used[z_fit_used > z1]
    # para: sample, z
    g_sample = np.empty((k_fit.shape[0], len(z_long)))
    for idx in range(len(z_long)):
        g_sample[:, idx] = fit_result[f"g_{idx}"]

    # para: sample, z
    hr_long = np.exp(
        g_sample - m0_fit * z_long / HBAR_C)
    raw_data = {}
    for color_idx, (conf, item) in enumerate(hb_by_conf.items()):
        # para: sample, z
        hb = item["hb_interp"]
        zr = log_zr(z_fit[None, :] / HBAR_C,
                    item["a_fm"] / HBAR_C, k_fit, log_lambda_fit,
                    m0_fit, d_fit)
        # para: sample, z
        ratio = hb / np.exp(zr)
        raw_data[f"{conf}, a={item['a_fm']:.4f} fm"] = (
            z_fit, ratio.mean(axis=0), sem(ratio), color_idx)

    curves = {
        "Gluon Pert. NLO": (z_fit, hpert, len(raw_data)),
    }
    band_data = {
        r"$\exp(g-m_0z)$": (
            z_long, hr_long.mean(axis=0), sem(hr_long), len(raw_data) + 1),
    }

    k_values = fit_result["k"]
    lambda_values = fit_result["Lambda_QCD"]
    d_values = fit_result["d"]
    m0_values = fit_result["m0"]
    k_text = rf"{k_values.mean():.2f}\pm{sem(k_values):.2f}"
    lambda_text = (
        rf"{lambda_values.mean():.2f}\pm{sem(lambda_values):.2f}")
    d_text = rf"{d_values.mean():.2f}\pm{sem(d_values):.2f}"
    m0_text = rf"{m0_values.mean():.2f}\pm{sem(m0_values):.2f}"
    text = (
        rf"$\Lambda_{{\rm QCD}}={lambda_text}\ {{\rm GeV}}$" "\n"
        rf"$k={k_text}$" "\n"
        rf"$d={d_text}$" "\n"
        rf"$m_0={m0_text}\ {{\rm GeV}}$" "\n"
        rf"$\chi^2/{{\rm dof}}={fit_result['chi2']:.2f}/"
        rf"{fit_result['dof']}={fit_result['chi2'] / fit_result['dof']:.2f}$"
    )

    z_tag = [int(round(value * 100)) for value in (
        z0, z1, z2, z_step)]
    fig_path = fig_dir / (
        f"zr_zt{z_tag[0]}_{z_tag[1]}_{z_tag[2]}"
        f"_step{z_tag[3]}.png")
    title = (
        rf"$z_0,z_1,z_2={z0:.2f},"
        rf"{z1:.2f},{z2:.2f}$ fm")

    plot_errbar1(
        raw_data, fig_path,
        xlabel=r"$z$ (fm)", ylabel=r"$h_B^n/Z_R$",
        xlim=[z0 - 0.02, z2 + 0.02],
        ylim=[0.5, 2.0],
        title=title, x_offset=0.002,
        show_xgrid=True, show_ygrid=True,
        band_data=band_data, band_x_offset=0.0,
        curves=curves,
        text=text, text_loc="lower center",
        legend_loc="lower left",
    )


def load_zr_data(zr_path: Path) -> dict[str, np.ndarray]:
    """
    读取 Z_R 拟合样本.

    参数:
    -----
    zr_path: Z_R 拟合结果文件路径.

    输出:
    -----
    zr_data: 拟合参数样本, 含 k, Lambda_QCD, m0, d, 每个数组 para: sample.
    """
    with np.load(zr_path) as data:
        zr_data = {
            name: data[name].astype(float)
            for name in ("k", "Lambda_QCD", "m0", "d")
        }
    return zr_data


def calc_hybrid_renormalization(
        conf_short: str, hb0_norm: np.ndarray,
        hb_by_mom: dict[int, np.ndarray],
        zr_data: dict[str, np.ndarray],
        z_s: float) -> dict[str, np.ndarray]:
    """
    做逐样本 hybrid 重整化. z <= z_s 采用 ratio 重整化, z > z_s 采用 self 重整化.

    参数:
    -----
    conf_short: 组态简称.
    hb0_norm: P=0 归一化 hB 数据, para: sample, z.
    hb_by_mom: 各非零动量归一化 hB 数据, key 为动量, value para: sample, z.
    zr_data: 拟合参数样本, 含 k, Lambda_QCD, m0, d, 每个数组 para: sample.
    z_s: 短距和长距分支的分段点, 单位 fm.

    输出:
    -----
    result: hybrid 重整化结果, 含 p{p}_hRnorm (para: sample, z) 和
        p{p}_lambda (para: z).
    """
    a_fm = get_conf(conf_short)["lattice_spacing"]
    # para: z
    z_fm = np.arange(hb0_norm.shape[1], dtype=float) * a_fm
    short_mask = (z_fm <= z_s)
    long_mask = ~short_mask

    k = zr_data["k"]
    log_lambda = np.log(zr_data["Lambda_QCD"])
    m0 = zr_data["m0"]
    d = zr_data["d"]
    # para: sample
    hb0_at_zs = np.array([
        np.interp(z_s, z_fm, row) for row in hb0_norm
    ])
    # para: sample
    zr_at_zs = np.exp(log_zr(
        z_s / HBAR_C,
        a_fm / HBAR_C,
        k,
        log_lambda,
        m0,
        d,
    ))
    # para: sample
    eta_s = zr_at_zs / hb0_at_zs
    # para: sample, z
    zr_long = np.exp(log_zr(
        z_fm[long_mask][None, :] / HBAR_C,
        a_fm / HBAR_C,
        k[:, None],
        log_lambda[:, None],
        m0[:, None],
        d[:, None],
    ))

    result = {}
    for mom, hb_norm in hb_by_mom.items():
        # para: sample, z
        hR_norm = np.empty_like(hb_norm)
        hR_norm[:, short_mask] = (
            hb_norm[:, short_mask] / hb0_norm[:, short_mask])
        hR_norm[:, long_mask] = (
            eta_s[:, None] * hb_norm[:, long_mask] / zr_long)

        p_gev = calc_momentum_GeV(mom, conf_short)
        # para: z
        lambda_ = z_fm / HBAR_C * p_gev
        result[f"p{mom}_hRnorm"] = hR_norm
        result[f"p{mom}_lambda"] = lambda_
    return result


def plot_hybrid_result(conf_short: str, momenta: tuple[int, ...],
                       result: dict[str, np.ndarray],
                       fig_dir: Path) -> None:
    """
    绘制各动量的 hybrid 重整化 h_R 对 lambda 的误差棒图.

    参数:
    -----
    conf_short: 组态简称.
    momenta: 待绘制的非零动量.
    result: hybrid 重整化结果, 含 p{p}_hRnorm (para: sample, z) 和
        p{p}_lambda (para: z).
    fig_dir: 图片输出目录.
    """
    a_fm = get_conf(conf_short)["lattice_spacing"]
    plot_data = {}
    for mom in momenta:
        hR_norm = result[f"p{mom}_hRnorm"]
        lambda_ = result[f"p{mom}_lambda"]
        pz_gev = calc_momentum_GeV(mom, conf_short)
        plot_data[rf"$p={pz_gev:.2f}\,\mathrm{{GeV}}$"] = (
            lambda_, hR_norm.mean(axis=0), sem(hR_norm))

    plot_errbar(
        plot_data,
        fig_dir / f"hR_{conf_short}.png",
        xlabel=r"$\lambda=zP_z$",
        ylabel=r"$h_R^n(\lambda)$",
        xlim=[-0.5, 14],
        ylim=[-0.6, 1.1],
        title=f"{conf_short}, $a={a_fm:.5f}$ fm",
        x_offset=0.0,
        show_xgrid=True,
        show_ygrid=True,
        legend_loc="lower left",
    )
