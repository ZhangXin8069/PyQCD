#!/public/home/huangcl/.venv3_10/bin/python
"""对 07/10 的 hybrid 重整化 hR 数据做逐 bootstrap 大 lambda 外推拟合.

输入:
    10_hybrid_renormal/01_data/hR_norm<conf>.npz: p{p}_lambda, p{p}_hRnorm.
输出:
    02_data/<conf>/fit_p{p}.npz: l1, a1, lambda0, chi2, dof.
    03_fig_rep/<conf>/fit_<conf>_<p>.png: 原始 hR 与 Eq. (9) 拟合结果.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "98_tools"))

from output_tools import save_npz  # noqa: E402  # type: ignore
from extrap_tools import (  # noqa: E402  # type: ignore
    fit_hR_extrap,
    load_hR,
    plot_hR_fit,
)


@dataclass(frozen=True)
class ExtrapConfig:
    """大 lambda 外推的拟合区间和输入输出配置."""

    fit_ranges: dict[str, dict[int, tuple[float, float]]]
    p0: dict[str, float]
    hR_dir: Path
    save_data_dir: Path
    fig_dir: Path


def init() -> ExtrapConfig:
    """
    初始化各组态动量的拟合区间和路径.

    输出:
    -----
    Extrap: 大 lambda 外推配置.
    """
    FIT_RANGES = {
        # "c24p29": {
        #     2: (4.0, 7.5),
        #     3: (5.0, 11.3),
        # },
        # "c32p29": {
        #     2: (2.6, 5.7),
        #     3: (4.1, 8.3),
        #     4: (6.2, 10.3),
        # },
        "e32p29": {
            #     2: (1.9, 4.0),
            #     3: (2.3, 7.1),
            4: (7, 11),
        },
        # "f32p30": {
        #     2: (3.1, 5.5),
        #     3: (4.7, 8.3),
        #     4: (5.4, 11.0),
        # },
        # "h48p32": {
        #     2: (1.5, 3.7),
        #     3: (1.5, 5.5),
        #     4: (4.1, 7.4),
        # },
    }
    FIT_P0 = {"l1": 2.0, "a1": 0.0, "lambda0": 4.0}
    HR_DIR = here.parent / "10_hybrid_renormal" / "01_data"
    SAVE_DATA_DIR = here / "02_data"
    FIG_DIR = here / "03_fig_rep"

    Extrap = ExtrapConfig(
        fit_ranges=FIT_RANGES,
        p0=FIT_P0,
        hR_dir=HR_DIR,
        save_data_dir=SAVE_DATA_DIR,
        fig_dir=FIG_DIR,
    )
    return Extrap


if __name__ == "__main__":
    t_total_begin = time.perf_counter()
    Extrap = init()
    for conf_short, p_ranges in Extrap.fit_ranges.items():
        hR_path = Extrap.hR_dir / f"hR_norm{conf_short}.npz"
        print(f"loading hR: {hR_path}")
        for p, fit_range in p_ranges.items():
            lambda_, hR = load_hR(hR_path, p)
            fit_result = fit_hR_extrap(
                lambda_, hR, fit_range, Extrap.p0)
            chi2 = float(fit_result["chi2"])
            dof = int(fit_result["dof"])
            print(f"{conf_short}, p={p}: chi2={chi2:.3f}, dof={dof}")
            save_npz(
                Extrap.save_data_dir / conf_short / f"fit_p{p}.npz",
                name=f"{conf_short} p{p} fit",
                **fit_result,
            )
            plot_hR_fit(
                conf_short,
                p,
                lambda_,
                hR,
                fit_result,
                fit_range,
                Extrap.fig_dir / conf_short / f"fit_{conf_short}_p{p}.png",
            )
    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
