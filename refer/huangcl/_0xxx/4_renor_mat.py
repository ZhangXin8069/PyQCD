#!/public/home/huangcl/.venv3_10/bin/python
"""读取各组态裸矩阵元, 逐样本归一化并按式(5)做 hybrid 重整化.

输入:
    11_fit_hB/01_data/<conf>/hB.npz: 各动量裸矩阵元.
    01_data/zr.npz: Pz=0 自重整化拟合样本.
输出:
    01_data/hR_norm<conf>.npz: 各非零动量的逐样本 h_R 和 lambda.
    03_fig_rep/hR_eq5_<conf>.png: h_R 对 lambda 的误差棒图.
"""

import sys
import time
from dataclasses import dataclass
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "98_tools"))
from output_tools import save_npz  # noqa: E402  # type: ignore
from renormal_tools import (  # noqa: E402  # type: ignore
    calc_hybrid_renormalization,
    get_norm_hb,
    load_zr_data,
    plot_hybrid_result,
)


@dataclass(frozen=True)
class RenormConfig:
    """hybrid 重整化配置, 包含组态动量映射, 分段点和输入输出路径."""

    momenta_by_conf: dict[str, tuple[int, ...]]
    z_s: float
    data_dir: Path
    zr_path: Path
    save_data_dir: Path
    fig_dir: Path


def init() -> RenormConfig:
    """
    初始化 hybrid 重整化的读取, 计算和保存配置.

    输出:
    -----
    Renorm: hybrid 重整化配置.
    """
    MOMENTA_BY_CONF = {
        "c24p29": (2, 3),
        "c32p29": (2, 3, 4),
        "e32p29": (2, 3, 4),
        "f32p30": (2, 3, 4),
        "h48p32": (2, 3, 4),
    }
    Z_S = 0.30  # fm
    DATA_DIR = here.parent / "11_fit_hB" / "01_data"
    ZR_PATH = here / "01_data" / "zr.npz"
    SAVE_DATA_DIR = here / "01_data"
    FIG_DIR = here / "03_fig_rep"

    Renorm = RenormConfig(
        momenta_by_conf=MOMENTA_BY_CONF,
        z_s=Z_S,
        data_dir=DATA_DIR,
        zr_path=ZR_PATH,
        save_data_dir=SAVE_DATA_DIR,
        fig_dir=FIG_DIR,
    )
    return Renorm


if __name__ == "__main__":
    t_total_begin = time.perf_counter()
    Renorm = init()
    zr_data = load_zr_data(Renorm.zr_path)
    for conf_short, momenta in Renorm.momenta_by_conf.items():
        hb0_norm = get_norm_hb(
            (conf_short,), 0, Renorm.data_dir)[conf_short]
        hb_by_mom = {
            mom: get_norm_hb((conf_short,), mom, Renorm.data_dir)[conf_short]
            for mom in momenta
        }
        result = calc_hybrid_renormalization(
            conf_short, hb0_norm, hb_by_mom, zr_data, Renorm.z_s)
        save_npz(
            Renorm.save_data_dir / f"hR_norm{conf_short}.npz",
            name="hR",
            **result,
        )
        plot_hybrid_result(
            conf_short, momenta, result, Renorm.fig_dir)
    print(f"job done, time={time.perf_counter() - t_total_begin:.0f}s")
