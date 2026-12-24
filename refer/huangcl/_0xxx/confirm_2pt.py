#!/public/home/huangcl/.venv3_10/bin/python
"""比较本项目质子 2pt 与参考数据的共同有效时间片."""

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "98_tools"))
from comparison_data_tools import compare_data  # noqa: E402  # type: ignore

CONF_ID = 11000
NT = 64
DT_MIN = 2
DT_MAX = 29

REF_FILE = Path(
    "/public/group/lqcd/donghx/2pt_Result/"
    "beta6.20_mu-0.2770_ms-0.2400_L32x64/momsmear3x/11000/"
    "twopt_slice_pp_Px3Py0Pz0_eginphase3_Cg5g4_nopol_ss_conf11000.npy"
)
NEW_FILE = PROJECT_DIR / "spt03_proton" / "test" / (
    f"momsmear_pp_Px3Py0Pz0_conf{CONF_ID}.npy"
)

if __name__ == "__main__":
    ref_data = np.load(REF_FILE)
    new_data = np.load(NEW_FILE)

    ref_dt = np.empty((NT, NT), dtype=ref_data.dtype)
    for t_source in range(NT):
        for t_sink in range(NT):
            dt = (t_sink - t_source) % NT
            ref_dt[dt, t_source] = ref_data[t_sink, t_source]

    ref_valid = ref_dt[DT_MIN:DT_MAX + 1, :]
    new_valid = new_data[DT_MIN:DT_MAX + 1, :]
    compare_data(
        [(ref_valid, new_valid, f"conf{CONF_ID}_dt{DT_MIN}-{DT_MAX}")],
        show_details=True,
    )
