#!/public/home/huangcl/.venv3_10/bin/python
"""比较不同 momsmear 的 NPcorr 数据与固定参考数据."""

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "98_tools"))
from comparison_data_tools import compare_data  # noqa: E402  # type: ignore

CONF_SHORT = "c32p29"
CONF_ID = 11000
MOMENTUM = [8, 0, 0]  # [Px, Py, Pz].
SMEAR_MOMENTUM = [-3, 0, 0]  # [px, py, pz], 按需修改.
MOMSMEAR_DIR = PROJECT_DIR / "test" / CONF_SHORT / str(CONF_ID)
REF_FILE = Path(
    "/public/home/huangcl/00_data/00_NP_2pt/cg5gt/momsmear3x/"
    "c32p29/11000/NPcorr_Px8Py0Pz0_conf11000.npy"
)
INPUT_FILE = MOMSMEAR_DIR / (
    f"NPcorr_Px{MOMENTUM[0]}Py{MOMENTUM[1]}Pz{MOMENTUM[2]}"
    f"_mx{SMEAR_MOMENTUM[0]}my{SMEAR_MOMENTUM[1]}"
    f"mz{SMEAR_MOMENTUM[2]}_conf{CONF_ID}.npy"
)

if __name__ == "__main__":
    ref = np.load(REF_FILE)
    new = np.load(INPUT_FILE)
    compare_data([(ref, new, INPUT_FILE.stem)], show_details=True)
    print(f"reference data: {REF_FILE}")
    print(f"compared data: {INPUT_FILE}")
