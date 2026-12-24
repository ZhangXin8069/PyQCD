from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PRODUCTION = ROOT.parent / "quark_l32x96_B_rf025_front50_20261127"
ACTIVE_CODE = ROOT.parent / "quark_gf_rf025_front50_missing_na100_20261203" / "f32"
CUDA_TEST = ROOT.parent / "quark_gf_cuda_contraction_20261208"
sys.path[:0] = [str(ACTIVE_CODE), str(CUDA_TEST)]

TASK = 1
CURRENT = 0
NE = 200
NV = 400
NZ = 21
