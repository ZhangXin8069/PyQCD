"""Run a frozen E32P29 task with the validated paired-threshold worker."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'landau_wilson_C24_F32_theta_pilot_20261202'))
import worker

if __name__ == '__main__':
    worker.ROOT = ROOT
    worker.run(int(sys.argv[1]))
