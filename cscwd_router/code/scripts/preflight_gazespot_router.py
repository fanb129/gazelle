"""Inspect complete GazeSpot weights and actual data before training."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cscwd_router.code.stag.gazespot_preflight import preflight


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gf-checkpoint", required=True)
    p.add_argument("--vat-checkpoint", required=True)
    p.add_argument("--gf-data", required=True)
    p.add_argument("--vat-data", required=True)
    p.add_argument("--forward-device", choices=("none", "cpu", "cuda"), default="none")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)

if __name__ == "__main__": preflight(parse_args())
