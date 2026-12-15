"""CPU audit of a completed dataset's GazeSpot Router A/B/C experiment."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cscwd_router.code.stag.gazespot_audit import audit

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("preflight", "source-summary", "data-path", "evaluation-dir", "output"):
        p.add_argument("--"+flag, required=True)
    audit(p.parse_args())
