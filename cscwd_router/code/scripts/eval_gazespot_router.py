"""Independent A/B/C accuracy, CPU complexity, or one fresh-process GPU timing cell."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cscwd_router.code.stag.gazespot_evaluation import accuracy, benchmark, complexity


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("accuracy", "complexity", "timing"))
    for flag in ("preflight", "source-summary", "data-path"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--output")
    p.add_argument("--output-dir")
    p.add_argument("--artifact-dir")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--order", choices=("forward", "reverse"), default="forward")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--latency-iters", type=int, default=200)
    p.add_argument("--throughput-iters", type=int, default=500)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.mode == "accuracy" and not (a.output_dir and a.artifact_dir):
        p.error("accuracy requires --output-dir and --artifact-dir")
    if a.mode != "accuracy" and not a.output:
        p.error("complexity/timing require --output")
    if a.mode == "timing" and a.batch_size not in (1, 8):
        p.error("first-round timing requires --batch-size 1 or 8")
    if min(a.batch_size, a.warmup, a.latency_iters, a.throughput_iters, a.repeats) < 1 or a.workers < 0:
        p.error("counts must be positive and workers nonnegative")
    return a

if __name__ == "__main__":
    args = parse_args()
    {"accuracy": accuracy, "complexity": complexity, "timing": benchmark}[args.mode](args)
