"""Thesis GazeSpot-B Router GF 3+5 -> VAT 8; backbone/Router freeze policy fixed."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cscwd_router.code.stag.gazespot_run import run


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("gazefollow", "vat"), required=True)
    for flag in ("preflight", "data-path", "run-dir", "report-dir", "provenance"):
        p.add_argument("--" + flag, required=True)
    p.add_argument("--gf-summary")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--grad-accumulation", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if (a.dataset == "vat") != bool(a.gf_summary):
        p.error("--gf-summary is required only for VAT")
    if min(a.batch_size, a.eval_batch_size, a.grad_accumulation) < 1 or a.workers < 0:
        p.error("batch/accumulation must be positive; workers must be nonnegative")
    # First round is a recorded recipe, not a parameter-search interface.
    a.support_epochs, a.decoder_epochs = (3, 5) if a.dataset == "gazefollow" else (0, 8)
    a.keep_ratio, a.seed, a.size = .5, 0, "b"
    a.router_lr, a.decoder_lr, a.inout_lr = (1e-3, 1e-4, 1e-3) if a.dataset == "gazefollow" else (0., 1e-5, 1e-3)
    a.weight_decay, a.clip_norm, a.budget_weight = 0., 1., .05
    a.router_hidden_dim, a.router_temperature, a.escape_tokens = 256, 1., 8
    a.train_frame_rate, a.test_frame_rate, a.log_every = 6, 6, 50
    return a

if __name__ == "__main__": run(parse_args())
