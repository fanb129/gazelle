"""Four fixed GF-only ViT-L cells on prepared ChildPlay test, without training."""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from cscwd_router.code.data_prep.childplay import PROTOCOL, atomic_json, load_prepared, reference, sha256
from cscwd_router.code.stag.childplay_models import VARIANTS, fixed_sources, build_cell


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=Path("/newhome/fb/dataset/ChildPlay/processed/test_zero_shot_v1/test_preprocessed.json"))
    p.add_argument("--evidence", type=Path, default=ROOT/"cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json")
    p.add_argument("--official-checkpoint", type=Path, default=ROOT/"checkpoints/gazelle_dinov2_vitl14.pt")
    p.add_argument("--run-id", default="20261228_vitl_seed0")
    p.add_argument("--report-root", type=Path, default=ROOT/"cscwd_router/results/childplay_zero_shot_v1")
    p.add_argument("--artifact-root", type=Path, default=ROOT/"experiments/cscwd_router/childplay_zero_shot_v1")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if a.batch_size < 1 or a.workers < 0 or Path(a.run_id).name != a.run_id or a.run_id in (".", ".."):
        p.error("invalid counts or run-id")
    return a


def run(args):
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"run from {ROOT}")
    payload = load_prepared(args.prepared)
    source, fixed = fixed_sources(args.evidence, args.official_checkpoint)
    from cscwd_router.code.stag.childplay import METRIC, evaluate
    import torch
    import numpy as np
    import cv2
    import sklearn
    new_sources = ["cscwd_router/code/data_prep/childplay.py", "data_prep/preprocess_childplay.py",
                   "cscwd_router/code/stag/childplay.py", "cscwd_router/code/stag/childplay_models.py",
                   "cscwd_router/code/scripts/eval_childplay_zero_shot.py",
                   "cscwd_router/code/scripts/run_childplay_zero_shot.sh",
                   "gazelle/model_v0_dinov2.py", "gazelle/backbone_v0_dinov2.py", "gazelle/utils.py"]
    common = {"protocol": PROTOCOL, "run_id": args.run_id, "training_dataset": "gazefollow",
              "target_training": False, "target_checkpoint_selection": False, "seed": 0,
              "precision": "fp32", "people_per_image": 1, "prepared": reference(args.prepared),
              "weights": fixed, "metric": METRIC, "batch_size": args.batch_size,
              "sources": {p: sha256(ROOT/p) for p in new_sources}}
    if args.check_only:
        print(json.dumps({"checked": True, "model_forward": False, "request": common,
                          "annotation_audit": payload["audit"]}, ensure_ascii=False, indent=2))
        return
    report_dir, artifact_dir = args.report_root/args.run_id, args.artifact_root/args.run_id
    manifest = report_dir/"manifest.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != common:
            raise ValueError("output exists or run configuration differs; use matching --resume or another run-id")
    else:
        atomic_json(manifest, common)
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
               "opencv": cv2.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
               "device": args.device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    if args.device == "cuda":
        runtime["gpu"] = torch.cuda.get_device_name(0)
    for variant in args.variants:
        output = report_dir/variant/"summary.json"
        request = {**common, "variant": variant}
        if output.exists():
            saved = json.loads(output.read_text())
            item = saved["predictions"]
            if not args.resume or saved["request"] != request or sha256(item["path"]) != item["sha256"]:
                raise ValueError(f"completed cell differs: {variant}")
            print(f"RESUME completed {variant}", flush=True)
            continue
        model, transform = build_cell(variant, fixed["artifacts"], source)
        model.to(args.device)
        predictions = artifact_dir/variant/"predictions.jsonl.gz"
        metrics, trace, identities = evaluate(model, transform, payload, args.prepared.parent, predictions,
                                             variant=variant, batch_size=args.batch_size,
                                             workers=args.workers, device=args.device)
        atomic_json(output, {"completed": True, "request": request, "metrics": metrics,
                             "trace": trace, "query_gt_sha256": identities,
                             "annotation_audit": payload["audit"], "runtime": runtime,
                             "predictions": reference(predictions)})
        print(json.dumps({"completed": variant, "metrics": metrics}), flush=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if all((report_dir/v/"summary.json").exists() for v in VARIANTS):
        cells = {v: json.loads((report_dir/v/"summary.json").read_text()) for v in VARIANTS}
        if any(c["request"] != {**common, "variant": v} for v, c in cells.items()):
            raise ValueError("four-cell requests differ")
        if len({c["query_gt_sha256"] for c in cells.values()}) != 1:
            raise ValueError("four-cell query identities or GT differ")
        if any(sha256(c["predictions"]["path"]) != c["predictions"]["sha256"] for c in cells.values()):
            raise ValueError("four-cell prediction artifact differs")
        final = {"completed": True, "request": common, "metrics": {v: c["metrics"] for v, c in cells.items()},
                 "reports": {v: reference(report_dir/v/"summary.json") for v in VARIANTS}}
        atomic_json(report_dir/"summary.json", final)
        rows = ["# ChildPlay · ViT-L · GF zero-shot", "", "| Variant | Group | Queries | Frames | AUC | L2 | GT coverage |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for v, cell in cells.items():
            for g, m in cell["metrics"].items():
                values = [v, g, m["persons"], m["frames"], m["auc"], m["l2"], m["routing_gt_point_coverage"]]
                rows.append("| " + " | ".join("—" if x is None else f"{x:.9f}" if isinstance(x, float) else str(x) for x in values) + " |")
        (report_dir/"summary.md").write_text("\n".join(rows) + "\n")
        print(f"COMPLETE {report_dir/'summary.json'}", flush=True)


if __name__ == "__main__":
    run(parse_args())
