"""Continue fixed ChildPlay cells on a SHA-verified SSD copy and worker tensor LRU."""
import argparse
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from cscwd_router.code.data_prep.childplay import PROTOCOL, atomic_json, reference, sha256
from cscwd_router.code.stag.childplay_models import VARIANTS, fixed_sources, build_cell


def load_ssd(prepared, parent):
    """Check the copy receipt and file identity without rereading every PNG."""
    prepared = Path(prepared)
    receipt_path = prepared.parent/"ssd_cache.json"
    receipt = json.loads(receipt_path.read_text())
    expected = parent["prepared"]["sha256"]
    if (receipt["format"] != "childplay_ssd_cache_v1" or sha256(prepared) != expected
            or receipt["prepared_sha256"] != expected):
        raise ValueError("SSD preparation differs from parent manifest")
    payload = json.loads(prepared.read_text())
    if (payload["protocol"] != PROTOCOL or payload["split"] != "test" or payload["subset"] != "full"
            or len(payload["records"]) != payload["audit"]["counts"]["valid_inside_queries"]
            or len({r["query_id"] for r in payload["records"]}) != len(payload["records"])):
        raise ValueError("SSD query population differs")
    if len(receipt["frames"]) != len(payload["frames"]) or receipt["verified_frames"] != len(payload["frames"]):
        raise ValueError("incomplete SSD receipt")
    for frame, copied in zip(payload["frames"], receipt["frames"]):
        st = (prepared.parent/frame["path"]).stat()
        if (frame["path"] != copied["path"] or frame["sha256"] != copied["sha256"]
                or st.st_size != copied["bytes"] or st.st_mtime_ns != copied["mtime_ns"]):
            raise ValueError(f"SSD file changed after verified copy: {frame['path']}")
    return payload, reference(receipt_path)


def validate_rows(rows, records, variant):
    identities = hashlib.sha256()
    if len(rows) > len(records):
        raise ValueError("too many prefix rows")
    for i, row in enumerate(rows):
        r = records[i]
        if any(row.get(k) != v for k, v in r.items()):
            raise ValueError(f"prefix query/GT mismatch at {i}")
        if (not math.isfinite(row["auc"]) or not 0 <= row["auc"] <= 1
                or not math.isfinite(row["l2"]) or not 0 <= row["l2"] <= math.sqrt(2)
                or len(row["prediction"]) != 2
                or any(not math.isfinite(v) or not 0 <= v < 1 for v in row["prediction"])
                or (type(row["gt_point_kept"]) is not bool if variant.startswith("gr") else row["gt_point_kept"] is not None)):
            raise ValueError(f"invalid prefix prediction at {i}")
        identities.update(json.dumps(r, sort_keys=True).encode()+b"\n")
    return identities.hexdigest()


def recover_prefix(path, records, variant, batch_size):
    """A missing gzip trailer is allowed, an invalid stream or query is not."""
    path = Path(path)
    decoder = zlib.decompressobj(16+zlib.MAX_WBITS)
    raw = decoder.decompress(path.read_bytes())
    lines = raw.split(b"\n")[:-1]  # only durable complete JSON lines
    rows = [json.loads(line) for line in lines]
    validate_rows(rows, records, variant)
    count = min(len(rows)//batch_size*batch_size, (len(records)-1)//batch_size*batch_size)
    return rows[:count], {**reference(path), "complete_json_rows": len(rows),
                          "reused_rows": count, "dropped_tail_rows": len(rows)-count,
                          "gzip_eof": decoder.eof, "original_batch_size": batch_size}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--parent-run-id", default="20261228_vitl_seed0")
    p.add_argument("--run-id", default="20261229_vitl_ssd_v1")
    p.add_argument("--report-root", type=Path, default=ROOT/"cscwd_router/results/childplay_zero_shot_v1")
    p.add_argument("--artifact-root", type=Path, default=ROOT/"experiments/cscwd_router/childplay_zero_shot_v1")
    p.add_argument("--evidence", type=Path, default=ROOT/"cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json")
    p.add_argument("--official-checkpoint", type=Path, default=ROOT/"checkpoints/gazelle_dinov2_vitl14.pt")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-frames", type=int, default=64)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    for value in (a.run_id, a.parent_run_id):
        if Path(value).name != value or value in (".", ".."):
            p.error("invalid run-id")
    if a.run_id == a.parent_run_id or a.workers < 0 or a.cache_frames < 1:
        p.error("requires a distinct run-id, nonnegative workers and positive cache capacity")
    return a


def run(args):
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"run from {ROOT}")
    parent_dir = args.report_root/args.parent_run_id
    parent = json.loads((parent_dir/"manifest.json").read_text())
    if (parent["protocol"] != PROTOCOL or parent["precision"] != "fp32" or parent["people_per_image"] != 1
            or parent["seed"] != 0 or parent["target_training"] or parent["target_checkpoint_selection"]):
        raise ValueError("parent scientific protocol differs")
    payload, receipt = load_ssd(args.prepared, parent)
    source, fixed = fixed_sources(args.evidence, args.official_checkpoint)
    if fixed != parent["weights"]:
        raise ValueError("parent fixed sources differ")
    from cscwd_router.code.stag.childplay import METRIC, evaluate, summarize
    if METRIC != parent["metric"]:
        raise ValueError("parent metric differs")
    import torch
    import numpy as np
    import cv2
    import sklearn
    sources = {p: sha256(ROOT/p) for p in parent["sources"]}
    sources.update({p: sha256(ROOT/p) for p in (
        "cscwd_router/code/scripts/stage_childplay_ssd.py",
        "cscwd_router/code/scripts/resume_childplay_ssd.py")})
    common = {**parent, "run_id": args.run_id, "prepared": reference(args.prepared), "sources": sources,
              "delivery": {"parent_manifest": reference(parent_dir/"manifest.json"), "ssd_receipt": receipt,
                           "workers": args.workers, "tensor_cache_frames_per_worker": args.cache_frames,
                           "prefix_policy": "preserve original batch size and global batch boundaries"}}
    report_dir, artifact_dir = args.report_root/args.run_id, args.artifact_root/args.run_id
    manifest = report_dir/"manifest.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != common:
            raise ValueError("continuation manifest differs or --resume missing")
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
    for variant in VARIANTS:
        output = report_dir/variant/"summary.json"
        request = {**common, "variant": variant}
        if output.exists():
            saved = json.loads(output.read_text())
            if (not args.resume or saved["request"] != request
                    or sha256(saved["predictions"]["path"]) != saved["predictions"]["sha256"]):
                raise ValueError(f"completed continuation differs: {variant}")
            print(f"RESUME completed {variant}", flush=True)
            continue
        old_report = parent_dir/variant/"summary.json"
        if old_report.exists():
            saved = json.loads(old_report.read_text())
            if (not saved["completed"] or saved["request"] != {**parent, "variant": variant}
                    or sha256(saved["predictions"]["path"]) != saved["predictions"]["sha256"]):
                raise ValueError(f"parent completed result differs: {variant}")
            with gzip.open(saved["predictions"]["path"], "rt") as stream:
                rows = [json.loads(line) for line in stream]
            identities = validate_rows(rows, payload["records"], variant)
            if (len(rows) != len(payload["records"]) or identities != saved["query_gt_sha256"]
                    or summarize(rows) != saved["metrics"]):
                raise ValueError(f"parent completed metrics differ: {variant}")
            atomic_json(output, {**saved, "request": request, "original_request": saved["request"],
                                 "reused_completed_report": reference(old_report)})
            print(f"REUSED completed {variant}", flush=True)
            continue
        prefix, provenance = [], None
        old_predictions = args.artifact_root/args.parent_run_id/variant/"predictions.jsonl.gz.tmp"
        if old_predictions.exists():
            prefix, provenance = recover_prefix(old_predictions, payload["records"], variant, parent["batch_size"])
        print(json.dumps({"starting": variant, "prefix_queries": len(prefix), "total": len(payload["records"])}), flush=True)
        model, transform = build_cell(variant, fixed["artifacts"], source)
        model.to(args.device)
        predictions = artifact_dir/variant/"predictions.jsonl.gz"
        metrics, trace, identities = evaluate(model, transform, payload, args.prepared.parent, predictions,
                                             variant=variant, batch_size=parent["batch_size"], workers=args.workers,
                                             device=args.device, prefix_rows=prefix, cache_frames=args.cache_frames)
        atomic_json(output, {"completed": True, "request": request, "metrics": metrics,
                             "trace": trace, "query_gt_sha256": identities, "prefix": provenance,
                             "annotation_audit": payload["audit"], "runtime": runtime,
                             "predictions": reference(predictions)})
        print(json.dumps({"completed": variant, "metrics": metrics}), flush=True)
        del model
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    cells = {v: json.loads((report_dir/v/"summary.json").read_text()) for v in VARIANTS}
    if len({c["query_gt_sha256"] for c in cells.values()}) != 1:
        raise ValueError("four-cell query identities or GT differ")
    atomic_json(report_dir/"summary.json", {"completed": True, "request": common,
                "metrics": {v: c["metrics"] for v, c in cells.items()},
                "reports": {v: reference(report_dir/v/"summary.json") for v in VARIANTS}})
    print(f"COMPLETE {report_dir/'summary.json'}", flush=True)


if __name__ == "__main__":
    run(parse_args())
