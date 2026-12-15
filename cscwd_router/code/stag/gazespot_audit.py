"""Verify returned A/B/C artifacts and reaggregate query-level metrics without GPU."""
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
from cscwd_router.code.stag.checkpoint import state_sha256
from sklearn.metrics import average_precision_score
from cscwd_router.code.data_prep.train_test import make_full_test, query_identifier
from cscwd_router.code.stag.gazespot_evaluation import ORDERS, prepare
from cscwd_router.code.stag.gazespot_run import (atomic_json, load_source, reference, verify_ref, fingerprint)


def close(a, b, label):
    if not math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-9):
        raise ValueError(f"aggregate differs: {label}: {a} != {b}")


def audit_rows(path, dataset, *, expected_dataset=None):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [(r["path"], r["head_index"]) for r in rows]
    if len(set(ids)) != len(ids): raise ValueError("duplicate query identifiers")
    if expected_dataset is not None:
        if len(expected_dataset) != len(rows): raise ValueError("query count differs from actual test data")
        for i, row in enumerate(rows):
            if query_identifier(expected_dataset, i) != {"path": row["path"], "head_index": row["head_index"]}:
                raise ValueError("query identity/order differs from test annotations")
            image_i, head_i = expected_dataset.data_idxs[i]
            head = expected_dataset.data[image_i]["heads"][head_i]
            if (head["inout"] != row["in_frame"] or list(head["gazex_norm"]) != row["gazex"]
                or list(head["gazey_norm"]) != row["gazey"]):
                raise ValueError("query GT differs from test annotations")
    valid = [r for r in rows if r["in_frame"]]
    keys = ("auc", "avg_l2", "min_l2") if dataset == "gazefollow" else ("auc", "l2")
    metrics = {k: float(np.mean([r[k] for r in valid])) for k in keys}
    for row in valid:
        px, py = row["prediction_xy"]
        xs, ys = np.asarray(row["gazex"]), np.asarray(row["gazey"])
        if dataset == "gazefollow":
            close(float(np.hypot(px-xs.mean(), py-ys.mean())), row["avg_l2"], "query avg_l2")
            close(float(np.hypot(px-xs, py-ys).min()), row["min_l2"], "query min_l2")
        else:
            close(float(np.hypot(px-xs[0], py-ys[0])), row["l2"], "query l2")
    if dataset == "vat":
        metrics["inout_ap"] = float(average_precision_score([r["in_frame"] for r in rows], [r["inout_score"] for r in rows]))
    hits, points = sum(r["gt_point_hits"] for r in rows), sum(r["gt_point_count"] for r in rows)
    metrics.update(persons=len(rows), inframe_persons=len(valid), gt_point_hits=hits, gt_point_count=points,
        routing_gt_point_coverage=hits/points, actual_kept_patches_mean=float(np.mean([r["actual_kept_patches"] for r in rows])))
    return metrics, [{k: r[k] for k in ("sample_index", "path", "head_index", "gazex", "gazey", "in_frame")} for r in rows]


def summarize_timings(cells):
    keyed = {(c["request"]["batch_size"], c["request"]["order"]): c for c in cells}
    if len(cells) != 4 or set(keyed) != {(b, o) for b in (1, 8) for o in ORDERS}:
        raise ValueError("requires exactly B1/B8 x forward/reverse")
    base = {k: v for k, v in cells[0]["request"].items() if k not in ("batch_size", "order", "raw_input")}
    uuid = cells[0]["environment"]["gpu_uuid"]
    for cell in cells:
        if {k: v for k, v in cell["request"].items() if k not in ("batch_size", "order", "raw_input")} != base:
            raise ValueError("timing protocol/checkpoints/source differ")
        if cell["environment"]["gpu_uuid"] != uuid or cell["timing_scope"] != cells[0]["timing_scope"]:
            raise ValueError("timing GPU/scope differ")
    for order in ORDERS:
        if keyed[1,order]["request"]["raw_input"]["samples"] != keyed[8,order]["request"]["raw_input"]["samples"][:1]:
            raise ValueError("B1 query is not the same prefix of the B8 inputs")
    geomean = lambda xs: math.exp(sum(math.log(x) for x in xs)/len(xs))
    result = {}
    for batch in (1, 8):
        pair = [keyed[batch, o] for o in ORDERS]
        if pair[0]["request"]["raw_input"] != pair[1]["request"]["raw_input"]:
            raise ValueError("timing inputs differ")
        variants = {}
        for v in ORDERS["forward"]:
            timings = [c["results"][v]["timing"] for c in pair]
            for t in timings:
                samples = [s for r in t["repeats"] for s in r["latency_samples_ms"]]
                if len(t["repeats"]) != base["settings"]["repeats"] or len(samples) != base["settings"]["repeats"]*base["settings"]["latency_iters"]:
                    raise ValueError("timing raw sample counts differ")
                close(float(np.median(samples)), t["latency_ms_median"], "latency median")
                for r in t["repeats"]:
                    close(float(np.median(r["latency_samples_ms"])), r["latency_median_ms"], "repeat median")
                    close(base["settings"]["throughput_iters"]*batch/r["throughput_seconds"], r["throughput_fps"], "throughput")
                close(float(np.median([r["throughput_fps"] for r in t["repeats"]])), t["throughput_fps_median"], "throughput median")
            variants[v] = {"latency_ms": geomean([t["latency_ms_median"] for t in timings]),
                "throughput_fps": geomean([t["throughput_fps_median"] for t in timings]),
                "peak_allocated_mib": max(t["peak_allocated_mib"] for t in timings),
                "order_latency_ms": [t["latency_ms_median"] for t in timings],
                "order_relative_span": max(t["latency_ms_median"] for t in timings)/min(t["latency_ms_median"] for t in timings)-1,
                "repeat_medians_ms": [[r["latency_median_ms"] for r in t["repeats"]] for t in timings]}
        result[str(batch)] = {"variants": variants,
            "c_speedup_vs_a": variants["a_dense"]["latency_ms"]/variants["c_k50"]["latency_ms"],
            "c_speedup_vs_b": variants["b_k100"]["latency_ms"]/variants["c_k50"]["latency_ms"]}
    return {"gpu_uuid": uuid, "batches": result}


def audit(args):
    request, source, payload = prepare(args)
    accuracy_path = Path(args.evaluation_dir)/"accuracy.json"
    accuracy = json.loads(accuracy_path.read_text())
    if accuracy["request"] != request: raise ValueError("accuracy source/config differs")
    ds = make_full_test(source["dataset"], args.data_path, None)
    identities = None
    for variant, cell in accuracy["results"].items():
        if {k: v for k, v in cell["request"].items() if k in request} != request:
            raise ValueError("accuracy cell checkpoint/config differs")
        verify_ref(cell["predictions"])
        metrics, ids = audit_rows(cell["predictions"]["path"], source["dataset"], expected_dataset=ds)
        for k, v in metrics.items(): close(v, cell["metrics"][k], variant+"/"+k)
        if identities is not None and identities != ids: raise ValueError("A/B/C queries/GT differ")
        identities = ids
    if set(accuracy["results"]) != set(ORDERS["forward"]): raise ValueError("A/B/C accuracy incomplete")
    for k, v in source["metrics"].items():
        other = accuracy["results"]["c_k50"]["metrics"].get(k)
        if isinstance(v, (float, int)) and other is not None: close(v, other, "independent K50/"+k)
    # Reconstruct epoch selection using exactly the recorded metric and tie rule.
    last = torch.load(source["artifacts"]["decoder_resume_checkpoint"]["path"], map_location="cpu", weights_only=False)
    metric = "min_l2" if source["dataset"] == "gazefollow" else "l2"
    selected = min(last["history"], key=lambda h: (h["test"][metric], -h["test"]["auc"], h["epoch"]))
    if selected["epoch"] != source["selection"]["epoch"] or selected["test"] != source["selection"]["metrics"]:
        raise ValueError("selection differs; mixed epoch columns are not permitted")
    if state_sha256(payload["model_state"]) != state_sha256(last["best_model_state"]):
        raise ValueError("selected checkpoint weights differ from last committed best state")
    epoch_path = Path(source["artifacts"]["best_test_checkpoint"]["path"]).with_name(f"epoch_{selected['epoch']}.pt")
    epoch = torch.load(epoch_path, map_location="cpu", weights_only=False)
    if state_sha256(epoch["model_state"]) != state_sha256(payload["model_state"]):
        raise ValueError("selected checkpoint weights differ from the selected epoch")
    initial = torch.load(source["artifacts"]["initial_checkpoint"]["path"], map_location="cpu", weights_only=False)
    if source["dataset"] == "vat":
        gf_payload = torch.load(source["artifacts"]["gf_checkpoint"]["path"], map_location="cpu", weights_only=False)
        if any(not torch.equal(initial["model_state"][k], v) for k, v in gf_payload["model_state"].items()):
            raise ValueError("VAT initial shared weights differ from its GF source")
        router_source = initial["model_state"]
    else:
        support = torch.load(source["artifacts"]["support_checkpoint"]["path"], map_location="cpu", weights_only=False)
        support_last = torch.load(source["artifacts"]["support_resume_checkpoint"]["path"], map_location="cpu", weights_only=False)
        for h in support_last["history"]:
            if h["train"]["trainable_parameters"]["backbone"] or h["train"]["trainable_parameters"]["decoder_and_inout"]:
                raise ValueError("support updated non-Router parameters")
        if any(not torch.equal(v, initial["model_state"][k]) for k, v in support["model_state"].items() if not k.startswith("router.")):
            raise ValueError("support changed task tensors/buffers")
        router_source = support["model_state"]
    for saved in (last["model_state"], payload["model_state"]):
        if any(not torch.equal(v, saved[k]) for k, v in router_source.items() if k.startswith("router.")):
            raise ValueError("task adaptation changed frozen Router tensors")
    for h in last["history"]:
        p = h["train"]["trainable_parameters"]
        if p["backbone"] or p["router"]: raise ValueError("task stage backbone/Router was not frozen")
    complexity_path = Path(args.evaluation_dir)/"complexity.json"
    counts = json.loads(complexity_path.read_text())
    if counts["request"] != request: raise ValueError("complexity source differs")
    cells = [json.loads((Path(args.evaluation_dir)/f"timing_b{b}_{o}.json").read_text()) for b in (1, 8) for o in ORDERS]
    for cell in cells:
        if {k: v for k, v in cell["request"].items() if k in request} != request:
            raise ValueError("timing and accuracy source differ")
    for variant in ORDERS["forward"]:
        expected_kept = 512 if variant == "c_k50" else 1024
        close(accuracy["results"][variant]["metrics"]["actual_kept_patches_mean"], expected_kept, "kept token budget")
        for cell in cells:
            trace = cell["results"][variant]["tokens"]
            batch = cell["request"]["batch_size"]
            expected = [{"block": i, "batch": batch, "tokens": (expected_kept if i > 5 else 1024)+5} for i in range(12)]
            if trace["kept_patches"] != expected_kept or trace["block_inputs"] != expected:
                raise ValueError("reported timing token graph differs from the actual budget")
        if counts["results"][variant]["tokens"]["kept_patches"] != expected_kept:
            raise ValueError("complexity and accuracy budgets differ")
    for ref_variant, key in (("a_dense", "c_mac_reduction_vs_a"), ("b_k100", "c_mac_reduction_vs_b")):
        close(1-counts["results"]["c_k50"]["macs"]/counts["results"][ref_variant]["macs"], counts[key], key)
    timing = summarize_timings(cells)
    a, b, c = [accuracy["results"][v]["metrics"] for v in ORDERS["forward"]]
    report = {"format": FORMAT, "verified": True, "request": request, "selection": source["selection"],
        "accuracy": {v: accuracy["results"][v]["metrics"] for v in ORDERS["forward"]},
        "c_minus_a": {k: c[k]-a[k] for k in (("auc", "avg_l2", "min_l2") if source["dataset"] == "gazefollow" else ("auc", "l2", "inout_ap"))},
        "c_minus_b": {k: c[k]-b[k] for k in (("auc", "avg_l2", "min_l2") if source["dataset"] == "gazefollow" else ("auc", "l2", "inout_ap"))},
        "complexity": counts, "timing": timing,
        "query_identity_sha256": fingerprint(identities), "paired_queries": len(identities),
        "verification_limit": "AUC reaggregated from per-query AUC; recomputation from raw heatmaps requires replay. No full heatmaps stored.",
        "artifacts": {p.name: reference(p) for p in [accuracy_path, complexity_path] + [Path(args.evaluation_dir)/f"timing_b{b}_{o}.json" for b in (1,8) for o in ORDERS]}}
    atomic_json(args.output, report)
    print(f"AUDIT COMPLETE {args.output}", flush=True)
    return report
