"""Matched A/B/C accuracy, native MAC counts and raw full-forward GPU timings."""
import gc
import json
import math
import os
import platform
from pathlib import Path
import statistics
import time
import torch

from cscwd_router.code.data_prep.train_test import make_full_test, make_loader
from cscwd_router.code.stag.complexity import flop_counter
from cscwd_router.code.stag.dinov3_efficiency import select_samples, prepare_inputs
from cscwd_router.code.scripts.benchmark_router_dinov2 import gpu_snapshot
from cscwd_router.code.stag.gazespot_engine import evaluate
from cscwd_router.code.stag.gazespot_model import build_model, load_dense, restore_task, FORMAT
from cscwd_router.code.stag.gazespot_run import (ROOT, atomic_json, load_preflight, load_source,
    reference, source_hashes, fingerprint)
from cscwd_router.code.stag.gazespot_preflight import token_trace

ORDERS = {"forward": ("a_dense", "b_k100", "c_k50"), "reverse": ("c_k50", "b_k100", "a_dense")}


def prepare(args):
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"run from {ROOT}")
    preflight = load_preflight(args.preflight)
    summary, manifest, payload = load_source(args.source_summary)
    if manifest["sources"] != source_hashes():
        raise ValueError("evaluation source differs from trained source; retain the original source checkout")
    if summary["artifacts"]["preflight"] != reference(args.preflight):
        raise ValueError("evaluation preflight differs from training")
    if summary["artifacts"]["backbone"] != preflight["backbone"]:
        raise ValueError("backbone differs")
    request = {"format": FORMAT, "dataset": summary["dataset"], "size": "b",
        "source_summary": reference(args.source_summary), "preflight": reference(args.preflight),
        "router_checkpoint": summary["artifacts"]["best_test_checkpoint"],
        "dense_checkpoint": preflight["dense"][summary["dataset"]]["artifact"],
        "backbone": preflight["backbone"], "source_selection": summary["selection"],
        "sources": source_hashes(), "data_path": str(Path(args.data_path).resolve())}
    for split in ("train", "test"):
        if reference(Path(args.data_path) / f"{split}_preprocessed.json") != manifest["data"][f"{split}_annotation"]:
            raise ValueError("evaluation annotations differ from training")
    return request, summary, payload


def variant_model(dataset, payload, dense_path, variant):
    if variant == "a_dense":
        model, transform = build_model(dataset, dense=True)
        load_dense(model, dense_path)
    else:
        model, transform = build_model(dataset, config=payload["model_config"])
        restore_task(model, payload["model_state"])
        model.router.keep_ratio = 1. if variant == "b_k100" else .5
    return model.eval().requires_grad_(False), transform


def accuracy(args):
    request, summary, payload = prepare(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for variant in ORDERS["forward"]:
        report_path = output_dir / f"{variant}.json"
        rows_path = Path(args.artifact_dir) / f"{variant}_predictions.jsonl.gz"
        cell_request = {**request, "variant": variant, "precision": "fp32", "test_frame_rate": 1,
                        "eval_batch_size": args.batch_size, "device": args.device}
        if report_path.exists():
            cell = json.loads(report_path.read_text())
            if not args.resume or cell["request"] != cell_request:
                raise ValueError("accuracy output exists or configuration differs")
            from cscwd_router.code.stag.gazespot_run import verify_ref
            verify_ref(cell["predictions"])
        else:
            if rows_path.exists():
                raise FileExistsError("uncommitted prediction artifact exists; use a new output/artifact directory")
            model, transform = variant_model(summary["dataset"], payload, request["dense_checkpoint"]["path"], variant)
            model.to(args.device)
            loader = make_loader(make_full_test(summary["dataset"], args.data_path, transform), args.batch_size, args.workers)
            metrics = evaluate(model, loader, args.device, dataset=summary["dataset"],
                keep_ratio=.5 if variant == "c_k50" else 1., rows_path=rows_path)
            cell = {"request": cell_request, "metrics": metrics, "predictions": reference(rows_path)}
            atomic_json(report_path, cell)
            del model, loader
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        results[variant] = cell
    report = {"request": request, "results": results,
              "interpretation": {"b_c": "same checkpoint; only keep budget differs",
                  "a_c": "complete systems with different task adaptation histories"}}
    atomic_json(output_dir / "accuracy.json", report)
    return report


@torch.inference_mode()
def complexity(args):
    request, summary, payload = prepare(args)
    if Path(args.output).exists(): raise FileExistsError(args.output)
    inputs = {"images": torch.zeros(1, 3, 512, 512), "bboxes": [[[.1, .1, .3, .3]]]}
    results = {}
    for variant in ORDERS["forward"]:
        model, _ = variant_model(summary["dataset"], payload, request["dense_checkpoint"]["path"], variant)
        trace = token_trace(model, inputs, .5 if variant == "c_k50" else 1.)
        with flop_counter() as counter:
            model(inputs)
        ops = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
        if not any("attention" in k or "bmm" in k for k in ops):
            raise RuntimeError("attention matrix products were not counted")
        total = counter.get_total_flops()
        results[variant] = {"macs": total / 2, "flops": total, "operator_flops": ops, "tokens": trace,
            "parameters": {"total": sum(p.numel() for p in model.parameters()),
                "task": sum(p.numel() for n, p in model.named_parameters() if not n.startswith("backbone.")),
                "router": sum(p.numel() for n, p in model.named_parameters() if n.startswith("router."))}}
        del model
        gc.collect()
    report = {"request": request, "results": results, "convention": "1 MAC = 2 FLOPs; counted matmul/convolution operators, not all scalar operations",
        "c_mac_reduction_vs_a": 1-results["c_k50"]["macs"]/results["a_dense"]["macs"],
        "c_mac_reduction_vs_b": 1-results["c_k50"]["macs"]/results["b_k100"]["macs"]}
    atomic_json(args.output, report)
    return report


def measure(model, inputs, args):
    """Synchronized wall-clock includes Python, Router, gather/scatter and decoder."""
    repeats = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16,
        enabled=args.precision == "fp16", cache_enabled=False):
        for _ in range(args.warmup): model(inputs)
        torch.cuda.synchronize()
        steady = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            gpu_snapshot()
            samples = []
            for _ in range(args.latency_iters):
                torch.cuda.synchronize()
                started = time.perf_counter()
                model(inputs)
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-started)*1000)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.throughput_iters): model(inputs)
            torch.cuda.synchronize()
            duration = time.perf_counter()-started
            repeats.append({"latency_samples_ms": samples, "latency_median_ms": statistics.median(samples),
                "throughput_seconds": duration, "throughput_fps": args.throughput_iters*len(inputs["images"])/duration})
        peak = torch.cuda.max_memory_allocated()
    return {"repeats": repeats, "latency_ms_median": statistics.median([v for r in repeats for v in r["latency_samples_ms"]]),
        "throughput_fps_median": statistics.median([r["throughput_fps"] for r in repeats]),
        "steady_allocated_mib": steady/2**20, "peak_allocated_mib": peak/2**20}


def benchmark(args):
    request, summary, payload = prepare(args)
    if Path(args.output).exists(): raise FileExistsError(args.output)
    # A fresh process is used for each B1/B8 x forward/reverse cell.
    request.update(batch_size=args.batch_size, order=args.order, precision=args.precision, seed=0,
        settings={k: getattr(args, k) for k in ("warmup", "latency_iters", "throughput_iters", "repeats")},
        raw_input=select_samples(args.data_path, args.batch_size, 0, dataset=summary["dataset"]))
    before = gpu_snapshot()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {}
    for variant in ORDERS[args.order]:
        model, transform = variant_model(summary["dataset"], payload, request["dense_checkpoint"]["path"], variant)
        model.cuda()
        inputs = prepare_inputs(args.data_path, request["raw_input"]["samples"], transform, "cuda")
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.precision == "fp16", cache_enabled=False):
            trace = token_trace(model, inputs, .5 if variant == "c_k50" else 1.)
        results[variant] = {"tokens": trace, "timing": measure(model, inputs, args)}
        del model, inputs
        gc.collect(); torch.cuda.empty_cache()
    report = {"request": request, "results": results, "environment": {"gpu_uuid": before["uuid"],
        "before": before, "after": gpu_snapshot(), "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "timing_scope": {"full_forward": True, "preprocessing": False, "h2d": False, "inference_mode": True,
            "autocast_cache_enabled": False, "tf32": False, "people_per_image": 1, "input_hw": [512, 512]}}
    atomic_json(args.output, report)
    return report
