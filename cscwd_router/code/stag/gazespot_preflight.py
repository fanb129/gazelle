"""Read-only legacy-weight/data inspection, optionally with native forward checks."""
import gc
import json
import platform
import subprocess
from pathlib import Path
import torch
from cscwd_router.code.data_prep.train_test import make_datasets
from cscwd_router.code.stag.dinov3_initializers import BACKBONE_SHA
from cscwd_router.code.stag.dinov3_run import atomic_json, task_state
from cscwd_router.code.stag.gazespot_model import FORMAT, build_model, load_dense, strict_subset_load
from cscwd_router.code.stag.gazespot_run import ROOT, reference, source_hashes


@torch.inference_mode()
def compare_dense(model, routed, inputs, *, atol=2e-5, rtol=2e-4):
    model.eval(); routed.eval()
    routed.router.keep_ratio = 1.
    calls = dict(ggsf=0, sasa=0)
    hooks = [getattr(routed, k).register_forward_hook(lambda m, a, o, k=k: calls.__setitem__(k, calls[k] + 1)) for k in calls]
    try:
        a, b = model(inputs), routed(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    errors = {}
    for key in ("heatmap", "inout", "geo_mask", "layer_weights"):
        if a.get(key) is None:
            continue
        x = torch.cat(a[key]) if isinstance(a[key], (list, tuple)) else a[key]
        y = torch.cat(b[key]) if isinstance(b[key], (list, tuple)) else b[key]
        errors[key] = float((x-y).abs().max())
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)
    if not all(calls.values()):
        raise ValueError("GGSF/SASA did not participate in forward")
    return {"max_absolute_errors": errors, "atol": atol, "rtol": rtol, "module_forward_calls": calls}


@torch.inference_mode()
def token_trace(model, inputs, keep_ratio):
    if hasattr(model, "router"):
        model.router.keep_ratio = keep_ratio
    trace = []
    hooks = [block.register_forward_pre_hook(lambda m, a, i=i: trace.append(
        {"block": i, "batch": a[0].shape[0], "tokens": a[0].shape[1]}))
        for i, block in enumerate(model.backbone.model.blocks)]
    try:
        output = model.eval()(inputs)
    finally:
        for hook in hooks: hook.remove()
    dense_count = model.featmap_h * model.featmap_w
    routing = output.get("routing")
    kept = dense_count if routing is None else routing.image_keep_indices.shape[1]
    special = model.backbone.model.n_storage_tokens + 1
    route = len(trace) if routing is None else model.route_after_block
    expected = [{"block": i, "batch": inputs["images"].shape[0],
        "tokens": (dense_count if i <= route else kept) + special} for i in range(len(trace))]
    if trace != expected or kept != round(dense_count * keep_ratio):
        raise ValueError(f"unexpected sparse suffix token graph: {trace}")
    for key in ("heatmap", "inout"):
        if output.get(key) is not None and not all(torch.isfinite(v).all() for v in output[key]):
            raise ValueError(f"non-finite {key}")
    return {"kept_patches": kept, "special_tokens": special, "block_inputs": trace,
            "heatmap_shapes": [list(v.shape) for v in output["heatmap"]],
            "out_indices": list(model.backbone.out_indices)}


def preflight(args):
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"run from {ROOT}")
    if Path(args.output).exists():
        raise FileExistsError("preflight output exists; use a new run_id/output")
    torch.manual_seed(0)
    backbone = reference(ROOT / "checkpoints/dinov3_vitb16_pretrain.pth")
    if backbone["sha256"] != BACKBONE_SHA["b"]:
        raise ValueError("DINOv3 backbone SHA differs from recorded seed0 source")
    sources = source_hashes()
    native_manifest = json.loads((ROOT / "cscwd_router/results/OFFLINE_NATIVE_SOURCE_MANIFEST.json").read_text())
    if sources["native_dinov3_source_tree"] != native_manifest["dinov3"]["source_tree_sha256"]:
        raise ValueError("native DINOv3 source differs from the recorded seed0 implementation")
    result = {"format": FORMAT, "backbone": backbone, "sources": sources, "dense": {}, "data": {},
              "structural_checks_passed": False, "forward_checks_performed": args.forward_device != "none",
              "scope": "weight/data preflight; generated-input checks are not accuracy or runtime evidence",
              "runtime": {"forward_device": args.forward_device, "seed": 0, "python": platform.python_version(),
                  "torch": str(torch.__version__), "cuda": torch.version.cuda,
                  "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}}
    for dataset, checkpoint, data_path in (("gazefollow", args.gf_checkpoint, args.gf_data), ("vat", args.vat_checkpoint, args.vat_data)):
        dense, transform = build_model(dataset, dense=True)
        inspected = load_dense(dense, checkpoint)
        if hasattr(dense, "router") or any(p.requires_grad for p in dense.backbone.parameters()):
            raise ValueError("dense reference must have no Router and a frozen backbone")
        train, test, metadata = make_datasets(dataset, data_path, transform, train_rate=6, test_rate=6)
        old_manifest = ROOT / ("cscwd_router/results/testselected_k050_seed0/gazefollow/vitb/manifest.json" if dataset == "gazefollow"
            else "cscwd_router/results/vat_from_gfb_router_k050_joint_seed0/manifest.json")
        old_data = json.loads(old_manifest.read_text())["data"]
        for key in ("train_persons", "test_persons", "train_frame_sample_every", "test_frame_sample_every"):
            if metadata[key] != old_data[key]:
                raise ValueError(f"actual seed0 data protocol differs: {dataset}/{key}")
        for split in ("train", "test"):
            if metadata[f"{split}_annotation"]["sha256"] != old_data[f"{split}_annotation"]["sha256"]:
                raise ValueError(f"actual seed0 annotations differ: {dataset}/{split}")
        # Read actual RGB/annotations through the existing loader; no downloads.
        samples = {split: {"persons": len(ds), "first_query_image_shape": list(ds[0][0].shape)}
                   for split, ds in (("train", train), ("test", test))}
        cell = {"artifact": reference(checkpoint), "inspection": inspected, "data_probe": samples,
                "seed0_manifest": reference(old_manifest),
                "task_architecture": {"input_hw": [512,512], "heatmap_hw": [64,64], "decoder_dim": 256, "decoder_layers": 3, "out_indices": [2,5,8,11]},
                "model_config": {"model": "gazelle_dinov3_vitb16" + ("_inout" if dataset == "vat" else ""),
                                 "spatial_prior": "ggsf", "fusion": "sasa", "router": False},
                "backbone_frozen": all(not p.requires_grad for p in dense.backbone.parameters())}
        if args.forward_device != "none":
            routed, _ = build_model(dataset)
            strict_subset_load(routed, task_state(dense), allowed_new={k for k in task_state(routed) if k.startswith("router.")})
            device = torch.device(args.forward_device)
            dense.to(device); routed.to(device)
            inputs = {"images": torch.randn(1, 3, 512, 512, device=device), "bboxes": [[[.1, .1, .3, .3]]]}
            cell["dense_k100_consistency"] = compare_dense(dense, routed, inputs)
            cell["k50_token_trace"] = token_trace(routed, inputs, .5)
            del routed, inputs
        result["dense"][dataset] = cell
        result["data"][dataset] = metadata
        del dense, train, test
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    result["structural_checks_passed"] = True
    atomic_json(args.output, result)
    print(f"PREFLIGHT COMPLETE {args.output}", flush=True)
    return result
