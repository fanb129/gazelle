"""Independent, frozen-backbone GF support/task stages and GF-to-VAT adaptation."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import torch

from cscwd_router.code.data_prep.train_test import make_datasets, make_full_test, make_loader
from cscwd_router.code.stag.checkpoint import sha256
from cscwd_router.code.stag.dinov3_run import (ROOT, atomic_json, atomic_torch, task_state,
    optimizer_for, selection_better, source_hashes as legacy_sources, register_provenance)
from cscwd_router.code.stag.engine import seed_everything
from cscwd_router.code.stag.gazespot_engine import evaluate, train_epoch
from cscwd_router.code.stag.gazespot_model import (FORMAT, build_model, load_dense,
    restore_task, transfer_gf, validate_config)


def source_hashes():
    files = list((ROOT / "cscwd_router/code/stag").glob("gazespot_*.py"))
    files += list((ROOT / "cscwd_router/code/scripts").glob("*gazespot*"))
    files += [ROOT / "gazelle/ablation_variants.py", ROOT / "cscwd_router/code/stag/complexity.py",
              ROOT / "cscwd_router/code/stag/dinov3_efficiency.py",
              ROOT / "cscwd_router/code/scripts/benchmark_router_dinov2.py"]
    return {**legacy_sources(), **{str(p.relative_to(ROOT)): sha256(p) for p in files}}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": sha256(path)}


def verify_ref(item):
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError(f"artifact SHA256 differs: {item['path']}")


def load_preflight(path):
    value = json.loads(Path(path).read_text())
    if value.get("format") != FORMAT or not value.get("structural_checks_passed"):
        raise ValueError("requires a successful GazeSpot structural preflight")
    if not value.get("forward_checks_performed") or any("dense_k100_consistency" not in value["dense"][d]
            or "k50_token_trace" not in value["dense"][d] for d in ("gazefollow", "vat")):
        raise ValueError("training requires the native forward preflight, not only the CPU structural report")
    if value["sources"] != source_hashes():
        raise ValueError("preflight source differs; run preflight with the current code")
    for item in [value["backbone"], value["dense"]["gazefollow"]["artifact"], value["dense"]["vat"]["artifact"]]:
        verify_ref(item)
    if reference(ROOT / "checkpoints/dinov3_vitb16_pretrain.pth") != value["backbone"]:
        raise ValueError("factory backbone path/SHA differs from preflight")
    return value


def load_source(path):
    summary = json.loads(Path(path).read_text())
    manifest = json.loads(Path(path).with_name("manifest.json").read_text())
    if summary.get("format") != FORMAT or not summary.get("completed"):
        raise ValueError("source must be a completed GazeSpot Router experiment")
    validate_config(summary["model_config"], dataset=summary["dataset"])
    if manifest["fingerprint"] != summary["context_fingerprint"] or manifest["model_config"] != summary["model_config"]:
        raise ValueError("source manifest differs")
    if fingerprint({k: v for k, v in manifest.items() if k not in ("fingerprint", "runtime")}) != manifest["fingerprint"]:
        raise ValueError("source manifest fingerprint is invalid")
    for item in summary["artifacts"].values():
        verify_ref(item)
    payload = torch.load(summary["artifacts"]["best_test_checkpoint"]["path"], map_location="cpu", weights_only=False)
    if (payload.get("format") != FORMAT or payload["model_config"] != summary["model_config"]
        or payload["context_fingerprint"] != summary["context_fingerprint"] or payload["selection"] != summary["selection"]):
        raise ValueError("source checkpoint differs from summary")
    return summary, manifest, payload


def stage_keep(stage, epoch, target, dataset):
    if dataset == "vat":
        return .5
    return .25 if stage == "support" else (1., .75, target)[min(epoch, 2)]


def run_stage(model, train, test_loader, device, args, context, *, stage, epochs):
    stage_dir = Path(args.run_dir) / stage
    last_path = stage_dir / "last.pt"
    optimizer = optimizer_for(model, stage, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history, selection, best_state, start_epoch = [], None, None, 0
    if args.resume and last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        if last["context_fingerprint"] != context["fingerprint"] or last["stage"] != stage:
            raise ValueError("resume checkpoint does not match this experiment")
        restore_task(model, last["model_state"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        history, selection, best_state = last["history"], last["selection"], last["best_model_state"]
        start_epoch = last["epoch"] + 1
        print(f"RESUME stage={stage} next_epoch={start_epoch}/{epochs}", flush=True)
    metric = "min_l2" if args.dataset == "gazefollow" else "l2"
    for epoch in range(start_epoch, epochs):
        epoch_seed = args.seed + epoch
        seed_everything(epoch_seed)
        loader = make_loader(train, args.batch_size, args.workers, training=True, seed=epoch_seed)
        active_keep = stage_keep(stage, epoch, args.keep_ratio, args.dataset)
        print(f"EPOCH stage={stage} epoch={epoch + 1}/{epochs} train_keep={active_keep}", flush=True)
        rates = [group["lr"] for group in optimizer.param_groups]
        trained = train_epoch(model, loader, optimizer, device, stage=stage,
                              accumulation=1 if stage == "support" else args.grad_accumulation,
                              clip_norm=args.clip_norm, keep_ratio=active_keep,
                              budget_weight=args.budget_weight, log_every=args.log_every)
        trained["trainable_parameters"] = {
            group: sum(p.numel() for name, p in model.named_parameters() if p.requires_grad and
                       (name.startswith(group + ".") if group in ("backbone", "router") else
                        not name.startswith(("backbone.", "router."))))
            for group in ("backbone", "router", "decoder_and_inout")}
        tested = evaluate(model, test_loader, device, dataset=args.dataset, keep_ratio=args.keep_ratio)
        scheduler.step()
        history.append({"epoch": epoch, "learning_rates": rates, "train": trained, "test": tested})
        if stage != "support" and selection_better(tested, selection, metric):
            selection = {"epoch": epoch, "metric": metric, "metrics": tested,
                         "policy": "test_selected", "tie_breakers": ["auc_max", "earliest_epoch"]}
            best_state = task_state(model)
        payload = {"format": FORMAT, "format_version": 1, "stage": stage, "epoch": epoch,
                   "model_config": model.get_model_config(), "model_state": task_state(model),
                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                   "selection": selection, "best_model_state": best_state, "history": history,
                   "context_fingerprint": context["fingerprint"], "context": context}
        atomic_torch(stage_dir / f"epoch_{epoch}.pt", {k: v for k, v in payload.items() if k not in ("optimizer", "scheduler", "best_model_state")})
        # The atomic last checkpoint is the epoch commit point. Best state is
        # embedded so an interruption between file writes cannot select a later epoch.
        atomic_torch(last_path, payload)
        atomic_json(Path(args.report_dir) / f"{stage}_history.json", history)
        print(json.dumps(history[-1], allow_nan=False), flush=True)
    if not last_path.exists():
        raise RuntimeError(f"stage did not produce a checkpoint: {stage}")
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    atomic_json(Path(args.report_dir) / f"{stage}_history.json", last["history"])
    selected = last["selection"]
    state = last["model_state"] if stage == "support" else last["best_model_state"]
    output = stage_dir / ("final.pt" if stage == "support" else "best_test.pt")
    if start_epoch < epochs or not output.exists():
        atomic_torch(output, {"format": FORMAT, "format_version": 1,
                             "model_config": model.get_model_config(), "model_state": state,
                             "stage": stage, "epoch": last["epoch"] if selected is None else selected["epoch"],
                             "selection": selected, "context": context,
                             "context_fingerprint": context["fingerprint"]})
    restore_task(model, state)
    return output, last["history"], selected



def run(args, *, model_factory=build_model):
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError(f"run from {ROOT}")
    run_dir, report_dir = Path(args.run_dir), Path(args.report_dir)
    for p in (run_dir, report_dir):
        if p.exists() and any(p.iterdir()) and not args.resume:
            raise FileExistsError("outputs exist; use matching --resume or a new run_id")
    if args.resume and any(p.exists() and any(p.iterdir()) for p in (run_dir, report_dir)) and not (report_dir / "manifest.json").exists():
        raise ValueError("cannot resume nonempty outputs without their manifest")
    preflight = load_preflight(args.preflight)
    seed_everything(args.seed)
    gf = gf_manifest = None
    if args.dataset == "vat":
        gf, gf_manifest, gf_payload = load_source(args.gf_summary)
        if gf["dataset"] != "gazefollow" or gf["model_config"]["keep_ratio"] != .5:
            raise ValueError("VAT must inherit this experiment's selected GF K50 model")
        if gf["artifacts"]["backbone"] != preflight["backbone"]:
            raise ValueError("GF/preflight backbone differs")
        config = {**gf["model_config"], "model": gf["model_config"]["model"] + "_inout"}
        model, transform = model_factory("vat", config=config)
        initialization = {**transfer_gf(model, gf_payload), "gf_summary": reference(args.gf_summary),
                          "gf_checkpoint": gf["artifacts"]["best_test_checkpoint"]}
    else:
        model, transform = model_factory("gazefollow")
        initialization = load_dense(model, preflight["dense"]["gazefollow"]["artifact"]["path"])
    train, test, data = make_datasets(args.dataset, args.data_path, transform,
        train_rate=args.train_frame_rate, test_rate=args.test_frame_rate)
    if data != preflight["data"][args.dataset]:
        raise ValueError("training data differs from preflight")
    recipe = {k: v for k, v in vars(args).items() if k not in ("resume", "run_dir", "report_dir", "provenance")}
    context = {"format": FORMAT, "recipe": recipe, "model_config": model.get_model_config(),
        "data": data, "initialization": initialization, "backbone": preflight["backbone"],
        "preflight": reference(args.preflight), "sources": source_hashes(), "torch_version": str(torch.__version__),
        "stage_policy": {"backbone_frozen": True, "router_frozen_during_task_adaptation": True,
            "vat_joint_router_updates": False, "gf_task_curriculum": [1., .75, .5],
            "gf_support_budget": .25, "vat_budget": .5,
            "gradient_clipping": "per_optimizer_group" if args.dataset == "vat" else "global",
            "optimizer": "AdamW", "scheduler": "CosineAnnealingLR_each_stage"}}
    context["fingerprint"] = fingerprint(context)
    manifest_path, summary_path = report_dir / "manifest.json", report_dir / "summary.json"
    if args.resume and manifest_path.exists() and json.loads(manifest_path.read_text())["fingerprint"] != context["fingerprint"]:
        raise ValueError("resume configuration/source differs; create a new run_id")
    if args.resume and summary_path.exists():
        completed, _, _ = load_source(summary_path)
        if completed["context_fingerprint"] != context["fingerprint"]:
            raise ValueError("completed context differs")
        print(f"COMPLETE already verified: {summary_path}", flush=True)
        return completed
    device = torch.device(args.device)
    model.to(device)
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "cuda": torch.version.cuda,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    atomic_json(manifest_path, {**context, "runtime": runtime})
    initial_path = run_dir / "initial.pt"
    if initial_path.exists():
        initial = torch.load(initial_path, map_location="cpu", weights_only=False)
        if initial.get("format") != FORMAT or initial["context_fingerprint"] != context["fingerprint"] or initial["model_config"] != model.get_model_config():
            raise ValueError("initial checkpoint configuration/source differs")
        expected_initial = task_state(model)
        if set(initial["model_state"]) != set(expected_initial) or any(not torch.equal(v, expected_initial[k]) for k, v in initial["model_state"].items()):
            raise ValueError("initial checkpoint task state differs from the declared initialization")
    else:
        atomic_torch(initial_path, {"format": FORMAT, "model_config": model.get_model_config(),
            "model_state": task_state(model), "context": context, "context_fingerprint": context["fingerprint"]})
    test_loader = make_loader(test, args.eval_batch_size, args.workers)
    artifacts = {"backbone": preflight["backbone"], "initial_checkpoint": reference(initial_path),
                 "preflight": reference(args.preflight)}
    if gf is None:
        artifacts["dense_initialization"] = preflight["dense"]["gazefollow"]["artifact"]
        support, _, _ = run_stage(model, train, test_loader, device, args, context, stage="support", epochs=args.support_epochs)
        artifacts["support_checkpoint"] = reference(support)
        artifacts["support_resume_checkpoint"] = reference(support.with_name("last.pt"))
    else:
        artifacts["gf_checkpoint"] = gf["artifacts"]["best_test_checkpoint"]
        artifacts["gf_summary"] = reference(args.gf_summary)
    best, history, selection = run_stage(model, train, test_loader, device, args, context,
        stage="sparse_decoder", epochs=args.decoder_epochs)
    full_loader = make_loader(make_full_test(args.dataset, args.data_path, transform), args.eval_batch_size, args.workers)
    rows = run_dir / "predictions.jsonl.gz"
    metrics = evaluate(model, full_loader, device, dataset=args.dataset, keep_ratio=.5, rows_path=rows)
    artifacts.update(best_test_checkpoint=reference(best), decoder_resume_checkpoint=reference(best.with_name("last.pt")),
                     per_query_predictions=reference(rows), manifest=reference(manifest_path))
    summary = {"format": FORMAT, "completed": True, "dataset": args.dataset, "size": "b",
        "model_config": model.get_model_config(), "selection": selection, "selection_policy": "test_selected",
        "selection_test_frame_rate": data["test_frame_sample_every"], "final_test_frame_rate": 1,
        "metrics": metrics, "artifacts": artifacts, "context_fingerprint": context["fingerprint"],
        "training_epochs": {"support": args.support_epochs if gf is None else 0, "sparse_decoder": len(history)},
        "runtime": runtime, "stage_policy": context["stage_policy"]}
    for path in list(run_dir.glob("*/epoch_*.pt")) + list(report_dir.glob("*_history.json")):
        artifacts[str(path.relative_to(run_dir)) if path.is_relative_to(run_dir) else path.name] = reference(path)
    atomic_json(summary_path, summary)
    register_provenance(args.provenance, summary_path, summary)
    print(f"COMPLETE {summary_path}", flush=True)
    return summary
