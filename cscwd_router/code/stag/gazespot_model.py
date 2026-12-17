"""Thesis GazeSpot-B + Router. The existing GGSF is the paper's HCSG."""
from pathlib import Path
import torch

from gazelle.model import GazeLLE
from gazelle.routing.model import CoverageAwareGazeLLE
from cscwd_router.code.stag.gazespot_backbone import GazeSpotBackbone
from cscwd_router.code.stag.checkpoint import sha256, state_sha256
from cscwd_router.code.stag.dinov3_run import task_state

FORMAT = "gazespot_router_v1"
BASE = "gazelle_dinov3_vitb16"
INOUT_KEYS = {"inout_token.weight", "inout_head.0.weight", "inout_head.0.bias",
              "inout_head.3.weight", "inout_head.3.bias"}


def validate_config(config, *, dataset=None):
    expected_name = BASE + ("_inout" if dataset == "vat" else "") if dataset else None
    if config.get("model") not in (BASE, BASE + "_inout") or (expected_name and config["model"] != expected_name):
        raise ValueError("requires DINOv3 ViT-B/16 with matching task")
    if config.get("spatial_prior") != "ggsf" or config.get("fusion") != "sasa":
        raise ValueError("requires complete GazeSpot: spatial_prior=ggsf, fusion=sasa")
    if "router_stage" in config and (config["router_stage"] != "backbone_sparse" or config["route_after_block"] != 5):
        raise ValueError("requires actual sparse suffix after block 5 (zero-based)")


def build_model(dataset, *, config=None, dense=False):
    name = BASE + ("_inout" if dataset == "vat" else "")
    if config is not None:
        validate_config(config, dataset=dataset)
    backbone = GazeSpotBackbone()
    transform = backbone.get_transform((512, 512))
    if dense:
        model = GazeLLE(backbone, inout=dataset == "vat", spatial_prior="ggsf", fusion="sasa")
    else:
        config = config or dict(model=name, router_stage="backbone_sparse", route_after_block=5,
            keep_ratio=.5, router_hidden_dim=256, router_temperature=1., escape_tokens=8,
            spatial_prior="ggsf", fusion="sasa")
        model = CoverageAwareGazeLLE(backbone, inout=dataset == "vat",
            **{k: v for k, v in config.items() if k != "model"})
        model.model_name = config["model"]
        model.set_trainable_backbone_suffix(False)
        if model.get_model_config() != config:
            raise ValueError("constructed model configuration differs")
    model.backbone.requires_grad_(False).eval()
    return model, transform


def strict_subset_load(model, state, *, allowed_new=()):
    """Explicit exact keys/shape/dtype check followed by a strict full-state load."""
    current = model.state_dict()
    required = {k for k in current if not k.startswith("backbone.")}
    expected = required - set(allowed_new)
    if set(state) != expected:
        raise ValueError(f"task keys differ: missing={sorted(expected-set(state))}, unexpected={sorted(set(state)-expected)}")
    for k, v in state.items():
        if not isinstance(v, torch.Tensor) or v.shape != current[k].shape or v.dtype != current[k].dtype:
            raise ValueError(f"task shape/dtype differs: {k}")
    current.update(state)
    model.load_state_dict(current, strict=True)
    if any(not torch.equal(model.state_dict()[k].cpu(), v.cpu()) for k, v in state.items()):
        raise ValueError("loaded tensors are not identical")
    return {"loaded_tensors": len(state), "new_keys": sorted(set(allowed_new)),
            "loaded_state_sha256": state_sha256(state)}


def restore_task(model, state):
    return strict_subset_load(model, state)


def load_dense(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_config" in payload:
        validate_config(payload["model_config"], dataset="vat" if model.inout else "gazefollow")
    state = payload.get("model_state", payload)
    embedded = {k: v for k, v in state.items() if k.startswith("backbone.")}
    # Never silently substitute an embedded backbone with another checkpoint.
    for k, v in embedded.items():
        if k not in model.state_dict() or not torch.equal(model.state_dict()[k].cpu(), v.cpu()):
            raise ValueError(f"embedded backbone differs from declared external weights: {k}")
    state = {k: v for k, v in state.items() if not k.startswith("backbone.")}
    allowed = {k for k in task_state(model) if k.startswith("router.")}
    result = strict_subset_load(model, state, allowed_new=allowed)
    return {**result, "path": str(Path(path).resolve()), "sha256": sha256(path),
        "router_reinitialized": bool(allowed), "embedded_backbone_tensors": len(embedded),
        "historical_config": payload.get("model_config"),
        "configuration_evidence": "checkpoint_metadata" if "model_config" in payload else "exact_task_keys_shapes_only",
        "historical_backbone_provenance": "matches_embedded_state" if embedded else "not_encoded_in_legacy_task_checkpoint",
        "task_schema": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state.items()}}


def transfer_gf(model, payload):
    if payload.get("format") != FORMAT:
        raise ValueError("GF source is not a gazespot_router_v1 checkpoint")
    validate_config(payload["model_config"], dataset="gazefollow")
    if {**model.get_model_config(), "model": BASE} != payload["model_config"]:
        raise ValueError("GF to VAT must inherit the complete configuration")
    report = strict_subset_load(model, payload["model_state"], allowed_new=INOUT_KEYS)
    return {**report, "shared_tensors_identical": True, "new_inout_keys": sorted(INOUT_KEYS),
            "gf_router_sha256": state_sha256({k: v for k, v in payload["model_state"].items() if k.startswith("router.")})}
