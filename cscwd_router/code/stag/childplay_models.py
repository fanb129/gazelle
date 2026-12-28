"""Build the four fixed GF-trained ViT-L cells without changing old trainers."""
from pathlib import Path
import json

from cscwd_router.code.data_prep.childplay import reference, sha256

ROOT = Path(__file__).resolve().parents[3]
VARIANTS = ("official", "gs_dense", "gr_k100", "gr_k50")
EXPECTED_CONFIG = dict(model="gazelle_dinov3_vitl16", router_stage="backbone_sparse",
                       route_after_block=11, keep_ratio=0.5, router_hidden_dim=256,
                       router_temperature=1.0, escape_tokens=8, spatial_prior="ggsf", fusion="sasa")
CORE_FILES = ("gazelle/backbone.py", "gazelle/model.py", "gazelle/ablation_variants.py",
              "gazelle/routing/backbone.py", "gazelle/routing/model.py", "gazelle/routing/router.py")


def verified(path, expected):
    result = reference(path)
    if result["sha256"] != expected:
        raise ValueError(f"artifact SHA256 differs: {path}")
    return result


def fixed_sources(evidence_path, official_path):
    evidence = json.loads(Path(evidence_path).read_text())
    source = evidence["models"]["l"]["datasets"]["gazefollow"]
    if source["model_config"] != EXPECTED_CONFIG or source["selection_epoch_1based"] != 3:
        raise ValueError("requires the recorded GR-02 GF ViT-L epoch 3 configuration")
    m = source["sources"]["manifest"]
    manifest = json.loads(Path(m["path"]).read_text())
    verified(m["path"], m["sha256"])
    s = source["sources"]["summary"]
    verified(s["path"], s["sha256"])
    summary = json.loads(Path(s["path"]).read_text())
    if (not summary["completed"] or summary["dataset"] != "gazefollow" or summary["size"] != "l"
            or summary["model_config"] != EXPECTED_CONFIG or summary["selection"]["epoch"] != 2):
        raise ValueError("requires completed GF ViT-L source")
    for role, key in (("best_test_checkpoint", "selected_checkpoint"), ("backbone", "backbone")):
        if summary["artifacts"][role]["sha256"] != source[key]["sha256"]:
            raise ValueError(f"source summary artifact differs: {role}")
    source = {**source, "selection": summary["selection"]}
    for name in CORE_FILES:
        verified(ROOT / name, manifest["sources"][name])
    # This published GF checkpoint was already hashed in the GOO-Real audit.
    official_record = json.loads((ROOT / "cscwd_router/results/gooreal_zero_shot_seed0/vitl/official/summary.json").read_text())["request"]
    for name in ("gazelle/model_v0_dinov2.py", "gazelle/backbone_v0_dinov2.py"):
        verified(ROOT/name, official_record["sources"][name])
    artifacts = {"official": verified(official_path, official_record["checkpoint"]["sha256"])}
    for name, key in [("gs_dense", "dense_checkpoint"), ("gr", "selected_checkpoint"), ("dinov3", "backbone")]:
        item = source[key]
        artifacts[name] = verified(item["path"], item["sha256"])
    item = official_record["backbone"]
    artifacts["dinov2"] = verified(item["path"], item["sha256"])
    native_sources = {}
    for version in ("dinov2", "dinov3"):
        files = sorted((ROOT / version).rglob("*.py"))
        if not files:
            raise FileNotFoundError(f"local native source missing: {ROOT / version}")
        import hashlib
        digest = hashlib.sha256()
        for file in files:
            digest.update(str(file.relative_to(ROOT)).encode() + b"\0" + file.read_bytes())
        native_sources[version] = digest.hexdigest()
    if native_sources["dinov3"] != manifest["sources"]["native_dinov3_source_tree"]:
        raise ValueError("native DINOv3 source differs from the recorded GR-02 execution")
    return source, {"evidence": reference(evidence_path), "artifacts": artifacts,
                    "model_config": EXPECTED_CONFIG, "selection_epoch_1based": 3,
                    "core_sources": {n: sha256(ROOT/n) for n in CORE_FILES},
                    "native_sources": native_sources}


def load_backbone(version, path):
    import torch
    from torch import nn
    if version == "dinov3":
        from gazelle.routing.backbone import RoutedDinoV3Backbone as Base
        name, indices = "dinov3_vitl16", [5, 11, 17, 23]
    else:
        from gazelle.backbone_v0_dinov2 import DinoV2Backbone as Base
        name, indices = "dinov2_vitl14", None

    class LocalBackbone(Base):
        def __init__(self):
            nn.Module.__init__(self)
            self.model = torch.hub.load(str(ROOT/version), name, source="local", pretrained=False)
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            if indices is not None:
                self.out_indices = indices
            self.eval().requires_grad_(False)

    return LocalBackbone()


def build_cell(variant, artifacts, source):
    import torch
    from cscwd_router.code.stag.gazespot_model import strict_subset_load
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "official":
        from gazelle.model_v0_dinov2 import GazeLLE
        backbone = load_backbone("dinov2", artifacts["dinov2"]["path"])
        model = GazeLLE(backbone, inout=False)
        state = torch.load(artifacts["official"]["path"], map_location="cpu", weights_only=True)
        strict_subset_load(model, state)
        size = 448
    else:
        backbone = load_backbone("dinov3", artifacts["dinov3"]["path"])
        if variant == "gs_dense":
            from gazelle.model import GazeLLE
            model = GazeLLE(backbone, inout=False, spatial_prior="ggsf", fusion="sasa")
            payload = torch.load(artifacts["gs_dense"]["path"], map_location="cpu", weights_only=False)
            state = payload.get("model_state", payload)
            embedded = {k: v for k, v in state.items() if k.startswith("backbone.")}
            for name, value in embedded.items():
                if name not in model.state_dict() or not torch.equal(value, model.state_dict()[name]):
                    raise ValueError(f"historical embedded backbone differs: {name}")
            strict_subset_load(model, {k: v for k, v in state.items() if not k.startswith("backbone.")})
        else:
            from gazelle.routing.model import CoverageAwareGazeLLE
            payload = torch.load(artifacts["gr"]["path"], map_location="cpu", weights_only=False)
            if (payload["format"] != "gazespot_router_v1" or payload["model_config"] != EXPECTED_CONFIG
                    or payload["selection"] != source["selection"]):
                raise ValueError("GR task checkpoint/selection differs from the fixed GF source")
            model = CoverageAwareGazeLLE(backbone, inout=False,
                                        **{k: v for k, v in EXPECTED_CONFIG.items() if k != "model"})
            model.model_name = EXPECTED_CONFIG["model"]
            strict_subset_load(model, payload["model_state"])
            model.router.keep_ratio = 1.0 if variant == "gr_k100" else 0.5
        size = 512
    model.eval().requires_grad_(False)
    return model, backbone.get_transform((size, size))
