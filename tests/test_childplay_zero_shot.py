"""Generated annotation/video and miniature-model checks, never ChildPlay results."""
import contextlib
import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

import cv2
import numpy as np

from cscwd_router.code.data_prep import childplay as data
from cscwd_router.code.stag import childplay as metrics
from cscwd_router.code.stag import childplay_models as models


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(data.FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def annotation(clip, frame=2, pid=1, cls="inside_visible", **changes):
    row = dict(clip=clip, frame=frame, person_id=pid, bbox_x=1, bbox_y=1,
               bbox_width=6, bbox_height=8, gaze_class=cls,
               gaze_x=8, gaze_y=8, is_child=1)
    return {**row, **changes}


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.clip = "youtube_101-107-downsampled"
        self.rows = [annotation(self.clip), annotation(self.clip, pid=2, is_child=0),
                     annotation(self.clip, 3, cls="outside_frame", gaze_x=-1, gaze_y=-1),
                     annotation(self.clip, 1, cls="gaze_shift"),
                     annotation(self.clip, 4, gaze_x=-1, gaze_y=-1)]
        write_csv(self.root/f"annotations/test/{self.clip}.csv", self.rows)
        write_csv(self.root/"annotations/test/4yWavYq9_Ks_405-451.csv",
                  [annotation("4yWavYq9_Ks_405-451", frame=48)])
        # These deliberately malformed files must never be read by a zero-shot run.
        for split in ("train", "val"):
            (self.root/f"annotations/{split}").mkdir()
            (self.root/f"annotations/{split}/do_not_read.csv").write_text("invalid\n")
        video = self.root/"source.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 24))
        if not writer.isOpened():
            self.skipTest("local OpenCV cannot encode the generated MP4")
        for color in ((10, 20, 200), (200, 30, 10), (30, 200, 40), (100, 30, 100)):
            writer.write(np.full((24, 32, 3), color, dtype=np.uint8))
        writer.release()
        capture = cv2.VideoCapture(str(video))
        capture.read()
        _, self.second_frame = capture.read()
        capture.release()
        with zipfile.ZipFile(self.root/"clips.zip", "w") as archive:
            archive.write(video, f"clips/{self.clip}.mp4")
        self.prepared = self.root/"cache/test_preprocessed.json"

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):
            data.prepare(self.root, self.prepared.parent)
        return data.load_prepared(self.prepared)

    def test_filter_relative_frames_downsample_color_and_resume(self):
        payload = self.prepare()
        counts = payload["audit"]["counts"]
        self.assertEqual(counts, {"raw_person_queries": 6, "valid_inside_queries": 2,
                                  "valid_outside_queries": 1, "excluded_state": 1,
                                  "invalid_inside_coordinates": 1, "known_missing_frame": 1})
        self.assertEqual(len(payload["frames"]), 1)
        self.assertEqual([r["person_id"] for r in payload["records"]], [1, 2])
        path = self.prepared.parent/payload["records"][0]["path"]
        np.testing.assert_array_equal(cv2.imread(str(path)), self.second_frame)
        observed = metrics.ChildPlayTest(payload["records"], self.prepared.parent, np.asarray)[0][0]
        np.testing.assert_array_equal(observed, self.second_frame[:, :, ::-1])
        self.assertTrue(data.prepare(self.root, self.prepared.parent, resume=True)["resumed"])
        with self.assertRaises(FileExistsError):
            data.prepare(self.root, self.prepared.parent)

    def test_duplicate_identity_and_corrupt_frame(self):
        write_csv(self.root/f"annotations/test/{self.clip}.csv", self.rows+self.rows[:1])
        with self.assertRaisesRegex(ValueError, "alignment"):
            data.read_test_annotations(self.root)
        write_csv(self.root/f"annotations/test/{self.clip}.csv", self.rows)
        p = self.prepare()
        (self.prepared.parent/p["frames"][0]["path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "frame differs"):
            data.load_prepared(self.prepared)

    def test_audit_only_does_not_decode(self):
        with patch.object(cv2, "VideoCapture", side_effect=AssertionError("decode during audit")):
            audit = data.prepare(self.root, self.prepared.parent, audit_only=True)
        self.assertEqual(audit["counts"]["valid_inside_queries"], 2)
        self.assertFalse(self.prepared.parent.exists())


class MetricTests(unittest.TestCase):
    def test_grid_and_author_gaussian_support(self):
        self.assertEqual(metrics.metric_grid(1920, 1080), (128, 72))
        self.assertEqual(metrics.metric_grid(1080, 1920), (72, 128))
        for width, height in ((128, 72), (72, 128), (128, 128)):
            for x, y in ((.5, .5), (.001, .01), (.999, .999)):
                # Independently render the author's truncated Gaussian then binarize.
                sigma = np.mean((width, height))/64*3
                ul = [int(x*width-3*sigma), int(y*height-3*sigma)]
                br = [int(x*width+3*sigma+1), int(y*height+3*sigma+1)]
                size = max(br[0]-ul[0], br[1]-ul[1])
                xx, yy = np.meshgrid(np.arange(size), np.arange(size))
                gaussian = np.exp(-((xx-size//2)**2+(yy-size//2)**2)/(2*sigma**2))
                target = np.zeros((height, width))
                target[max(0, ul[1]):min(br[1], height), max(0, ul[0]):min(br[0], width)] = gaussian[
                    max(0, -ul[1]):min(br[1], height)-ul[1], max(0, -ul[0]):min(br[0], width)-ul[0]]
                np.testing.assert_array_equal(metrics.positive_mask(x, y, width, height), target > 0)

    def test_auc_ties_native_argmax_and_shared_subgroups(self):
        record = dict(gaze_norm=[.5, .25], width=1920, height=1080)
        h = np.ones((64, 64), dtype=np.float32)
        self.assertEqual(metrics.query_metrics(h, record)["auc"], .5)
        h[16, 32] = 2
        self.assertEqual(metrics.query_metrics(h, record)["l2"], 0)
        grid = metrics.metric_grid(1920, 1080)
        self.assertEqual(metrics.query_metrics(metrics.positive_mask(.5, .25, *grid), record)["auc"], 1)
        rows = [dict(clip="c", frame=1, is_child=i, auc=.5+i/10, l2=.1,
                     gt_point_kept=bool(i)) for i in (0, 1)]
        s = metrics.summarize(rows)
        self.assertEqual(s["full"]["persons"], 2)
        self.assertEqual(s["full"]["frames"], 1)
        self.assertEqual(s["full"]["routing_gt_point_coverage"], .5)
        self.assertEqual(s["child"]["auc"], .6)


HAS_MODELS = all(importlib.util.find_spec(n) for n in ("torch", "torchvision", "timm", "sklearn"))


@unittest.skipUnless(HAS_MODELS, "model dependency set unavailable")
class ModelTests(unittest.TestCase):
    def test_ssd_copy_tensor_reuse_and_partial_gzip(self):
        import torch
        from cscwd_router.code.scripts import stage_childplay_ssd as stage
        from cscwd_router.code.scripts import resume_childplay_ssd as resume
        fixture = PreparationTests()
        fixture.setUp()
        try:
            payload = fixture.prepare()
            target = fixture.root/"ssd"
            with contextlib.redirect_stdout(io.StringIO()):
                stage.stage(fixture.prepared, target)
            prepared = target/"test_preprocessed.json"
            parent = {"prepared": data.reference(fixture.prepared)}
            copied, _ = resume.load_ssd(prepared, parent)
            self.assertEqual(copied, payload)
            with contextlib.redirect_stdout(io.StringIO()):
                stage.stage(fixture.prepared, fixture.root/"ssd_decode", fixture.root/"clips.zip")
            decoded, _ = resume.load_ssd(fixture.root/"ssd_decode/test_preprocessed.json", parent)
            self.assertEqual(decoded, payload)
            calls = []
            def transform(image):
                calls.append(1)
                return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()/255
            plain = metrics.ChildPlayTest(payload["records"], fixture.prepared.parent, transform)
            cached = metrics.ChildPlayTest(payload["records"], target, transform, cache_frames=1)
            for i in range(2):
                torch.testing.assert_close(plain[i][0], cached[i][0], rtol=0, atol=0)
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(cached.cache), 1)
            records = [{**payload["records"][0], "index": i, "query_id": f"q/{i}"} for i in range(10)]
            rows = [{**r, "auc": .5, "l2": .2, "prediction": [.25, .5], "gt_point_kept": True} for r in records]
            compressor = zlib.compressobj(wbits=31)
            raw = b"".join(json.dumps(r).encode()+b"\n" for r in rows[:7])+b'{"partial"'
            prefix = fixture.root/"partial.gz.tmp"
            prefix.write_bytes(compressor.compress(raw)+compressor.flush(zlib.Z_SYNC_FLUSH))
            recovered, proof = resume.recover_prefix(prefix, records, "gr_k100", 4)
            self.assertEqual(recovered, rows[:4])
            self.assertEqual(proof["complete_json_rows"], 7)
            self.assertFalse(proof["gzip_eof"])
            rows[0]["person_id"] += 1
            prefix.write_bytes(gzip.compress(b"".join(json.dumps(r).encode()+b"\n" for r in rows[:4])))
            with self.assertRaisesRegex(ValueError, "query/GT mismatch"):
                resume.recover_prefix(prefix, records, "gr_k100", 4)
            (target/payload["frames"][0]["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed after verified"):
                resume.load_ssd(prepared, parent)
        finally:
            fixture.tearDown()

    def test_four_cell_output_and_resume_with_generated_frames(self):
        import torch
        from torch import nn
        from types import SimpleNamespace
        from cscwd_router.code.scripts import eval_childplay_zero_shot as cli

        class Block(nn.Module):
            def forward(self, x):
                return x

        class Fake(nn.Module):
            def __init__(self, variant):
                super().__init__()
                self.variant = variant
                self.backbone = SimpleNamespace(model=SimpleNamespace(blocks=nn.ModuleList(Block() for _ in range(24))))
            def forward(self, inputs):
                b = len(inputs["images"])
                for i, block in enumerate(self.backbone.model.blocks):
                    n = 1025 if self.variant == "official" else 517 if self.variant == "gr_k50" and i > 11 else 1029
                    block(torch.zeros(b, n, 1))
                heat = torch.zeros(b, 64, 64)
                heat[:, 16, 32] = 1
                route = None
                if self.variant.startswith("gr"):
                    mask = torch.zeros(b, 1024, dtype=torch.bool)
                    mask[:, :512 if self.variant == "gr_k50" else 1024] = True
                    route = SimpleNamespace(image_hard_masks=mask.reshape(b, 32, 32))
                return {"heatmap": [h.unsqueeze(0) for h in heat], "inout": None, "routing": route}

        fixture = PreparationTests()
        fixture.setUp()
        try:
            for row in fixture.rows[:2]:
                row.update(gaze_x=16, gaze_y=6)
            fixture.rows.extend([{**fixture.rows[0], "person_id": i} for i in range(3, 7)])
            write_csv(fixture.root/f"annotations/test/{fixture.clip}.csv", fixture.rows)
            fixture.prepare()
            args = cli.parse_args(["--prepared", str(fixture.prepared), "--device", "cpu", "--workers", "0",
                                   "--report-root", str(fixture.root/"reports"), "--artifact-root", str(fixture.root/"artifacts")])
            def transform(image):
                return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
            with patch.object(cli, "fixed_sources", return_value=({}, {"artifacts": {}})), \
                    patch.object(cli, "build_cell", side_effect=lambda variant, *_: (Fake(variant), transform)), \
                    contextlib.redirect_stdout(io.StringIO()):
                cli.run(args)
                args.resume = True
                cli.run(args)
            result = json.loads((fixture.root/"reports"/args.run_id/"summary.json").read_text())
            self.assertTrue(result["completed"])
            self.assertEqual(set(result["metrics"]), set(models.VARIANTS))
            for variant in models.VARIANTS:
                rows = fixture.root/"artifacts"/args.run_id/variant/"predictions.jsonl.gz"
                with gzip.open(rows, "rt") as handle:
                    saved_rows = [json.loads(r) for r in handle]
                    self.assertEqual(len(saved_rows), 6)
                self.assertEqual(result["metrics"][variant]["full"]["persons"], 6)
                self.assertEqual(result["metrics"][variant]["full"]["l2"], 0)
                payload = data.load_prepared(fixture.prepared)
                with contextlib.redirect_stdout(io.StringIO()):
                    values, trace, identities = metrics.evaluate(
                        Fake(variant), transform, payload, fixture.prepared.parent,
                        fixture.root/f"continued_{variant}.gz", variant=variant,
                        batch_size=4, workers=0, device="cpu", prefix_rows=saved_rows[:4], cache_frames=2)
                self.assertEqual(values, result["metrics"][variant])
                self.assertEqual(trace["reused_prefix_queries"], 4)
                with gzip.open(fixture.root/f"continued_{variant}.gz", "rt") as handle:
                    self.assertEqual([json.loads(r) for r in handle], saved_rows)
                saved = json.loads((fixture.root/"reports"/args.run_id/variant/"summary.json").read_text())
                self.assertEqual(identities, saved["query_gt_sha256"])
            from cscwd_router.code.scripts import resume_childplay_ssd as fast
            from cscwd_router.code.scripts import stage_childplay_ssd as stage
            for variant in ("gr_k100", "gr_k50"):
                (fixture.root/"reports"/args.run_id/variant/"summary.json").unlink()
            artifact = fixture.root/"artifacts"/args.run_id/"gr_k100"/"predictions.jsonl.gz"
            artifact.rename(artifact.with_name(artifact.name+".tmp"))
            with contextlib.redirect_stdout(io.StringIO()):
                stage.stage(fixture.prepared, fixture.root/"ssd")
            fast_args = fast.parse_args(["--prepared", str(fixture.root/"ssd/test_preprocessed.json"),
                "--parent-run-id", args.run_id, "--run-id", "generated_ssd_check", "--device", "cpu", "--workers", "0",
                "--report-root", str(fixture.root/"reports"), "--artifact-root", str(fixture.root/"artifacts")])
            with patch.object(fast, "fixed_sources", return_value=({}, {"artifacts": {}})), \
                    patch.object(fast, "build_cell", side_effect=lambda variant, *_: (Fake(variant), transform)), \
                    contextlib.redirect_stdout(io.StringIO()):
                fast.run(fast_args)
                fast_args.resume = True
                fast.run(fast_args)
            continued = json.loads((fixture.root/"reports"/fast_args.run_id/"summary.json").read_text())
            self.assertEqual(continued["metrics"], result["metrics"])
            continued_k100 = json.loads((fixture.root/"reports"/fast_args.run_id/"gr_k100/summary.json").read_text())
            self.assertEqual(continued_k100["prefix"]["reused_rows"], 4)
        finally:
            fixture.tearDown()

    def test_l_constructor_strict_keys_and_shared_budget_weights(self):
        import torch
        from torch import nn
        from gazelle.routing.backbone import RoutedDinoV3Backbone
        native = Path(__file__).resolve().parents[1]/"cscwd_router/results/local_artifacts_20261125/native_source/dinov3"
        if not native.exists():
            native = Path(__file__).resolve().parents[1]/"dinov3"
        sys.path.insert(0, str(native))
        from dinov3.models.vision_transformer import DinoVisionTransformer
        from gazelle.model import GazeLLE
        from gazelle.routing.model import CoverageAwareGazeLLE

        class Tiny(RoutedDinoV3Backbone):
            def __init__(self):
                nn.Module.__init__(self)
                torch.manual_seed(11)
                self.model = DinoVisionTransformer(img_size=64, patch_size=16, embed_dim=32,
                    depth=24, num_heads=4, ffn_ratio=2, n_storage_tokens=4, pos_embed_rope_dtype="fp32")
                self.model.init_weights()
                self.out_indices = [5, 11, 17, 23]
            def get_out_size(self, shape):
                return 4, 4
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dense = GazeLLE(Tiny(), spatial_prior="ggsf", fusion="sasa")
            state = {k: v for k, v in dense.state_dict().items() if not k.startswith("backbone.")}
            torch.save(state, root/"dense.pt")
            sparse = CoverageAwareGazeLLE(Tiny(), **{k: v for k, v in models.EXPECTED_CONFIG.items() if k != "model"})
            selection = {"epoch": 2}
            task = {k: v for k, v in sparse.state_dict().items() if not k.startswith("backbone.")}
            torch.save(dict(format="gazespot_router_v1", model_config=models.EXPECTED_CONFIG,
                            model_state=task, selection=selection), root/"sparse.pt")
            artifacts = {"dinov3": {"path": "unused"}, "gs_dense": {"path": str(root/"dense.pt")},
                         "gr": {"path": str(root/"sparse.pt")}}
            with patch.object(models, "load_backbone", side_effect=lambda *a: Tiny()):
                a, _ = models.build_cell("gs_dense", artifacts, {"selection": selection})
                b, _ = models.build_cell("gr_k100", artifacts, {"selection": selection})
                c, _ = models.build_cell("gr_k50", artifacts, {"selection": selection})
                for name, tensor in b.state_dict().items():
                    torch.testing.assert_close(tensor, c.state_dict()[name], rtol=0, atol=0)
                self.assertTrue(all(not p.requires_grad for p in c.parameters()))
                x = {"images": torch.randn(1, 3, 64, 64), "bboxes": [[[.1, .1, .3, .3]]]}
                with torch.inference_mode():
                    for m, kept in ((a, None), (b, 16), (c, 8)):
                        result = m(x)
                        self.assertIsNone(result["inout"])
                        if kept is not None:
                            self.assertEqual(int(result["routing"].image_hard_masks.sum()), kept)
                del state["head_token.weight"]
                torch.save(state, root/"dense.pt")
                with self.assertRaisesRegex(ValueError, "task keys differ"):
                    models.build_cell("gs_dense", artifacts, {"selection": selection})

    def test_official_gf_task_load(self):
        import torch
        from torch import nn
        from gazelle.model_v0_dinov2 import GazeLLE

        class TinyV2(nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = nn.Conv2d(3, 32, 16, stride=16)
            def get_out_size(self, shape):
                return 4, 4
            def get_dimension(self):
                return 32
            def get_transform(self, shape):
                return None
            def forward(self, x):
                return self.projection(x)

        with tempfile.TemporaryDirectory() as folder:
            source = GazeLLE(TinyV2())
            path = Path(folder)/"official.pt"
            task = {k: v for k, v in source.state_dict().items() if not k.startswith("backbone.")}
            torch.save(task, path)
            artifacts = {"dinov2": {"path": "unused"}, "official": {"path": str(path)}}
            with patch.object(models, "load_backbone", return_value=TinyV2()):
                loaded, _ = models.build_cell("official", artifacts, {})
            self.assertFalse(loaded.inout)
            for k, v in task.items():
                torch.testing.assert_close(v, loaded.state_dict()[k], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
