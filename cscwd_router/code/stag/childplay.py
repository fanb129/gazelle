"""ChildPlay metrics and independent-person, FP32 zero-shot evaluation."""
import gzip
import hashlib
import json
from pathlib import Path
from collections import OrderedDict
import time

import cv2
import numpy as np

METRIC = {
    "auc": "macro query ROC AUC on ChildPlay aspect-ratio evaluation grid; positive Gaussian support at 3 sigma",
    "evaluation_grid": "longer image side 512 then divide both integer sides by 4, as ChildPlay author code",
    "prediction_resize": "OpenCV INTER_LINEAR from native heatmap to the common evaluation grid for AUC only",
    "l2": "native heatmap argmax (column/width,row/height), normalized XY Euclidean distance; macro query mean",
    "population": "all valid GT-inside test queries; one person per model image; full/child/adult",
    "sigma": "mean(evaluation_width,evaluation_height)/64*3; positive support from int(pt-3*sigma) to int(pt+3*sigma+1)",
    "ap": None, "p_head": None,
    "scope": "project adaptation of ChildPlay author metric code; Gaze-LLE exact ChildPlay preprocessing unpublished",
    "reference": "https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/eval_on_vat_childplay.py#L121-L162",
}


def metric_grid(width, height):
    if width >= height:
        return 128, max(1, int(512 * height / width) // 4)
    return max(1, int(512 * width / height) // 4), 128


def positive_mask(x, y, width, height):
    sigma = (width + height) / 2 / 64 * 3
    left, top = int(x * width - 3*sigma), int(y * height - 3*sigma)
    right, bottom = int(x * width + 3*sigma + 1), int(y * height + 3*sigma + 1)
    target = np.zeros((height, width), dtype=np.uint8)
    target[max(0, top):min(height, bottom), max(0, left):min(width, right)] = 1
    return target


def query_metrics(heatmap, record):
    from sklearn.metrics import roc_auc_score
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all():
        raise ValueError("expected a finite two-dimensional heatmap")
    x, y = record["gaze_norm"]
    size = metric_grid(record["width"], record["height"])
    resized = cv2.resize(heatmap, size, interpolation=cv2.INTER_LINEAR)
    target = positive_mask(x, y, *size)
    row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
    predicted = [float(col/heatmap.shape[1]), float(row/heatmap.shape[0])]
    return {"auc": float(roc_auc_score(target.ravel(), resized.ravel())),
            "l2": float(np.hypot(predicted[0]-x, predicted[1]-y)), "prediction": predicted}


class ChildPlayTest:
    def __init__(self, records, root, transform, cache_frames=0):
        self.records, self.root, self.transform = records, Path(root), transform
        self.cache_frames, self.cache = cache_frames, OrderedDict()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image
        path = self.records[index]["path"]
        if path in self.cache:
            tensor = self.cache.pop(path)
            self.cache[path] = tensor
            return tensor, index
        with Image.open(self.root/path) as image:
            tensor = self.transform(image.convert("RGB"))
        if self.cache_frames:
            self.cache[path] = tensor
            if len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)
        return tensor, index


def collate(batch):
    import torch
    images, indices = zip(*batch)
    return torch.stack(images), list(indices)


def summarize(rows):
    output = {}
    for group in ("full", "child", "adult"):
        selected = [r for r in rows if group == "full" or r["is_child"] == int(group == "child")]
        n = len(selected)
        covered = [r["gt_point_kept"] for r in selected if r["gt_point_kept"] is not None]
        output[group] = {"persons": n, "frames": len({(r["clip"], r["frame"]) for r in selected}),
                         "auc": float(np.mean([r["auc"] for r in selected])) if n else None,
                         "l2": float(np.mean([r["l2"] for r in selected])) if n else None,
                         "routing_gt_point_coverage": float(np.mean(covered)) if covered else None}
    return output


def evaluate(model, transform, payload, prepared_root, output, *, variant, batch_size, workers, device,
             prefix_rows=(), cache_frames=0):
    import torch
    from torch.utils.data import DataLoader, Subset
    records = payload["records"]
    start = len(prefix_rows)
    if start % batch_size or start >= len(records):
        if start:
            raise ValueError("continuation must end at an original full-batch boundary before EOF")
    dataset = ChildPlayTest(records, prepared_root, transform, cache_frames)
    loader = DataLoader(Subset(dataset, range(start, len(records))), batch_size=batch_size,
                        num_workers=workers, shuffle=False, collate_fn=collate, pin_memory=device == "cuda")
    rows, trace, identities = [], None, hashlib.sha256()
    times = dict(data_wait=0., forward_and_transfer=0., metrics_and_output=0.)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with torch.inference_mode(), gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for i, row in enumerate(prefix_rows):
            r = records[i]
            if any(row.get(k) != v for k, v in r.items()):
                raise ValueError(f"prefix query/GT mismatch at {i}")
            rows.append(row)
            identities.update(json.dumps(r, sort_keys=True).encode() + b"\n")
            stream.write(json.dumps(row, allow_nan=False)+"\n")
        started = last_end = time.monotonic()
        for batch_index, (images, indices) in enumerate(loader):
            ready = time.monotonic()
            times["data_wait"] += ready-last_end
            boxes = [[records[i]["bbox_norm"]] for i in indices]
            block_trace, hooks = [], []
            if trace is None:
                for block_index, block in enumerate(model.backbone.model.blocks):
                    hooks.append(block.register_forward_pre_hook(lambda m, a, i=block_index:
                        block_trace.append({"block": i, "tokens": a[0].shape[1]})))
            try:
                result = model({"images": images.to(device), "bboxes": boxes})
            finally:
                for hook in hooks:
                    hook.remove()
            if result.get("inout") is not None:
                raise ValueError("GF-only protocol must have no inout branch")
            heat = torch.cat(result["heatmap"]).float().cpu().numpy()
            finished_forward = time.monotonic()
            times["forward_and_transfer"] += finished_forward-ready
            if heat.shape != (len(indices), 64, 64):
                raise ValueError(f"unexpected native heatmaps: {heat.shape}")
            route = result.get("routing")
            masks = route.image_hard_masks.cpu().numpy() if route is not None else None
            expected = 512 if variant == "gr_k50" else 1024
            if masks is not None and not np.all(masks.sum(axis=(1, 2)) == expected):
                raise ValueError("actual per-person route budget differs")
            if trace is None:
                special = 1 if variant == "official" else 5
                expected_trace = [{"block": i, "tokens": (512 if variant == "gr_k50" and i > 11 else 1024)+special}
                                  for i in range(24)]
                if block_trace != expected_trace:
                    raise ValueError(f"ViT-L token execution differs: {block_trace}")
                trace = {"input_shape": list(images.shape[1:]), "heatmap_shape": [64, 64],
                         "people_per_image": 1, "kept_spatial_tokens": expected, "block_inputs": block_trace}
            for j, index in enumerate(indices):
                r = records[index]
                metrics = query_metrics(heat[j], r)
                x, y = r["gaze_norm"]
                kept = bool(masks[j, min(int(y*32), 31), min(int(x*32), 31)]) if masks is not None else None
                row = {**r, **metrics, "gt_point_kept": kept}
                rows.append(row)
                identities.update(json.dumps(r, sort_keys=True).encode() + b"\n")
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            last_end = time.monotonic()
            times["metrics_and_output"] += last_end-finished_forward
            if batch_index % 50 == 0:
                print(json.dumps({"variant": variant, "processed": len(rows), "total": len(records),
                                  "new_queries": len(rows)-start, "elapsed_s": last_end-started,
                                  "stage_seconds": times}), flush=True)
    if len(rows) != len(records):
        raise ValueError("incomplete ChildPlay test predictions")
    temporary.replace(output)
    trace["stage_seconds"] = times
    trace["new_queries"] = len(rows)-start
    trace["reused_prefix_queries"] = start
    return summarize(rows), trace, identities.hexdigest()
