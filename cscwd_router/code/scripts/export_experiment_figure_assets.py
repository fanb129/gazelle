"""Export exactly 16 real tiles: four stages for four different test inputs."""

import argparse
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from render_intro_router_figure import DESIGN, ROOT, sha


CASE_IDS = ("gf_single_00", "vat_single_00", "vat_single_01", "vat_multi_01")
STAGES = ("input_queries", "learned_support", "shared_mask", "final_heatmaps")
PERSON_COLORS = ("#e64b35", "#4dbbd5", "#00a087")
CANVAS = (1024, 576)


def fit_to_canvas(pixels):
    image = Image.fromarray(pixels)
    scale = min(CANVAS[0] / image.width, CANVAS[1] / image.height)
    size = (round(image.width * scale), round(image.height * scale))
    image = image.resize(size, Image.Resampling.LANCZOS)
    offset = ((CANVAS[0] - size[0]) // 2, (CANVAS[1] - size[1]) // 2)
    canvas = Image.new("RGB", CANVAS, "white")
    canvas.paste(image, offset)
    return canvas, offset, size


def annotate(canvas, offset, size, heads, predictions=None):
    draw = ImageDraw.Draw(canvas)
    ox, oy = offset
    width, height = size
    for person, head in enumerate(heads):
        color = PERSON_COLORS[person]
        x0, y0, x1, y1 = head["bbox_norm"]
        draw.rectangle((ox + x0 * width, oy + y0 * height,
                        ox + x1 * width, oy + y1 * height), outline=color, width=6)
        if predictions is not None:
            px, py = predictions[person]
            cx, cy = ox + px * width, oy + py * height
            for delta in (-1, 1):
                line = (cx - 8, cy - delta * 8, cx + 8, cy + delta * 8)
                draw.line(line, fill="white", width=7)
                draw.line(line, fill=color, width=3)
    return canvas


def export(manifest_path, output_dir):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records, outputs = [], []
    for column, case_id in enumerate(CASE_IDS, 1):
        entry = next(item for item in manifest["cases"] if item["id"] == case_id)
        case_path = manifest_path.parent / entry["path"]
        if sha(case_path) != entry["sha256"]:
            raise ValueError("Archived case SHA256 mismatch: " + case_id)
        case = json.loads(case_path.read_text())
        rgb_path = (manifest_path.parent / case["image_relative_path"]).resolve()
        if sha(rgb_path) != manifest["artifacts"]["image_" + case_id]["sha256"]:
            raise ValueError("Archived RGB SHA256 mismatch: " + case_id)
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        height, width = rgb.shape[:2]
        pred = case["predictions"]["union"]
        supports = np.asarray(pred["support_probs"], dtype=float)
        support = np.asarray(pred["union_probs"], dtype=float).reshape(-1, 32, 32)[0]
        mask = np.asarray(pred["kept_masks"][0], dtype=bool)
        heatmaps = np.asarray(pred["heatmaps"], dtype=float)
        people = len(case["heads"])
        if supports.shape != (people, 32, 32) or heatmaps.shape != (people, 64, 64):
            raise ValueError("Unexpected archived array shapes: " + case_id)
        if not np.allclose(supports.max(0), support, atol=1e-7, rtol=0):
            raise ValueError("Shared support differs from pointwise maximum")
        if mask.sum() != 512 or set(pred["keep_indices"][0]) != set(np.flatnonzero(mask)):
            raise ValueError("Shared mask must contain exactly 512 selected locations")
        for person, heatmap in enumerate(heatmaps):
            row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
            if [col / 64, row / 64] != pred["prediction_xy"][person]:
                raise ValueError("Archived prediction differs from the heatmap peak")

        support_vmax = float(support.max())
        support_pixels = np.asarray(Image.fromarray(support.astype("float32")).resize(
            (width, height), Image.Resampling.NEAREST))
        support_color = plt.get_cmap("magma")(
            np.clip(support_pixels / support_vmax, 0, 1))[..., :3] * 255
        support_overlay = np.round(.30 * rgb + .70 * support_color).astype("uint8")
        expanded_mask = np.asarray(Image.fromarray(mask.astype("uint8")).resize(
            (width, height), Image.Resampling.NEAREST), dtype=bool)
        selected = np.round(rgb * np.where(expanded_mask[..., None], 1., .15)).astype("uint8")

        # Identity-colored heatmap layers share one scale within each case.
        # The weighted color blend is only a visualization of all per-person maps.
        heatmap_vmax = float(heatmaps.max())
        fields = np.stack([np.asarray(Image.fromarray((h / heatmap_vmax).astype("float32")).resize(
            (width, height), Image.Resampling.BILINEAR)) for h in heatmaps])
        colors = np.array([tuple(bytes.fromhex(color[1:])) for color in PERSON_COLORS[:people]], dtype=float)
        weights = fields.sum(axis=0)
        mixed_color = np.einsum("nhw,nc->hwc", fields, colors) / np.maximum(weights[..., None], 1e-12)
        alpha = .80 * fields.max(axis=0)[..., None]
        heatmap_overlay = np.round((1 - alpha) * rgb + alpha * mixed_color).astype("uint8")
        pixels_by_stage = (rgb, support_overlay, selected, heatmap_overlay)
        stage_records = []
        for row, (stage, pixels) in enumerate(zip(STAGES, pixels_by_stage), 1):
            canvas, offset, size = fit_to_canvas(pixels)
            annotate(canvas, offset, size, case["heads"],
                     predictions=pred["prediction_xy"] if stage == "final_heatmaps" else None)
            if column == 1:
                # Remove only the added padding, preserving every content pixel.
                ox, oy = offset
                canvas = canvas.crop((ox, oy, ox + size[0], oy + size[1]))
            path = output_dir / f"r{row:02d}_c{column:02d}_{stage}.png"
            canvas.save(path)
            outputs.append(path)
            stage_records.append({"row": row, "stage": stage,
                                  "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
        records.append({"column": column, "case_id": case_id, "dataset": case["dataset"],
                        "queries": people, "case_path": str(case_path), "case_sha256": sha(case_path),
                        "source_rgb": str(rgb_path), "rgb_sha256": sha(rgb_path),
                        "rgb_size": [width, height],
                        "canvas_offset": [0, 0] if column == 1 else list(offset),
                        "canvas_content_size": list(size), "prediction_key": "union",
                        "exported_size": list(canvas.size), "padding_trimmed": column == 1,
                        "selected_patch_count": int(mask.sum()), "total_patch_count": int(mask.size),
                        "support_vmax": support_vmax, "heatmap_vmax": heatmap_vmax,
                        "prediction_xy": pred["prediction_xy"], "inout_scores": pred["inout_scores"],
                        "GT_heads": case["heads"], "person_colors": list(PERSON_COLORS[:people]),
                        "stages": stage_records})

    if len(outputs) != 16 or len(list(output_dir.glob("*.png"))) != 16:
        raise ValueError("The material folder must contain exactly 16 PNG files")
    bundle = output_dir.with_suffix(".zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(outputs):
            item = zipfile.ZipInfo(path.name, date_time=(2026, 12, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, path.read_bytes())
    return {"phase": "FIG-UNION-V03-ASSETS", "status": "Draft", "date": "2026-12-01",
            "source_manifest": str(manifest_path), "manifest_sha256": sha(manifest_path),
            "image_count": 16, "columns": 4, "rows": list(STAGES),
            "image_sizes_by_column": {str(record["column"]): record["exported_size"] for record in records},
            "titles_or_metric_labels": False, "cropping": False, "aspect_ratio_preserved": True,
            "padding": "added padding removed from all four first-column images",
            "support_display": "pointwise maximum of per-person learned supports, magma overlay",
            "mask_unselected_multiplier": .15,
            "heatmap_display": "identity-colored per-person layers combined on the same RGB",
            "heatmap_alpha": ".80 * max_i normalized_heatmap_i",
            "heatmap_color": "heatmap-weighted person color; shared scale within each case",
            "prediction_markers": "person-colored crosses with a white outline",
            "cases": records, "bundle": str(bundle.relative_to(ROOT)),
            "outputs": {str(path.relative_to(ROOT)): sha(path) for path in [*outputs, bundle]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT /
                        "cscwd_router/results/final_visualizations_inframe3_seed0/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=DESIGN / "ai_drafts/fig_union_v03_materials")
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    result = export(args.manifest, args.output_dir)
    if args.provenance:
        args.provenance.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
