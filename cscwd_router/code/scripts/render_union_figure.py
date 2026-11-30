"""Compose a compact, real multi-query experiment figure for PPT redrawing."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from render_intro_router_figure import DESIGN, ROOT, sha


PERSON_COLORS = ("#e64b35", "#4dbbd5", "#00a087")


def render(case_path, output_dir):
    case_path = Path(case_path).resolve()
    manifest_path = case_path.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    case = json.loads(case_path.read_text())
    source = next(item for item in manifest["cases"] if item["id"] == case["id"])
    if sha(case_path) != source["sha256"]:
        raise ValueError("Archived case SHA256 mismatch")
    rgb_path = (manifest_path.parent / case["image_relative_path"]).resolve()
    if sha(rgb_path) != manifest["artifacts"]["image_" + case["id"]]["sha256"]:
        raise ValueError("Archived RGB SHA256 mismatch")
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    height, width = rgb.shape[:2]
    independent, shared = case["predictions"]["independent"], case["predictions"]["union"]
    independent_masks = np.asarray(independent["kept_masks"], dtype=bool)
    shared_mask = np.asarray(shared["kept_masks"][0], dtype=bool)
    supports = np.asarray(independent["support_probs"], dtype=float)
    shared_supports = np.asarray(shared["support_probs"], dtype=float)
    heatmaps = np.asarray(shared["heatmaps"], dtype=float)
    if supports.shape != (3, 32, 32) or heatmaps.shape != (3, 64, 64):
        raise ValueError("Expected three real query supports and heatmaps")
    if independent_masks.shape != (3, 32, 32) or not np.all(independent_masks.sum((1, 2)) == 512):
        raise ValueError("Each independent route must keep 512 spatial patches")
    if shared_mask.sum() != 512 or set(shared["keep_indices"][0]) != set(np.flatnonzero(shared_mask)):
        raise ValueError("Shared mask and indices must agree on 512 spatial patches")
    if not np.allclose(shared_supports.max(0), np.asarray(shared["union_probs"])[0], atol=1e-7, rtol=0):
        raise ValueError("Shared support differs from pointwise maximum")
    for person, heatmap in enumerate(heatmaps):
        row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
        if [col / 64, row / 64] != shared["prediction_xy"][person]:
            raise ValueError("Heatmap peak differs from the archived prediction")

    output_dir = Path(output_dir).resolve()
    assets = output_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    stem = "fig_union_v02"
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "real-union-compact-v02"})
    support_vmax = float(max(supports.max(), shared_supports.max()))
    heatmap_vmax = float(heatmaps.max())

    def support_image(person):
        score = np.asarray(Image.fromarray(supports[person].astype("float32")).resize(
            (width, height), Image.Resampling.NEAREST))
        colors = plt.get_cmap("magma")(np.clip(score / support_vmax, 0, 1))[..., :3] * 255
        return np.round(.30 * rgb + .70 * colors).astype("uint8")

    def selected_image(mask):
        mask = np.asarray(Image.fromarray(mask.astype("uint8")).resize(
            (width, height), Image.Resampling.NEAREST), dtype=bool)
        return np.round(rgb * np.where(mask[..., None], 1., .15)).astype("uint8")

    def heatmap_image(person):
        score = np.asarray(Image.fromarray((heatmaps[person] / heatmap_vmax).astype("float32")).resize(
            (width, height), Image.Resampling.BILINEAR))
        colors = plt.get_cmap("turbo")(np.clip(score, 0, 1))[..., :3] * 255
        return np.round(.50 * rgb + .50 * colors).astype("uint8")

    tiles = []
    for person in range(3):
        tiles.append({"id": f"support_p{person + 1}", "pixels": support_image(person),
                      "people": [person], "prediction": False,
                      "source": f"predictions.independent.support_probs[{person}]"})
        route = independent["person_to_image"][person]
        tiles.append({"id": f"individual_mask_p{person + 1}",
                      "pixels": selected_image(independent_masks[route]),
                      "people": [person], "prediction": False,
                      "source": f"predictions.independent.kept_masks[{route}]"})
    tiles.append({"id": "shared_mask", "pixels": selected_image(shared_mask),
                  "people": [0, 1, 2], "prediction": False,
                  "source": "predictions.union.kept_masks[0]"})
    for person in range(3):
        tiles.append({"id": f"shared_output_p{person + 1}", "pixels": heatmap_image(person),
                      "people": [person], "prediction": True,
                      "source": f"predictions.union.heatmaps[{person}]"})
    by_id = {tile["id"]: tile for tile in tiles}

    def draw_tile(ax, tile, x, y, w):
        h = w * height / width
        ax.imshow(tile["pixels"], extent=(x, x + w, y + h, y), aspect="auto",
                  interpolation="nearest", zorder=1)
        for person in tile["people"]:
            head, color = case["heads"][person], PERSON_COLORS[person]
            x0, y0, x1, y1 = head["bbox_norm"]
            ax.add_patch(Rectangle((x + x0 * w, y + y0 * h), (x1-x0)*w, (y1-y0)*h,
                                  fill=False, edgecolor=color, linewidth=.65, zorder=3))
            if head["inout"]:
                ax.scatter(x + np.asarray(head["gazex_norm"]) * w,
                           y + np.asarray(head["gazey_norm"]) * h,
                           marker="*", s=12, c=color, edgecolors="#26313b",
                           linewidths=.25, zorder=4)
            if tile["prediction"]:
                px, py = shared["prediction_xy"][person]
                ax.scatter([x + px * w], [y + py * h], marker="x", s=11,
                           color="white", linewidths=.8, zorder=5,
                           path_effects=[effects.Stroke(linewidth=1.4, foreground="#26313b"),
                                         effects.Normal()])
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#b4bbc1",
                              linewidth=.25, zorder=2))

    outputs = []
    tile_records = []
    for tile in tiles:
        tile_width = 23 if tile["id"].startswith(("support", "individual")) else 20
        tile_height = tile_width * height / width
        fig = plt.figure(figsize=(tile_width / 25.4, tile_height / 25.4), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, tile_width)
        ax.set_ylim(tile_height, 0)
        ax.axis("off")
        draw_tile(ax, tile, 0, 0, tile_width)
        path = assets / f"{stem}_{tile['id']}.png"
        fig.savefig(path, dpi=1200, facecolor="white")
        plt.close(fig)
        outputs.append(path)
        tile_records.append({"id": tile["id"], "source": tile["source"],
                             "path": str(path.relative_to(ROOT)),
                             "people": [person + 1 for person in tile["people"]],
                             "prediction_markers": tile["prediction"]})

    fig = plt.figure(figsize=(86 / 25.4, 70 / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 86)
    ax.set_ylim(70, 0)
    ax.axis("off")

    def label(x, y, value, size=7.5, ha="center", color="#26313b", weight="normal"):
        return ax.text(x, y, value, fontsize=size, ha=ha, va="center", color=color,
                       weight=weight, linespacing=1.0)

    label(1, 3, "(a) Individual routing", 8.5, ha="left", weight="bold")
    for person, x in enumerate((14, 38.5, 63)):
        label(x + 11.5, 8, f"P{person + 1}", 8, color=PERSON_COLORS[person], weight="bold")
        draw_tile(ax, by_id[f"support_p{person + 1}"], x, 11, 23)
        draw_tile(ax, by_id[f"individual_mask_p{person + 1}"], x, 26, 23)
    label(6.7, 17.46875, "Support")
    label(6.7, 32.46875, "Indiv.\nmask")
    label(1, 43, "(b) Shared execution", 8.5, ha="left", weight="bold")
    label(85.5, 43, "1536 → 512 slots", 7.5, ha="right")
    for index, (x, tile_id) in enumerate(zip((1, 22.5, 44, 65.5),
                                           ("shared_mask", "shared_output_p1", "shared_output_p2", "shared_output_p3"))):
        label(x + 10, 48.5, "Shared mask" if index == 0 else f"P{index} output",
              7.5, color="#26313b" if index == 0 else PERSON_COLORS[index - 1])
        draw_tile(ax, by_id[tile_id], x, 52, 20)
    for person, x in enumerate((29, 31, 33)):
        ax.scatter([x], [67], marker="*", s=12, c=PERSON_COLORS[person],
                   edgecolors="#26313b", linewidths=.25)
    label(35, 67, "GT", ha="left")
    ax.scatter([47], [67], marker="x", s=11, color="white", linewidths=.8,
               path_effects=[effects.Stroke(linewidth=1.4, foreground="#26313b"), effects.Normal()])
    label(49, 67, "Prediction", ha="left")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in ax.texts:
        bounds = item.get_window_extent(renderer)
        if bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height:
            raise ValueError("Label outside canvas: " + item.get_text())
    for extension in ("png", "svg"):
        path = output_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=600, facecolor="white",
                    metadata={"Date": None} if extension == "svg" else None)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        outputs.append(path)
    label_list = [item.get_text() for item in ax.texts]
    plt.close(fig)
    return {"figure": stem, "status": "Draft", "source_case": str(case_path),
            "case_sha256": sha(case_path), "source_manifest": str(manifest_path),
            "manifest_sha256": sha(manifest_path), "source_rgb": str(rgb_path),
            "rgb_sha256": sha(rgb_path), "render_size_mm": [86, 70],
            "minimum_font_pt": 7.5, "all_text_within_canvas": True,
            "layout": {"panel_a": "3 columns x 2 rows: independent supports and masks",
                       "panel_b": "1 shared mask + 3 shared-route outputs"},
            "independent_spatial_slots": int(independent_masks.sum()),
            "shared_spatial_slots": int(shared_mask.sum()),
            "special_tokens_counted_in_slots": False,
            "support_vmax": support_vmax, "heatmap_vmax": heatmap_vmax,
            "mask_unselected_multiplier": .15, "heatmap_overlay_alpha": .50,
            "support_overlay_alpha": .70, "support_prediction_key": "independent",
            "output_prediction_key": "union", "tile_records": tile_records,
            "shared_prediction_xy": shared["prediction_xy"],
            "shared_inout_scores": shared["inout_scores"],
            "labels": label_list,
            "outputs": {str(path.relative_to(ROOT)): sha(path) for path in outputs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=ROOT /
                        "cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json")
    parser.add_argument("--output-dir", type=Path, default=DESIGN / "ai_drafts")
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    report = render(args.case, args.output_dir)
    if args.provenance:
        args.provenance.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
