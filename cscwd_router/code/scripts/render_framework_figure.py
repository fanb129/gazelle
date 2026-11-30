"""Render a concise Router framework using an archived real multi-person case."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

from render_intro_router_figure import COLORS, DESIGN, ROOT, sha
from framework_shapes import cue_cube, feature_stack, gather_tokens, module_shape, render_shape_key


PERSON_COLORS = ("#e64b35", "#4dbbd5", "#00a087")


def render(case_path, output_dir, version="v08"):
    use_shapes = version in ("v09", "v10")
    use_photo_heatmaps = version == "v10"
    case_path = Path(case_path).resolve()
    manifest_path = case_path.parent.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    case = json.loads(case_path.read_text())
    entry = next(item for item in manifest["cases"] if item["id"] == case["id"])
    if sha(case_path) != entry["sha256"]:
        raise ValueError("Archived case SHA256 mismatch")
    rgb_path = (manifest_path.parent / case["image_relative_path"]).resolve()
    if sha(rgb_path) != manifest["artifacts"]["image_" + case["id"]]["sha256"]:
        raise ValueError("Archived RGB SHA256 mismatch")
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    pred = case["predictions"]["union"]
    supports = np.asarray(pred["support_probs"], dtype=float)
    union = np.asarray(pred["union_probs"], dtype=float).reshape(-1, 32, 32)[0]
    mask = np.asarray(pred["kept_masks"][0], dtype=bool)
    indices = np.asarray(pred["keep_indices"][0], dtype=int)
    heatmaps = np.asarray(pred["heatmaps"], dtype=float)
    if supports.shape != (3, 32, 32) or heatmaps.shape != (3, 64, 64):
        raise ValueError("Expected three archived support maps and heatmaps")
    if not np.allclose(supports.max(axis=0), union, atol=1e-7, rtol=0):
        raise ValueError("Archived union differs from pointwise max")
    if int(mask.sum()) != 512 or set(indices) != set(np.flatnonzero(mask)):
        raise ValueError("Expected the archived shared K50 mask and matching indices")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = output_dir / "assets"
    assets.mkdir(exist_ok=True)
    stem = f"fig_framework_{version}"
    height, width = rgb.shape[:2]
    support_vmax = float(supports.max())
    heatmap_vmax = float(heatmaps.max())
    support_images, heatmap_images, heatmap_overlays, asset_paths = [], [], [], []
    for person in range(3):
        upsampled = np.asarray(Image.fromarray(supports[person].astype("float32")).resize(
            (width, height), Image.Resampling.NEAREST))
        support_color = plt.get_cmap("magma")(
            np.clip(upsampled / support_vmax, 0, 1))[..., :3] * 255
        support_image = np.round(0.30 * rgb + 0.70 * support_color).astype("uint8")
        heatmap_image = np.round(plt.get_cmap("turbo")(
            np.clip(heatmaps[person] / heatmap_vmax, 0, 1))[..., :3] * 255).astype("uint8")
        support_images.append(support_image)
        if use_photo_heatmaps:
            normalized = np.clip(heatmaps[person] / heatmap_vmax, 0, 1)
            photo_heat = np.asarray(Image.fromarray(normalized.astype("float32")).resize(
                (width, height), Image.Resampling.BILINEAR))
            photo_colors = plt.get_cmap("turbo")(photo_heat)[..., :3] * 255
            overlay = np.round(0.50 * rgb + 0.50 * photo_colors).astype("uint8")
            overlay_path = assets / f"{stem}_heatmap_overlay_p{person + 1}.png"
            Image.fromarray(overlay).save(overlay_path)
            heatmap_overlays.append(overlay)
            heatmap_images.append(overlay)
            asset_paths.append(overlay_path)
        else:
            heatmap_images.append(heatmap_image)
        for kind, pixels in (("support", support_image), ("heatmap", heatmap_image)):
            path = assets / f"{stem}_{kind}_p{person + 1}.png"
            Image.fromarray(pixels).save(path)
            asset_paths.append(path)
    mask_path = assets / f"{stem}_shared_mask.png"
    Image.fromarray(mask.astype("uint8") * 255).save(mask_path)
    asset_paths.append(mask_path)
    shared_selection_asset = None
    if use_shapes:
        expanded_mask = np.asarray(Image.fromarray(mask.astype("uint8")).resize(
            (width, height), Image.Resampling.NEAREST), dtype=bool)
        selected_rgb = np.round(rgb * np.where(expanded_mask[..., None], 1.0, 0.15)).astype("uint8")
        selected_path = assets / f"{stem}_shared_selected.png"
        Image.fromarray(selected_rgb).save(selected_path)
        large_mask_path = assets / f"{stem}_shared_mask_large.png"
        Image.fromarray(mask.astype("uint8") * 255).resize(
            (1024, 1024), Image.Resampling.NEAREST).save(large_mask_path)
        asset_paths.extend([selected_path, large_mask_path])
        shared_selection_asset = {
            "photo": str(selected_path.relative_to(ROOT)),
            "large_binary_mask": str(large_mask_path.relative_to(ROOT)),
            "selected_multiplier": 1.0, "unselected_multiplier": 0.15,
            "head_box_overlay": False, "grid_overlay": False,
            "selection_source": "predictions.union.kept_masks[0]",
        }

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": f"framework-real-simplified-{version}"})
    fig = plt.figure(figsize=(178 / 25.4, 103 / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 178)
    ax.set_ylim(103, 0)
    ax.axis("off")

    bounded_labels = []

    def text(x, y, value, size=9.0, color=None, weight="normal", ha="center", bounds=None):
        item = ax.text(x, y, value, fontsize=size, color=color or COLORS["ink"],
                       weight=weight, ha=ha, va="center", linespacing=1.04, zorder=6)
        if bounds:
            bounded_labels.append((item, bounds))
        return item

    def arrow(a, b, color=None, dashed=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9,
                     linewidth=0.9, color=color or COLORS["ink"],
                     linestyle="--" if dashed else "-", zorder=4))

    def panel(x, y, w, h, fill, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.12,rounding_size=1.0",
                     facecolor=fill, edgecolor=edge, linewidth=0.95, zorder=2))

    def photo(pixels, x, y, w, person=None, all_heads=False):
        h = w * pixels.shape[0] / pixels.shape[1]
        ax.imshow(pixels, extent=(x, x + w, y + h, y), aspect="auto",
                  interpolation="nearest", zorder=3)
        ax.add_patch(Rectangle((x, y), w, h, fill=False,
                     edgecolor="#8a929b", linewidth=0.45, zorder=4))
        people = range(3) if all_heads else (() if person is None else (person,))
        for index in people:
            x0, y0, x1, y1 = case["heads"][index]["bbox_norm"]
            ax.add_patch(Rectangle((x + x0 * w, y + y0 * h), (x1-x0)*w, (y1-y0)*h,
                         fill=False, edgecolor=PERSON_COLORS[index],
                         linewidth=0.85 if all_heads else 0.6, zorder=5))
        return h

    # Preserve the a/b/c architecture; simplify only the internal detail.
    for x, y, w, h in ((1, 1, 176, 55), (1, 58, 120.5, 43), (124, 58, 53, 43)):
        panel(x, y, w, h, "white", "#8b929a")
    text(2.5, 4.8, "(a) Overall framework", 10.4, weight="bold", ha="left")
    text(175.5, 4.8, "Draft", 8.5, color="#a95039", ha="right")
    photo(rgb, 2, 16.5, 24, all_heads=True)
    text(14, 32.8, "RGB + queries", 8.5)

    def module(x, y, w, h, fill, edge, kind):
        if use_shapes:
            module_shape(ax, x, y, w, h, fill, edge, kind)
        else:
            panel(x, y, w, h, fill, edge)

    module(31, 15, 20, 18, COLORS["blue"], COLORS["blue_edge"], "encoder")
    text(41, 24, "Shared\ndense\nprefix", 9.2, COLORS["blue_edge"], "bold",
         bounds=(31, 15, 20, 18))
    text(41, 35.6, "1024 patches", 8.5, COLORS["blue_edge"])
    if use_shapes:
        gather_tokens(ax, 56, 19, 12, 10)
        text(62, 32.5, "Gather", 8.5)
    else:
        panel(56, 19, 12, 10, "#f7f8fa", "#65717d")
        text(62, 24, "Gather", 8.5, bounds=(56, 19, 12, 10))
    module(74, 15, 21, 18, COLORS["teal_fill"], COLORS["teal"], "encoder")
    text(84.5, 24, "Shared\nsparse\nsuffix", 9.2, COLORS["teal"], "bold",
         bounds=(74, 15, 21, 18))
    text(84.5, 35.6, "512 patches", 8.5, COLORS["teal"])
    schematic_positions = {(0, 1), (1, 3), (1, 4), (2, 0), (3, 2)}
    if use_shapes:
        feature_stack(ax, 104, 15, 21, 18, schematic_positions)
        text(114.5, 37.3, "Grid restoration\n(c)", 8.5, COLORS["blue_edge"])
    else:
        panel(104, 15, 21, 18, "#edf3f8", COLORS["blue_edge"])
        text(114.5, 24, "Grid restore\n(c)", 9.0, COLORS["blue_edge"],
             bounds=(104, 15, 21, 18))
    module(136, 15, 21, 18, "#fce6cb", "#a46b30", "decoder")
    text(146.5, 24, "Multi-level\nper-person\ndecoder", 8.8, "#8b5e2c",
         bounds=(136, 15, 21, 18))
    for a, b in [((26.2, 24), (30.8, 24)), ((51.2, 24), (55.8, 24)),
                 ((68.2, 24), (73.8, 24)),
                 ((95.2, 24), (105.3 if use_shapes else 103.8, 24)),
                 ((123.7 if use_shapes else 125.2, 24), (135.8, 24))]:
        arrow(a, b)

    module(45, 38, 39, 13, COLORS["purple_fill"], COLORS["purple"], "router")
    text(64.5, 44.5, "Person-conditioned\nRouter (b)", 9.7,
         COLORS["purple"], "bold", bounds=(45, 38, 39, 13))
    ax.plot([31, 29.5, 29.5], [32.0 if use_shapes else 32.5, 32.0 if use_shapes else 32.5, 44.5],
            color=COLORS["blue_edge"], linewidth=0.85)
    arrow((29.5, 44.5), (44.8, 44.5), COLORS["blue_edge"])
    ax.plot([26, 28, 28], [29.8, 29.8, 48.5], color="#a56d67",
            linewidth=0.8, linestyle="--")
    arrow((28, 48.5), (44.8, 48.5), "#a56d67", dashed=True)
    text(25, 54.0 if use_shapes else 53.3, "Head boxes", 8.5, "#a56d67")
    if use_shapes:
        ax.plot([28, 28, 146.5], [48.5, 52.0, 52.0], color="#a56d67",
                linewidth=0.8, linestyle="--")
        arrow((146.5, 52.0), (146.5, 33.2), "#a56d67", dashed=True)
        ax.plot([70, 70], [37.8, 27.0], color=COLORS["purple"], linewidth=0.85)
        arrow((70, 27.0), (68.2, 26.0), COLORS["purple"])
        text(67.5, 35.7, "S", 8.5, COLORS["purple"])
    else:
        arrow((62, 37.8), (62, 29.2), COLORS["purple"])
        text(65.5, 34.2, "S", 8.5, COLORS["purple"])
    if use_shapes:
        ax.plot([84.2, 129, 129], [44.5, 44.5, 30.0], color=COLORS["purple"], linewidth=0.85)
        arrow((129, 30.0), (123.7, 30.0), COLORS["purple"])
    else:
        ax.plot([84.2, 114.5], [44.5, 44.5], color=COLORS["purple"], linewidth=0.85)
        arrow((114.5, 44.5), (114.5, 33.2), COLORS["purple"])
    text(101, 48.3, "Same S", 8.5, COLORS["purple"])
    ax.plot([51, 53, 53, 114.5] if use_shapes else [53, 53, 114.5],
            [24, 24, 10.0, 10.0] if use_shapes else [24, 10.0, 10.0],
            color=COLORS["blue_edge"], linewidth=0.85)
    arrow((114.5, 10.0), (114.5, 14.8), COLORS["blue_edge"])
    text(83.5, 7.8, "Raw route tokens" if use_shapes else "Intermediate fill", 8.5, COLORS["blue_edge"])
    output_bus_x = 163.0 if use_photo_heatmaps else 164.0
    arrow((157.2, 24), (output_bus_x, 24), "#8b5e2c")
    ax.plot([output_bus_x, output_bus_x], [14.75, 39.75], color="#8b5e2c", linewidth=0.8)
    for person, y in enumerate((10.5, 23.0, 35.5)):
        text(162.2 if use_photo_heatmaps else 162.5, y + 4.25, f"P{person + 1}", 8.5, PERSON_COLORS[person],
             "bold", ha="right")
        if use_photo_heatmaps:
            output_width = 11.5
            output_height = output_width * height / width
            photo(heatmap_images[person], 164.5, y + 4.25 - output_height / 2, output_width)
            arrow((output_bus_x, y + 4.25), (164.3, y + 4.25), "#8b5e2c")
        else:
            photo(heatmap_images[person], 166, y, 8.5)
            arrow((164, y + 4.25), (165.8, y + 4.25), "#8b5e2c")
    text(168.5 if use_shapes else 170, 49.3 if use_shapes else 48.5,
         "Heatmaps\nVAT in/out" if use_shapes else "VAT in/out", 8.5)

    text(2.5, 61.5, "(b) Person-conditioned routing", 10.2,
         weight="bold", ha="left")
    if use_shapes:
        cue_cube(ax, 6.8, 69.5, 10, 2.4)
        text(13, 88.0, "Scene\nHead cues\nGeometry", 8.5, COLORS["purple"])
    else:
        panel(4, 72, 18, 20, "#f3eef8", "#ad94c3")
        text(13, 82, "Scene\nHead cues\nGeometry", 8.5, COLORS["purple"],
             bounds=(4, 72, 18, 20))
    panel(26, 72, 21, 20, COLORS["purple_fill"], COLORS["purple"])
    text(36.5, 82, "Shared\nsupport\npredictor", 9.2, COLORS["purple"],
         bounds=(26, 72, 21, 20))
    arrow((22.2, 82), (25.8, 82), COLORS["purple"])
    arrow((47.2, 82), (52, 82), COLORS["purple"])
    centers = []
    for person, y in enumerate((67, 77.5, 88)):
        text(67.5, y - 1.7, f"P{person + 1}", 8.5,
             PERSON_COLORS[person], "bold")
        h = photo(support_images[person], 61, y, 13, person=person)
        centers.append(y + h / 2)
    ax.plot([52, 52], [centers[0], centers[-1]],
            color=COLORS["purple"], linewidth=0.8)
    ax.plot([78, 78], [centers[0], centers[-1]],
            color=COLORS["purple"], linewidth=0.8)
    for center in centers:
        arrow((52, center), (60.8, center), COLORS["purple"])
        ax.plot([74.2, 78], [center, center], color=COLORS["purple"], linewidth=0.8)
    module(82, 72, 23, 20, COLORS["purple_fill"], COLORS["purple"], "selection")
    arrow((78, 82), (81.8, 82), COLORS["purple"])
    text(93.5, 82.0 if use_shapes else 78.8,
         "Max-union\nPriorities\nTop-K" if use_shapes else "Max-union\n+ Top-K",
         9.2 if use_shapes else 9.4, COLORS["purple"], "bold",
         bounds=(82, 72, 23, 20))
    text(93.5, 96.0 if use_shapes else 87.4, "K = 512", 8.5, COLORS["purple"],
         bounds=None if use_shapes else (82, 72, 23, 20))
    shared_mask_rgb = np.where(mask[..., None],
                              np.array([37, 140, 121]), np.array([240, 242, 245])).astype("uint8")
    photo(shared_mask_rgb, 111, 77.5, 8)
    arrow((105.2, 82), (110.8, 82), COLORS["purple"])
    text(114.5 if use_shapes else 115, 74.0, "Indices S" if use_shapes else "S", 8.5, COLORS["purple"])
    text(115, 91.0 if use_shapes else 89.2, "Shared\nmask" if use_shapes else "Shared S", 8.5, COLORS["purple"])

    text(125.5, 61.5, "(c) Grid restoration", 10.2,
         weight="bold", ha="left")

    def schematic_grid(x, y, mode):
        size = 11 / 5
        for row in range(5):
            for col in range(5):
                chosen = (row, col) in schematic_positions
                if mode == "deep":
                    color = COLORS["teal_fill"] if chosen else "white"
                elif mode == "mid":
                    color = COLORS["blue"]
                else:
                    color = COLORS["teal_fill"] if chosen else COLORS["blue"]
                if chosen and mode != "mid":
                    color = "#64c7b2"
                ax.add_patch(Rectangle((x + col * size, y + row * size),
                             size, size, facecolor=color, edgecolor="#65717d",
                             linewidth=0.35, zorder=3))

    schematic_grid(127, 68, "deep")
    schematic_grid(127, 85, "mid")
    schematic_grid(163, 76, "restored")
    text(132.5, 65.8, "Deep", 8.5, COLORS["teal"])
    text(132.5, 98.3, "Mid-layer", 8.5, COLORS["blue_edge"])
    text(168.5, 73.5, "Full grid", 8.5)
    if use_shapes:
        module_shape(ax, 145.5, 75.5, 12, 12, "white", "#65717d", "fill")
    else:
        panel(145, 77, 13, 9, "white", "#65717d")
    text(151.5, 81.5, "Fill", 9.3, bounds=(145, 75.5 if use_shapes else 77, 13, 12 if use_shapes else 9))
    ax.plot([138.2, 141.5, 141.5], [73.5, 73.5, 79.5],
            color=COLORS["teal"], linewidth=0.8)
    arrow((141.5, 79.5), (144.8, 79.5), COLORS["teal"])
    ax.plot([138.2, 141.5, 141.5], [90.5, 90.5, 83.5],
            color=COLORS["blue_edge"], linewidth=0.8)
    arrow((141.5, 83.5), (144.8, 83.5), COLORS["blue_edge"])
    module(148, 66, 8, 5, COLORS["purple_fill"], COLORS["purple"], "router")
    text(152, 68.5, "S", 9.0, COLORS["purple"], bounds=(148, 66, 8, 5))
    arrow((152, 71.2), (152, 75.3 if use_shapes else 76.8), COLORS["purple"])
    arrow((158.2, 81.5), (162.8, 81.5))
    text(168.5, 91.0, "Then\nnormalize", 8.5)
    text(151, 98.3, "Schematic", 8.5, color="#65717d")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    minimum_font = min(item.get_fontsize() for item in ax.texts)
    for item in ax.texts:
        bounds = item.get_window_extent(renderer)
        if (bounds.x0 < 0 or bounds.y0 < 0 or bounds.x1 > fig.bbox.width or
                bounds.y1 > fig.bbox.height):
            raise ValueError("Label outside canvas: " + item.get_text())
    for item, (x, y, w, h) in bounded_labels:
        extent = item.get_window_extent(renderer)
        lower = ax.transData.transform((x + 0.35, y + h - 0.35))
        upper = ax.transData.transform((x + w - 0.35, y + 0.35))
        if (extent.x0 < lower[0] or extent.y0 < lower[1] or
                extent.x1 > upper[0] or extent.y1 > upper[1]):
            raise ValueError("Label exceeds module bounds: " + item.get_text())
    if minimum_font < 8.5:
        raise ValueError("A framework label is smaller than 8.5 pt")

    png, svg = output_dir / (stem + ".png"), output_dir / (stem + ".svg")
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    outputs = [png, svg, *asset_paths]
    if version == "v09":
        outputs.extend(render_shape_key(output_dir))
    if use_photo_heatmaps:
        preview = plt.figure(figsize=(178 / 25.4, 40 / 25.4), facecolor="white")
        for person, overlay in enumerate(heatmap_overlays):
            panel_ax = preview.add_axes([0.006 + person / 3, 0.02, 0.322, 0.82])
            panel_ax.imshow(overlay, interpolation="nearest")
            panel_ax.axis("off")
            panel_ax.set_title(f"P{person + 1}", fontsize=10, weight="bold",
                               color=PERSON_COLORS[person], pad=4)
        for extension in ("png", "svg"):
            preview_path = output_dir / f"{stem}_heatmaps.{extension}"
            preview.savefig(preview_path, dpi=400, facecolor="white",
                            metadata={"Date": None} if extension == "svg" else None)
            if extension == "svg":
                preview_path.write_text("\n".join(line.rstrip() for line in preview_path.read_text().splitlines()) + "\n")
            outputs.append(preview_path)
        plt.close(preview)
    return {
        "figure": stem, "status": "Draft", "source_case": str(case_path),
        "case_sha256": sha(case_path), "source_manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path), "source_rgb": str(rgb_path),
        "rgb_sha256": sha(rgb_path), "checkpoint": manifest["request"]["checkpoints"]["multi"],
        "prediction_key": "union", "people": 3, "support_shape": list(supports.shape),
        "heatmap_shape": list(heatmaps.shape), "shared_mask_count": int(mask.sum()),
        "total_spatial_patches": int(mask.size), "max_union_verified": True,
        "mask_indices_verified": True, "inout_scores": pred["inout_scores"],
        "support_vmax": support_vmax, "heatmap_vmax": heatmap_vmax,
        "render_size_mm": [178, 103], "png_dpi": 600,
        "minimum_font_pt": minimum_font, "all_text_within_canvas": True,
        "module_labels_within_boxes": True,
        "panels": ["a", "b", "c"], "panel_c_has_formulas": False,
        "panel_c_grid_shape": [5, 5],
        "panel_c_selected_positions_1_based": [[r + 1, c + 1] for r, c in sorted(schematic_positions)],
        "shared_selection_asset": shared_selection_asset,
        "heatmap_display": {
            "source": "predictions.union.heatmaps", "shared_vmin": 0.0,
            "shared_vmax": heatmap_vmax, "colormap": "turbo",
            "rgb_overlay": use_photo_heatmaps,
            "overlay_alpha": 0.50 if use_photo_heatmaps else None,
            "display_resampling": "bilinear" if use_photo_heatmaps else "native",
            "head_box_overlay": False,
            "raw_prediction_xy": pred["prediction_xy"],
            "raw_heatmap_peaks": heatmaps.max(axis=(1, 2)).tolist(),
        },
        "shape_vocabulary": (["encoder_trapezoid", "decoder_trapezoid", "gather_tokens",
                              "feature_stack", "cue_cube", "router_capsule",
                              "selection_hexagon", "fill_circle"] if use_shapes else ["rounded_rectangles"]),
        "outputs": {str(p.relative_to(ROOT)): sha(p) for p in outputs}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=ROOT /
                        "cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json")
    parser.add_argument("--output-dir", type=Path, default=DESIGN / "ai_drafts")
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--version", choices=("v08", "v09", "v10"), default="v08")
    args = parser.parse_args()
    report = render(args.case, args.output_dir, args.version)
    if args.provenance:
        args.provenance.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
