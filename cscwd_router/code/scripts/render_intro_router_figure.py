"""Compose the Router teaser from archived RGB, support and execution masks."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
DESIGN = ROOT / "cscwd_router/latex/figures/method_design"
COLORS = dict(ink="#25313d", blue="#deecf8", blue_edge="#608eb7",
              purple="#7946ae", purple_fill="#eee2f8",
              teal="#258c79", teal_fill="#dff2ec", query="#e64b35")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(case_path, output_dir, person=0):
    case_path = Path(case_path).resolve()
    case = json.loads(case_path.read_text())
    manifest = json.loads((case_path.parent.parent / "manifest.json").read_text())
    entry = next(item for item in manifest["cases"] if item["id"] == case["id"])
    if sha(case_path) != entry["sha256"]:
        raise ValueError("Archived case SHA256 mismatch")
    image_path = (case_path.parent.parent / case["image_relative_path"]).resolve()
    expected = manifest["artifacts"]["image_" + case["id"]]["sha256"]
    if sha(image_path) != expected:
        raise ValueError("Archived RGB SHA256 mismatch")
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    pred = case["predictions"]["independent"]
    support = np.asarray(pred["support_probs"][person], dtype=float)
    selected = np.asarray(pred["kept_masks"][person], dtype=bool)
    if support.shape != (32, 32) or selected.shape != (32, 32):
        raise ValueError("Expected the archived 32 x 32 grid")
    if int(selected.sum()) != 512:
        raise ValueError("Expected an archived K50 mask with exactly 512 patches")
    indices = np.asarray(pred["keep_indices"][person], dtype=int)
    if set(indices.tolist()) != set(np.flatnonzero(selected).tolist()):
        raise ValueError("Archived mask and keep indices differ")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assets = output_dir / "assets"
    assets.mkdir(exist_ok=True)
    h, w = rgb.shape[:2]
    box = case["heads"][person]["bbox_norm"]
    crop_box = (int(np.floor(box[0] * w)), int(np.floor(box[1] * h)),
                int(np.ceil(box[2] * w)), int(np.ceil(box[3] * h)))
    crop = rgb[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]
    selection_pixels = np.asarray(
        Image.fromarray(selected.astype("uint8") * 255).resize(
            (w, h), Image.Resampling.NEAREST)) > 0
    kept_rgb = np.round(rgb.astype(float) * np.where(
        selection_pixels[..., None], 1.0, 0.15)).astype("uint8")
    vmax = float(support.max())
    support_pixels = np.asarray(Image.fromarray(support.astype("float32")).resize(
        (w, h), Image.Resampling.NEAREST))
    support_colors = plt.get_cmap("magma")(
        np.clip(support_pixels / vmax, 0, 1))[..., :3] * 255
    support_rgb = np.round(0.30 * rgb + 0.70 * support_colors).astype("uint8")
    stem = "fig_motivation_v02"
    for suffix, pixels in (("head", crop), ("support", support_rgb),
                           ("selected", kept_rgb)):
        Image.fromarray(pixels).save(assets / f"{stem}_{suffix}_p{person + 1}.png")

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "intro-router-real-v02"})
    # Native single-column size. Text sizes below are final-print point sizes.
    fig = plt.figure(figsize=(86 / 25.4, 75 / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 86)
    ax.set_ylim(75, 0)
    ax.axis("off")

    def text(x, y, value, size=8.0, color=None, weight="normal", ha="center", va="center"):
        return ax.text(x, y, value, fontsize=size, color=color or COLORS["ink"],
                       weight=weight, ha=ha, va=va, linespacing=1.06)

    def arrow(a, b, color=None, dashed=False, width=0.85):
        patch = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7.5,
                                linewidth=width, color=color or COLORS["ink"],
                                linestyle="--" if dashed else "-", zorder=4)
        ax.add_patch(patch)

    def node(x, y, width, height, label, fill, edge, size=8.0, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), width, height,
                                   boxstyle="round,pad=0.12,rounding_size=0.7",
                                   facecolor=fill, edgecolor=edge, linewidth=0.8,
                                   zorder=3))
        text(x + width / 2, y + height / 2, label, size, edge,
             "bold" if bold else "normal")

    def photo(pixels, x, y, width, query=True, grid=False, target=None):
        draw_ax = ax if target is None else target
        height = width * pixels.shape[0] / pixels.shape[1]
        draw_ax.imshow(pixels, extent=(x, x + width, y + height, y), aspect="auto",
                       interpolation="nearest", zorder=1)
        if grid:
            for index in range(33):
                draw_ax.plot([x + width * index / 32] * 2, [y, y + height],
                             color="white", linewidth=0.11, alpha=0.35, zorder=2)
                draw_ax.plot([x, x + width], [y + height * index / 32] * 2,
                             color="white", linewidth=0.11, alpha=0.35, zorder=2)
        draw_ax.add_patch(Rectangle((x, y), width, height, fill=False,
                                    edgecolor="#6e7883", linewidth=0.5, zorder=3))
        if query:
            bx0, by0, bx1, by1 = box
            draw_ax.add_patch(Rectangle((x + bx0 * width, y + by0 * height),
                                        (bx1 - bx0) * width, (by1 - by0) * height,
                                        fill=False, edgecolor=COLORS["query"],
                                        linewidth=0.8, zorder=4))
        return height

    text(1, 4.4, "(a) Full-token encoding", 9.4, weight="bold", ha="left")
    text(84, 4.4, "Draft", 7.5, color="#a95039", ha="right")
    # The upper row is a schematic dense execution pattern, not a model prediction.
    photo(rgb, 1, 10, 18.5)
    node(23, 10.4, 10, 11.0, "Dense\nprefix",
         COLORS["blue"], COLORS["blue_edge"])
    for index in range(6):
        ax.add_patch(Rectangle((37 + index * 1.8, 11.1), 1.05, 9.5,
                               facecolor="#9abbd7", edgecolor="#608eb7",
                               linewidth=0.25))
    node(55, 10.4, 10, 11.0, "Dense\nsuffix",
         COLORS["blue"], COLORS["blue_edge"])
    photo(rgb, 68, 10.45, 17.0, grid=True)
    for a, b in [((19.6, 15.4), (22.8, 15.4)), ((33.1, 15.4), (36.6, 15.4)),
                 ((48.2, 15.4), (54.8, 15.4)), ((65.1, 15.4), (67.8, 15.4))]:
        arrow(a, b)
    text(10.2, 24.0, "RGB + query", 7.6)
    text(43.0, 24.0, "All patches", 7.6)
    text(76.5, 23.3, "1024 patches", 7.6)
    text(43.0, 28.6, "Full-image deep processing", 7.8, color="#6082a2")
    ax.plot([1, 85], [32, 32], color="#87919c", linewidth=0.7, linestyle=(0, (4, 3)))

    text(1, 36.2, "(b) Person-conditioned routing", 9.4, weight="bold", ha="left")
    photo(rgb, 1, 41, 18.5)
    node(23, 41.0, 10, 11.0, "Dense\nprefix",
         COLORS["blue"], COLORS["blue_edge"])
    node(35.5, 39, 17.0, 15.8, "",
         COLORS["purple_fill"], COLORS["purple"])
    text(44, 43.2, "Router", 11.0, COLORS["purple"], "bold")
    text(44, 50.0, "Support\n+ Top-K", 7.5, COLORS["purple"])
    node(55, 41.0, 10, 11.0, "Sparse\nsuffix",
         COLORS["teal_fill"], COLORS["teal"])
    photo(kept_rgb, 68, 41.45, 17.0)
    arrow((19.6, 46.4), (22.8, 46.4))
    arrow((33.1, 46.4), (35.3, 46.4))
    arrow((52.7, 46.4), (54.8, 46.4), COLORS["purple"])
    arrow((65.1, 46.4), (67.8, 46.4), COLORS["teal"])
    text(76.5, 54.3, "512 patches", 7.6, color=COLORS["teal"], weight="bold")
    text(60.0, 56.0, "K = 512", 7.5, color=COLORS["teal"])
    # Exact head-box crop acts as a query icon, with no additional head encoder.
    crop_width = 7.0
    crop_height = photo(crop, 5.0, 59.6, crop_width, query=False)
    ax.add_patch(Rectangle((5, 59.6), crop_width, crop_height, fill=False,
                           edgecolor=COLORS["query"], linewidth=0.85))
    text(8.5, 70.6, "Query", 7.5, color=COLORS["query"])
    ax.plot([12.2, 29.6, 29.6], [63.5, 63.5, 61.1],
            color=COLORS["query"], linewidth=0.8, linestyle="--")
    arrow((29.6, 61.1), (35.3, 52.0), COLORS["query"], dashed=True)
    text(21.6, 66.3, "Head box", 7.5, color=COLORS["query"])
    arrow((44, 55.0), (44, 58.0), COLORS["purple"])
    photo(support_rgb, 35.5, 58.1, 17.0)
    text(44.0, 70.6, "Router support", 7.5, color=COLORS["purple"])
    text(68.5, 65.4, "Select before\ndeep execution", 7.8,
         color=COLORS["purple"], weight="bold")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    minimum_font = min(item.get_fontsize() for item in ax.texts)
    if minimum_font < 7.5:
        raise ValueError("A label is smaller than 7.5 pt at native print size")
    for item in ax.texts:
        bounds = item.get_window_extent(renderer)
        if (bounds.x0 < 0 or bounds.y0 < 0 or
                bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height):
            raise ValueError("A label extends beyond the figure: " + item.get_text())
    png = output_dir / (stem + ".png")
    svg = output_dir / (stem + ".svg")
    fig.savefig(png, dpi=600, facecolor="white")
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)

    # Export the photo and grid; the query box can be added separately in PPT.
    tile_width = 17.0
    tile_height = tile_width * h / w
    tile_fig = plt.figure(figsize=(tile_width / 25.4, tile_height / 25.4),
                          facecolor="white")
    tile_ax = tile_fig.add_axes([0, 0, 1, 1])
    tile_ax.set_xlim(0, tile_width)
    tile_ax.set_ylim(tile_height, 0)
    tile_ax.axis("off")
    photo(rgb, 0, 0, tile_width, query=False, grid=True, target=tile_ax)
    if len(tile_ax.lines) != 66:
        raise ValueError("Expected 33 horizontal and 33 vertical grid boundaries")
    tile_stem = assets / f"{stem}_full_grid_p{person + 1}"
    tile_fig.savefig(tile_stem.with_suffix(".png"), dpi=1200, facecolor="white")
    tile_fig.savefig(tile_stem.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
    tile_svg = tile_stem.with_suffix(".svg")
    tile_svg.write_text("\n".join(line.rstrip() for line in tile_svg.read_text().splitlines()) + "\n")
    plt.close(tile_fig)
    return {
        "figure": stem, "status": "Draft", "source_case": str(case_path),
        "source_manifest": str(case_path.parent.parent / "manifest.json"),
        "manifest_sha256": sha(case_path.parent.parent / "manifest.json"),
        "checkpoint": manifest["request"]["checkpoints"]["multi"],
        "case_sha256": sha(case_path), "source_rgb": str(image_path),
        "rgb_sha256": sha(image_path), "rgb_size": [w, h],
        "case_id": case["id"], "prediction_key": "independent", "person_index": person,
        "head_bbox_norm": box, "head_crop_xyxy_pixels": list(crop_box),
        "support_shape": list(support.shape), "support_sum": float(support.sum()),
        "support_vmax": vmax, "kept_patch_count": int(selected.sum()),
        "total_patch_count": int(selected.size), "mask_and_indices_agree": True,
        "upper_row": "Schematic full-token execution; original RGB with a full grid",
        "lower_row": "Archived real support and independent-person K50 mask",
        "selection_display_multiplier": {"selected": 1.0, "unselected": 0.15},
        "render_size_mm": [86, 75], "png_dpi": 600,
        "minimum_font_pt": minimum_font, "all_text_within_canvas": True,
        "full_grid_asset": {"png": str(tile_stem.with_suffix(".png").relative_to(ROOT)),
                            "svg": str(tile_svg.relative_to(ROOT)), "grid": [32, 32],
                            "spatial_patches": 1024, "query_head_box": False,
                            "dpi": 1200, "uses_same_photo_renderer_as_panel_a": True},
        "outputs": {str(f.relative_to(ROOT)): sha(f) for f in
                    [png, svg, *sorted(assets.glob(stem + "_*.png")),
                     *sorted(assets.glob(stem + "_*.svg"))]}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=ROOT /
                        "cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json")
    parser.add_argument("--output-dir", type=Path, default=DESIGN / "ai_drafts")
    parser.add_argument("--person", type=int, default=0)
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    report = render(args.case, args.output_dir, args.person)
    if args.provenance:
        args.provenance.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
