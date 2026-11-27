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


PERSON_COLORS = ("#e64b35", "#4dbbd5", "#00a087")


def render(case_path, output_dir):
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
    stem = "fig_framework_v08"
    height, width = rgb.shape[:2]
    support_vmax = float(supports.max())
    heatmap_vmax = float(heatmaps.max())
    support_images, heatmap_images, asset_paths = [], [], []
    for person in range(3):
        upsampled = np.asarray(Image.fromarray(supports[person].astype("float32")).resize(
            (width, height), Image.Resampling.NEAREST))
        support_color = plt.get_cmap("magma")(
            np.clip(upsampled / support_vmax, 0, 1))[..., :3] * 255
        support_image = np.round(0.30 * rgb + 0.70 * support_color).astype("uint8")
        heatmap_image = np.round(plt.get_cmap("turbo")(
            np.clip(heatmaps[person] / heatmap_vmax, 0, 1))[..., :3] * 255).astype("uint8")
        support_images.append(support_image)
        heatmap_images.append(heatmap_image)
        for kind, pixels in (("support", support_image), ("heatmap", heatmap_image)):
            path = assets / f"{stem}_{kind}_p{person + 1}.png"
            Image.fromarray(pixels).save(path)
            asset_paths.append(path)
    mask_path = assets / f"{stem}_shared_mask.png"
    Image.fromarray(mask.astype("uint8") * 255).save(mask_path)
    asset_paths.append(mask_path)

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "svg.hashsalt": "framework-real-simplified-v08"})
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

    panel(31, 15, 20, 18, COLORS["blue"], COLORS["blue_edge"])
    text(41, 24, "Shared\ndense\nprefix", 9.2, COLORS["blue_edge"], "bold",
         bounds=(31, 15, 20, 18))
    text(41, 35.6, "1024 patches", 8.5, COLORS["blue_edge"])
    panel(56, 19, 12, 10, "#f7f8fa", "#65717d")
    text(62, 24, "Gather", 8.5, bounds=(56, 19, 12, 10))
    panel(74, 15, 21, 18, COLORS["teal_fill"], COLORS["teal"])
    text(84.5, 24, "Shared\nsparse\nsuffix", 9.2, COLORS["teal"], "bold",
         bounds=(74, 15, 21, 18))
    text(84.5, 35.6, "512 patches", 8.5, COLORS["teal"])
    panel(104, 15, 21, 18, "#edf3f8", COLORS["blue_edge"])
    text(114.5, 24, "Grid restore\n(c)", 9.0, COLORS["blue_edge"],
         bounds=(104, 15, 21, 18))
    panel(136, 15, 21, 18, "#fce6cb", "#a46b30")
    text(146.5, 24, "Multi-level\nper-person\ndecoder", 8.8, "#8b5e2c",
         bounds=(136, 15, 21, 18))
    for a, b in [((26.2, 24), (30.8, 24)), ((51.2, 24), (55.8, 24)),
                 ((68.2, 24), (73.8, 24)), ((95.2, 24), (103.8, 24)),
                 ((125.2, 24), (135.8, 24))]:
        arrow(a, b)

    panel(45, 38, 39, 13, COLORS["purple_fill"], COLORS["purple"])
    text(64.5, 44.5, "Person-conditioned\nRouter (b)", 9.7,
         COLORS["purple"], "bold", bounds=(45, 38, 39, 13))
    ax.plot([31, 29.5, 29.5], [32.5, 32.5, 44.5],
            color=COLORS["blue_edge"], linewidth=0.85)
    arrow((29.5, 44.5), (44.8, 44.5), COLORS["blue_edge"])
    ax.plot([26, 28, 28], [29.8, 29.8, 48.5], color="#a56d67",
            linewidth=0.8, linestyle="--")
    arrow((28, 48.5), (44.8, 48.5), "#a56d67", dashed=True)
    text(25, 53.3, "Head boxes", 8.5, "#a56d67")
    arrow((62, 37.8), (62, 29.2), COLORS["purple"])
    text(65.5, 34.2, "S", 8.5, COLORS["purple"])
    ax.plot([84.2, 114.5], [44.5, 44.5], color=COLORS["purple"], linewidth=0.85)
    arrow((114.5, 44.5), (114.5, 33.2), COLORS["purple"])
    text(101, 48.3, "Same S", 8.5, COLORS["purple"])
    ax.plot([53, 53, 114.5], [24, 10.0, 10.0],
            color=COLORS["blue_edge"], linewidth=0.85)
    arrow((114.5, 10.0), (114.5, 14.8), COLORS["blue_edge"])
    text(83.5, 7.8, "Intermediate fill", 8.5, COLORS["blue_edge"])
    arrow((157.2, 24), (164, 24), "#8b5e2c")
    ax.plot([164, 164], [14.75, 39.75], color="#8b5e2c", linewidth=0.8)
    for person, y in enumerate((10.5, 23.0, 35.5)):
        text(162.5, y + 4.25, f"P{person + 1}", 8.5, PERSON_COLORS[person],
             "bold", ha="right")
        photo(heatmap_images[person], 166, y, 8.5)
        arrow((164, y + 4.25), (165.8, y + 4.25), "#8b5e2c")
    text(170, 48.5, "VAT in/out", 8.5)

    text(2.5, 61.5, "(b) Person-conditioned routing", 10.2,
         weight="bold", ha="left")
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
    panel(82, 72, 23, 20, COLORS["purple_fill"], COLORS["purple"])
    arrow((78, 82), (81.8, 82), COLORS["purple"])
    text(93.5, 78.8, "Max-union\n+ Top-K", 9.4, COLORS["purple"], "bold",
         bounds=(82, 72, 23, 20))
    text(93.5, 87.4, "K = 512", 8.5, COLORS["purple"],
         bounds=(82, 72, 23, 20))
    shared_mask_rgb = np.where(mask[..., None],
                              np.array([37, 140, 121]), np.array([240, 242, 245])).astype("uint8")
    photo(shared_mask_rgb, 111, 77.5, 8)
    arrow((105.2, 82), (110.8, 82), COLORS["purple"])
    text(115, 74.0, "S", 8.5, COLORS["purple"])
    text(115, 89.2, "Shared S", 8.5, COLORS["purple"])

    text(125.5, 61.5, "(c) Grid restoration", 10.2,
         weight="bold", ha="left")
    schematic_positions = {(0, 1), (1, 3), (1, 4), (2, 0), (3, 2)}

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
    panel(145, 77, 13, 9, "white", "#65717d")
    text(151.5, 81.5, "Fill", 9.3, bounds=(145, 77, 13, 9))
    ax.plot([138.2, 141.5, 141.5], [73.5, 73.5, 79.5],
            color=COLORS["teal"], linewidth=0.8)
    arrow((141.5, 79.5), (144.8, 79.5), COLORS["teal"])
    ax.plot([138.2, 141.5, 141.5], [90.5, 90.5, 83.5],
            color=COLORS["blue_edge"], linewidth=0.8)
    arrow((141.5, 83.5), (144.8, 83.5), COLORS["blue_edge"])
    panel(148, 66, 8, 5, COLORS["purple_fill"], COLORS["purple"])
    text(152, 68.5, "S", 9.0, COLORS["purple"], bounds=(148, 66, 8, 5))
    arrow((152, 71.2), (152, 76.8), COLORS["purple"])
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
        "outputs": {str(p.relative_to(ROOT)): sha(p) for p in outputs}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=ROOT /
                        "cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json")
    parser.add_argument("--output-dir", type=Path, default=DESIGN / "ai_drafts")
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    report = render(args.case, args.output_dir)
    if args.provenance:
        args.provenance.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
