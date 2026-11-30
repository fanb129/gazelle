"""Editable diagram symbols for the Router framework and its PPT shape key."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


BLUE, BLUE_EDGE = "#deecf8", "#608eb7"
TEAL, TEAL_FILL = "#258c79", "#dff2ec"
PURPLE, PURPLE_FILL = "#7946ae", "#eee2f8"


def module_shape(ax, x, y, w, h, fill, edge, kind):
    """Use shape semantics consistently while leaving all text editable."""
    if kind in ("encoder", "decoder"):
        inset = h * 0.14
        points = ([(x, y), (x + w, y + inset), (x + w, y + h - inset), (x, y + h)]
                  if kind == "encoder" else
                  [(x, y + inset), (x + w, y), (x + w, y + h), (x, y + h - inset)])
        patch = Polygon(points, closed=True, facecolor=fill, edgecolor=edge,
                        linewidth=1.0, zorder=2)
    elif kind == "selection":
        inset = w * 0.16
        patch = Polygon([(x, y + h / 2), (x + inset, y), (x + w - inset, y),
                         (x + w, y + h / 2), (x + w - inset, y + h),
                         (x + inset, y + h)], closed=True, facecolor=fill,
                        edgecolor=edge, linewidth=1.0, zorder=2)
    elif kind == "fill":
        patch = Circle((x + w / 2, y + h / 2), min(w, h) / 2,
                       facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=2)
    else:
        radius = h / 2 if kind == "router" else 1.5
        patch = FancyBboxPatch((x, y), w, h,
                              boxstyle=f"round,pad=0,rounding_size={radius}",
                              facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=2)
    ax.add_patch(patch)
    return patch


def feature_stack(ax, x, y, w, h, selected=None):
    """Overlapping same-resolution grids, inspired by the reference feature maps."""
    size = min(w - 4, h - 4)
    left = x + (w - size - 4) / 2
    for offset, fill, edge in ((4, TEAL_FILL, TEAL), (2, BLUE, BLUE_EDGE)):
        ax.add_patch(Rectangle((left + offset, y + 4 - offset), size, size,
                              facecolor=fill, edgecolor=edge, linewidth=0.6, zorder=3))
    for row in range(5):
        for col in range(5):
            color = "#64c7b2" if selected and (row, col) in selected else BLUE
            ax.add_patch(Rectangle((left + col * size / 5, y + 4 + row * size / 5),
                                  size / 5, size / 5, facecolor=color,
                                  edgecolor=BLUE_EDGE, linewidth=0.3, zorder=4))


def cue_cube(ax, x, y, size=10, depth=2.4):
    """A feature tensor symbol; the label names its three conditioning sources."""
    ax.add_patch(Polygon([(x, y + depth), (x + depth, y),
                         (x + size + depth, y), (x + size, y + depth)],
                        facecolor="#f3eef8", edgecolor=PURPLE, linewidth=0.75, zorder=3))
    ax.add_patch(Polygon([(x + size, y + depth), (x + size + depth, y),
                         (x + size + depth, y + size), (x + size, y + size + depth)],
                        facecolor="#d6c1e8", edgecolor=PURPLE, linewidth=0.75, zorder=3))
    for row in range(3):
        for col in range(3):
            ax.add_patch(Rectangle((x + col * size / 3, y + depth + row * size / 3),
                                  size / 3, size / 3, facecolor=PURPLE_FILL,
                                  edgecolor=PURPLE, linewidth=0.45, zorder=4))


def gather_tokens(ax, x, y, w, h):
    """A symbolic collection operation, with token counts stated in nearby text."""
    size = 1.55
    for row in range(5):
        selected = row % 2 == 0
        ax.add_patch(Rectangle((x, y + row * 2), size * 1.7, size,
                              facecolor=TEAL_FILL if selected else "#eef0f3",
                              edgecolor=TEAL if selected else "#b5bdc5",
                              linewidth=0.5, zorder=3))
    for row in range(3):
        ax.add_patch(Rectangle((x + w - size * 1.7, y + 2 + row * 2), size * 1.7, size,
                              facecolor=TEAL_FILL, edgecolor=TEAL,
                              linewidth=0.5, zorder=3))
    ax.add_patch(FancyArrowPatch((x + 3.2, y + h / 2), (x + w - 3.0, y + h / 2),
                                arrowstyle="-|>", mutation_scale=7,
                                linewidth=0.7, color=PURPLE, zorder=4))


def render_shape_key(output_dir):
    """Export eight vector symbols in one sheet for manual PPT replacement."""
    fig = plt.figure(figsize=(178 / 25.4, 88 / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 178)
    ax.set_ylim(88, 0)
    ax.axis("off")
    ax.text(3, 5, "Framework v09 | Editable shape key", fontsize=11,
            weight="bold", color="#26313b", va="center")
    labels = ["Encoder stages\nRight-narrowing trapezoid", "Per-person decoder\nRight-expanding trapezoid",
              "Restored feature grids\nOverlapping maps", "Conditioning cues\nFeature-tensor cube",
              "Gather\nToken collection symbol", "Person-conditioned Router\nPurple capsule",
              "Max-union / priorities / Top-K\nSelection hexagon", "Scatter + fill\nCircular operation"]
    for index, label in enumerate(labels):
        col, row = index % 4, index // 4
        x, y = 2 + col * 44, 12 + row * 37
        if index == 0:
            module_shape(ax, x + 10, y, 24, 17, BLUE, BLUE_EDGE, "encoder")
        elif index == 1:
            module_shape(ax, x + 10, y, 24, 17, "#fce6cb", "#a46b30", "decoder")
        elif index == 2:
            feature_stack(ax, x + 12, y, 20, 17, {(0, 1), (2, 2), (4, 3)})
        elif index == 3:
            cue_cube(ax, x + 15, y + 1, 13)
        elif index == 4:
            gather_tokens(ax, x + 15, y + 3, 14, 10)
        elif index == 5:
            module_shape(ax, x + 7, y + 2, 30, 13, PURPLE_FILL, PURPLE, "router")
        elif index == 6:
            module_shape(ax, x + 11, y, 23, 17, PURPLE_FILL, PURPLE, "selection")
        else:
            module_shape(ax, x + 14, y, 17, 17, "white", "#65717d", "fill")
            ax.text(x + 22.5, y + 8.5, "Fill", fontsize=9, ha="center", va="center")
        ax.text(x + 22, y + 24, label, fontsize=8.5, ha="center", va="center",
                color="#26313b", linespacing=1.2)
    ax.text(89, 84.5, "Symbols denote module roles; grid sizes and token counts are schematic.",
            fontsize=8.5, ha="center", va="center", color="#65717d")
    paths = [Path(output_dir) / f"fig_framework_v09_shapes.{ext}" for ext in ("png", "svg")]
    fig.savefig(paths[0], dpi=400, facecolor="white")
    fig.savefig(paths[1], facecolor="white", metadata={"Date": None})
    paths[1].write_text("\n".join(line.rstrip() for line in paths[1].read_text().splitlines()) + "\n")
    plt.close(fig)
    return paths
