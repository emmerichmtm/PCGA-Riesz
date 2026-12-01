"""One print-scale PDF of the three refined meshes, ordered 5, 8, 10."""

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image
from scipy.ndimage import gaussian_filter1d

import make_five_riesz as five
import make_riesz_picture as ten
from render_eight import photographic_base


ROOT = Path(__file__).resolve().parents[1]
HEIGHT_MM = 89.0
# The existing green figure is 1,020 pixels high, printed at 89 mm on page 5.
MARK_RADIUS_MM = 43 * HEIGHT_MM / 1020
STROKE_PT = (3 * HEIGHT_MM / 1020) * 72 / 25.4


def geometry(name, k, face_count):
    def read(suffix):
        return json.loads((ROOT / "data" / f"{name}-{suffix}.json").read_text())
    triangles, sites = read("triangles"), read("epas-points")
    if len(triangles) != face_count or len(sites) != k or len(set(map(tuple, sites))) != k:
        raise ValueError(f"Unexpected triangle or refined-site count on {name}")
    return triangles, sites


def five_panel():
    triangles, sites = geometry("five", 5, 97)
    with Image.open(five.CLEAN_BASE) as image:
        base = np.asarray(image.convert("RGB"))
    with Image.open(five.DOTTED_BASE) as image:
        source_box = five.bounding_box(five.segment_blue(np.asarray(image.convert("RGB"))))
    target_box = five.bounding_box(five.segment_blue(base))
    def register(point):
        return five.map_point(point, source_box, target_box)
    return (base, [[register(p) for p in tri] for tri in triangles], [register(p) for p in sites],
            (12, 48, 72, 160), (16, 49, 78, 215))


def eight_panel():
    triangles, sites = geometry("eight", 8, 102)
    base = np.asarray(photographic_base().convert("RGB"))
    # The eight needs extra linen above its top disk. Use the plain bottom
    # border of the registered photo. Its top eight rows show a neighboring
    # blue numeral; all orange ink and measured vertices lie below that strip.
    margin, trim = 39, 8
    top = base[-(margin + trim):].astype(float)
    seam = base[trim:trim + 10].mean(axis=0) - top[-10:].mean(axis=0)
    top = np.clip(top + gaussian_filter1d(seam, sigma=30, axis=0), 0, 255).round().astype("uint8")
    bottom = base[-margin:][::-1]
    base = np.concatenate((top, base[trim:], bottom), axis=0)
    offset = np.array([0, margin])
    return (base, np.asarray(triangles) + offset, np.asarray(sites) + offset,
            (87, 47, 29, 170), (90, 42, 21, 240))


def ten_panel():
    triangles, sites = geometry("ten", 10, 117)
    with Image.open(ten.CLEAN_BASE) as image:
        base = np.asarray(image.convert("RGB"))
    components = [ten.component_for_x(sum(x for x, y in tri) / 3) for tri in triangles]
    source_boxes = {
        digit: ten.bounds([ten.source_to_upright(*p) for tri, code in zip(triangles, components)
                           if code == digit for p in tri])
        for digit in ten.TARGET_BOXES
    }
    def register(p, digit):
        return ten.align_to_clean_base(ten.source_to_upright(*p), digit, source_boxes)
    registered = [[register(p, digit) for p in tri] for tri, digit in zip(triangles, components)]
    points = [register(p, ten.component_for_x(p[0])) for p in sites]
    return base, registered, points, (50, 62, 22, 155), (70, 76, 20, 212)


def main():
    panels = [five_panel(), eight_panel(), ten_panel()]
    widths = [HEIGHT_MM * image.shape[1] / image.shape[0] for image, *_ in panels]
    total = sum(widths)
    fig = Figure(figsize=(total / 25.4, HEIGHT_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, total), ylim=(HEIGHT_MM, 0), aspect="equal")
    ax.set_axis_off()
    left = 0.0
    for width, (image, triangles, sites, ink, fill) in zip(widths, panels):
        scale = HEIGHT_MM / image.shape[0]
        ax.imshow(image, extent=(left, left + width, HEIGHT_MM, 0), origin="upper",
                  interpolation="none", zorder=0)
        # Archived artwork coordinates name pixel centers; the image extent
        # runs between the outer pixel edges.
        offset = np.array([left, 0]) + 0.5 * scale
        edges = {tuple(sorted((tuple(a), tuple(b)))) for tri in triangles
                 for a, b in zip(tri, list(tri[1:]) + [tri[0]])}
        segments = np.asarray(sorted(edges)) * scale + offset
        ax.add_collection(LineCollection(segments, colors=[np.array(ink) / 255],
                                         linewidths=STROKE_PT, capstyle="round", zorder=1))
        for x, y in np.asarray(sites) * scale + offset:
            if not (left + MARK_RADIUS_MM <= x <= left + width - MARK_RADIUS_MM and
                    MARK_RADIUS_MM <= y <= HEIGHT_MM - MARK_RADIUS_MM):
                raise ValueError("A complete point disk must fit inside its panel")
            ax.add_patch(Circle((x, y), MARK_RADIUS_MM, facecolor=np.array(fill) / 255,
                                edgecolor="none", zorder=2))
        left += width
    ax.set_xlim(0, total)
    ax.set_ylim(HEIGHT_MM, 0)
    output = ROOT / "figures" / "triangulated-5-8-10.pdf"
    with mpl.rc_context({"pdf.compression": 9, "image.composite_image": False}):
        fig.savefig(output, format="pdf", metadata={"Title": "Refined Riesz sites on 5, 8 and 10",
                    "CreationDate": None, "ModDate": None})
    print(f"{output.name}: {total:.2f} by {HEIGHT_MM:.2f} mm, disk diameter {2*MARK_RADIUS_MM:.4f} mm")


if __name__ == "__main__":
    main()
