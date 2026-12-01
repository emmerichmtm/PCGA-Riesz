"""Render the ten measured triangle unions and their final sites on one PDF plate."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import rgb_to_hsv
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.path import Path as VectorPath
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
sys.path.insert(0, str(REFERENCE / "scripts"))
from render_comparison import eight_panel, five_panel, ten_panel
from make_five_riesz import segment_blue
from make_eight_mesh import orange_mask


WIDTH, HEIGHT = 260.0, 124.0  # native PDF dimensions in millimetres
DIAMETER = 5.0
RIM = 0.14
FIELD = "#faf7ef"
MISSING_INKS = {
    1: (87, 24, 59), 2: (22, 43, 78), 3: (24, 65, 47), 4: (15, 50, 58),
    6: (32, 19, 50), 7: (100, 58, 43), 9: (109, 65, 14),
}


def check_saved_sites(data_dir, points_file, certificate_file, k, face_count):
    points = np.asarray(json.loads((data_dir / points_file).read_text()), dtype=float)
    cert = json.loads((data_dir / certificate_file).read_text())
    exact = np.asarray([[float(Fraction(c)) for c in p] for p in cert["refined_points_exact"]])
    if points.shape != (k, 2) or len(np.unique(points, axis=0)) != k:
        raise ValueError(f"Unexpected number of distinct sites on {k}")
    if cert["triangles"] != face_count:
        raise ValueError(f"Certificate and mesh face counts differ on {k}")
    if not np.array_equal(points, exact):
        raise ValueError(f"Published sites differ from the rational certificate for {k}")
    return points


def panel(k):
    reused = {5: ("five", five_panel), 8: ("eight", eight_panel), 10: ("ten", ten_panel)}
    if k in reused:
        name, render = reused[k]
        art, triangles, sites, edge, disk = render()
        check_saved_sites(REFERENCE / "data", f"{name}-epas-points.json",
                          f"{name}-epas-certificate.json", k, len(triangles))
        # Recover the full cleaned printed silhouette for the three archival
        # panels. Their sparse geometry deliberately leaves out some edge ink.
        if k == 5:
            mask = segment_blue(art)
        elif k == 8:
            mask = orange_mask(art)
        else:
            hsv = rgb_to_hsv(art.astype(float) / 255)
            yellow = (hsv[..., 0] > 0.105) & (hsv[..., 0] < 0.19) & (hsv[..., 1] > 0.24)
            labels, _ = ndimage.label(ndimage.binary_closing(yellow, iterations=2))
            largest_two = np.argsort(np.bincount(labels.ravel())[1:])[-2:] + 1
            mask = np.isin(labels, largest_two)
        art = np.dstack((art, np.uint8(mask)*255))
    else:
        data = ROOT / "data"
        triangles = json.loads((data / f"digit-{k}-triangles.json").read_text())
        if k == 6:
            mesh = json.loads((data / "mesh-info.json").read_text())["6"]
            if mesh["holes"] != 1 or mesh["components"] != 1:
                raise ValueError("The gallery six needs its completed, one-hole domain")
        sites = check_saved_sites(data, f"digit-{k}-points.json", f"digit-{k}-certificate.json",
                                  k, len(triangles))
        with Image.open(ROOT / "art" / f"digit-{k}-base.png") as im:
            art = np.asarray(im.convert("RGB"))
        ink = MISSING_INKS[k]
        edge, disk = (*ink, 155), (*ink, 236)
    return art, np.asarray(triangles, dtype=float), np.asarray(sites), edge, disk


def plot_panel(ax, item, x, y, cell_width, cell_height, scale):
    image, triangles, sites, ink, fill = item
    vertices = triangles.reshape(-1, 2)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    offset = np.array([x + cell_width / 2, y + cell_height / 2]) - scale * center
    # Image coordinates denote pixel centers. The seven new images follow the
    # measured mesh; the three legacy images retain their registered ink masks.
    left, top = offset - 0.5 * scale
    h, w = image.shape[:2]
    tex = ax.imshow(image, extent=[left, left + w*scale, top + h*scale, top],
                    origin="upper", interpolation="none", zorder=0)
    if image.shape[2] == 3:
        faces = triangles * scale + offset
        cross = ((faces[:, 1, 0] - faces[:, 0, 0]) * (faces[:, 2, 1] - faces[:, 0, 1])
                 - (faces[:, 1, 1] - faces[:, 0, 1]) * (faces[:, 2, 0] - faces[:, 0, 0]))
        faces[cross < 0] = faces[cross < 0, ::-1]
        tex.set_clip_path(VectorPath.make_compound_path_from_polys(faces), ax.transData)
    edges = {tuple(sorted((tuple(a), tuple(b)))) for tri in triangles
             for a, b in zip(tri, np.roll(tri, -1, axis=0))}
    segments = np.asarray(sorted(edges)) * scale + offset
    ax.add_collection(LineCollection(segments, colors=[np.asarray(ink)/255], linewidths=0.40,
                                     capstyle="round", zorder=1))
    # Stroke is centered on the circle path. Its full outer diameter is exactly
    # DIAMETER for every site, including sites on a stroke boundary.
    for px, py in sites * scale + offset:
        if min(px - x, x + cell_width - px, py - y, y + cell_height - py) < DIAMETER / 2:
            raise ValueError("A site disk would extend beyond its tile")
        ax.add_patch(Circle((px, py), (DIAMETER - RIM)/2, facecolor=np.asarray(fill)/255,
                            edgecolor=FIELD, linewidth=RIM*72/25.4, zorder=2))


def main():
    items = [panel(k) for k in range(1, 11)]
    # Match actual numeral heights. The wide 10 receives a proportionately
    # wider tile, and the shared absolute disk size stays independent of scale.
    extents = np.array([np.ptp(t.reshape(-1, 2), axis=0) for _, t, *_ in items])
    ratios = extents[:, 0] / extents[:, 1]
    side_air = DIAMETER/2 + 1.8
    row_height = HEIGHT / 2
    glyph_height = min(49.0, (WIDTH - 10*side_air) / max(sum(ratios[:5]), sum(ratios[5:])))
    figure = Figure(figsize=(WIDTH/25.4, HEIGHT/25.4), facecolor=FIELD)
    ax = figure.add_axes([0, 0, 1, 1], frameon=False)
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()
    for row in range(2):
        start = row*5
        widths = glyph_height*ratios[start:start+5] + 2*side_air
        widths += (WIDTH - widths.sum()) / 5
        left = 0.0
        for col, width in enumerate(widths):
            i = start + col
            plot_panel(ax, items[i], left, row*row_height, width, row_height, glyph_height/extents[i, 1])
            left += width
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)
    dest = ROOT / "figures" / "gallery-1-to-10.pdf"
    dest.parent.mkdir(exist_ok=True)
    with mpl.rc_context({"pdf.compression": 9, "image.composite_image": False}):
        figure.savefig(dest, format="pdf", facecolor=FIELD,
                       metadata={"Title": "Triangulated numerals 1 to 10 with 55 Riesz sites",
                                 "Subject": "The purple 6 uses a photograph-guided completion of the clipped stroke.",
                                 "CreationDate": None, "ModDate": None})
    print(f"{dest.name}: {WIDTH:g} x {HEIGHT:g} mm; 55 disks of {DIAMETER:g} mm")


if __name__ == "__main__":
    main()
