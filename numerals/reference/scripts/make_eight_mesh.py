"""Reconstruct the orange numeral, including both openings, from the photograph."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as PolygonPath
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import Delaunay

from make_five_riesz import farthest_interior_points, polygon_area, sample_closed_contour


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCE = ROOT / "source"
CROP = (872, 12, 1130, 342)
MAG = 3


def upright_input():
    with Image.open(SOURCE / "original.jpg") as im:
        return im.convert("RGB").crop(CROP).transpose(Image.Transpose.ROTATE_180)


def orange_mask(im):
    r, g, b = np.moveaxis(np.asarray(im).astype(int), -1, 0)
    ink = (r-g > 30) & (r-b > 55)
    ink = ndimage.binary_closing(ink, structure=np.ones((3, 3)), iterations=2)
    labels, _ = ndimage.label(ink)
    ink = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    enclosed, count = ndimage.label(ndimage.binary_fill_holes(ink) & ~ink)
    sizes = np.bincount(enclosed.ravel())
    holes = [i for i in range(1, count+1) if sizes[i] > 800]
    if len(holes) != 2:
        raise ValueError("The orange 8 must have two enclosed openings")
    return ndimage.binary_fill_holes(ink) & ~np.isin(enclosed, holes)


def make_mesh(mask):
    fig, ax = plt.subplots()
    contours = ax.contour(mask.astype(float), levels=[0.5]).allsegs[0]
    contours = sorted(contours, key=polygon_area, reverse=True)
    plt.close(fig)
    if len(contours) != 3:
        raise ValueError("Expected one outer contour and two openings")
    # Fix the origin and orientation of each ring before equal arc-length sampling.
    rings = []
    for contour, count in zip(contours, [44, 14, 14]):
        ring = contour[:-1]
        start = int(np.lexsort((ring[:, 0], ring[:, 1]))[0])
        ring = np.roll(ring, -start, axis=0)
        ring = np.vstack([ring, ring[0]])
        rings.append(np.rint(4 * sample_closed_contour(ring, count)) / 4)
    boundaries = np.vstack(rings)
    interior = farthest_interior_points(mask, boundaries, 14)
    vertices = np.vstack([boundaries, interior])
    raw = Delaunay(vertices).simplices
    centers = vertices[raw].mean(axis=1)
    keep = PolygonPath(rings[0]).contains_points(centers)
    for hole in rings[1:]:
        keep &= ~PolygonPath(hole).contains_points(centers)
    faces = raw[keep]
    edges = Counter(tuple(sorted((int(a), int(b)))) for f in faces for a, b in zip(f, np.roll(f, -1)))
    offset = 0
    prescribed = set()
    for ring in rings:
        prescribed.update(tuple(sorted((offset+i, offset+(i+1) % len(ring)))) for i in range(len(ring)))
        offset += len(ring)
    boundary_edges = {e for e, n in edges.items() if n == 1}
    if boundary_edges != prescribed or not all(n in (1,2) for n in edges.values()):
        raise ValueError(f"The face edges did not recover the three closed rings: {len(boundary_edges ^ prescribed)} edges differ")
    if len(set(faces.ravel())) - len(edges) + len(faces) != -1:
        raise ValueError("Mesh Euler characteristic disagrees with two holes")
    tri = vertices[faces]
    raster = Image.new("1", (mask.shape[1],mask.shape[0]), 0)
    draw = ImageDraw.Draw(raster)
    for t in tri:
        draw.polygon(list(map(tuple, t)), fill=1)
    filled = np.asarray(raster, dtype=bool)
    info = dict(triangles=len(tri), vertices=len(set(faces.ravel())), edges=len(edges),
                rings=[len(r) for r in rings], holes=2, interior_vertices=len(interior),
                mask_pixels=int(mask.sum()), coverage=float((filled & mask).sum()/mask.sum()),
                spill=float((filled & ~mask).sum()/filled.sum()), original_crop=list(CROP),
                working_scale=MAG, working_size=[mask.shape[1]*MAG,mask.shape[0]*MAG])
    return tri * MAG, info


def main():
    im = upright_input()
    im.save(SOURCE / "eight-dotted-upright.png")
    triangles, metrics = make_mesh(orange_mask(im))
    for name, data in (("eight-triangles.json",triangles.tolist()), ("eight-mesh.json",metrics)):
        (DATA / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
