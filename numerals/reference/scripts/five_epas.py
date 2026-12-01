"""Certified compact-domain Riesz search for the five, in upright crop pixels.

All predicates that affect a certificate, an optimum, or a refinement move use
integers or fractions. Floating point is used for a feasible starting guess,
for drawing, and for the human-readable copies of exact results.
"""

import json
import math
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
from PIL import Image

from make_five_riesz import DOTTED_BASE, coordinate_descent, farthest_first, render, segment_blue


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
K = 5
EPSILON = F(1)


def squared(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def energy(points):
    return sum(1 / squared(a, b) for a, b in combinations(points, 2))


def clip(poly, a, b, c):
    """Clip an ordered convex polygon (possibly a segment/point) to ax+by<=c."""
    if not poly:
        return ()
    signs = [a * x + b * y - c for x, y in poly]
    if max(signs) <= 0:
        return poly
    if min(signs) > 0:
        return ()
    out = []
    for i, p in enumerate(poly):
        q = poly[i - 1]
        prev, curr = signs[i - 1], signs[i]
        if (prev < 0 < curr) or (curr < 0 < prev):
            t = prev / (prev - curr)
            out.append((q[0] + t * (p[0] - q[0]), q[1] + t * (p[1] - q[1])))
        if curr <= 0:
            out.append(p)
    return tuple(dict.fromkeys(out))


def mean_point(poly):
    return tuple(sum(p[i] for p in poly) / len(poly) for i in range(2))


def inside(p, tri):
    sides = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
             for a, b in zip(tri, tri[1:] + tri[:1])]
    return min(sides) >= 0 or max(sides) <= 0


def farthest_on_mesh(triangles, centers):
    """Maximize distance to the nearest center over the entire triangle union."""
    best = None
    for center in centers:
        cx, cy = center
        planes = [(2 * (x - cx), 2 * (y - cy), x*x + y*y - cx*cx - cy*cy)
                  for x, y in centers if (x, y) != center]
        for tri in triangles:
            region = tri
            for a, b, c in planes:
                region = clip(region, a, b, c)
                if not region:
                    break
            for vertex in region:
                # On this convex piece the nearest site is center. A maximum
                # of squared distance is attained at a vertex, including ties.
                option = squared(vertex, center), vertex
                if best is None or option > best:
                    best = option
    return best


def covering_centers(triangles, count=K):
    centers = [min(p for tri in triangles for p in tri)]
    while len(centers) < 2 * count:
        _, p = farthest_on_mesh(triangles, centers)
        centers.append(p)
    r2 = min(squared(a, b) for a, b in combinations(centers, 2))
    cover2, farthest = farthest_on_mesh(triangles, centers)
    assert 0 < cover2 <= r2
    assert all(any(inside(p, t) for t in triangles) for p in centers)
    return centers, r2, cover2, farthest


def cell_key(p, width):
    return (p[0] // width, p[1] // width)


def bounds(poly, axis):
    items = [p[axis] for p in poly]
    return min(items), max(items)


def cell_representatives(triangles, width):
    """Use the first triangle meeting each half-open cell and its vertex mean."""
    witnesses = {}
    for tri in triangles:
        xmin, xmax = bounds(tri, 0)
        for i in range(xmin // width, xmax // width + 1):
            strip = clip(clip(tri, -1, 0, -i*width), 1, 0, (i+1)*width)
            if not strip:
                continue
            ymin, ymax = bounds(strip, 1)
            for j in range(ymin // width, ymax // width + 1):
                key = (i, j)
                if key in witnesses:
                    continue
                poly = clip(clip(strip, 0, -1, -j*width), 0, 1, (j+1)*width)
                if poly:
                    p = mean_point(poly)
                    if cell_key(p, width) == key:
                        witnesses[key] = p
    return [witnesses[key] for key in sorted(witnesses)]


def initial_choice(points, count=K):
    arr = np.asarray(points, dtype=float)
    good = None
    best = math.inf
    for start in np.linspace(0, len(arr) - 1, 7, dtype=int):
        ids = farthest_first(arr, count, int(start))
        ids, _ = coordinate_descent(arr, ids)
        value = float(energy([points[i] for i in ids]))
        if value < best:
            best, good = value, tuple(sorted(map(int, ids)))
    return good


def exact_subset(points, initial):
    """Exhaustively partition all unordered k-subsets, pruning by integer bounds."""
    scale, weight = 1000, 10**18
    boxes = [(math.floor(x * scale), math.ceil(x * scale),
              math.floor(y * scale), math.ceil(y * scale)) for x, y in points]
    nodes = []

    def tree(indices):
        xt = min(boxes[i][0] for i in indices), max(boxes[i][1] for i in indices)
        yt = min(boxes[i][2] for i in indices), max(boxes[i][3] for i in indices)
        dx, dy = xt[1] - xt[0], yt[1] - yt[0]
        if len(indices) == 1:
            left = right = -1
            site = indices[0]
        else:
            axis = 0 if dx >= dy else 2
            indices.sort(key=lambda i: (boxes[i][axis] + boxes[i][axis+1], i))
            mid = len(indices) // 2
            left, right = tree(indices[:mid]), tree(indices[mid:])
            site = -1
        nodes.append((*xt, *yt, dx*dx + dy*dy, len(indices), left, right, site))
        return len(nodes) - 1

    root = tree(list(range(len(points))))
    best_ids = initial
    best_energy = energy([points[i] for i in initial])
    ceiling = math.ceil(best_energy * weight / scale**2)
    visited = pruned = leaves = discarded_subsets = 0

    @lru_cache(maxsize=300000)
    def pair_bound(i, j):
        a, b = nodes[i], nodes[j]
        dx = max(a[1] - b[0], b[1] - a[0])
        dy = max(a[3] - b[2], b[3] - a[2])
        far2 = dx * dx + dy * dy
        # An outward box never underestimates the maximum squared distance;
        # flooring each inverse-distance term is another lower bound.
        return weight // far2 if far2 else weight

    def search(state):
        nonlocal best_ids, best_energy, ceiling, visited, pruned, leaves, discarded_subsets
        visited += 1
        if sum(pair_bound(a, b) for a, b in combinations(state, 2)) > ceiling:
            pruned += 1
            # Disjoint subtrees, with a prescribed number of sites from each.
            discarded_subsets += math.prod(
                math.comb(nodes[n][5], len(tuple(group))) for n, group in groupby(state)
            )
            return
        split = max(state, key=lambda n: nodes[n][4] if nodes[n][5] > 1 else -1)
        if nodes[split][5] == 1:
            leaves += 1
            ids = tuple(sorted(nodes[n][8] for n in state))
            val = energy([points[i] for i in ids])
            if (val, ids) < (best_energy, best_ids):
                best_energy, best_ids = val, ids
                ceiling = math.ceil(val * weight / scale**2)
            return
        start = state.index(split)
        m = state.count(split)
        left, right = nodes[split][6:8]
        for kleft in range(max(0, m - nodes[right][5]), min(m, nodes[left][5]) + 1):
            search(state[:start] + (left,)*kleft + (right,)*(m-kleft) + state[start+m:])

    search((root,) * K)
    assert discarded_subsets + leaves == math.comb(len(points), K)
    return best_ids, best_energy, dict(visited=visited, pruned=pruned, exact_leaves=leaves,
                                       subsets_certifiably_pruned=discarded_subsets)


def refinement_pool(triangles, width, witness):
    """Finite candidate list within one original half-open cell (Section 6.1)."""
    i, j = cell_key(witness, width)
    x0, y0 = i * width, j * width
    candidates = {witness}
    pieces = []
    for tri in triangles:
        poly = clip(clip(tri, -1, 0, -x0), 1, 0, x0 + width)
        poly = clip(clip(poly, 0, -1, -y0), 0, 1, y0 + width)
        if poly:
            pieces.append(tri)
            candidates.update(p for p in (*poly, mean_point(poly)) if cell_key(p, width) == (i, j))
    for u in range(17):
        for v in range(17):
            p = (x0 + width*F(u, 16), y0 + width*F(v, 16))
            if cell_key(p, width) == (i, j) and any(inside(p, t) for t in pieces):
                candidates.add(p)
    return sorted(candidates)


def refine(triangles, width, selected):
    points = list(selected)
    keys = [cell_key(p, width) for p in points]
    assert len(set(keys)) == len(selected)
    pools = [refinement_pool(triangles, width, p) for p in points]
    history = []
    while True:
        moves = 0
        previous = energy(points)
        for i, pool in enumerate(pools):
            others = points[:i] + points[i+1:]
            current = points[i]
            def potential(p):
                return sum(1 / squared(p, q) for q in others)
            val, p = min((potential(p), p) for p in pool)
            if val < potential(current):
                points[i] = p
                moves += 1
        value = energy(points)
        assert value < previous if moves else value == previous
        assert [cell_key(p, width) for p in points] == keys
        history.append(dict(moves=moves, energy=float(value), exact=str(value)))
        if not moves:
            break
    return points, history, list(map(len, pools))


def json_file(name, value):
    (DATA / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def exact_xy(points):
    return [[str(x), str(y)] for x, y in points]


def main():
    raw = json.loads((DATA / "five-triangles.json").read_text(), parse_float=F, parse_int=F)
    triangles = [tuple(tuple(p) for p in tri) for tri in raw]
    centers, r2, cover2, farthest = covering_centers(triangles)
    incumbent = energy(centers[:K])
    harmonic = sum(F(1, j) for j in range(1, 2*K+1))
    bound = min(incumbent, 16 * harmonic / r2)
    scale = F(1)
    while 4 * bound * scale**2 <= 1:
        scale *= 2
    while bound * scale**2 > 1:
        scale /= 2
    width = EPSILON * scale / 16  # 4*q*d, q=d=2
    print(f"Certified cover, grid side {width}", flush=True)
    witnesses = cell_representatives(triangles, width)
    initial = initial_choice(witnesses)
    print(f"{len(witnesses)} representatives; exact subset search", flush=True)
    ids, value, search = exact_subset(witnesses, initial)
    selected = [witnesses[i] for i in ids]
    points, history, sizes = refine(triangles, width, selected)
    final = energy(points)
    assert all(any(inside(p, tri) for tri in triangles) for p in points)
    lower = value / (1 + EPSILON)
    assert lower <= final <= value
    audit = dict(k=K, triangles=len(triangles), epsilon=float(EPSILON), s=2,
                 continuous_cover_centers=exact_xy(centers), separation_squared=str(r2),
                 covering_radius_squared=str(cover2), farthest_covered_point=exact_xy([farthest])[0],
                 initial_energy=float(incumbent), dyadic_separation=float(scale), cell_side_px=float(width),
                 representatives=len(witnesses), possible_subsets=math.comb(len(witnesses), K),
                 search=search, exact_reduced_points=exact_xy(selected), reduced_energy=float(value),
                 exact_reduced_energy=str(value), selected_cells=[list(cell_key(p,width)) for p in selected],
                 refinement_pool_sizes=sizes, sweeps=history, refined_points_exact=exact_xy(points),
                 refined_energy=float(final), exact_refined_energy=str(final),
                 certified_lower=float(lower), certified_lower_exact=str(lower),
                 upper_to_lower_ratio=float(final/lower))
    json_file("five-epas-certificate.json", audit)
    json_file("five-epas-points.json", [[float(x), float(y)] for x, y in points])
    source_mask = segment_blue(np.asarray(Image.open(DOTTED_BASE).convert("RGB")))
    render(np.asarray(triangles, dtype=float), np.asarray(points, dtype=float), source_mask,
           FIGURES / "five-epas-points.png", FIGURES / "five-epas-triangulation.png")
    print("Certified energy interval", float(lower), float(final), search, flush=True)


if __name__ == "__main__":
    main()
