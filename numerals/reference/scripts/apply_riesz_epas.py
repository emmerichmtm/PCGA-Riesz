from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent.parent
TRIANGLES_PATH = ROOT / "data" / "ten-triangles.json"
OUTPUT_PATH = ROOT / "data" / "ten-riesz-10-points.json"
METRICS_PATH = ROOT / "data" / "experiment-metrics.json"

K = 10
S = 2
D = 2
EPSILON = 1.0
Q = 2
ORIGIN = np.array([0.0, 0.0])


def energy(points: np.ndarray) -> float:
    total = 0.0
    for i in range(len(points)):
        delta = points[i + 1 :] - points[i]
        if len(delta):
            total += float(np.sum(1.0 / np.sum(delta * delta, axis=1)))
    return total


def farthest_first(candidates: np.ndarray, count: int, first_index: int) -> tuple[np.ndarray, np.ndarray]:
    chosen = [int(first_index)]
    nearest_sq = np.sum((candidates - candidates[first_index]) ** 2, axis=1)
    insertion = [math.inf]
    for _ in range(1, count):
        index = int(np.argmax(nearest_sq))
        insertion.append(math.sqrt(float(nearest_sq[index])))
        chosen.append(index)
        distance_sq = np.sum((candidates - candidates[index]) ** 2, axis=1)
        nearest_sq = np.minimum(nearest_sq, distance_sq)
    return np.asarray(chosen, dtype=int), np.asarray(insertion, dtype=float)


def raster_domain_samples(triangles: np.ndarray, scale: int = 2) -> np.ndarray:
    minimum = np.floor(triangles.reshape(-1, 2).min(axis=0) - 2).astype(int)
    maximum = np.ceil(triangles.reshape(-1, 2).max(axis=0) + 2).astype(int)
    size = ((maximum - minimum) * scale + 1).astype(int)
    mask = Image.new("1", (int(size[0]), int(size[1])), 0)
    draw = ImageDraw.Draw(mask)
    for triangle in triangles:
        polygon = [tuple((point - minimum) * scale) for point in triangle]
        draw.polygon(polygon, fill=1)
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    return np.column_stack([xs / scale + minimum[0], ys / scale + minimum[1]])


def clip_against(poly: list[np.ndarray], axis: int, bound: float, keep_greater: bool) -> list[np.ndarray]:
    if not poly:
        return []

    def inside(point: np.ndarray) -> bool:
        if keep_greater:
            return bool(point[axis] >= bound - 1e-10)
        return bool(point[axis] <= bound + 1e-10)

    output: list[np.ndarray] = []
    previous = poly[-1]
    previous_inside = inside(previous)
    for current in poly:
        current_inside = inside(current)
        if current_inside != previous_inside:
            denominator = current[axis] - previous[axis]
            if abs(denominator) > 1e-15:
                fraction = (bound - previous[axis]) / denominator
                output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous = current
        previous_inside = current_inside
    return output


def clip_triangle_to_cell(triangle: np.ndarray, ix: int, iy: int, h: float) -> np.ndarray:
    x0 = ORIGIN[0] + ix * h
    x1 = x0 + h
    y0 = ORIGIN[1] + iy * h
    y1 = y0 + h
    poly = [point.copy() for point in triangle]
    poly = clip_against(poly, 0, x0, True)
    poly = clip_against(poly, 0, x1, False)
    poly = clip_against(poly, 1, y0, True)
    poly = clip_against(poly, 1, y1, False)
    if not poly:
        return np.empty((0, 2), dtype=float)
    unique = []
    for point in poly:
        if not any(np.linalg.norm(point - other) <= 1e-9 for other in unique):
            unique.append(point)
    return np.asarray(unique, dtype=float)


def grid_witnesses(triangles: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    witnesses: dict[tuple[int, int], np.ndarray] = {}
    for triangle in triangles:
        xmin, ymin = triangle.min(axis=0)
        xmax, ymax = triangle.max(axis=0)
        ix0 = math.floor((xmin - ORIGIN[0]) / h) - 1
        ix1 = math.floor((xmax - ORIGIN[0]) / h) + 1
        iy0 = math.floor((ymin - ORIGIN[1]) / h) - 1
        iy1 = math.floor((ymax - ORIGIN[1]) / h) + 1
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                clipped = clip_triangle_to_cell(triangle, ix, iy, h)
                if len(clipped) == 0:
                    continue
                witness = clipped.mean(axis=0)
                # Assign boundary-only intersections to the half-open cell containing the witness.
                key = (
                    math.floor((float(witness[0]) - ORIGIN[0]) / h + 1e-12),
                    math.floor((float(witness[1]) - ORIGIN[1]) / h + 1e-12),
                )
                if key not in witnesses:
                    witnesses[key] = witness
    ordered_keys = sorted(witnesses)
    return (
        np.asarray([witnesses[key] for key in ordered_keys], dtype=float),
        np.asarray(ordered_keys, dtype=int),
    )


def nearest_unique_indices(points: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    tree = cKDTree(candidates)
    _, neighbors = tree.query(points, k=min(32, len(candidates)))
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    selected: list[int] = []
    for row in neighbors:
        for index in np.atleast_1d(row):
            index = int(index)
            if index not in selected:
                selected.append(index)
                break
    if len(selected) != len(points):
        raise RuntimeError("Could not map the initial centers to distinct representatives")
    return np.asarray(selected, dtype=int)


def greedy_energy_start(candidates: np.ndarray) -> np.ndarray:
    first = int(np.lexsort((candidates[:, 1], candidates[:, 0]))[0])
    distances = np.sum((candidates - candidates[first]) ** 2, axis=1)
    selected = [first, int(np.argmax(distances))]
    while len(selected) < K:
        others = candidates[selected]
        dx = candidates[:, 0, None] - others[None, :, 0]
        dy = candidates[:, 1, None] - others[None, :, 1]
        squared = dx * dx + dy * dy
        potential = np.sum(np.divide(1.0, squared, out=np.full_like(squared, np.inf), where=squared > 1e-18), axis=1)
        potential[selected] = np.inf
        selected.append(int(np.argmin(potential)))
    return np.asarray(selected, dtype=int)


def coordinate_descent(candidates: np.ndarray, selected: np.ndarray, max_sweeps: int = 30) -> tuple[np.ndarray, int]:
    selected = selected.copy()
    sweeps = 0
    for sweep in range(max_sweeps):
        improved = False
        for position in range(K):
            other_indices = np.delete(selected, position)
            others = candidates[other_indices]
            dx = candidates[:, 0, None] - others[None, :, 0]
            dy = candidates[:, 1, None] - others[None, :, 1]
            squared = dx * dx + dy * dy
            potential = np.sum(np.divide(1.0, squared, out=np.full_like(squared, np.inf), where=squared > 1e-18), axis=1)
            potential[other_indices] = np.inf
            replacement = int(np.argmin(potential))
            current = int(selected[position])
            if potential[replacement] < potential[current] - 1e-15:
                selected[position] = replacement
                improved = True
        sweeps = sweep + 1
        if not improved:
            break
    return selected, sweeps


def point_in_triangle(points: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    a, b, c = triangle
    v0 = c - a
    v1 = b - a
    v2 = points - a
    dot00 = float(v0 @ v0)
    dot01 = float(v0 @ v1)
    dot11 = float(v1 @ v1)
    dot02 = v2 @ v0
    dot12 = v2 @ v1
    denominator = dot00 * dot11 - dot01 * dot01
    if abs(denominator) < 1e-18:
        return np.zeros(len(points), dtype=bool)
    inv = 1.0 / denominator
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1.0 + 1e-10)


def local_cell_candidates(key: np.ndarray, h: float, triangles: np.ndarray, subdivisions: int = 16) -> np.ndarray:
    ix, iy = map(int, key)
    x0 = ORIGIN[0] + ix * h
    y0 = ORIGIN[1] + iy * h
    xs = np.linspace(x0, x0 + h, subdivisions + 1)
    ys = np.linspace(y0, y0 + h, subdivisions + 1)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    keep = np.zeros(len(grid), dtype=bool)
    extras = []
    for triangle in triangles:
        if triangle[:, 0].max() < x0 - 1e-10 or triangle[:, 0].min() > x0 + h + 1e-10:
            continue
        if triangle[:, 1].max() < y0 - 1e-10 or triangle[:, 1].min() > y0 + h + 1e-10:
            continue
        keep |= point_in_triangle(grid, triangle)
        clipped = clip_triangle_to_cell(triangle, ix, iy, h)
        if len(clipped):
            extras.extend(clipped)
            extras.append(clipped.mean(axis=0))
    candidates = grid[keep]
    if extras:
        candidates = np.vstack([candidates, np.asarray(extras)])
    if len(candidates) == 0:
        raise RuntimeError("A selected representative cell has no feasible refinement points")
    return np.unique(np.round(candidates, 12), axis=0)


def fixed_cell_refinement(points: np.ndarray, keys: np.ndarray, h: float, triangles: np.ndarray, max_sweeps: int = 10) -> tuple[np.ndarray, int]:
    points = points.copy()
    candidate_sets = [local_cell_candidates(key, h, triangles) for key in keys]
    sweeps = 0
    for sweep in range(max_sweeps):
        improved = False
        for position in range(K):
            candidates = candidate_sets[position]
            others = np.delete(points, position, axis=0)
            dx = candidates[:, 0, None] - others[None, :, 0]
            dy = candidates[:, 1, None] - others[None, :, 1]
            squared = dx * dx + dy * dy
            potential = np.sum(np.divide(1.0, squared, out=np.full_like(squared, np.inf), where=squared > 1e-18), axis=1)
            current_delta = points[position] - others
            current = float(np.sum(1.0 / np.sum(current_delta * current_delta, axis=1)))
            replacement = int(np.argmin(potential))
            if potential[replacement] < current - 1e-15:
                points[position] = candidates[replacement]
                improved = True
        sweeps = sweep + 1
        if not improved:
            break
    return points, sweeps


def main() -> None:
    triangles = np.asarray(json.loads(TRIANGLES_PATH.read_text()), dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 2):
        raise RuntimeError("Expected a flat list of 2D triangles")

    dense = raster_domain_samples(triangles, scale=2)
    start_vertex = triangles.reshape(-1, 2)[np.lexsort((triangles.reshape(-1, 2)[:, 1], triangles.reshape(-1, 2)[:, 0]))[0]]
    first_index = int(np.argmin(np.sum((dense - start_vertex) ** 2, axis=1)))
    centers20, insertion = farthest_first(dense, 2 * K, first_index)
    center_points = dense[centers20]
    r20 = float(insertion[-1])
    incumbent = center_points[:K]
    incumbent_energy = energy(incumbent)

    harmonic20 = sum(1.0 / j for j in range(1, 2 * K + 1))
    exchange_bound = 16.0 * harmonic20 / (r20 * r20)
    hybrid_bound = min(incumbent_energy, exchange_bound)
    sigma = hybrid_bound ** -0.5
    dyadic_sigma = 2.0 ** math.floor(math.log2(sigma))
    cell_side = EPSILON * dyadic_sigma / (4.0 * Q * D)

    representatives, keys = grid_witnesses(triangles, cell_side)
    if len(representatives) < K:
        raise RuntimeError("The compact-domain grid produced too few representatives")

    starts: list[np.ndarray] = []
    starts.append(nearest_unique_indices(incumbent, representatives))
    starts.append(greedy_energy_start(representatives))
    seed_indices = np.linspace(0, len(representatives) - 1, 8, dtype=int)
    for seed in seed_indices:
        indices, _ = farthest_first(representatives, K, int(seed))
        starts.append(indices)

    best_indices = None
    best_energy = math.inf
    best_sweeps = 0
    for start in starts:
        optimized, sweeps = coordinate_descent(representatives, start)
        value = energy(representatives[optimized])
        if value < best_energy - 1e-15:
            best_energy = value
            best_indices = optimized
            best_sweeps = sweeps
    if best_indices is None:
        raise RuntimeError("Reduced-space optimization failed")

    reduced_points = representatives[best_indices]
    selected_keys = keys[best_indices]
    refined_points, refinement_sweeps = fixed_cell_refinement(
        reduced_points,
        selected_keys,
        cell_side,
        triangles,
    )
    refined_energy = energy(refined_points)

    # Stable output order only; it does not affect energy.
    order = np.lexsort((refined_points[:, 1], refined_points[:, 0]))
    refined_points = refined_points[order]
    output = [[round(float(x), 6), round(float(y), 6)] for x, y in refined_points]
    OUTPUT_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    exact_limit = 27  # Paper's M limit for k=10 at a 10^7-subset budget.
    diagnostics = {
        "points_file": "data/ten-riesz-10-points.json",
        "k": K,
        "s": S,
        "epsilon": EPSILON,
        "domain_triangles": len(triangles),
        "dense_certificate_samples": len(dense),
        "r20": r20,
        "incumbent_energy": incumbent_energy,
        "exchange_bound": exchange_bound,
        "hybrid_bound": hybrid_bound,
        "sigma": sigma,
        "dyadic_sigma": dyadic_sigma,
        "cell_side": cell_side,
        "representatives": len(representatives),
        "paper_exact_enumeration_budget_limit_M": exact_limit,
        "exact_reduced_enumeration_feasible": len(representatives) <= exact_limit,
        "starts": len(starts),
        "reduced_sweeps": best_sweeps,
        "reduced_energy": best_energy,
        "refinement_sweeps": refinement_sweeps,
        "refined_energy": refined_energy,
        "relative_improvement_from_incumbent": (incumbent_energy - refined_energy) / incumbent_energy,
        "points": output,
    }
    METRICS_PATH.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics_file": str(METRICS_PATH), **diagnostics}, indent=2))


if __name__ == "__main__":
    main()
