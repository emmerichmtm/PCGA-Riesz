from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import Delaunay


ROOT = Path(__file__).resolve().parent.parent
DOTTED_BASE = ROOT / "source" / "five-dotted-upright.png"
CLEAN_BASE = ROOT / "source" / "five-clean-base.png"
TRIANGLES_PATH = ROOT / "data" / "five-triangles.json"
POINTS_PATH = ROOT / "data" / "five-riesz-points.json"
METRICS_PATH = ROOT / "data" / "five-metrics.json"
POINTS_FIGURE = ROOT / "figures" / "five-riesz-points.png"
FINAL_FIGURE = ROOT / "figures" / "five-riesz-triangulation.png"

K = 5
S = 2


def segment_blue(image: np.ndarray) -> np.ndarray:
    red = image[:, :, 0].astype(int)
    green = image[:, :, 1].astype(int)
    blue = image[:, :, 2].astype(int)
    mask = (blue > red + 25) & (green > red + 15) & (blue > 75) & (green > 55)
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=2)
    labels, count = ndimage.label(mask)
    if count == 0:
        raise RuntimeError("No blue numeral component was found")
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    component = labels == (int(np.argmax(sizes)) + 1)
    component = ndimage.binary_closing(component, structure=np.ones((3, 3)), iterations=1)
    return ndimage.binary_fill_holes(component)


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def extract_outer_contour(mask: np.ndarray) -> np.ndarray:
    figure = plt.figure(figsize=(5, 6))
    contour_set = plt.contour(mask.astype(float), levels=[0.5])
    contours = [segment for segment in contour_set.allsegs[0] if len(segment) >= 4]
    plt.close(figure)
    if not contours:
        raise RuntimeError("Could not extract the numeral boundary")
    return max(contours, key=lambda segment: abs(polygon_area(segment)))


def sample_closed_contour(contour: np.ndarray, count: int) -> np.ndarray:
    if not np.allclose(contour[0], contour[-1]):
        contour = np.vstack([contour, contour[0]])
    lengths = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    targets = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    samples = []
    for target in targets:
        index = int(np.searchsorted(cumulative, target, side="right") - 1)
        index = min(index, len(lengths) - 1)
        fraction = 0.0 if lengths[index] == 0 else (target - cumulative[index]) / lengths[index]
        samples.append(contour[index] + fraction * (contour[index + 1] - contour[index]))
    return np.asarray(samples, dtype=float)


def farthest_interior_points(mask: np.ndarray, anchors: np.ndarray, count: int) -> np.ndarray:
    distance = ndimage.distance_transform_edt(mask)
    ys, xs = np.nonzero(distance >= 9.0)
    candidates = np.column_stack([xs, ys]).astype(float)[::12]
    selected = anchors.copy()
    output = []
    for _ in range(count):
        squared = np.sum((candidates[:, None, :] - selected[None, :, :]) ** 2, axis=2)
        pick = int(np.argmax(squared.min(axis=1)))
        point = candidates[pick]
        output.append(point)
        selected = np.vstack([selected, point])
        candidates = np.delete(candidates, pick, axis=0)
    return np.asarray(output, dtype=float)


def triangle_samples(triangle: np.ndarray, steps: int = 8) -> np.ndarray:
    a, b, c = triangle
    samples = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            u = i / steps
            v = j / steps
            samples.append((1.0 - u - v) * a + u * b + v * c)
    return np.asarray(samples)


def build_triangulation(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    contour = extract_outer_contour(mask)
    boundary = sample_closed_contour(contour, 56)
    interior = farthest_interior_points(mask, boundary, 26)
    vertices = np.vstack([boundary, interior])
    raw = Delaunay(vertices).simplices
    validation = ndimage.binary_dilation(mask, iterations=1)
    height, width = mask.shape
    accepted = []
    for simplex in raw:
        triangle = vertices[simplex]
        samples = triangle_samples(triangle)
        sx = np.clip(np.rint(samples[:, 0]).astype(int), 0, width - 1)
        sy = np.clip(np.rint(samples[:, 1]).astype(int), 0, height - 1)
        centroid = triangle.mean(axis=0)
        cx = int(np.clip(round(float(centroid[0])), 0, width - 1))
        cy = int(np.clip(round(float(centroid[1])), 0, height - 1))
        if validation[sy, sx].mean() >= 0.97 and mask[cy, cx]:
            accepted.append(triangle)
    triangles = np.asarray(accepted, dtype=float)
    if len(triangles) < 60 or len(triangles) > 120:
        raise RuntimeError(f"Unexpected triangle count: {len(triangles)}")
    return contour, triangles


def triangulation_quality(triangles: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    height, width = mask.shape
    raster = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(raster)
    for triangle in triangles:
        draw.polygon([tuple(point) for point in triangle], fill=1)
    mesh = np.asarray(raster, dtype=bool)
    coverage = float((mesh & mask).sum() / mask.sum())
    spill = float((mesh & ~mask).sum() / max(int(mesh.sum()), 1))
    return coverage, spill


def energy(points: np.ndarray) -> float:
    total = 0.0
    for index in range(len(points)):
        delta = points[index + 1 :] - points[index]
        if len(delta):
            total += float(np.sum(1.0 / np.sum(delta * delta, axis=1)))
    return total


def farthest_first(candidates: np.ndarray, count: int, first_index: int) -> np.ndarray:
    chosen = [int(first_index)]
    nearest_sq = np.sum((candidates - candidates[first_index]) ** 2, axis=1)
    for _ in range(1, count):
        index = int(np.argmax(nearest_sq))
        chosen.append(index)
        squared = np.sum((candidates - candidates[index]) ** 2, axis=1)
        nearest_sq = np.minimum(nearest_sq, squared)
    return np.asarray(chosen, dtype=int)


def greedy_energy_start(candidates: np.ndarray) -> np.ndarray:
    first = int(np.lexsort((candidates[:, 1], candidates[:, 0]))[0])
    distances = np.sum((candidates - candidates[first]) ** 2, axis=1)
    selected = [first, int(np.argmax(distances))]
    while len(selected) < K:
        others = candidates[selected]
        delta = candidates[:, None, :] - others[None, :, :]
        squared = np.sum(delta * delta, axis=2)
        potential = np.sum(
            np.divide(1.0, squared, out=np.full_like(squared, np.inf), where=squared > 1e-18),
            axis=1,
        )
        potential[selected] = np.inf
        selected.append(int(np.argmin(potential)))
    return np.asarray(selected, dtype=int)


def coordinate_descent(candidates: np.ndarray, selected: np.ndarray, max_sweeps: int = 30) -> tuple[np.ndarray, int]:
    selected = selected.copy()
    sweeps = 0
    for sweep in range(max_sweeps):
        improved = False
        for position in range(len(selected)):
            others_index = np.delete(selected, position)
            others = candidates[others_index]
            delta = candidates[:, None, :] - others[None, :, :]
            squared = np.sum(delta * delta, axis=2)
            potential = np.sum(
                np.divide(1.0, squared, out=np.full_like(squared, np.inf), where=squared > 1e-18),
                axis=1,
            )
            potential[others_index] = np.inf
            replacement = int(np.argmin(potential))
            current = int(selected[position])
            if potential[replacement] < potential[current] - 1e-15:
                selected[position] = replacement
                improved = True
        sweeps = sweep + 1
        if not improved:
            break
    return selected, sweeps


def optimize_points(mask: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
    height, width = mask.shape
    step = 3
    ys, xs = np.mgrid[0:height:step, 0:width:step]
    grid = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    feasible = mask[ys.ravel(), xs.ravel()]
    candidates = grid[feasible]

    starts = [greedy_energy_start(candidates)]
    for seed in np.linspace(0, len(candidates) - 1, 11, dtype=int):
        starts.append(farthest_first(candidates, K, int(seed)))

    best_indices = None
    best_energy = math.inf
    best_sweeps = 0
    for start in starts:
        optimized, sweeps = coordinate_descent(candidates, start)
        value = energy(candidates[optimized])
        if value < best_energy - 1e-15:
            best_indices = optimized
            best_energy = value
            best_sweeps = sweeps
    if best_indices is None:
        raise RuntimeError("Riesz optimization failed")

    points = candidates[best_indices].copy()
    refinement_sweeps = 0
    for sweep in range(12):
        improved = False
        for position in range(K):
            x, y = points[position]
            x0, x1 = max(0, int(x) - 5), min(width - 1, int(x) + 5)
            y0, y1 = max(0, int(y) - 5), min(height - 1, int(y) + 5)
            yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
            local = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
            local = local[mask[yy.ravel(), xx.ravel()]]
            others = np.delete(points, position, axis=0)
            delta = local[:, None, :] - others[None, :, :]
            squared = np.sum(delta * delta, axis=2)
            potential = np.sum(1.0 / squared, axis=1)
            current_delta = points[position] - others
            current = float(np.sum(1.0 / np.sum(current_delta * current_delta, axis=1)))
            replacement = int(np.argmin(potential))
            if potential[replacement] < current - 1e-15:
                points[position] = local[replacement]
                improved = True
        refinement_sweeps = sweep + 1
        if not improved:
            break

    order = np.lexsort((points[:, 1], points[:, 0]))
    points = points[order]
    diagnostics = {
        "candidate_grid_step": step,
        "candidates": len(candidates),
        "starts": len(starts),
        "coordinate_descent_sweeps": best_sweeps,
        "refinement_sweeps": refinement_sweeps,
        "riesz_s": S,
        "energy": energy(points),
    }
    return points, diagnostics


def bounding_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def map_point(
    point: np.ndarray | tuple[float, float],
    source_box: tuple[float, float, float, float],
    target_box: tuple[float, float, float, float],
) -> tuple[float, float]:
    sx0, sy0, sx1, sy1 = source_box
    tx0, ty0, tx1, ty1 = target_box
    x, y = map(float, point)
    return (
        tx0 + (x - sx0) * (tx1 - tx0) / (sx1 - sx0),
        ty0 + (y - sy0) * (ty1 - ty0) / (sy1 - sy0),
    )


def render(
    triangles: np.ndarray, points: np.ndarray, source_mask: np.ndarray,
    points_figure: Path = POINTS_FIGURE, mesh_figure: Path = FINAL_FIGURE,
) -> int:
    clean = Image.open(CLEAN_BASE).convert("RGBA")
    clean_array = np.asarray(clean.convert("RGB"))
    target_mask = segment_blue(clean_array)
    source_box = bounding_box(source_mask)
    target_box = bounding_box(target_mask)

    mapped_triangles = [
        [map_point(vertex, source_box, target_box) for vertex in triangle]
        for triangle in triangles
    ]
    mapped_points = [map_point(point, source_box, target_box) for point in points]

    point_layer = Image.new("RGBA", clean.size, (0, 0, 0, 0))
    point_draw = ImageDraw.Draw(point_layer)
    radius = 43
    for x, y in mapped_points:
        point_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(16, 49, 78, 215))
    points_picture = Image.alpha_composite(clean, point_layer)
    points_picture.convert("RGB").save(points_figure)

    edges: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    for triangle in mapped_triangles:
        for index in range(3):
            a = tuple(round(value, 4) for value in triangle[index])
            b = tuple(round(value, 4) for value in triangle[(index + 1) % 3])
            edges.add(tuple(sorted((a, b))))

    mesh_layer = Image.new("RGBA", clean.size, (0, 0, 0, 0))
    mesh_draw = ImageDraw.Draw(mesh_layer)
    for a, b in edges:
        mesh_draw.line((a, b), fill=(12, 48, 72, 160), width=3)
    final = Image.alpha_composite(clean, mesh_layer)
    final = Image.alpha_composite(final, point_layer)
    final.convert("RGB").save(mesh_figure)
    return len(edges)


def main() -> None:
    dotted = np.asarray(Image.open(DOTTED_BASE).convert("RGB"))
    source_mask = segment_blue(dotted)
    _, triangles = build_triangulation(source_mask)
    coverage, spill = triangulation_quality(triangles, source_mask)
    points, diagnostics = optimize_points(source_mask)
    mesh_edges = render(triangles, points, source_mask)

    triangle_json = [
        [[round(float(x), 3), round(float(y), 3)] for x, y in triangle]
        for triangle in triangles
    ]
    point_json = [[round(float(x), 6), round(float(y), 6)] for x, y in points]
    TRIANGLES_PATH.write_text(json.dumps(triangle_json, indent=2) + "\n", encoding="utf-8")
    POINTS_PATH.write_text(json.dumps(point_json, indent=2) + "\n", encoding="utf-8")

    pairwise = []
    for i in range(K):
        for j in range(i + 1, K):
            pairwise.append(float(np.linalg.norm(points[i] - points[j])))
    metrics = {
        "k": K,
        "triangles": len(triangles),
        "mesh_edges": mesh_edges,
        "raster_silhouette_coverage": coverage,
        "outside_spill": spill,
        "original_decorative_points_visible": 0,
        "optimized_points_visible": K,
        "minimum_pair_distance_px": min(pairwise),
        "mean_pair_distance_px": float(np.mean(pairwise)),
        "maximum_pair_distance_px": max(pairwise),
        **diagnostics,
        "points": point_json,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"final_figure": str(FINAL_FIGURE), **metrics}, indent=2))


if __name__ == "__main__":
    main()
