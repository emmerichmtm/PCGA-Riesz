from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import Delaunay


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source" / "original.jpg"
OUTPUT = ROOT / "data" / "ten-triangles.json"
METRICS_OUTPUT = ROOT / "data" / "triangulation-metrics.json"


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb.astype(np.float64) / 255.0
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    nonzero = delta > 1e-12

    red = (maximum == rgb[:, :, 0]) & nonzero
    green = (maximum == rgb[:, :, 1]) & nonzero
    blue = (maximum == rgb[:, :, 2]) & nonzero
    hue[red] = np.mod((rgb[:, :, 1] - rgb[:, :, 2])[red] / delta[red], 6.0)
    hue[green] = (rgb[:, :, 2] - rgb[:, :, 0])[green] / delta[green] + 2.0
    hue[blue] = (rgb[:, :, 0] - rgb[:, :, 1])[blue] / delta[blue] + 4.0
    hue /= 6.0
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
    return hue, saturation, maximum


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def extract_contours(mask: np.ndarray) -> list[np.ndarray]:
    figure = plt.figure(figsize=(6, 4))
    contour_set = plt.contour(mask.astype(float), levels=[0.5])
    contours = [segment for segment in contour_set.allsegs[0] if len(segment) >= 4]
    plt.close(figure)
    return sorted(contours, key=lambda segment: abs(polygon_area(segment)), reverse=True)


def sample_closed_contour(contour: np.ndarray, count: int) -> np.ndarray:
    if not np.allclose(contour[0], contour[-1]):
        contour = np.vstack([contour, contour[0]])
    lengths = np.linalg.norm(np.diff(contour, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    targets = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    sampled = []
    for target in targets:
        index = int(np.searchsorted(cumulative, target, side="right") - 1)
        index = min(index, len(lengths) - 1)
        fraction = 0.0 if lengths[index] == 0 else (target - cumulative[index]) / lengths[index]
        sampled.append(contour[index] + fraction * (contour[index + 1] - contour[index]))
    return np.asarray(sampled, dtype=float)


def retain_only_large_hole(component: np.ndarray) -> np.ndarray:
    filled = ndimage.binary_fill_holes(component)
    holes = filled & ~component
    labels, count = ndimage.label(holes)
    if count == 0:
        return filled
    sizes = [(label_id, int((labels == label_id).sum())) for label_id in range(1, count + 1)]
    central_hole = max(sizes, key=lambda item: item[1])[0]
    return filled & ~(labels == central_hole)


def farthest_interior_points(mask: np.ndarray, existing: np.ndarray, count: int) -> np.ndarray:
    distance = ndimage.distance_transform_edt(mask)
    ys, xs = np.nonzero(distance >= 4.0)
    candidates = np.column_stack([xs, ys]).astype(float)[::5]
    anchors = existing.copy()
    chosen = []
    for _ in range(count):
        distances = np.sum((candidates[:, None, :] - anchors[None, :, :]) ** 2, axis=2)
        pick = int(np.argmax(distances.min(axis=1)))
        point = candidates[pick]
        chosen.append(point)
        anchors = np.vstack([anchors, point])
        candidates = np.delete(candidates, pick, axis=0)
    return np.asarray(chosen, dtype=float)


def triangle_samples(triangle: np.ndarray, steps: int = 8) -> np.ndarray:
    a, b, c = triangle
    samples = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            u = i / steps
            v = j / steps
            samples.append((1.0 - u - v) * a + u * b + v * c)
    return np.asarray(samples)


def triangulate(mask: np.ndarray, boundary_specs: list[tuple[np.ndarray, int]], interior_count: int) -> tuple[np.ndarray, list[list[int]]]:
    boundary = np.vstack([sample_closed_contour(contour, count) for contour, count in boundary_specs])
    interior = farthest_interior_points(mask, boundary, interior_count)
    points = np.vstack([boundary, interior])
    raw_triangles = Delaunay(points).simplices
    height, width = mask.shape
    validation_mask = ndimage.binary_dilation(mask, iterations=1)
    accepted = []
    for simplex in raw_triangles:
        triangle = points[simplex]
        samples = triangle_samples(triangle)
        sx = np.clip(np.rint(samples[:, 0]).astype(int), 0, width - 1)
        sy = np.clip(np.rint(samples[:, 1]).astype(int), 0, height - 1)
        centroid = triangle.mean(axis=0)
        cx = int(np.clip(round(float(centroid[0])), 0, width - 1))
        cy = int(np.clip(round(float(centroid[1])), 0, height - 1))
        if validation_mask[sy, sx].mean() >= 0.95 and mask[cy, cx]:
            accepted.append([int(index) for index in simplex])
    return points, accepted


def main() -> None:
    image = np.asarray(Image.open(SOURCE).convert("RGB"))
    height, width = image.shape[:2]
    hue, saturation, _ = rgb_to_hsv(image)

    # Isolate the yellow-green “10” in the original photograph.
    foreground = (hue > 0.105) & (hue < 0.19) & (saturation > 0.24)
    roi = np.zeros_like(foreground)
    roi[0:270, 280:650] = True
    foreground &= roi
    foreground = ndimage.binary_closing(foreground, iterations=2)

    labels, component_count = ndimage.label(foreground)
    components = []
    for label_id in range(1, component_count + 1):
        component = labels == label_id
        area = int(component.sum())
        if area > 10_000:
            ys, xs = np.nonzero(component)
            components.append((float(xs.mean()), area, component))
    if len(components) != 2:
        raise RuntimeError(f"Expected two digit components, found {len(components)}")

    components.sort(key=lambda item: item[0])
    ring_mask = retain_only_large_hole(components[0][2])
    one_mask = ndimage.binary_fill_holes(components[1][2])
    ring_mask = ndimage.binary_closing(ring_mask, structure=np.ones((3, 3)), iterations=1)
    one_mask = ndimage.binary_closing(one_mask, structure=np.ones((3, 3)), iterations=1)

    ring_contours = extract_contours(ring_mask)
    one_contours = extract_contours(one_mask)
    if len(ring_contours) < 2 or not one_contours:
        raise RuntimeError("Could not recover the required outer and inner contours")

    # Exactly 100 source points overall: 65 on the ring-shaped digit and 35 on the other digit.
    ring_points, ring_triangles = triangulate(
        ring_mask,
        [(ring_contours[0], 30), (ring_contours[1], 16)],
        interior_count=19,
    )
    one_points, one_triangles = triangulate(
        one_mask,
        [(one_contours[0], 26)],
        interior_count=9,
    )

    triangle_list = []
    for points, triangles in ((ring_points, ring_triangles), (one_points, one_triangles)):
        for indices in triangles:
            triangle = []
            for index in indices:
                x, y = points[index]
                triangle.append([round(float(x), 3), round(float(y), 3)])
            triangle_list.append(triangle)

    # Verify that every one of the 100 points participates in at least one listed triangle.
    unique_points = {tuple(point) for triangle in triangle_list for point in triangle}
    if len(unique_points) != 100:
        raise RuntimeError(f"Expected 100 used points, found {len(unique_points)}")

    # Validate coverage and spill without adding anything to the output structure.
    combined_mask = ring_mask | one_mask
    raster = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(raster)
    for triangle in triangle_list:
        draw.polygon([tuple(point) for point in triangle], fill=1)
    mesh_mask = np.asarray(raster, dtype=bool)
    coverage = float((mesh_mask & combined_mask).sum() / combined_mask.sum())
    spill = float((mesh_mask & ~combined_mask).sum() / max(int(mesh_mask.sum()), 1))
    if coverage < 0.90:
        raise RuntimeError(f"Coverage too low: {coverage:.6f}")
    if spill > 0.03:
        raise RuntimeError(f"Outside spill too high: {spill:.6f}")

    OUTPUT.write_text(json.dumps(triangle_list, indent=2) + "\n", encoding="utf-8")
    metrics = {
        "triangles_file": "data/ten-triangles.json",
        "source_points": len(unique_points),
        "triangles": len(triangle_list),
        "raster_silhouette_coverage": round(coverage, 6),
        "outside_spill": round(spill, 6),
    }
    METRICS_OUTPUT.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics_file": str(METRICS_OUTPUT), **metrics}))


if __name__ == "__main__":
    main()
