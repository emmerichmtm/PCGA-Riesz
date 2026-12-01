from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
CLEAN_BASE = ROOT / "source" / "clean-ten-base.png"
POINTS = ROOT / "data" / "ten-riesz-10-points.json"
TRIANGLES = ROOT / "data" / "ten-triangles.json"
POINTS_OUTPUT = ROOT / "figures" / "06-riesz-points-photo-crop.png"
FINAL_OUTPUT = ROOT / "figures" / "07-final-triangulation-and-points.png"
METRICS_OUTPUT = ROOT / "data" / "visualization-metrics.json"

# The geometry is stored in coordinates of the original upside-down photograph.
# This is the original crop/scale used before alignment to the cleaned artwork.
SOURCE_CROP = (300.0, 10.0, 650.0, 265.0)
SOURCE_SCALE = 4.0
COMPONENT_SPLIT_X = 500.0

# Pixel bounds of the two yellow components in source/clean-ten-base.png.
# The clean base is a retouched copy used only for the final artwork; the raw
# photograph and preprocessing figures remain unchanged.
TARGET_BOXES = {
    "one": (88.0, 79.0, 579.0, 930.0),
    "zero": (592.0, 89.0, 1306.0, 944.0),
}


def component_for_x(x: float) -> str:
    return "zero" if x < COMPONENT_SPLIT_X else "one"


def source_to_upright(x: float, y: float) -> tuple[float, float]:
    left, top, right, bottom = SOURCE_CROP
    width = right - left
    height = bottom - top
    return (
        ((width - 1.0) - (float(x) - left)) * SOURCE_SCALE,
        ((height - 1.0) - (float(y) - top)) * SOURCE_SCALE,
    )


def bounds(points: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def align_to_clean_base(
    point: tuple[float, float],
    component: str,
    source_boxes: dict[str, tuple[float, float, float, float]],
) -> tuple[float, float]:
    sx0, sy0, sx1, sy1 = source_boxes[component]
    tx0, ty0, tx1, ty1 = TARGET_BOXES[component]
    x, y = point
    u = (x - sx0) / (sx1 - sx0)
    v = (y - sy0) / (sy1 - sy0)
    return tx0 + u * (tx1 - tx0), ty0 + v * (ty1 - ty0)


def render(points_path=POINTS, points_output=POINTS_OUTPUT, mesh_output=FINAL_OUTPUT):
    points = json.loads(points_path.read_text(encoding="utf-8"))
    triangles = json.loads(TRIANGLES.read_text(encoding="utf-8"))
    if len(points) != 10 or len({tuple(point) for point in points}) != 10:
        raise RuntimeError("Expected exactly ten distinct optimized point coordinates")

    base = Image.open(CLEAN_BASE).convert("RGBA")
    if base.size != (1400, 1020):
        raise RuntimeError(f"Unexpected clean base size: {base.size}")

    upright_vertices: dict[str, list[tuple[float, float]]] = {"one": [], "zero": []}
    triangle_components: list[str] = []
    for triangle in triangles:
        component = component_for_x(sum(float(point[0]) for point in triangle) / 3.0)
        triangle_components.append(component)
        upright_vertices[component].extend(source_to_upright(*point) for point in triangle)
    source_boxes = {component: bounds(vertices) for component, vertices in upright_vertices.items()}

    edges: set[tuple[str, tuple[float, float], tuple[float, float]]] = set()
    for triangle, component in zip(triangles, triangle_components):
        for index in range(3):
            a = tuple(round(float(value), 6) for value in triangle[index])
            b = tuple(round(float(value), 6) for value in triangle[(index + 1) % 3])
            first, second = sorted((a, b))
            edges.add((component, first, second))

    aligned_points = []
    for x, y in points:
        component = component_for_x(float(x))
        upright = source_to_upright(float(x), float(y))
        aligned_points.append(align_to_clean_base(upright, component, source_boxes))

    if not all(0 <= x < base.width and 0 <= y < base.height for x, y in aligned_points):
        raise RuntimeError("An aligned optimized point fell outside the output image")

    # Exactly ten olive discs are composited onto the clean numeral. Alpha
    # preserves the photographed paper/ink texture under each new point.
    points_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    points_draw = ImageDraw.Draw(points_layer)
    point_radius = 43
    for x, y in aligned_points:
        points_draw.ellipse(
            (x - point_radius, y - point_radius, x + point_radius, y + point_radius),
            fill=(70, 76, 20, 212),
        )
    points_picture = Image.alpha_composite(base, points_layer)
    points_picture.convert("RGB").save(points_output)

    mesh_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    mesh_draw = ImageDraw.Draw(mesh_layer)
    for component, a, b in edges:
        aligned_a = align_to_clean_base(source_to_upright(*a), component, source_boxes)
        aligned_b = align_to_clean_base(source_to_upright(*b), component, source_boxes)
        mesh_draw.line((aligned_a, aligned_b), fill=(50, 62, 22, 155), width=3)

    # Draw the mesh below the ten point discs so each optimized location remains
    # visually distinct while all triangulation edges stay legible.
    final_picture = Image.alpha_composite(base, mesh_layer)
    final_picture = Image.alpha_composite(final_picture, points_layer)
    final_picture.convert("RGB").save(mesh_output)

    metrics = {
        "clean_base": "source/clean-ten-base.png",
        "points_figure": str(points_output.relative_to(ROOT)),
        "final_figure": str(mesh_output.relative_to(ROOT)),
        "width": base.width,
        "height": base.height,
        "triangles": len(triangles),
        "mesh_edges": len(edges),
        "original_decorative_points_visible": 0,
        "optimized_points_visible": len(aligned_points),
    }
    return metrics


def main() -> None:
    metrics = render()
    METRICS_OUTPUT.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics_output": str(METRICS_OUTPUT), **metrics}))


if __name__ == "__main__":
    main()
