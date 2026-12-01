"""Eight-site compact EPAS and the fixed-cell post-processing on the orange 8."""

import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction as F
from pathlib import Path

from five_epas import (DATA, EPSILON, cell_key, cell_representatives, covering_centers,
                       energy, exact_xy, initial_choice, inside, json_file, refine)


K = 8
POSITION_SCALE = 1024
WEIGHT_SCALE = 1 << 60
ROOT = Path(__file__).resolve().parent.parent


def prepare():
    raw = json.loads((DATA / "eight-triangles.json").read_text(), parse_float=F, parse_int=F)
    triangles = [tuple(tuple(p) for p in t) for t in raw]
    centers, r2, cover2, farthest = covering_centers(triangles, K)
    incumbent = energy(centers[:K])
    harmonic = sum(F(1, j) for j in range(1, 2*K+1))
    bound = min(incumbent, 16 * harmonic / r2)
    dyadic = F(1)
    while 4 * bound * dyadic**2 <= 1:
        dyadic *= 2
    while bound * dyadic**2 > 1:
        dyadic /= 2
    width = EPSILON * dyadic / 16
    print(f"Verified 16-site cover and grid side {width}", flush=True)
    sites = cell_representatives(triangles, width)
    initial = initial_choice(sites, K)
    return triangles, centers, r2, cover2, farthest, incumbent, dyadic, width, sites, initial


def write_search_input(path, sites, initial):
    upper = energy([sites[i] for i in initial])
    threshold = math.ceil(upper * WEIGHT_SCALE / POSITION_SCALE**2)
    with path.open("w") as f:
        f.write(f"{len(sites)} {K} {threshold} {WEIGHT_SCALE}\n")
        for x, y in sites:
            f.write(f"{math.floor(x*POSITION_SCALE)} {math.ceil(x*POSITION_SCALE)} "
                    f"{math.floor(y*POSITION_SCALE)} {math.ceil(y*POSITION_SCALE)}\n")
    return threshold


def native_search(directory, sites, initial):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("The eight-site exhaustive search needs GCC or Clang with 128-bit integer support")
    exe, inp, out = (directory / name for name in ("eight_subset","search-input","search-output"))
    source = ROOT / "scripts" / "eight_subset.cpp"
    base_command = [compiler, "-O3", "-std=c++17", str(source), "-o", str(exe)]
    parallel = subprocess.run([*base_command, "-fopenmp"], capture_output=True)
    if parallel.returncode != 0:
        subprocess.run(base_command, check=True)
    write_search_input(inp, sites, initial)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
    subprocess.run([str(exe), str(inp), str(out)], env=env, check=True)
    return out


def finalize(prepared, output_file):
    triangles, centers, r2, cover2, farthest, incumbent, dyadic, width, sites, initial = prepared
    rows = output_file.read_text().splitlines()
    visited, pruned, excluded, leaves = map(int, rows[0].split())
    possible = math.comb(len(sites), K)
    if excluded + leaves != possible or leaves != len(rows)-1:
        raise ValueError("The native proof does not account for every eight-subset")
    finalists = [tuple(map(int, r.split())) for r in rows[1:]]
    if initial not in finalists or any(len(set(s)) != K for s in finalists):
        raise ValueError("The shortlist must contain the incumbent, with eight distinct sites per subset")
    value, ids = min((energy([sites[i] for i in ids]), ids) for ids in finalists)
    selected = [sites[i] for i in ids]
    final, sweeps, pool_sizes = refine(triangles, width, selected)
    total = energy(final)
    if not all(any(inside(p,t) for t in triangles) for p in final):
        raise ValueError("A refined center lies outside the closed triangle domain")
    lower = value / (1 + EPSILON)
    # Instance-specific form of the paper's snapping inequality. The continuous
    # optimum has separation >= 1/sqrt(total); a pair loses at most 2*sqrt(2)*h.
    # Round the resulting relative distance loss *up* using integer arithmetic.
    loss2 = 8 * width**2 * total
    units = 10**8
    root_ceil = math.isqrt(loss2.numerator * units**2 // loss2.denominator)
    if F(root_ceil, units)**2 < loss2:
        root_ceil += 1
    loss = F(root_ceil, units)
    if not 0 < loss < 1:
        raise ValueError("The distance-loss bound must preserve distinctness")
    geometric_lower = max(lower, value*(1-loss)**2)
    assert geometric_lower <= total <= value
    audit = dict(k=K, triangles=len(triangles), epsilon=float(EPSILON), s=2,
                 coordinate_frame="upright crop pixels, three units per original-image pixel",
                 continuous_cover_centers=exact_xy(centers), separation_squared=str(r2),
                 covering_radius_squared=str(cover2), farthest_covered_point=exact_xy([farthest])[0],
                 initial_energy=float(incumbent), dyadic_separation=float(dyadic), cell_side_px=float(width),
                 representatives=len(sites), possible_subsets=possible,
                 search=dict(visited=visited, pruned=pruned, subsets_certifiably_pruned=excluded,
                             exact_leaves=leaves, integer_position_scale=POSITION_SCALE, weight_scale=WEIGHT_SCALE,
                             initial_indices=list(initial), initial_representative_energy=str(energy([sites[i] for i in initial])),
                             finalist_indices=finalists, optimal_indices=list(ids)),
                 exact_reduced_points=exact_xy(selected), reduced_energy=float(value), exact_reduced_energy=str(value),
                 selected_cells=[list(cell_key(p,width)) for p in selected], refinement_pool_sizes=pool_sizes,
                 sweeps=sweeps, refined_points_exact=exact_xy(final), refined_energy=float(total),
                 exact_refined_energy=str(total), certified_lower=float(lower), certified_lower_exact=str(lower),
                 relative_distance_loss_bound=str(loss), geometric_lower=float(geometric_lower),
                 geometric_lower_exact=str(geometric_lower), geometric_factor=float(total/geometric_lower))
    json_file("eight-epas-certificate.json",audit)
    json_file("eight-epas-points.json",[[float(x),float(y)] for x,y in final])
    print("Eight-site exact grid and refined energies",float(value),float(total),flush=True)


def main():
    prepared = prepare()
    with tempfile.TemporaryDirectory(prefix="eight-epas-") as tmp:
        sites, initial = prepared[-2:]
        print(f"Exact subset search over {len(sites)} witnesses", flush=True)
        output = native_search(Path(tmp), sites, initial)
        finalize(prepared, output)
    from render_eight import main as render
    render()


if __name__ == "__main__":
    main()
