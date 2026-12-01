"""Certified two-level compact-domain EPAS for ten sites on the photographed 10.

The one-pixel reference grid, its coarser candidate grid, and the continuum
lower-bound calculation all use the same archived closed triangles.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np

from five_epas import (DATA, EPSILON, ROOT, bounds, cell_key, cell_representatives,
                       clip, covering_centers, energy, exact_xy, initial_choice,
                       inside, json_file, mean_point, refinement_pool, squared)
from make_riesz_picture import render
from ten_continuous_bound import verify as kernel_bound


K = 10
POS = 4096
WEIGHT = 1 << 60
ORIGIN = (300, 10)


def clipped_cells(triangles, width):
    cells = {}
    for triangle in triangles:
        xmin, xmax = bounds(triangle, 0)
        for i in range(xmin // width, xmax // width + 1):
            strip = clip(clip(triangle, -1, 0, -i*width), 1, 0, (i+1)*width)
            if not strip:
                continue
            ymin, ymax = bounds(strip, 1)
            for j in range(ymin // width, ymax // width + 1):
                poly = clip(clip(strip, 0, -1, -j*width), 0, 1, (j+1)*width)
                if poly and cell_key(mean_point(poly), width) == (i,j):
                    cells.setdefault((i,j), []).append(poly)
    return cells


def prepare():
    raw = json.loads((DATA / "ten-triangles.json").read_text(), parse_float=F, parse_int=F)
    tris = [tuple(tuple(p) for p in t) for t in raw]
    centers, r2, cover2, farthest = covering_centers(tris, K)
    initial = energy(centers[:K])
    bound = min(initial, 16*sum(F(1,i) for i in range(1,2*K+1))/r2)
    dyadic = F(1)
    while 4*bound*dyadic**2 <= 1:
        dyadic *= 2
    while bound*dyadic**2 > 1:
        dyadic /= 2
    h = EPSILON*dyadic/16
    fine = cell_representatives(tris,h)
    seed_indices = initial_choice(fine,K)
    return tris,centers,r2,cover2,farthest,initial,h,fine,seed_indices


def enclosed(pieces):
    vertices = [v for poly in pieces for v in poly]
    return (*bounds(vertices,0), *bounds(vertices,1))


def point_box(p):
    return (p[0],p[0],p[1],p[1])


def build_native(work):
    compiler = shutil.which(os.environ.get("CXX","c++"))
    if not compiler:
        raise RuntimeError("The ten-site search needs GCC or Clang with 128-bit integers")
    exe = work/"ten-subset"
    cmd = [compiler,"-std=c++17","-O3","-DRIESZ_SITE_COUNT=10",
           str(ROOT/"scripts/eight_subset.cpp"),"-o",str(exe)]
    if subprocess.run([*cmd,"-fopenmp"],capture_output=True).returncode:
        subprocess.run(cmd,check=True)
    return exe


def native_filter(work, name, exe, boxes, cutoff):
    """Enclose positions outward, use an upper-rounded cutoff, and account for all leaves."""
    inp, out = work/(name+".in"), work/(name+".out")
    threshold = math.ceil(cutoff * WEIGHT / POS**2)
    with inp.open("w") as f:
        f.write(f"{len(boxes)} {K} {threshold} {WEIGHT}\n")
        for xl,xu,yl,yu in boxes:
            f.write(f"{math.floor((xl-ORIGIN[0])*POS)} {math.ceil((xu-ORIGIN[0])*POS)} "
                    f"{math.floor((yl-ORIGIN[1])*POS)} {math.ceil((yu-ORIGIN[1])*POS)}\n")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS",str(min(8,os.cpu_count() or 1)))
    subprocess.run([str(exe),str(inp),str(out)],check=True,env=env)
    lines = out.read_text().splitlines()
    visited,pruned,excluded,leaves = map(int,lines[0].split())
    finalists = [tuple(map(int,r.split())) for r in lines[1:]]
    possible = math.comb(len(boxes),K)
    if excluded+leaves != possible or leaves != len(finalists):
        raise ValueError("Unaccounted ten-site subsets")
    stats = dict(cells=len(boxes),possible_subsets=possible,visited=visited,pruned_states=pruned,
                 excluded_subsets=excluded,surviving_subsets=leaves,score_cutoff=threshold)
    return finalists,stats


def coarse_solve(work, exe, tris, width, fine, seed_indices):
    cells = clipped_cells(tris,width)
    keys = sorted(cells)
    fine_by_cell = {key:[] for key in keys}
    for p in fine:
        fine_by_cell[cell_key(p,width)].append(p)
    representatives = {}
    for key in keys:
        center = mean_point(cells[key][0])
        representatives[key] = min(fine_by_cell[key],key=lambda p:(squared(p,center),p))
    # Every retained witness belongs to the canonical grid. In occupied seed
    # cells prefer the fresh fine-grid incumbent, independent of the old run.
    seed = [fine[i] for i in seed_indices]
    seed_keys = [cell_key(p,width) for p in seed]
    if len(set(seed_keys)) != K:
        raise ValueError("The initial witnesses must occupy distinct coarse cells")
    representatives.update(zip(seed_keys,seed))
    sites = [representatives[key] for key in keys]
    finalists, stats = native_filter(work,"reduced",exe,[point_box(p) for p in sites],energy(seed))
    if tuple(sorted(keys.index(k) for k in seed_keys)) not in finalists:
        raise ValueError("The exact search discarded its initial feasible selection")
    value, ids = min((energy([sites[i] for i in ids]),ids) for ids in finalists)
    return [sites[i] for i in ids],value,cells,stats,list(ids)


def broad_pool(pieces, fine_points, width, witness):
    """Fine-grid witnesses plus exact samples on the clipped polygon edges."""
    key = cell_key(witness, width)
    candidates = set(fine_points)
    candidates.add(witness)
    for poly in pieces:
        candidates.add(mean_point(poly))
        for a, b in zip(poly, poly[1:] + poly[:1]):
            n = max(1, math.ceil(8*(abs(a[0]-b[0]) + abs(a[1]-b[1]))))
            for j in range(n):
                t = F(j,n)
                candidates.add((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
    return sorted(p for p in candidates if cell_key(p,width) == key)


def integer_box(p):
    return (math.floor(p[0]*POS), math.ceil(p[0]*POS),
            math.floor(p[1]*POS), math.ceil(p[1]*POS))


def best_site(pool, boxes, current, others):
    """Bound each potential outwards, then compare every possible winner exactly."""
    xl, xu, yl, yu = boxes.T
    lower = np.zeros(len(pool), dtype=np.int64)
    upper = np.zeros(len(pool), dtype=np.int64)
    for q in others:
        a,b,c,d = integer_box(q)
        dx = np.maximum(abs(xl-b), abs(xu-a))
        dy = np.maximum(abs(yl-d), abs(yu-c))
        far = dx*dx + dy*dy
        dx = np.maximum(0,np.maximum(xl-b,a-xu))
        dy = np.maximum(0,np.maximum(yl-d,c-yu))
        near = dx*dx + dy*dy
        if not np.all(near > 0):
            raise ValueError("Fixed-cell pools must be separated at the enclosure precision")
        lower += WEIGHT // far
        upper += (WEIGHT-1) // near + 1
    def potential(p):
        return sum(1/squared(p,q) for q in others)
    old = potential(current)
    best, site = min((potential(pool[i]),pool[i]) for i in np.flatnonzero(lower <= upper.min()))
    return site if best < old else current


def sweeps(selected, pools, width):
    points = list(selected)
    boxes = [np.asarray([integer_box(p) for p in pool],dtype=np.int64) for pool in pools]
    keys = [cell_key(p,width) for p in points]
    assert len(set(keys)) == K and all(p in pool for p,pool in zip(points,pools))
    history = []
    previous = energy(points)
    while True:
        moves = 0
        for i,(pool,box) in enumerate(zip(pools,boxes)):
            p = best_site(pool,box,points[i],points[:i] + points[i+1:])
            if p != points[i]:
                points[i] = p
                moves += 1
        value = energy(points)
        assert (value < previous if moves else value == previous)
        assert [cell_key(p,width) for p in points] == keys
        history.append(dict(moves=moves,energy=float(value),exact=str(value)))
        if not moves:
            return points,history
        previous = value


def refine_ten(tris, fine, cells, selected, width, h):
    keys = [cell_key(p,width) for p in selected]
    local = {key:[] for key in keys}
    for p in fine:
        key = cell_key(p,width)
        if key in local:
            local[key].append(p)
    pools = [broad_pool(cells[k],local[k],width,p) for k,p in zip(keys,selected)]
    broad, broad_history = sweeps(selected,pools,width)
    close_pools = [refinement_pool(tris,h,p) for p in broad]
    final, close_history = sweeps(broad,close_pools,h)
    return final, [
        dict(stage="selected coarse cells",width=str(width),cells=keys,pool_sizes=list(map(len,pools)),
             sweeps=broad_history,exact_points=exact_xy(broad)),
        dict(stage="selected one-pixel cells",width=str(h),cells=[cell_key(p,h) for p in broad],
             pool_sizes=list(map(len,close_pools)),sweeps=close_history,exact_points=exact_xy(final))]


def box_certificate(work, exe, tris, h, value):
    width = 14*h
    target = value*F(72,100)
    if 2*width**2*value >= 1:
        raise ValueError("Two optimal sites could share a verification cell")
    cells = clipped_cells(tris,width)
    boxes = [enclosed(cells[k]) for k in sorted(cells)]
    finalists,stats = native_filter(work,"continuous",exe,boxes,target)
    if finalists:
        raise ValueError("The continuum boxes could not certify the requested threshold")
    return target,dict(width=str(width),lower_exact=str(target),search=stats)


def write_result(prepared, reduced, refined, dual, independent):
    tris,centers,r2,cover2,farthest,initial,h,fine,seed_indices = prepared
    selected,value,_,stats,ids = reduced
    points,stages = refined
    lower,proof = dual
    box_lower,box_proof = independent
    final = sorted(points)
    total = energy(final)
    assert len(set(final)) == K and all(any(inside(p,t) for t in tris) for p in final)
    assert 0 < max(lower,box_lower) <= total <= value <= (1+EPSILON)*max(lower,box_lower)
    baseline = json.loads((DATA/"experiment-metrics.json").read_text())["refined_energy"]
    distances = [math.sqrt(squared(a,b)) for a,b in combinations(final,2)]
    json_file("ten-epas-points.json",[[float(x),float(y)] for x,y in final])
    drawing = render(DATA/"ten-epas-points.json",ROOT/"figures/ten-epas-points.png",
                     ROOT/"figures/ten-epas-triangulation.png")
    cert = dict(k=K,exponent=2,dimension=2,epsilon=str(EPSILON),triangles=len(tris),
                coordinates="pixels of the original 1536 by 710 photograph; x right, y down",
                continuous_cover_centers=exact_xy(centers),separation_squared=str(r2),
                covering_radius_squared=str(cover2),farthest_covered_point=exact_xy([farthest])[0],
                initial_energy=float(initial),initial_energy_exact_hex=[hex(initial.numerator),hex(initial.denominator)],
                dyadic_sigma=str(16*h/EPSILON),
                reference_grid_width=str(h),reference_witnesses=len(fine),
                reference_subsets=math.comb(len(fine),K),reference_grid_solved_exactly=False,
                reference_seed_indices=list(seed_indices),exact_solve_width=str(32*h),
                exact_solve_search=stats,selected_coarse_ids=ids,
                exact_reduced_points=exact_xy(selected),exact_reduced_energy=str(value),reduced_energy=float(value),
                refinement=stages,refined_points_exact=exact_xy(final),refined_energy=float(total),
                exact_refined_energy=str(total),continuous_kernel_proof=proof,independent_box_proof=box_proof,
                continuous_lower_exact=str(max(lower,box_lower)),continuous_lower=float(max(lower,box_lower)),
                ratio_exact=str(total/max(lower,box_lower)),ratio=float(total/max(lower,box_lower)),
                points_by_digit={"1":sum(x>F(1007,2) for x,y in final),"0":sum(x<F(1007,2) for x,y in final)},
                pair_distances_pixels=dict(minimum=min(distances),mean=sum(distances)/len(distances),maximum=max(distances)),
                earlier_refined_energy=baseline,drawing=drawing)
    json_file("ten-epas-certificate.json",cert)
    print("Ten sites; reduced energy",float(value),"refined energy",float(total),
          "continuous lower bound",float(max(lower,box_lower)),"factor",cert["ratio"],flush=True)


def main():
    prepared = prepare()
    tris,_,_,_,_,_,h,fine,seed_indices = prepared
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        exe = build_native(work)
        reduced = coarse_solve(work,exe,tris,32*h,fine,seed_indices)
        selected,value,cells,_,_ = reduced
        dual = kernel_bound(tris,fine,h,value)
        independent = box_certificate(work,exe,tris,h,value)
        if value > (1+EPSILON)*max(dual[0],independent[0]):
            raise ValueError("The reduced selection failed its continuous approximation test")
        refined = refine_ten(tris,fine,cells,selected,32*h,h)
    write_result(prepared,reduced,refined,dual,independent)


if __name__ == "__main__":
    main()
