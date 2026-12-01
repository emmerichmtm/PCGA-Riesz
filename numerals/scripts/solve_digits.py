"""Certified compact-domain Riesz placements for the six new nontrivial digits.

Each run constructs the epsilon=1 reference grid. The larger search may keep
one of these witnesses per coarser cell; that shortcut is accepted only after
certifying its accuracy over the whole continuous triangle union.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "reference" / "scripts"
DATA = ROOT / "data"
sys.path.insert(0, str(REFERENCE))
from five_epas import (cell_key, cell_representatives, covering_centers, energy,
                       exact_xy, initial_choice, inside, mean_point, refinement_pool, squared)
from ten_epas import best_site, broad_pool, clipped_cells, integer_box


DIGITS = (2, 3, 4, 6, 7, 9)
WEIGHT = 1 << 60
EPSILON = F(1)


def read_mesh(k):
    raw = json.loads((DATA/f"digit-{k}-triangles.json").read_text(), parse_float=F, parse_int=F)
    return [tuple(map(tuple, triangle)) for triangle in raw]


def diameter_pair(triangles):
    vertices = sorted({p for tri in triangles for p in tri})
    distance2, pair = max((squared(a,b),(a,b)) for a,b in combinations(vertices,2))
    return distance2, pair


def prepare(k):
    triangles = read_mesh(k)
    centers, separation2, cover2, farthest = covering_centers(triangles,k)
    incumbent = energy(centers[:k])
    hybrid = min(incumbent, 16*sum(F(1,j) for j in range(1,2*k+1))/separation2)
    dyadic = F(1)
    while 4*hybrid*dyadic**2 <= 1:
        dyadic *= 2
    while hybrid*dyadic**2 > 1:
        dyadic /= 2
    h = EPSILON*dyadic/16
    fine = cell_representatives(triangles,h)
    domain_diameter2, pair = diameter_pair(triangles)
    preferred = None
    additional_bound = None
    if k == 2:
        preferred = pair
    elif k == 4:
        from four_bound import warm_start
        preferred, lower, details = warm_start(triangles)
        additional_bound = (lower,details)
    if preferred is not None:
        # Corollary 4.1 permits any feasible witness in an occupied cell. Two
        # diameter endpoints and four independently optimized sites supply the
        # preferences in their respective experiments.
        by_key = {cell_key(p,h):i for i,p in enumerate(fine)}
        seed = tuple(sorted(by_key[cell_key(p,h)] for p in preferred))
        if len(set(seed)) != k or not all(any(inside(p,t) for t in triangles) for p in preferred):
            raise ValueError("Preferred witnesses must occupy distinct feasible grid cells")
        for p in preferred:
            fine[by_key[cell_key(p,h)]] = p
    else:
        seed = initial_choice(fine,k)
    cover = dict(continuous_cover_centers=exact_xy(centers),separation_squared=str(separation2),
                 covering_radius_squared=str(cover2),farthest_covered_point=exact_xy([farthest])[0],
                 initial_energy=float(incumbent),dyadic_separation=float(dyadic))
    if preferred is not None:
        cover["preferred_reference_witnesses_exact"] = exact_xy(preferred)
    return triangles, cover, h, fine, seed, domain_diameter2, pair, additional_bound


def coarse_witnesses(triangles, fine, seed, h, limit=100):
    """Seed preference keeps the current feasible upper bound on the nested set."""
    seed_points = [fine[i] for i in seed]
    width = h
    while len({cell_key(p,width) for p in fine}) > limit:
        trial = 2*width
        if len({cell_key(p,trial) for p in seed_points}) < len(seed):
            break
        width = trial
    if width == h:
        return fine, seed, h, {}
    pieces = clipped_cells(triangles,width)
    keys = sorted(pieces)
    grouped = {key:[] for key in keys}
    for p in fine:
        grouped[cell_key(p,width)].append(p)
    retained = {}
    for key in keys:
        center = mean_point(pieces[key][0])
        retained[key] = min(grouped[key],key=lambda p:(squared(p,center),p))
    seed_keys = [cell_key(p,width) for p in seed_points]
    retained.update(zip(seed_keys,seed_points))
    points = [retained[key] for key in keys]
    ids = tuple(sorted(keys.index(key) for key in seed_keys))
    return points, ids, width, pieces


def native_selection(k, sites, initial, work):
    """Exact subset selection using the shared native bounds and rational finalists."""
    compiler = shutil.which(os.environ.get("CXX","c++"))
    if not compiler:
        raise RuntimeError("The spatial subset search requires a C++17 compiler supporting __int128")
    exe = work / f"subset-{k}"
    if not exe.exists():
        args = [compiler,"-std=c++17","-O3",f"-DRIESZ_SITE_COUNT={k}",str(REFERENCE/"eight_subset.cpp"),"-o",str(exe)]
        if subprocess.run([*args,"-fopenmp"],capture_output=True).returncode:
            subprocess.run(args,check=True)
    possible = math.comb(len(sites),k)
    if possible*k >= 2**128:
        raise OverflowError("The binomial subtotal would exceed the native counter")
    origin = [math.floor(min(p[i] for p in sites)) for i in range(2)]
    pos = 4096
    upper = energy([sites[i] for i in initial])
    while math.ceil(upper*WEIGHT/pos**2) > 500000000:
        pos *= 2
    if any(math.ceil((max(p[i] for p in sites)-origin[i])*pos)>2000000 for i in range(2)):
        raise ValueError("Mesh or score falls outside the shared native arithmetic limits")
    threshold = math.ceil(upper*WEIGHT/pos**2)
    inp, out = work/f"witnesses-{k}.txt",work/f"finalists-{k}.txt"
    with inp.open("w") as f:
        f.write(f"{len(sites)} {k} {threshold} {WEIGHT}\n")
        for x,y in sites:
            px,py = (x-origin[0])*pos,(y-origin[1])*pos
            f.write(f"{math.floor(px)} {math.ceil(px)} {math.floor(py)} {math.ceil(py)}\n")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS",str(min(8,os.cpu_count() or 1)))
    subprocess.run([str(exe),str(inp),str(out)],check=True,env=env)
    rows = out.read_text().splitlines()
    visited,pruned,excluded,leaves = map(int,rows[0].split())
    finalists = [tuple(map(int,row.split())) for row in rows[1:]]
    if len(finalists)!=leaves or leaves+excluded!=possible or initial not in finalists:
        raise ValueError("The exact selection failed subset accounting")
    value, ids = min((energy([sites[i] for i in entry]),entry) for entry in finalists)
    stats = dict(cells=len(sites),possible_subsets=possible,visited=visited,pruned_states=pruned,
                 excluded_subsets=excluded,surviving_subsets=leaves,finalist_indices=finalists,
                 position_scale=pos,position_origin=origin,weight_scale=WEIGHT,score_cutoff=threshold)
    return [sites[i] for i in ids], value, stats, ids


def run_sweeps(points, pools, width, label):
    keys = [cell_key(p,width) for p in points]
    if len(set(keys))!=len(points) or any(p not in pool for p,pool in zip(points,pools)):
        raise ValueError("The fixed cells must be distinct and contain the incumbent")
    points = list(points)
    enclosures = [np.asarray([integer_box(p) for p in pool],dtype=np.int64) for pool in pools]
    previous = energy(points)
    history = []
    while True:
        moves = 0
        for i,(pool,boxes) in enumerate(zip(pools,enclosures)):
            q = best_site(pool,boxes,points[i],points[:i]+points[i+1:])
            if q!=points[i]:
                points[i] = q
                moves += 1
        total = energy(points)
        if [cell_key(p,width) for p in points] != keys or (total >= previous if moves else total != previous):
            raise ValueError("A refinement sweep violated feasibility or energy descent")
        history.append(dict(moves=moves,energy=float(total),exact=str(total)))
        if not moves:
            stage = dict(stage=label,width=float(width),cells=keys,pool_sizes=list(map(len,pools)),
                         sweeps=history,exact_points=exact_xy(points))
            return points, stage
        previous = total


def refine(triangles, fine, selected, coarse_cells, width, h):
    points = selected
    stages = []
    if width != h:
        keys = [cell_key(p,width) for p in points]
        by_key = {key:[] for key in keys}
        for p in fine:
            key = cell_key(p,width)
            if key in by_key:
                by_key[key].append(p)
        pools = [broad_pool(coarse_cells[key],by_key[key],width,p) for key,p in zip(keys,points)]
        points, stage = run_sweeps(points,pools,width,"selected coarse cells")
        stages.append(stage)
    fine_pools = [refinement_pool(triangles,h,p) for p in points]
    points, stage = run_sweeps(points,fine_pools,h,"selected reference cells")
    stages.append(stage)
    return sorted(points),stages


def certified_snapping(value, final_energy, width):
    """Round up the relative distance lost in snapping an optimal pair."""
    loss2 = 8 * width**2 * final_energy
    precision = 10**9
    upper = math.isqrt(loss2.numerator*precision**2//loss2.denominator)
    if F(upper,precision)**2 < loss2:
        upper += 1
    loss = F(upper,precision)
    return (value*(1-loss)**2 if loss < 1 else F(0)),loss


def solve(k,work):
    triangles,cover,h,fine,seed,diameter2,pair,additional_bound = prepare(k)
    if k >= 9:
        sites,initial,width,pieces = coarse_witnesses(triangles,fine,seed,h)
    else:
        sites,initial,width,pieces = fine,seed,h,{}
    print(f"Digit {k}: {len(triangles)} triangles, h={h}, {len(fine)} reference witnesses; exact selection from {len(sites)}",flush=True)
    selected,value,stats,ids = native_selection(k,sites,initial,work)
    points,stages = refine(triangles,fine,selected,pieces,width,h)
    total = energy(points)
    lower,loss = certified_snapping(value,total,width)
    lower_proofs = dict(relative_distance_loss_upper=str(loss),snapping_lower_exact=str(lower),
                        diameter_squared=str(diameter2),diameter_endpoints=exact_xy(pair))
    if width == h:
        lower = max(lower,value/(1+EPSILON))
        lower_proofs["compact_EPAS_lower_exact"] = str(value/(1+EPSILON))
    if k == 2:
        if total != 1/diameter2:
            raise ValueError("Exact two-site placement must realize the domain diameter")
        lower = total
        lower_proofs["diameter_lower_exact"] = str(total)
    if k == 3:
        from three_global import verify as verify_three
        exact_lower, details = verify_three(triangles,total)
        lower = max(lower,exact_lower)
        lower_proofs["boundary_segment_proof"] = details
    if additional_bound is not None:
        domain_lower, details = additional_bound
        lower = max(lower,domain_lower)
        lower_proofs["triangle_product_proof"] = details
    if k >= 4:
        from continuous_bound import certify
        smooth_lower,details = certify(triangles,k,value)
        lower = max(lower,smooth_lower)
        lower_proofs["continuous_bound"] = details
    if not (0 < lower <= total <= value <= (1+EPSILON)*lower):
        raise ValueError(f"Uncertified approximation for digit {k}: L={float(lower)}, V={float(value)}")
    if len(set(points))!=k or not all(any(inside(p,t) for t in triangles) for p in points):
        raise ValueError("Final sites must be distinct and belong to the triangle union")
    cert = dict(k=k,s=2,epsilon=float(EPSILON),triangles=len(triangles),
                coordinate_frame="upright native crop pixels, x right and y down",**cover,
                reference_grid_width=float(h),reference_witnesses=len(fine),reference_subsets=math.comb(len(fine),k),
                reference_grid_solved_exactly=width==h,reference_seed_indices=seed,exact_solve_width=float(width),
                exact_solve_search=stats,exact_reduced_points=exact_xy(selected),selected_ids=ids,
                reduced_energy=float(value),exact_reduced_energy=str(value),refinement=stages,
                refined_points_exact=exact_xy(points),refined_energy=float(total),exact_refined_energy=str(total),
                continuous_lower_exact=str(lower),continuous_lower=float(lower),ratio_exact=str(total/lower),
                ratio=float(total/lower),continuous_proofs=lower_proofs)
    cert["search_scope"] = "full_reference_grid" if width == h else "certified_coarsening"
    for part,data in [("points",[[float(x),float(y)] for x,y in points]),("certificate",cert)]:
        (DATA/f"digit-{k}-{part}.json").write_text(json.dumps(data,indent=2)+"\n")
    print(f"Digit {k}: U={float(total):.12g}, L={float(lower):.12g}, ratio={float(total/lower):.8f}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("digits",nargs="*",type=int,help="subset of 2 3 4 6 7 9; default all six")
    args = parser.parse_args()
    digits = args.digits or DIGITS
    if any(k not in DIGITS for k in digits):
        parser.error("supported digits are 2, 3, 4, 6, 7, and 9")
    with tempfile.TemporaryDirectory(prefix="numerals-epas-") as work:
        for k in digits:
            solve(k,Path(work))


if __name__ == "__main__":
    main()
