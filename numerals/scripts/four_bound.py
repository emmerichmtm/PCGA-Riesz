"""Exact enclosures and feasible four-site witnesses on a continuous triangle union."""

import math
from fractions import Fraction as F
from itertools import combinations, product

import numpy as np


PAIRS = tuple(combinations(range(4),2))
LEFT, RIGHT = map(list,zip(*PAIRS))
CORNERS = np.asarray(list(product(range(3),repeat=4)))
SCALE = 2**52
RELATIVE_TOLERANCE = F(1,10**6)


def choose_vertices(points):
    """Floating scores only select a feasible starting tuple."""
    diff = points[:,None,:]-points[None,:,:]
    d2 = (diff*diff).sum(axis=2)
    np.fill_diagonal(d2,1)
    cost = 1/d2
    n = len(points)
    best = math.inf
    for a in range(n-3):
        for b in range(a+1,n-2):
            c,d = np.triu_indices(n-b-1,k=1)
            c += b+1
            d += b+1
            values = cost[a,b]+cost[a,c]+cost[a,d]+cost[b,c]+cost[b,d]+cost[c,d]
            j = np.argmin(values)
            if values[j] < best:
                best = values[j]
                ids = (a,b,c[j],d[j])
    return points[list(ids)]


def exact_energy(sites,scale):
    return sum(F(scale**2,int(d@d)) for d in sites[LEFT]-sites[RIGHT])


def initial_products(mesh,upper,scale):
    """Account for every triangle multiset, including repeated triangles."""
    n = len(mesh)
    far2 = np.zeros((n,n),dtype=np.int64)
    for a,b in product(range(3),repeat=2):
        diff = mesh[:,None,a,:]-mesh[None,:,b,:]
        far2 = np.maximum(far2,(diff*diff).sum(axis=2))
    if far2.min() <= 0:
        raise ValueError("Expected nondegenerate triangles")
    floor_cost = SCALE//far2
    threshold = math.ceil(upper*SCALE/scale**2)
    all_c,all_d = np.triu_indices(n)
    remaining = []
    for a in range(n):
        for b in range(a,n):
            c,d = all_c[all_c>=b], all_d[all_c>=b]
            scores = (floor_cost[a,b]+floor_cost[a,c]+floor_cost[a,d]
                      +floor_cost[b,c]+floor_cost[b,d]+floor_cost[c,d])
            kept = scores <= threshold
            remaining.extend((a,b,int(i),int(j)) for i,j in zip(c[kept],d[kept]))
    return remaining


def warm_start(triangles):
    """Return (four rational sites, global lower bound, JSON proof details).

    For each product of four closed triangles, 1/q >= 2/t - q/t²
    makes a jointly concave lower surrogate, minimized at a product vertex.
    An unresolved product is bisected along its longest constituent edge.
    """
    vertices = sorted({tuple(F(v) for v in p) for tri in triangles for p in tri})
    unit = math.lcm(*(v.denominator for p in vertices for v in p))
    origin = tuple(min(p[i] for p in vertices) for i in range(2))
    integer_points = [[int((p[i]-origin[i])*unit) for i in range(2)] for p in vertices]
    max_coord = max(max(p) for p in integer_points)
    lift = 2**min(20,((2**29)//max_coord).bit_length()-1) if 0 < max_coord <= 2**29 else 0
    if lift < 1:
        raise ValueError("Four-site coordinates exceed the exact int64 geometry range")
    points = np.asarray(integer_points,dtype=np.int64)
    ids = {p:i for i,p in enumerate(vertices)}
    mesh = points[[[ids[tuple(p)] for p in tri] for tri in triangles]]
    seed = choose_vertices(points)
    initial = exact_energy(seed,unit)
    def fractions(sites,denominator):
        return sorted(tuple(F(int(p[i]),denominator)+origin[i] for i in range(2)) for p in sites)
    vertex_seed = fractions(seed,unit)
    tuples = initial_products(mesh,initial,unit)
    den = unit*lift
    den2 = den*den
    tree = [(lift*mesh[list(t)],0) for t in tuples]
    upper = initial
    best = seed*lift
    target = upper*(1-RELATIVE_TOLERANCE)
    limited_lower = initial
    visited = splits = limited = improvements = maxdepth = 0
    while tree:
        tri,depth = tree.pop()
        visited += 1
        maxdepth = max(maxdepth,depth)
        positions = tri[np.arange(4)[None,:],CORNERS,:]
        delta = positions[:,LEFT,:]-positions[:,RIGHT,:]
        distances = (delta*delta).sum(axis=2)
        far = distances.max(axis=0).tolist()
        if 0 in far:
            continue
        lower = sum(F(den2,r) for r in far)
        if lower >= target:
            continue
        feasible = np.flatnonzero(np.all(distances>0,axis=1))
        if len(feasible):
            # A float only chooses which actual corner will supply t. The
            # improved energy and every bound on the full product are exact.
            idx = feasible[np.argmin((1/distances[feasible]).sum(axis=1))]
            ref = distances[idx].tolist()
            value = sum(F(den2,r) for r in ref)
            if value < upper:
                upper = value
                best = positions[idx].copy()
                improvements += 1
                target = upper*(1-RELATIVE_TOLERANCE)
            common = math.lcm(*(r*r for r in ref))
            weights = [common//(r*r) for r in ref]
            constant = 2*sum(common//r for r in ref)
            maximum = max(sum(w*q for w,q in zip(weights,row)) for row in distances.tolist())
            lower = max(lower,F(den2*(constant-maximum),common))
            if lower >= target:
                continue
        diffs = tri[:,[1,2,0]]-tri
        lengths = (diffs*diffs).sum(axis=2)
        j,a = np.unravel_index(np.argmax(lengths),lengths.shape)
        b = (a+1)%3
        doubled_midpoint = tri[j,a]+tri[j,b]
        if np.any(doubled_midpoint%2):
            # A fully valid, potentially weaker interval at the precision limit.
            limited_lower = min(limited_lower,lower)
            limited += 1
            continue
        midpoint = doubled_midpoint//2
        for vertex in (a,b):
            child = tri.copy()
            child[j,vertex] = midpoint
            tree.append((child,depth+1))
        splits += 1
    assert visited == len(tuples)+2*splits
    sites = fractions(best,den)
    lower = min(limited_lower,target)
    total = math.comb(len(mesh)+3,4)
    encode = lambda sites:[[str(v) for v in p] for p in sites]
    return sites,lower,dict(method="continuous four-triangle products with rational concave tangents",
                            triangle_multisets=total,initial_integer_exclusions=total-len(tuples),
                            initial_survivors=len(tuples),tree_states=visited,bisections=splits,
                            max_depth=maxdepth,precision_limited_states=limited,
                            integer_screen_scale=SCALE,coordinate_scale=den,
                            relative_bracket_target=str(RELATIVE_TOLERANCE),integer_vertex_seed=encode(vertex_seed),
                            initial_vertex_energy_exact=str(initial),incumbent_updates=improvements,
                            witness_sites=encode(sites),witness_energy_exact=str(upper),lower_exact=str(lower))
