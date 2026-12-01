"""Exact continuous certificate for three inverse-square sites on a triangle union."""

import math
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product


def determinant(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def boundary_edges(triangles):
    """Remove only shared edges with verified triangles on opposite sides."""
    sides = defaultdict(list)
    for triangle in triangles:
        tri = tuple(tuple(Fraction(x) for x in p) for p in triangle)
        if len(tri) != 3 or determinant(*tri) == 0:
            raise ValueError("The three-site proof requires nondegenerate triangles")
        for i in range(3):
            a,b = sorted((tri[i],tri[(i+1)%3]))
            sides[(a,b)].append(determinant(a,b,tri[(i+2)%3]))
    edges = []
    for edge, orientations in sorted(sides.items()):
        if len(orientations) == 1:
            edges.append(edge)
        elif len(orientations) != 2 or orientations[0]*orientations[1] >= 0:
            raise ValueError("A shared mesh edge must have opposite incident triangle orientations")
    if not edges:
        raise ValueError("The mesh has no boundary edges")
    # An open shared edge has a neighborhood on both sides. At a vertex with
    # only shared edges, intersect its incident triangle sectors with a small
    # circle. Every arc endpoint has sectors on both sides, so these closed
    # arcs cover the entire circle. Such a vertex is interior as well.
    return edges


def squared_distance(p, q):
    return (p[0]-q[0])**2 + (p[1]-q[1])**2


def pair_squares(sites):
    return tuple(squared_distance(a,b) for a,b in combinations(sites,2))


def midpoint(edge):
    return tuple((a+b)/2 for a,b in zip(*edge))


def verify(triangles, upper):
    """Return a rational global lower bound from boundary segment triples.

    An interior site can move normally away from the line through the other
    two sites, increasing both pair distances. If it lies on the line, either
    normal direction works. Thus a minimizer consists of boundary sites.

    For a positive reference squared distance r, 1/q >= 2/r - q/r**2.
    The sum of these tangent functions is jointly concave in the three site
    positions. Its minimum on three segments is attained at one of their
    eight endpoint configurations, including coinciding corners in the
    surrogate calculation. Collisions have infinite actual energy.
    """
    edges = boundary_edges(triangles)
    upper = Fraction(upper)
    if upper <= 0:
        raise ValueError("A feasible positive three-site energy is required")
    scale = 2**60
    cutoff = math.ceil(scale*upper)
    far = [[max(squared_distance(a,b) for a,b in product(e,f)) for f in edges] for e in edges]
    scores = [[math.floor(scale/q) for q in row] for row in far]
    lower = upper
    screened = passed_separate = passed_tangent = inconclusive = 0
    for i,j,k in combinations_with_replacement(range(len(edges)),3):
        if scores[i][j] + scores[i][k] + scores[j][k] > cutoff:
            screened += 1
            continue
        bound = 1/far[i][j] + 1/far[i][k] + 1/far[j][k]
        if bound >= upper:
            passed_separate += 1
            continue
        segments = (edges[i], edges[j], edges[k])
        corners = [pair_squares(sites) for sites in product(*segments)]
        finite = [q for q in corners if all(q)]
        references = [pair_squares(tuple(map(midpoint,segments)))]
        if finite:
            references.insert(0,min(finite,key=lambda row:sum(1/q for q in row)))
        for ref in references:
            if not all(ref):
                continue
            weights = [1/q**2 for q in ref]
            maximum = max(sum(w*q for w,q in zip(weights,row)) for row in corners)
            tangent = 2*sum(1/q for q in ref) - maximum
            bound = max(bound,tangent)
            if bound >= upper:
                break
        if bound >= upper:
            passed_tangent += 1
        else:
            inconclusive += 1
            lower = min(lower,bound)
    total = math.comb(len(edges)+2,3)
    assert screened + passed_separate + passed_tangent + inconclusive == total
    return lower, dict(method="boundary edge triples with exact concave tangent bounds",
                       boundary_edges=len(edges),edge_triples_with_repetition=total,
                       integer_screened=screened,integer_scale=scale,
                       exact_separate_bounds=passed_separate,exact_tangent_bounds=passed_tangent,
                       remaining_below_incumbent=inconclusive,lower_exact=str(lower),
                       matches_feasible_upper=(lower==upper))
