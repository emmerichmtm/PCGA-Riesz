"""Check a rational lower bound for every ten-point placement on the mesh.

The two positive-definite radial kernels are (a/(a+q))**m, q a squared
distance. All proof operations use integers, including every table entry.
The frozen nonnegative reference weights are numerical suggestions only;
their origin and their sum do not affect validity.
"""

import json
import math
from fractions import Fraction as F

import numpy as np

from five_epas import DATA, bounds, cell_key


def intersects_mesh(lo, hi, mesh):
    """Closed triangle/rectangle overlap by projections on all edge normals."""
    hit = np.zeros(len(lo),dtype=bool)
    for tri in mesh:
        relevant = np.flatnonzero(~hit & np.all(lo <= tri.max(axis=0),axis=1)
                                  & np.all(hi >= tri.min(axis=0),axis=1))
        for edge in np.roll(tri,-1,axis=0)-tri:
            normal = np.array([-edge[1],edge[0]])
            npos, nneg = np.maximum(0,normal), np.minimum(0,normal)
            span = tri @ normal
            smallest = lo[relevant]@npos + hi[relevant]@nneg
            largest = hi[relevant]@npos + lo[relevant]@nneg
            relevant = relevant[(smallest <= span.max()) & (largest >= span.min())]
        hit[relevant] = True
    return hit


def potential_bounds(lo, hi, coords, terms, weight_den, upper=False):
    total = np.zeros(len(lo),dtype=np.int64)
    for coeff,weights,bot,top in terms:
        values = np.zeros(len(lo),dtype=np.int64)
        for j,w in weights:
            if upper:
                delta = np.maximum(0,np.maximum(lo-coords[j],coords[j]-hi))
                near = (delta*delta).sum(axis=1)//10**6
                values += w*top[near]
            else:
                delta = np.maximum(abs(lo-coords[j]),abs(hi-coords[j]))
                far = ((delta*delta).sum(axis=1)+10**6-1)//10**6
                values += w*bot[far]
        rounded = (values+weight_den-1)//weight_den if upper else values//weight_den
        total += coeff*rounded
    return total


def verify(triangles, fine, h, incumbent):
    witness = json.loads((DATA/"ten-kernel-witness.json").read_text())
    atoms = sorted({p for t in triangles for p in t})
    assert h == 1 and all((1000*z).denominator == 1 for p in atoms for z in p)
    coords = np.asarray([[int(1000*x),int(1000*y)] for x,y in atoms],dtype=np.int64)
    cells = np.asarray([cell_key(p,h) for p in fine],dtype=np.int64)
    xmin,xmax = bounds(atoms,0)
    ymin,ymax = bounds(atoms,1)
    # Every optimal pair costs at most the feasible incumbent's total energy.
    qmin = math.floor(1/incumbent)
    qmax = math.ceil((xmax-xmin)**2+(ymax-ymin)**2)
    limit = math.ceil((xmax-xmin+2)**2+(ymax-ymin+2)**2)+2
    weight_den = witness["weight_denominator"]
    coeff_den = witness["coefficient_denominator"]
    kernel_scale = 10**9
    pair_scale = kernel_scale*coeff_den
    n = np.arange(qmin,qmax+1,dtype=np.int64)
    difference = pair_scale//(n+1)
    kernel_bounds = []
    corrections = F(0)
    terms = []
    for kernel in witness["kernels"]:
        a = kernel["a"]
        m = kernel["power"]
        coeff = kernel["coefficient_numerator"]
        assert a > 0 and m > 0 and coeff >= 0
        factor = kernel_scale*a**m
        bot = np.fromiter((factor//(a+i)**m for i in range(limit+1)),dtype=np.int64)
        top = np.fromiter(((factor-1)//(a+i)**m+1 for i in range(limit+1)),dtype=np.int64)
        weights = [(int(j),int(w)) for j,w in kernel["weight_numerators"].items()]
        assert all(0 <= j < len(atoms) and w > 0 for j,w in weights)
        assert sum(w for _,w in weights)*kernel_scale < 2**63
        potential = np.zeros(len(cells),dtype=np.int64)
        reference_upper = 0
        for j,w in weights:
            # The furthest corner encloses every feasible point of the cell.
            d0 = cells*1000 - coords[j]
            delta = np.maximum(abs(d0),abs(d0+1000))
            far = ((delta*delta).sum(axis=1)+10**6-1)//10**6
            potential += w*bot[far]
            for k,v in weights:
                d = coords[j]-coords[k]
                near = int(d@d)//10**6
                reference_upper += w*v*int(top[near])
        minimum = F(int(potential.min()),weight_den*kernel_scale)
        ref_upper = F(reference_upper,weight_den**2*kernel_scale)
        # Positive semidefiniteness applied to the signed measure S - weights.
        lower = 10*minimum - ref_upper/2 - 5
        corrections += F(coeff,coeff_den)*(ref_upper/2+5)
        terms.append((coeff,weights,bot,top))
        # On each [n,n+1] use the smallest 1/q and largest kernel value.
        difference -= coeff*top[n]
        kernel_bounds.append(dict(a=a,power=m,atoms=len(weights),potential_lower=str(minimum),
                                  reference_upper=str(ref_upper),pair_sum_lower=str(lower)))
    constant = F(int(difference.min()),pair_scale)
    # Test the *sum* of potentials on the domain. An atom is a feasible
    # point, so boxes above the smallest upper bound at an atom can be dropped.
    feasible_upper = int(potential_bounds(coords,coords,coords,terms,weight_den,True).min())
    mesh = np.asarray([[[int(1000*x),int(1000*y)] for x,y in t] for t in triangles],dtype=np.int64)
    lo = cells*1000
    widths = [1000,500,250,125]
    subdivisions = []
    for i,width in enumerate(widths):
        if i:
            offsets = np.array([[0,0],[0,width],[width,0],[width,width]])
            lo = (lo[:,None,:]+offsets[None,:,:]).reshape(-1,2)
            lo = lo[intersects_mesh(lo,lo+width,mesh)]
        values = potential_bounds(lo,lo+width,coords,terms,weight_den)
        tested = len(lo)
        keep = values <= feasible_upper
        lo = lo[keep]
        subdivisions.append(dict(width_millipixels=width,tested=tested,retained=len(lo)))
        joint_min = min(feasible_upper,int(values[keep].min())) if len(lo) else feasible_upper
        if not len(lo):
            break
    joint_lower = F(joint_min,pair_scale)
    value = 10*joint_lower - corrections + 45*constant
    return value, dict(method="positive-definite kernel minorant on the continuous triangle union",
                       cells_checked=len(cells),squared_distance_bins=[qmin,qmax],
                       subdivisions=subdivisions,weighted_potential_lower=str(joint_lower),
                       pair_constant_exact=str(constant),kernels=kernel_bounds,
                       lower_exact=str(value),lower=float(value))


def fit_reference_weights():
    """Optional numerical construction; the integer certificate checker uses the archived witness."""
    from scipy.optimize import minimize
    from scipy.spatial.distance import cdist

    mesh = json.loads((DATA/"ten-triangles.json").read_text(),parse_float=F,parse_int=F)
    atoms = np.asarray(sorted({tuple(p) for t in mesh for p in t}),dtype=float)
    q = cdist(atoms,atoms,"sqeuclidean")
    kernels = []
    for a,m,coeff in [(8000,1,14305),(46000,8,16841)]:
        gram = (1+q/a)**(-m)
        start = np.full(len(atoms),1/len(atoms))
        solution = minimize(lambda w:w@gram@w,start,jac=lambda w:2*gram@w,
                            method="SLSQP",bounds=[(0,1)]*len(atoms),
                            constraints=[dict(type="eq",fun=lambda w:w.sum()-1,jac=lambda w:np.ones(len(w)))],
                            options=dict(ftol=1e-12,maxiter=260))
        if not solution.success:
            raise RuntimeError(solution.message)
        weights = {str(i):round(float(v)*100000) for i,v in enumerate(solution.x*10)
                   if round(float(v)*100000)>0}
        kernels.append(dict(a=a,power=m,coefficient_numerator=coeff,weight_numerators=weights))
    return dict(atom_order="lexicographically sorted distinct vertices of data/ten-triangles.json, zero-based",
                weight_denominator=100000,coefficient_denominator=100000000,kernels=kernels)


if __name__ == "__main__":
    print(json.dumps(fit_reference_weights(),indent=2))
