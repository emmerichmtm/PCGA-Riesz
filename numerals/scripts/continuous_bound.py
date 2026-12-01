"""An independently checkable lower bound on continuous inverse-square energy.

The vertex weights and nonnegative kernel coefficients are fitted in floating
point. The separate verifier uses rational geometry and integer enclosures only.
Its signed-measure inequality is recorded in the report.
"""
from fractions import Fraction as F
from itertools import combinations
import math

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist


COORD_SCALE = 4096
KERNEL_SCALE = 10**8
WEIGHT_DEN = 100000
COEFF_DEN = 100000


def _exact(value):
    return value if isinstance(value, F) else F(str(value))


def _geometry(triangles):
    """Translate to the origin and rescale dyadically for bounded integer tables."""
    mesh = [[tuple(map(_exact,p)) for p in t] for t in triangles]
    atoms = sorted({p for t in mesh for p in t})
    origin = tuple(min(p[i] for p in atoms) for i in range(2))
    span = max(max(p[i] for p in atoms)-origin[i] for i in range(2))
    if not span:
        raise ValueError("An energy domain needs at least two distinct points")
    unit = F(1)
    while span > 200*unit:
        unit *= 2
    while span <= 100*unit:
        unit /= 2
    index = {p:i for i,p in enumerate(atoms)}
    faces = np.array([[index[p] for p in t] for t in mesh],dtype=np.int64)
    scaled = [tuple((p[j]-origin[j])/unit for j in range(2)) for p in atoms]
    lo = np.array([[math.floor(z*COORD_SCALE) for z in p] for p in scaled],dtype=np.int64)
    hi = np.array([[math.ceil(z*COORD_SCALE) for z in p] for p in scaled],dtype=np.int64)
    diameter2 = max(sum((a-b)**2 for a,b in zip(p,q)) for p,q in combinations(scaled,2))
    return faces,scaled,lo,hi,unit,diameter2


def _simplex_equilibrium(gram):
    """Mass transfers on the simplex supply a proposal for the proof."""
    w = np.zeros(len(gram))
    w[0] = 1
    potential = gram[0].copy()
    for _ in range(1800):
        receive = int(np.argmin(potential))
        donate = int(np.argmax(np.where(w>1e-13,potential,-np.inf)))
        gap = potential[donate]-potential[receive]
        if gap < 5e-7:
            break
        curvature = 2*(1-gram[donate,receive])
        if curvature <= 0:
            break
        mass = min(w[donate],gap/curvature)
        w[donate] -= mass
        w[receive] += mass
        potential += mass*(gram[receive]-gram[donate])
    return w


def _fit(geom,k,incumbent):
    faces,atoms,lo,hi,unit,diameter2 = geom
    xy = np.array(atoms,dtype=float)
    ds = cdist(xy,xy,"sqeuclidean")
    tris = xy[faces]
    probes = np.concatenate([(i*tris[:,0]+j*tris[:,1]+(4-i-j)*tris[:,2])/4
                             for i in range(5) for j in range(5-i)])
    probe_ds = cdist(probes,xy,"sqeuclidean")
    pairs = math.comb(k,2)
    scaled_energy = float(incumbent*unit**2)
    harmonic = pairs/scaled_energy
    ref = math.ceil(diameter2)
    t = np.geomspace(1/scaled_energy,ref,1250)
    specs,bases,values = [],[],[]
    for power in (1,2,4,8):
        for fraction in (0.12,0.25,0.45,0.8,1.4,2.4):
            a = max(1,round(harmonic*fraction*power))
            gram = (1+ds/a)**(-power)
            w = _simplex_equilibrium(gram)*k
            use = w>0.5/WEIGHT_DEN
            occupied = np.flatnonzero(use)
            w = np.rint(w[use]*WEIGHT_DEN).astype(np.int64)
            weights = w/WEIGHT_DEN
            potentials = np.einsum("ij,j->i",(1+probe_ds[:,use]/a)**(-power),weights)
            reference = np.einsum("i,ij,j->",weights,gram[np.ix_(use,use)],weights)
            bound = k*potentials.min() - reference/2 - k/2
            specs.append(dict(a=a,power=power,
                              weights=[[int(i),int(v)] for i,v in zip(occupied,w)]))
            bases.append((1+t/a)**(-power))
            values.append(bound)
    # Refit the minorant constant exactly on all squared distances in verify().
    mat=np.vstack([*bases,np.ones(len(t))]).T
    result=linprog(-np.array([*values,pairs]),A_ub=mat,b_ub=ref/t,
                   bounds=[(0,250)]*len(values)+[(None,None)],method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    selected=[]
    for spec,c in zip(specs,result.x[:-1]):
        numerator=round(float(c)*COEFF_DEN)
        if numerator>0:
            selected.append(dict(**spec,coefficient=numerator))
    return selected


def _potential(lo,hi,terms,atom_lo,atom_hi,upper):
    values = np.zeros(len(lo),dtype=np.int64)
    for coefficient,weights,down,up in terms:
        potential = np.zeros(len(lo),dtype=np.int64)
        for i,w in weights:
            if upper:
                delta = np.maximum(0,np.maximum(lo-atom_hi[i],atom_lo[i]-hi))
                dist = np.sum(delta*delta,axis=1)//COORD_SCALE**2
                potential += w*up[dist]
            else:
                delta = np.maximum(abs(lo-atom_hi[i]),abs(hi-atom_lo[i]))
                dist = (np.sum(delta*delta,axis=1)+COORD_SCALE**2-1)//COORD_SCALE**2
                potential += w*down[dist]
        rounded = (potential+WEIGHT_DEN-1)//WEIGHT_DEN if upper else potential//WEIGHT_DEN
        values += coefficient*rounded
    return values


def _children(tris,upper):
    """Enclose all four midpoint subtriangles, including shared edges."""
    mids = (tris+np.roll(tris,-1,axis=1)+(1 if upper else 0))//2
    parts = [np.stack((tris[:,j],mids[:,j],mids[:,(j-1)%3]),axis=1) for j in range(3)]
    return np.concatenate([*parts,mids])


def _verify(geom,k,incumbent,witness):
    faces,atoms,lo,hi,unit,d2 = geom
    k=int(k)
    pairs = math.comb(k,2)
    ref=math.ceil(d2)
    start = math.floor(1/(incumbent*unit**2))
    # A positive first bin at zero has the same finite lower endpoint 1/(0+1).
    bins=np.arange(start,ref+1,dtype=np.int64)
    scale=KERNEL_SCALE*COEFF_DEN
    diff=np.array([(ref*scale)//(int(n)+1) for n in bins],dtype=np.int64)
    delta=hi.max(axis=0)-lo.min(axis=0)+8
    limit=(int(delta@delta)+COORD_SCALE**2-1)//COORD_SCALE**2+3
    correction=F(0)
    terms=[]
    if sum(int(s["coefficient"]) for s in witness)*max(k+1,2)*KERNEL_SCALE >= 2**61:
        raise ValueError("Certificate coefficients exceed the integer checker range")
    for spec in witness:
        a,p,c=int(spec["a"]),int(spec["power"]),int(spec["coefficient"])
        weights=[(int(i),int(w)) for i,w in spec["weights"]]
        if a<=0 or not 1<=p<=12 or c<=0 or not weights or any(i<0 or i>=len(atoms) or w<=0 for i,w in weights):
            raise ValueError("Invalid kernel witness")
        mass=sum(w for _,w in weights)
        if mass>WEIGHT_DEN*(k+1) or mass*KERNEL_SCALE>=2**61:
            raise ValueError("Reference weights exceed the integer checker range")
        num=KERNEL_SCALE*a**p
        down=np.fromiter((num//(a+i)**p for i in range(limit+1)),dtype=np.int64)
        up=np.fromiter(((num-1)//(a+i)**p+1 for i in range(limit+1)),dtype=np.int64)
        diff -= c*up[bins]
        quadratic=0
        for i,w in weights:
            for j,v in weights:
                dd = np.maximum(0,np.maximum(lo[i]-hi[j],lo[j]-hi[i]))
                near=int(dd@dd)//COORD_SCALE**2
                quadratic += w*v*int(up[near])
        correction += F(c,COEFF_DEN)*(F(quadratic,WEIGHT_DEN**2*KERNEL_SCALE)+k)/2
        terms.append((c,weights,down,up))
    constant=F(int(diff.min()),scale)
    if not terms:
        return F(pairs,1)/(ref*unit**2),dict(pair_constant=str(constant),rounds=[])
    tri_lo,tri_hi=lo[faces],hi[faces]
    # Barycentric probes are feasible, so their upper potential bounds allow
    # the removal of any triangle whose lower bound is larger.
    probe_lo,probe_hi=[],[]
    for i in range(5):
        for j in range(5-i):
            n=4-i-j
            probe_lo.append((i*tri_lo[:,0]+j*tri_lo[:,1]+n*tri_lo[:,2])//4)
            probe_hi.append((i*tri_hi[:,0]+j*tri_hi[:,1]+n*tri_hi[:,2]+3)//4)
    attainable=int(_potential(np.concatenate(probe_lo),np.concatenate(probe_hi),terms,lo,hi,True).min())
    rounds=[]
    for level in range(9):
        lower=_potential(tri_lo.min(axis=1),tri_hi.max(axis=1),terms,lo,hi,False)
        allowed=lower<=attainable
        min_potential=min(attainable,int(lower.min()))
        count=int(allowed.sum())
        rounds.append(dict(level=level,triangles=len(lower),retained=count,minimum_numerator=min_potential))
        if not count or count*4>60000 or level==8:
            break
        tri_lo=_children(tri_lo[allowed],False)
        tri_hi=_children(tri_hi[allowed],True)
    lower_energy=(pairs*constant+k*F(min_potential,scale)-correction)/(ref*unit**2)
    return lower_energy,dict(pair_constant=str(constant),check_scale=scale,
                             normalization_squared=str(ref*unit**2), squared_distance_bins=[start,ref],
                             weighted_potential_lower=str(F(min_potential,scale)),
                             reference_correction_upper=str(correction),rounds=rounds)


def verify_witness(triangles,k,incumbent,witness):
    """Independently recheck the integer certificate without refitting."""
    geom=_geometry(triangles)
    simple=F(math.comb(k,2),1)/(geom[-1]*geom[-2]**2)
    if not witness:
        return simple
    lower,_=_verify(geom,k,_exact(incumbent),witness)
    return max(simple,lower)


def certify(triangles,k,incumbent):
    """Return an exact continuous lower bound and its reproducible evidence."""
    geom=_geometry(triangles)
    incumbent=_exact(incumbent)
    pairs=math.comb(k,2)
    diameter2=geom[-1]*geom[-2]**2
    elementary=F(pairs,1)/diameter2
    witness=[] if k==2 else _fit(geom,k,incumbent)
    if witness:
        kernel,verification=_verify(geom,k,incumbent,witness)
    else:
        kernel,verification=elementary,{}
    value=max(elementary,kernel)
    if not 0<value<=incumbent:
        raise ArithmeticError("Inconsistent feasible upper and continuous lower bounds")
    proof=dict(method="diameter and positive-definite radial-kernel minorant",
               diameter_squared=str(diameter2),diameter_lower=str(elementary),
               kernel_lower=str(kernel),lower_exact=str(value),lower=float(value),
               kernel_witness=witness,weight_denominator=WEIGHT_DEN,coefficient_denominator=COEFF_DEN,
               atom_order="lexicographically sorted distinct mesh vertices, zero based",
               verification=verification)
    return value,proof
