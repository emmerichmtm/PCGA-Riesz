"""Audit the meshes and point placements and export every site in photo pixels."""

import json
import math
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_NAMES = {5:"five", 8:"eight", 10:"ten"}


def cross(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])


def contains(t, p):
    products = [cross(t[i-1], t[i], p) for i in range(3)]
    return min(products) >= 0 or max(products) <= 0


def disjoint_interiors(a, b):
    """The separating-axis test includes touching edges and vertices as disjoint interiors."""
    for tri in (a, b):
        for j in range(3):
            p, q = tri[j-1], tri[j]
            pa = [cross(p,q,x) for x in a]
            pb = [cross(p,q,x) for x in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return True
    return False


def check_mesh(mesh):
    denominator = math.lcm(*(v.denominator for tri in mesh for p in tri for v in p))
    integer = [[tuple(int(c*denominator) for c in p) for p in t] for t in mesh]
    boxes = [(min(p[0] for p in t),max(p[0] for p in t),
              min(p[1] for p in t),max(p[1] for p in t)) for t in integer]
    if any(cross(*t)==0 for t in integer):
        raise ValueError("Zero-area mesh face")
    for i,j in combinations(range(len(integer)),2):
        a,b,c,d = boxes[i]
        e,f,g,h = boxes[j]
        if a<f and e<b and c<h and g<d and not disjoint_interiors(integer[i],integer[j]):
            raise ValueError(f"Mesh faces {i} and {j} have overlapping interiors")


def original_coordinates(k, point, info):
    x,y = point
    if k==10:
        return x,y
    if k==5:
        # The first original pixel center maps onto the center of the three
        # enlarged pixels (index 1). The upright crop was enlarged as an image.
        return (1918-x)/3,(1948-y)/3
    if k==8:
        # In this experiment numerical mesh coordinates were multiplied by 3.
        return 1129-x/3,341-y/3
    _,_,right,bottom = info[str(k)]["original_crop"]
    return right-1-x,bottom-1-y


def energy(points):
    return sum((1/((x-u)**2+(y-v)**2) for (x,y),(u,v) in combinations(points,2)),F(0))


def read_result(k):
    directory = ROOT/"data"
    tri, pts, cert = (f"digit-{k}-{name}.json" for name in ("triangles","points","certificate"))
    if k in REFERENCE_NAMES:
        name = REFERENCE_NAMES[k]
        directory = ROOT/"reference/data"
        tri, pts, cert = (f"{name}-triangles.json",f"{name}-epas-points.json",f"{name}-epas-certificate.json")
    mesh = json.loads((directory/tri).read_text(),parse_int=F,parse_float=F)
    return mesh,json.loads((directory/pts).read_text()),json.loads((directory/cert).read_text())


def run():
    info = json.loads((ROOT/"data/mesh-info.json").read_text())
    result = {}
    for k in range(1,11):
        mesh, displayed, cert = read_result(k)
        check_mesh(mesh)
        points = [tuple(map(F,p)) for p in cert["refined_points_exact"]]
        if len(set(points))!=k or len(displayed)!=k or len(mesh)!=cert["triangles"]:
            raise ValueError(f"{k}: cardinality mismatch")
        if any(not any(contains(t,p) for t in mesh) for p in points):
            raise ValueError(f"{k}: infeasible point")
        for p,q in zip(points,displayed):
            if any(abs(float(a)-b)>1e-7 for a,b in zip(p,q)):
                raise ValueError(f"{k}: saved decimal and exact coordinates disagree")
        value = energy(points)
        if value != F(cert["exact_refined_energy"]):
            raise ValueError(f"{k}: inconsistent energy")
        if k==1:
            areas = [abs(cross(*t))/2 for t in mesh]
            center = tuple(sum(a*sum(p[j] for p in t) for a,t in zip(areas,mesh))
                           /(3*sum(areas)) for j in range(2))
            if center!=points[0] or F(cert["area_exact"])!=sum(areas) or value!=0:
                raise ValueError("The single site must be the mesh area centroid")
        else:
            lower_key = {5:"certified_lower_exact",8:"geometric_lower_exact"}.get(k,"continuous_lower_exact")
            lower = F(cert[lower_key])
            reduced = F(cert["exact_reduced_energy"])
            if not 0<lower<=value<=reduced<=(1+F(str(cert["epsilon"])))*lower:
                raise ValueError(f"{k}: invalid continuous interval or approximation factor")
            groups = cert["refinement"] if "refinement" in cert else [{"sweeps":cert["sweeps"]}]
            prior = reduced
            for stage in groups:
                sweeps = stage["sweeps"]
                if not sweeps or sweeps[-1]["moves"] != 0:
                    raise ValueError(f"{k}: incomplete fixed-cell sweep")
                for sweep in sweeps:
                    current = F(sweep["exact"])
                    if current>prior or (current==prior)!=(sweep["moves"]==0):
                        raise ValueError(f"{k}: inconsistent sweep log")
                    prior = current
            if prior!=value:
                raise ValueError(f"{k}: last sweep and published energy disagree")
            if k==2:
                vertices = {tuple(p) for tri in mesh for p in tri}
                diam2 = max((x-u)**2+(y-v)**2 for (x,y),(u,v) in combinations(vertices,2))
                if value!=1/diam2 or lower!=value:
                    raise ValueError("The two sites must attain the continuous mesh diameter")
        original = [original_coordinates(k,p,info) for p in points]
        if energy(original) != value*(9 if k in (5,8) else 1):
            raise ValueError(f"{k}: coordinate conversion changed the energy scale")
        result[str(k)] = [[round(float(x),9),round(float(y),9)] for x,y in original]
        print(f"{k}: {len(mesh)} non-overlapping triangles and {k} feasible sites")
    (ROOT/"data/points-original-photo.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    run()
