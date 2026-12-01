"""Trace the seven new numeral domains in upright, native photo pixels."""
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.path import Path as PolygonPath
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import Delaunay


ROOT = Path(__file__).resolve().parents[1]
# Half-open pixel crops in the full photograph after its 180-degree rotation.
UPRIGHT_CROPS = {1:(20,37,195,310), 2:(187,32,459,380), 3:(472,70,679,335),
                 4:(686,10,901,256), 6:(0,326,191,641), 7:(204,392,412,685), 9:(666,258,906,576)}
INTERIOR_SAMPLES = {1:12,2:18,3:16,4:16,6:16,7:16,9:18}


def digit_mask(k, image):
    """Color predicates also admit dark decorative ink of the same hue."""
    r,g,b = np.asarray(image,dtype=np.int16).transpose(2,0,1)
    if k==1:
        ink=(r-g>20)&(b-g>5)
    elif k==2:
        ink=(b-r>15)&(b-g>10)
    elif k==3:
        ink=(g-r>8)&(g-b>3)
    elif k==4:
        ink=(b-r>13)&(g-r>9)
    elif k==6:
        ink=(b-g>7)&(b-r>2)&(b>=21)
    elif k==7:
        ink=(r-g>21)&(g-b>8)&(r-b>36)
    elif k==9:
        ink=(r-g>29)&(g-b>22)&(r-b>61)
    else:
        raise ValueError(k)
    # Pad by replication so the truncated 6 retains visible ink up to x=0.
    padded=np.pad(ink,4,mode='edge')
    closed=ndimage.binary_closing(padded,structure=np.ones((3,3)),iterations=2)[4:-4,4:-4]
    components,n=ndimage.label(closed)
    sizes=np.bincount(components.ravel())
    if n==0:
        raise ValueError("No colored stroke in crop")
    mask=components==sizes[1:].argmax()+1
    holes,n=ndimage.label(ndimage.binary_fill_holes(mask)&~mask)
    sizes=np.bincount(holes.ravel())
    # Small isolated photographic gaps occupy fewer than 250 native pixels.
    for i in range(1,n+1):
        if sizes[i]<250: mask[holes==i]=True
    return mask


def shoelace(ring):
    x,y=ring.T
    return np.sum(x*np.roll(y,-1)-y*np.roll(x,-1))/2


def simplify(points, tol):
    if len(points)<3:
        return points
    a,b=points[0],points[-1]
    d=b-a
    t=np.clip((points-a)@d/(d@d),0,1) if d@d else np.zeros(len(points))
    dist=np.linalg.norm(points-a-t[:,None]*d,axis=1)
    j=dist.argmax()
    if dist[j]<=tol: return points[[0,-1]]
    return np.vstack((simplify(points[:j+1],tol)[:-1],simplify(points[j:],tol)))


def polygon_ring(contour, width, height):
    p=contour[:-1]
    start=np.lexsort((p[:,0],p[:,1]))[0]
    p=np.roll(p,-start,axis=0)
    opposite=np.linalg.norm(p-p[0],axis=1).argmax()
    p=np.vstack((simplify(p[:opposite+1],1.35)[:-1],simplify(np.vstack((p[opposite:],p[0])),1.35)[:-1]))
    out=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        count=max(1,int(np.ceil(np.linalg.norm(a-b)/16)))
        for step in range(count):
            q=np.round(np.clip(a+(b-a)*step/count,(0,0),(width-1,height-1))*4)/4
            if not out or not np.array_equal(q,out[-1]):out.append(q)
    if np.array_equal(out[-1],out[0]):out.pop()
    return np.asarray(out)


def contours(mask):
    # Pixel centers are integers. A zero-padded raster closes contours at frame edges.
    ax=Figure().subplots()
    segments=ax.contour(np.pad(mask.astype(float),1),levels=[0.5]).allsegs[0]
    segments=sorted((s-1 for s in segments),key=lambda s:abs(shoelace(s)),reverse=True)
    return [polygon_ring(s,mask.shape[1],mask.shape[0]) for s in segments]


def restored_six(visible):
    """Complete only the missing contours, leaving measured arcs in place."""
    # Coordinates below are relative to the original visible 191 x 315 crop.
    # The interpolation record is retained separately for the report diagram.
    ax=Figure().subplots()
    boundary=max(ax.contour(np.pad(visible.astype(float),1),levels=[0.5]).allsegs[0],
                 key=lambda s:abs(shoelace(s)))[:-1]-1
    def observed(start,end):
        i=np.sum((boundary-start)**2,axis=1).argmin()
        j=np.sum((boundary-end)**2,axis=1).argmin()
        return boundary[i:j+1] if i<=j else np.vstack((boundary[i:],boundary[:j+1]))
    def bezier(a,b,c,d):
        controls=np.asarray([a,b,c,d])
        t=np.linspace(0,1,max(3,int(np.ceil(np.linalg.norm(np.diff(controls,axis=0),axis=1).sum()))))[:,None]
        q=1-t
        return q**3*controls[0]+3*q*q*t*controls[1]+3*q*t*t*controls[2]+t**3*controls[3]
    outer_right=observed((160,23),(1,284))
    outer_shoulder=observed((1,77),(44,26))
    counter=observed((55,238),(35,207))
    # At y≈190 the visible right-hand stroke is about 65 px thick. The
    # outermost inferred left x=-33 gives a comparable thickness relative
    # to the observed left edge of the inner opening (x≈35).
    mid=np.array([-33.,208.])
    left=np.vstack((bezier(outer_right[-1],(-21,269),(-34,242),mid)[:-1],
                    bezier(mid,(-32,163),(-22,113),outer_shoulder[0])))
    cap=bezier(outer_shoulder[-1],(78,2),(132,-6),outer_right[0])
    inner_join=bezier(counter[-1],(33,222),(41,235),counter[0])
    offset=np.array([58,14],dtype=int)
    segments=[('outer','observed',outer_right),('outer','inferred',left),
              ('outer','observed',outer_shoulder),('outer','inferred',cap),
              ('counter','observed',counter),('counter','inferred',inner_join)]
    rings=[np.vstack([p[:-1]+offset for name,kind,p in segments if name==ring]) for ring in ['outer','counter']]
    size=(249,329)
    xx,yy=np.meshgrid(np.arange(size[0]),np.arange(size[1]))
    query=np.column_stack((xx.ravel(),yy.ravel()))
    mask=(PolygonPath(rings[0]).contains_points(query)&~PolygonPath(rings[1]).contains_points(query)).reshape(xx.shape)
    clean=[polygon_ring(np.vstack((r,r[0])),*size) for r in rings]
    record=dict(
        method="Keep three measured arcs, complete missing outer-left and top arcs and the short lower-left counter arc with cubic Beziers.",
        measured_upright_full_crop=list(UPRIGHT_CROPS[6]),expanded_upright_full_crop=[-58,312,191,641],
        measured_crop_offset=offset.tolist(),coordinate_frame="expanded upright native pixels, x right and y down",
        controls_in_measured_crop=[[outer_right[-1].tolist(),[-21,269],[-34,242],mid.tolist()],
                                   [mid.tolist(),[-32,163],[-22,113],outer_shoulder[0].tolist()],
                                   [outer_shoulder[-1].tolist(),[78,2],[132,-6],outer_right[0].tolist()],
                                   [counter[-1].tolist(),[33,222],[41,235],counter[0].tolist()]],
        segments=[dict(ring=name,kind=kind,points=np.round(p+offset,3).tolist()) for name,kind,p in segments],
        limitation="Curve interiors in occluded and off-photograph regions are inferred. The rendered positions and certificate apply to this completed polygon.")
    return mask,clean,record


def make_mesh(k,mask,rings=None):
    if rings is None:
        rings=contours(mask)
    boundary=np.vstack(rings)
    distance=ndimage.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    yy,xx=np.nonzero(distance>=6)
    cloud=np.column_stack((xx,yy))[::6]
    scores=np.full(len(cloud),np.inf)
    for p in boundary:
        scores=np.minimum(scores,np.sum((cloud-p)**2,axis=1))
    interior=[]
    for _ in range(INTERIOR_SAMPLES[k]):
        p=cloud[scores.argmax()]
        interior.append(p)
        scores=np.minimum(scores,np.sum((cloud-p)**2,axis=1))
    for attempt in range(12):
        vertices=np.vstack([*rings,interior])
        delaunay=Delaunay(vertices).simplices
        centers=vertices[delaunay].mean(axis=1)
        keep=PolygonPath(rings[0]).contains_points(centers)
        for hole in rings[1:]:
            keep &= ~PolygonPath(hole).contains_points(centers)
        faces=delaunay[keep]
        edges=Counter(tuple(sorted((int(a),int(b)))) for f in faces for a,b in zip(f,np.roll(f,-1)))
        boundary_edges={edge for edge,count in edges.items() if count==1}
        prescribed=set()
        offset=0
        for ring in rings:
            prescribed.update(tuple(sorted((offset+i,offset+(i+1)%len(ring)))) for i in range(len(ring)))
            offset+=len(ring)
        if prescribed==boundary_edges:
            break
        # Split a missing constrained edge, then recompute. Both resulting edges
        # are included in all subsequent topology and area checks.
        missing=prescribed-boundary_edges
        fixed=[]; offset=0; changes=0
        for ring in rings:
            pts=[]
            for i,a in enumerate(ring):
                j=(i+1)%len(ring); b=ring[j];pts.append(a)
                if tuple(sorted((offset+i,offset+j))) in missing:
                    mid=np.round((a+b)*2)/4
                    if not (np.array_equal(a,mid) or np.array_equal(mid,b)):
                        pts.append(mid);changes+=1
            fixed.append(np.asarray(pts)); offset+=len(ring)
        if changes==0:raise ValueError(f"{k}: cannot recover boundary")
        rings=fixed
    else:raise ValueError(f"{k}: failed to triangulate")
    assert set(edges.values())<={1,2}
    assert len(set(faces.ravel()))-len(edges)+len(faces)==2-len(rings)
    triangles=vertices[faces].copy()
    for t in triangles:
        if shoelace(t)<0:t[[1,2]]=t[[2,1]]
    # Canonical orientation and order remove arbitrary Delaunay face ordering.
    ordered=[]
    for tri in triangles:
        i=np.lexsort((tri[:,1],tri[:,0]))[0]
        ordered.append(np.roll(tri,-i,axis=0).tolist())
    triangles=np.asarray(sorted(ordered))
    mesh_area=sum(shoelace(t) for t in triangles)
    ring_area=abs(shoelace(rings[0]))-sum(abs(shoelace(r)) for r in rings[1:])
    assert mesh_area==ring_area and np.all(triangles*4==np.round(triangles*4))
    # Evaluate at native pixel centers rather than rounded outline pixels.
    indices=np.indices(mask.shape)
    query=indices[::-1].reshape(2,-1).T
    fill=PolygonPath(rings[0]).contains_points(query,radius=1e-7)
    for hole in rings[1:]:fill &= ~PolygonPath(hole).contains_points(query,radius=-1e-7)
    fill=fill.reshape(mask.shape)
    info=dict(triangles=len(triangles),vertices=len(set(faces.ravel())),edges=len(edges),
              holes=len(rings)-1,components=1,boundary_vertices=[len(r) for r in rings],
              area_native_px2=mesh_area,segmented_pixels=int(mask.sum()),
              coverage=(fill&mask).sum()/mask.sum(),spill=(fill&~mask).sum()/fill.sum())
    return triangles,info


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def clean_art(source, k, image, mask,measured_mask=None):
    """Render the measured silhouette on photographed, unprinted paper grain."""
    # This continuous strip of bare linen lies between the blue 5 and the letter
    # column. Its light color is also the common illumination reference.
    linen=np.asarray(source.crop((1210,60,1285,430)),dtype=float)
    paper=np.median(linen.reshape(-1,3),axis=0)
    grain=linen.mean(axis=2)
    grain-=ndimage.gaussian_filter(grain,5.0)
    # Reflect only the grain, with a deterministic offset for each numeral.
    yy,xx=np.indices(mask.shape)
    def reflected(index, length):
        index=index%(2*(length-1))
        return np.minimum(index,2*(length-1)-index)
    surface=grain[reflected(yy+51*k,len(grain)),reflected(xx+29*k,grain.shape[1])]
    rgb=np.asarray(image,dtype=float)
    r,g,b=rgb.transpose(2,0,1)
    bare=(~ndimage.binary_dilation(mask,iterations=4))&(r>=g)&(g>=b)&(r-g<36)&(g-b<32)&(g>90)
    measured_paper=np.median(rgb[bare],axis=0)
    interior=ndimage.binary_erosion(mask if measured_mask is None else measured_mask,iterations=3)
    # Dark printed disks occupy the lower tail. Sample the upper-middle
    # luminance band, using true ink color ratios relative to adjacent paper.
    intensity=rgb.mean(axis=2)
    low,high=np.percentile(intensity[interior],[55,85])
    sample=interior&(intensity>=low)&(intensity<=high)
    measured_ink=np.median(rgb[sample],axis=0)
    ink=np.clip(paper*(0.10+0.90*measured_ink/measured_paper),0,255)
    alpha=ndimage.gaussian_filter(mask.astype(float),0.65)[...,None]
    coverage=ndimage.gaussian_filter(bare.astype(float),32)
    illumination=ndimage.gaussian_filter(np.where(bare,intensity,0),32)/np.maximum(coverage,1e-12)
    illumination=np.clip(illumination-np.median(illumination[bare]),-18,18)*0.35
    result=paper*(1-alpha)+ink*alpha+(surface+illumination)[...,None]
    return Image.fromarray(np.uint8(np.clip(np.rint(result),0,255)))


def one_center(triangles):
    # All vertices are exact quarters. Delaunay faces partition the polygon,
    # and make_mesh compares their exact dyadic area with the ring area.
    tris=[[(Fraction(x),Fraction(y)) for x,y in face] for face in triangles.tolist()]
    mass=Fraction(0);moment=[Fraction(0),Fraction(0)]
    for face in tris:
        (ax,ay),(bx,by),(cx,cy)=face
        area=((bx-ax)*(cy-ay)-(by-ay)*(cx-ax))/2
        mass+=area
        for j in range(2):moment[j]+=area*sum(p[j] for p in face)/3
    center=tuple(a/mass for a in moment)
    def contains(face):
        return all((q[0]-p[0])*(center[1]-p[1])-(q[1]-p[1])*(center[0]-p[0])>=0
                   for p,q in zip(face,face[1:]+face[:1]))
    support=[i for i,t in enumerate(tris) if contains(t)]
    points=[[float(q) for q in center]]
    cert=dict(k=1,method="area centroid of the visible closed triangle union",triangles=len(triangles),
              area_exact=str(mass),centroid_exact=[str(q) for q in center],refined_points_exact=[[str(q) for q in center]],
              mesh_membership=bool(support),containing_triangles=support,exact_refined_energy='0',refined_energy=0,
              exact_lower_bound='0',lower_bound=0,message="The pair sum is empty at k=1; every feasible site is optimal.")
    return points,cert


def main():
    data=ROOT/'data';art=ROOT/'art';data.mkdir(exist_ok=True);art.mkdir(exist_ok=True)
    original=Image.open(ROOT/'reference/source/original.jpg').convert('RGB')
    w,h=original.size;source=original.transpose(Image.Transpose.ROTATE_180)
    info={}
    for k,box in UPRIGHT_CROPS.items():
        im=source.crop(box);mask=digit_mask(k,im)
        rings=None;measured=None
        if k==6:
            visible=mask
            mask,rings,construction=restored_six(visible)
            write_json(data/'digit-6-reconstruction.json',construction)
            box=tuple(construction['expanded_upright_full_crop'])
            im=source.crop(box)
            measured=np.zeros_like(mask)
            ox,oy=construction['measured_crop_offset']
            measured[oy:oy+visible.shape[0],ox:ox+visible.shape[1]]=visible
        triangles,metrics=make_mesh(k,mask,rings)
        l,t,r,b=box
        metrics.update(original_crop=[w-r,h-b,w-l,h-t],upright_full_crop=list(box),working_size=list(im.size),
                       working_scale=1,frame="upright native crop pixels, integer pixel centers")
        if k==6:
            metrics['limitation']=construction['limitation']
            metrics['reconstruction_file']='data/digit-6-reconstruction.json'
            metrics['visible_mask_pixels']=int(visible.sum())
            metrics['completed_mask_pixels']=int(mask.sum())
            metrics['visible_pixels_retained']=int((mask&measured).sum())
            metrics['new_model_pixels']=int((mask&~measured).sum())
            metrics['modeled_pixels_beyond_photo']=int(mask[:,:ox].sum())
            metrics['segmented_pixels_description']='rasterized full contour model, including inferred portions'
        info[str(k)]=metrics
        write_json(data/f'digit-{k}-triangles.json',triangles.tolist())
        clean_art(source,k,im,mask,measured).save(art/f'digit-{k}-base.png',optimize=True)
        if k==1:
            pt,cert=one_center(triangles)
            write_json(data/'digit-1-points.json',pt);write_json(data/'digit-1-certificate.json',cert)
        print(k,metrics,flush=True)
    write_json(data/'mesh-info.json',info)


if __name__=='__main__':
    main()
