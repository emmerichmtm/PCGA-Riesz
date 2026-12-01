"""Register the unmarked photographic base; draw the measured mesh and sites."""

import json

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import RBFInterpolator, RectBivariateSpline

from make_eight_mesh import DATA, MAG, ROOT, SOURCE, orange_mask, upright_input
from make_five_riesz import polygon_area


def outlines(mask):
    fig, ax = plt.subplots()
    segments = ax.contour(mask.astype(float), levels=[0.5]).allsegs[0]
    plt.close(fig)
    outer, *holes = sorted(segments, key=polygon_area, reverse=True)
    return [outer, *sorted(holes, key=lambda curve: curve[:, 1].mean())]


def radial_landmarks(curve, count):
    center = (curve.max(axis=0) + curve.min(axis=0)) / 2
    a, edge = curve[:-1] - center, np.diff(curve, axis=0)
    cross = lambda u, v: u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]
    out = []
    for angle in np.arange(count)*2*np.pi/count:
        ray = np.array([np.cos(angle), np.sin(angle)])
        den = cross(ray, edge)
        valid = abs(den) > 1e-10
        along = cross(a[valid], edge[valid])/den[valid]
        across = cross(a[valid], ray)/den[valid]
        hits = along[(along >= 0) & (across >= -1e-10) & (across <= 1 + 1e-10)]
        if not len(hits):
            raise ValueError("Registration ray missed an outline")
        out.append(center + ray*hits.max())
    return np.asarray(out)


def photographic_base():
    mask = orange_mask(upright_input())
    w, h = mask.shape[1]*MAG, mask.shape[0]*MAG
    with Image.open(SOURCE / "eight-clean-base.png") as img:
        clean = img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    target_mask = orange_mask(clean)
    fixed, moving = [], []
    for original, new, n in zip(outlines(mask), outlines(target_mask), (72, 36, 36)):
        fixed.extend(radial_landmarks(original, n)*MAG)
        moving.extend(radial_landmarks(new, n))
    border = [(-2,-2),(w/2,-2),(w+2,-2),(w+2,h/2),(w+2,h+2),(w/2,h+2),(-2,h+2),(-2,h/2)]
    fixed, moving = np.asarray(fixed+border), np.asarray(moving+border)
    # Interpolate only the small displacement. Smooth changes between close
    # landmarks avoid spurious folds from nearly collinear contour segments.
    xgrid = np.linspace(0, w-1, 1+int(np.ceil(w/8)))
    ygrid = np.linspace(0, h-1, 1+int(np.ceil(h/8)))
    xc,yc = np.meshgrid(xgrid,ygrid)
    smooth = RBFInterpolator(fixed, moving-fixed, kernel="thin_plate_spline", smoothing=40.0)
    sparse = smooth(np.column_stack([xc.ravel(),yc.ravel()])).reshape(*xc.shape,2)
    yy, xx = np.indices((h,w))
    dx,dy = [RectBivariateSpline(ygrid,xgrid,sparse[:,:,i])(np.arange(h),np.arange(w)) for i in range(2)]
    xy_y,xy_x = np.gradient(xx+dx)
    yy_y,yy_x = np.gradient(yy+dy)
    if (xy_x*yy_y-xy_y*yy_x).min() <= 0:
        raise ValueError("Photographic registration must preserve orientation")
    coords = np.array([(yy+dy).ravel(),(xx+dx).ravel()])
    rgb = np.asarray(clean)
    warped = np.stack([ndimage.map_coordinates(rgb[:,:,c],coords,order=1,mode='nearest')
                       for c in range(3)],axis=-1).reshape(h,w,3)
    return Image.fromarray(warped).convert("RGBA")


def render_figure(base, edges, points, mesh, dots, destination):
    # The overlay uses exactly the enlarged upright coordinates written to JSON.
    scale = 2
    layer = Image.new("RGBA", (base.width*scale, base.height*scale))
    draw = ImageDraw.Draw(layer)
    if mesh:
        for a,b in sorted(edges):
            draw.line([tuple(scale*x for x in v) for v in (a,b)],fill=(87,47,29,170),width=4)
    if dots:
        radius = 23*scale
        for x,y in points:
            cx,cy = x*scale,y*scale
            draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius), fill=(90,42,21,240))
    art = Image.alpha_composite(base, layer.resize(base.size, Image.Resampling.LANCZOS)).convert("RGB")
    # This orange-and-linen illustration uses an indexed palette for lossless
    # storage of the quantized figure in the report and download package.
    art.quantize(colors=256, dither=Image.Dither.NONE).save(destination, optimize=True)


def main():
    tris = json.loads((DATA/"eight-triangles.json").read_text())
    points = json.loads((DATA/"eight-epas-points.json").read_text())
    if len(points) != 8 or len(set(map(tuple,points))) != 8:
        raise ValueError("The orange artwork needs eight distinct centers")
    edges = {tuple(sorted((tuple(a),tuple(b)))) for tri in tris for a,b in zip(tri,tri[1:]+tri[:1])}
    base = photographic_base()
    target = ROOT/"figures"
    render_figure(base,edges,points,True,False,target/"eight-triangulation.png")
    render_figure(base,edges,points,False,True,target/"eight-epas-points.png")
    render_figure(base,edges,points,True,True,target/"eight-epas-triangulation.png")


if __name__ == "__main__":
    main()
