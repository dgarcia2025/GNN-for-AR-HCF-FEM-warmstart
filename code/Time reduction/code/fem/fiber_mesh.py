#!/usr/bin/env python
"""
fiber_mesh.py -- STEP 1/3 of the open-source FEM modal solver.
Reads a 2D fibre cross-section from a DXF file, rebuilds the planar topology
using Gmsh OpenCASCADE boolean fragments, classifies the domains (air, silica, pml)
and generates a Netgen .vol mesh for NGSolve.
"""
from collections import defaultdict, deque
import json
import math
import os
import sys
import time
import numpy as np
from fiber_io import relative_path

try:
    import ezdxf
except ImportError as exc:
    raise ImportError("ezdxf is required: pip install ezdxf") from exc
try:
    import gmsh
except ImportError as exc:
    raise ImportError("gmsh is required: pip install gmsh") from exc

MAT_AIR, MAT_SILICA, MAT_PML = "air", "silica", "pml"
BND_OUTER, BND_TUBE, BND_IFACE = "outer", "tube", "iface"


def read_dxf(filename):
    doc = ezdxf.readfile(filename)
    ents = []
    for e in doc.modelspace():
        t = e.dxftype()
        layer = e.dxf.layer
        if t == "CIRCLE":
            c = e.dxf.center
            ents.append(dict(type="circle", layer=layer, cx=c[0], cy=c[1], r=e.dxf.radius))
        elif t == "ARC":
            c = e.dxf.center
            ents.append(
                dict(
                    type="arc",
                    layer=layer,
                    cx=c[0],
                    cy=c[1],
                    r=e.dxf.radius,
                    a0=e.dxf.start_angle,
                    a1=e.dxf.end_angle,
                )
            )
        elif t == "LINE":
            ents.append(
                dict(type="line", layer=layer, p0=tuple(e.dxf.start)[:2], p1=tuple(e.dxf.end)[:2])
            )
        elif t in ("LWPOLYLINE", "POLYLINE"):
            for sub in e.virtual_entities():
                st = sub.dxftype()
                if st == "LINE":
                    ents.append(
                        dict(
                            type="line",
                            layer=layer,
                            p0=tuple(sub.dxf.start)[:2],
                            p1=tuple(sub.dxf.end)[:2],
                        )
                    )
                elif st == "ARC":
                    c = sub.dxf.center
                    ents.append(
                        dict(
                            type="arc",
                            layer=layer,
                            cx=c[0],
                            cy=c[1],
                            r=sub.dxf.radius,
                            a0=sub.dxf.start_angle,
                            a1=sub.dxf.end_angle,
                        )
                    )
    return ents


def circles_from_entities(ents, tol=1e-3):
    out = []
    for e in ents:
        if e["type"] in ("circle", "arc") and e["r"] > 0:
            c = (e["cx"], e["cy"], e["r"])
            if not any(
                abs(o[0] - c[0]) < tol and abs(o[1] - c[1]) < tol and abs(o[2] - c[2]) < tol
                for o in out
            ):
                out.append(c)
    return out


def find_radii(ents, pml_layer, silica_layer):
    def largest(layer):
        cs = [e for e in ents if e["type"] == "circle" and e["layer"].lower() == layer.lower()]
        return max(cs, key=lambda e: e["r"]) if cs else None

    pml_c, sil_c = largest(pml_layer), largest(silica_layer)
    if pml_c is not None and sil_c is not None:
        if math.hypot(pml_c["cx"] - sil_c["cx"], pml_c["cy"] - sil_c["cy"]) > 1e-6:
            raise ValueError("Outer PML and silica circles must be concentric.")
        if pml_c["r"] <= sil_c["r"]:
            raise ValueError("The PML radius must exceed the silica radius.")
        return pml_c["r"], sil_c["r"], (pml_c["cx"], pml_c["cy"])
    radii = sorted({round(e["r"], 6) for e in ents if e["type"] == "circle"}, reverse=True)
    if len(radii) >= 2:
        big = max((e for e in ents if e["type"] == "circle"), key=lambda e: e["r"])
        return radii[0], radii[1], (big["cx"], big["cy"])
    raise ValueError("DXF needs outer PML and silica circles; radii cannot be inferred.")


def estimate_min_thickness(circles, r_silica, center, tol=1e-3):
    inside = [
        c
        for c in circles
        if math.hypot(c[0] - center[0], c[1] - center[1]) + c[2] < r_silica - 1e-6
    ]
    groups = defaultdict(list)
    for cx, cy, r in inside:
        key = None
        for k in groups:
            if abs(k[0] - cx) < tol and abs(k[1] - cy) < tol:
                key = k
                break
        groups[key or (cx, cy)].append(r)
    cands = []
    for k, rs in groups.items():
        rs = sorted(set(round(r, 6) for r in rs))
        if len(rs) >= 2:
            cands += [b - a for a, b in zip(rs[:-1], rs[1:]) if b - a > 1e-3]
        elif len(rs) == 1:
            cands.append(2 * rs[0])
    return min(cands) if cands else 1.0


def sample_curve(tag, n=16):
    lo, hi = gmsh.model.getParametrizationBounds(1, tag)
    ts = np.linspace(lo[0], hi[0], n)
    xyz = np.array(gmsh.model.getValue(1, tag, ts.tolist())).reshape(-1, 3)
    return xyz[:, :2]


def surface_curves(s):
    return [abs(t) for _, t in gmsh.model.getBoundary([(2, s)], oriented=False, combined=False)]


def build_geometry(ents, r_pml, center):
    occ = gmsh.model.occ
    curves = []
    for e in ents:
        if e["type"] == "circle":
            curves.append(occ.addCircle(e["cx"], e["cy"], 0, e["r"]))
        elif e["type"] == "arc":
            a0, a1 = math.radians(e["a0"]), math.radians(e["a1"])
            while a1 <= a0:
                a1 += 2 * math.pi
            curves.append(occ.addCircle(e["cx"], e["cy"], 0, e["r"], angle1=a0, angle2=a1))
        elif e["type"] == "line":
            if math.dist(e["p0"], e["p1"]) < 1e-9:
                continue
            p0 = occ.addPoint(e["p0"][0], e["p0"][1], 0)
            p1 = occ.addPoint(e["p1"][0], e["p1"][1], 0)
            curves.append(occ.addLine(p0, p1))
    disk = occ.addDisk(center[0], center[1], 0, r_pml, r_pml)
    occ.fragment([(2, disk)], [(1, c) for c in curves])
    occ.synchronize()
    for d, t in gmsh.model.getEntities(1):
        up, _ = gmsh.model.getAdjacencies(1, t)
        if len(up) == 0:
            pts = sample_curve(t, 5)
            if np.max(np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])) > r_pml + 1e-6:
                gmsh.model.removeEntities([(1, t)], recursive=True)


def classify_domains(r_pml, r_silica, center, probe_offset, mode="parity"):
    cx, cy = center
    surfs = [t for _, t in gmsh.model.getEntities(2)]
    curve_cache = {}

    def curve_pts(c):
        if c not in curve_cache:
            curve_cache[c] = sample_curve(c, 24)
        return curve_cache[c]

    s_curves = {s: surface_curves(s) for s in surfs}
    max_r = {}
    for s in surfs:
        pts = np.vstack([curve_pts(c) for c in s_curves[s]])
        max_r[s] = np.max(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))

    tol = 1e-4 * max(1.0, r_silica)
    inside = [s for s in surfs if max_r[s] <= r_silica + tol]
    pml = [s for s in surfs if s not in inside]

    rp = r_silica - probe_offset
    probes = [(cx + rp, cy), (cx, cy + rp), (cx - rp, cy), (cx, cy - rp)]
    seeds = set()
    for s in inside:
        for (x, y) in probes:
            if gmsh.model.isInside(2, s, [x, y, 0]) > 0:
                seeds.add(s)
    if not seeds:
        raise RuntimeError("No silica domain found at the probe points; check probe_offset")

    mat = {s: MAT_PML for s in pml}
    if mode == "probe":
        for s in inside:
            mat[s] = MAT_SILICA if s in seeds else MAT_AIR
        return mat, dict(n_conflicts=0, mode="probe", s_curves=s_curves)

    curve_to_surfs = defaultdict(list)
    for s in inside:
        for c in s_curves[s]:
            curve_to_surfs[c].append(s)
    color = {s: 1 for s in seeds}
    queue = deque(seeds)
    conflicts = 0
    while queue:
        s = queue.popleft()
        for c in s_curves[s]:
            for nb in curve_to_surfs[c]:
                if nb == s:
                    continue
                want = 1 - color[s]
                if nb not in color:
                    color[nb] = want
                    queue.append(nb)
                elif color[nb] != want:
                    conflicts += 1
    if conflicts:
        raise ValueError(f"{conflicts} material parity conflicts. Check the DXF topology.")
    for s in inside:
        mat[s] = MAT_SILICA if color.get(s, 0) == 1 else MAT_AIR
    return mat, dict(n_conflicts=conflicts, mode=mode, s_curves=s_curves)


def tube_boundary_curves(circles, center, r_pml_outer):
    hollow = []
    for i, (x, y, radius) in enumerate(circles):
        if math.hypot(x - center[0], y - center[1]) < 1e-5:
            continue
        if any(
            j != i and math.hypot(x - xx, y - yy) < 1e-5 and abs(radius - rr) > 1e-5
            for j, (xx, yy, rr) in enumerate(circles)
        ):
            hollow.append((x, y, radius))
    if not hollow:
        raise ValueError("No concentric hollow tube boundaries found")
    selected = []
    for _, curve in gmsh.model.getEntities(1):
        pts = sample_curve(curve, 12)
        if any(
            np.max(np.abs(np.hypot(pts[:, 0] - x, pts[:, 1] - y) - radius)) < 1e-4
            for x, y, radius in hollow
        ):
            selected.append(curve)
    return sorted(selected)


def make_mesh(
    dxf,
    out_dir="Outputs",
    tri_hmax=0.5,
    tri_hnarrow=9.0,
    pml_hmax=0.3,
    hmin=0.05,
    narrow_thickness=None,
    grading_length=2.0,
    pml_layer="PML",
    silica_layer="Silica",
    probe_offset=1.0,
    classify_mode="parity",
    pml_mapped=True,
    preview=False,
    verbose=False,
):
    for name, value in dict(
        tri_hmax=tri_hmax,
        tri_hnarrow=tri_hnarrow,
        pml_hmax=pml_hmax,
        hmin=hmin,
        grading_length=grading_length,
        probe_offset=probe_offset,
    ).items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if hmin > tri_hmax:
        raise ValueError("hmin must not exceed tri_hmax.")
    base = os.path.splitext(os.path.basename(dxf))[0]
    mesh_dir = os.path.join(out_dir, "mesh")
    os.makedirs(mesh_dir, exist_ok=True)

    ents = read_dxf(dxf)
    circles = circles_from_entities(ents)
    r_pml, r_silica, center = find_radii(ents, pml_layer, silica_layer)
    if not 0 < r_silica < r_pml or not 0 < probe_offset < r_silica:
        raise ValueError("Require 0 < probe offset < silica radius < PML radius.")

    t_min = narrow_thickness or estimate_min_thickness(circles, r_silica, center)
    h_narrow = max(hmin, min(tri_hmax, t_min / max(tri_hnarrow, 1e-9)))

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.option.setNumber("Geometry.ToleranceBoolean", 1e-5)
    gmsh.model.add(base)
    try:
        build_geometry(ents, r_pml, center)
        mat, info = classify_domains(r_pml, r_silica, center, probe_offset, classify_mode)
        s_curves = info["s_curves"]
        groups = defaultdict(list)
        for s, m in mat.items():
            groups[m].append(s)

        all_curves = [t for _, t in gmsh.model.getEntities(1)]
        cpts = {c: sample_curve(c, 9) for c in all_curves}
        outer = [
            c
            for c in all_curves
            if np.all(
                np.abs(np.hypot(cpts[c][:, 0] - center[0], cpts[c][:, 1] - center[1]) - r_pml)
                < 1e-4 * r_pml
            )
        ]
        curve_mats = defaultdict(set)
        for s, cl in s_curves.items():
            for c in cl:
                curve_mats[c].add(mat[s])
        interfaces = [c for c in all_curves if curve_mats[c] == {MAT_AIR, MAT_SILICA}]
        tube = tube_boundary_curves(circles, center, r_pml)
        iface_other = [c for c in all_curves if c not in outer and c not in tube]

        for m in (MAT_AIR, MAT_SILICA, MAT_PML):
            if groups[m]:
                gmsh.model.addPhysicalGroup(2, groups[m], name=m)
        gmsh.model.addPhysicalGroup(1, outer, name=BND_OUTER)
        if tube:
            gmsh.model.addPhysicalGroup(1, tube, name=BND_TUBE)
        if iface_other:
            gmsh.model.addPhysicalGroup(1, iface_other, name=BND_IFACE)

        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", interfaces or all_curves)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 400)
        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", h_narrow)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", tri_hmax)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", 0.5 * t_min)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", 0.5 * t_min + grading_length)
        f_pml = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumber(f_pml, "VIn", pml_hmax)
        gmsh.model.mesh.field.setNumber(f_pml, "VOut", 1e22)
        gmsh.model.mesh.field.setNumbers(f_pml, "SurfacesList", groups[MAT_PML])
        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thr, f_pml])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", max(tri_hmax, pml_hmax))
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)

        if pml_mapped:
            for s in groups[MAT_PML]:
                cl = s_curves[s]
                if len(cl) != 4:
                    continue
                lens = {c: gmsh.model.occ.getMass(1, c) for c in cl}
                verts = {
                    c: {abs(t) for _, t in gmsh.model.getBoundary([(1, c)], oriented=False)}
                    for c in cl
                }
                c0 = cl[0]
                opp0 = [c for c in cl[1:] if not (verts[c] & verts[c0])]
                if len(opp0) != 1:
                    continue
                pair1 = [c0, opp0[0]]
                pair2 = [c for c in cl if c not in pair1]
                for pair in (pair1, pair2):
                    n = max(1, int(math.ceil(max(lens[c] for c in pair) / pml_hmax)))
                    for c in pair:
                        gmsh.model.mesh.setTransfiniteCurve(c, n + 1)
                gmsh.model.mesh.setTransfiniteSurface(s)
                gmsh.model.mesh.setRecombine(2, s)

        gmsh.model.mesh.generate(2)
        msh_path = os.path.join(mesh_dir, base + ".msh")
        gmsh.write(msh_path)

        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(coords).reshape(-1, 3)[:, :2]
        tag2idx = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
        tag2idx[node_tags.astype(np.int64)] = np.arange(len(node_tags))

        elems2d = {}
        for m in (MAT_AIR, MAT_SILICA, MAT_PML):
            tri_l, quad_l = [], []
            for s in groups[m]:
                etypes, _, enodes = gmsh.model.mesh.getElements(2, s)
                for et, en in zip(etypes, enodes):
                    en = tag2idx[np.asarray(en, dtype=np.int64)]
                    if et == 2:
                        tri_l.append(en.reshape(-1, 3))
                    elif et == 3:
                        quad_l.append(en.reshape(-1, 4))
            elems2d[m] = dict(
                tri=np.vstack(tri_l) if tri_l else np.zeros((0, 3), np.int64),
                quad=np.vstack(quad_l) if quad_l else np.zeros((0, 4), np.int64),
            )

        def segs(curves):
            out = []
            for c in curves:
                etypes, _, enodes = gmsh.model.mesh.getElements(1, c)
                for et, en in zip(etypes, enodes):
                    if et == 1:
                        out.append(tag2idx[np.asarray(en, dtype=np.int64)].reshape(-1, 2))
            return np.vstack(out) if out else np.zeros((0, 2), np.int64)

        seg_outer, seg_tube, seg_iface = segs(outer), segs(tube), segs(iface_other)
        seg_interfaces = segs(interfaces)
        seg_all = segs(all_curves)
    finally:
        gmsh.finalize()

    def ccw(el):
        if len(el) == 0:
            return el
        p = coords[el]
        x, y = p[..., 0], p[..., 1]
        area2 = np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
        el = el.copy()
        neg = area2 < 0
        el[neg] = el[neg][:, ::-1]
        return el

    for m in elems2d:
        elems2d[m]["tri"] = ccw(elems2d[m]["tri"])
        elems2d[m]["quad"] = ccw(elems2d[m]["quad"])

    n_tri = sum(len(v["tri"]) for v in elems2d.values())
    n_quad = sum(len(v["quad"]) for v in elems2d.values())

    vol_path = os.path.join(mesh_dir, base + ".vol")
    write_netgen_mesh(
        vol_path,
        coords,
        elems2d,
        {BND_OUTER: seg_outer, BND_TUBE: seg_tube, BND_IFACE: seg_iface},
    )

    aux_path = os.path.join(mesh_dir, base + "_aux.npz")
    np.savez_compressed(
        aux_path,
        tube_segments=coords[seg_tube] if len(seg_tube) else np.zeros((0, 2, 2)),
        interface_segments=coords[seg_interfaces] if len(seg_interfaces) else np.zeros((0, 2, 2)),
        all_segments=coords[seg_all] if len(seg_all) else np.zeros((0, 2, 2)),
    )
    meta_path = os.path.join(mesh_dir, base + "_meta.json")
    meta = dict(
        schema_version=2,
        dxf=os.path.abspath(dxf),
        base=base,
        length_unit="um",
        r_pml=r_pml,
        r_silica=r_silica,
        center=list(center),
        circles=[list(c) for c in circles],
        tri_hmax=tri_hmax,
        tri_hnarrow=tri_hnarrow,
        pml_hmax=pml_hmax,
        narrow_thickness=t_min,
        h_narrow=h_narrow,
        classification=info["mode"],
        parity_conflicts=info["n_conflicts"],
        n_domains={m: len(groups[m]) for m in groups},
        n_nodes=int(len(coords)),
        n_triangles=int(n_tri),
        n_quads=int(n_quad),
        materials=[MAT_AIR, MAT_SILICA, MAT_PML],
        boundaries=[BND_OUTER, BND_TUBE, BND_IFACE],
        files={
            key: relative_path(value, meta_path)
            for key, value in dict(vol=vol_path, msh=msh_path, aux=aux_path).items()
        },
    )
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta_path


def write_netgen_mesh(path, coords, elems2d, bnd_segments):
    from netgen.meshing import Mesh as NGMesh

    ngm = NGMesh(dim=2)
    pts = np.zeros((len(coords), 3))
    pts[:, :2] = coords
    ngm.AddPoints(pts)
    for m in (MAT_AIR, MAT_SILICA, MAT_PML):
        idx = ngm.AddRegion(m, dim=2)
        for key in ("tri", "quad"):
            el = elems2d[m][key]
            if len(el):
                ngm.AddElements(
                    dim=2, index=idx, data=np.ascontiguousarray(el, dtype=np.int32), base=0
                )
    for name, sg in bnd_segments.items():
        idx = ngm.AddRegion(name, dim=1)
        if len(sg):
            ngm.AddElements(dim=1, index=idx, data=np.ascontiguousarray(sg, dtype=np.int32), base=0)
    ngm.Save(path)
