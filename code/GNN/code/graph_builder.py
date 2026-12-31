"""Graph construction for Anti-Resonant Hollow-Core Fiber (AR-HCF) cross-sections.

Converts any parametric AR-HCF design (`geometry.json` + parameter dictionary) into a
universal, physics-informed Multi-Relational Graph `(node_features, edge_index, edge_attr, global_features)`
that generalizes across unseen AR-HCF topologies (4-, 5-, 6-, 7-, and 8-fold symmetries,
single/double nesting, tripod/twin-ear/trifoliate clusters, and interstitial/internal solid rods).
"""
from __future__ import annotations

import ast
import math
import operator
import re
import numpy as np

U01_BESSEL_ROOT = 2.404825557695773
U11_BESSEL_ROOT = 3.8317059702075125

NODE_FEATURE_COLS = [
    "cx_norm",
    "cy_norm",
    "r_dist_norm",
    "cos_theta",
    "sin_theta",
    "cos_2theta",
    "sin_2theta",
    "r_outer_over_rc",
    "r_inner_over_rc",
    "wall_um",
    "arrow_m_phase",
    "arrow_sin_pi_m",
    "curvature_rc_ratio",
    "glass_area_norm",
    "air_area_norm",
    "hierarchy_depth",
    "is_core",
    "is_jacket",
    "is_main_tube",
    "is_nested_tube",
    "is_rod",
]  # 21 dimensionless / scale-consistent node features

EDGE_FEATURE_COLS = [
    "dx_norm",
    "dy_norm",
    "center_dist_norm",
    "surface_gap_over_rc",
    "evanescent_coupling",
    "glued_chord_over_rc",
    "etype_core",
    "etype_jacket_contact",
    "etype_parent_child",
    "etype_sibling_or_gap",
]  # 10 features

GLOBAL_FEATURE_COLS = [
    "wavelength_um",
    "k0_inv_um",
    "n_silica",
    "core_radius_um",
    "inner_radius_um",
    "r_core_over_r_jacket",
    "min_glued_contact_um",
    "nguess_lp01",
    "nguess_lp11",
    "min_az_gap_over_rc",
    "mean_az_gap_over_rc",
    "r_hm3_over_rc",
    "mean_walls_ray",
    "frac_unshielded_ray",
    "total_glass_fraction",
    "mean_arrow_sin_pi_m",
]  # 16 universal physical features (no discrete design ID shortcuts)

_RAY_ANGLES = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)

_FUNCTIONS = {
    name: getattr(math, name)
    for name in (
        "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "radians", "degrees", "exp", "log", "log10", "hypot", "floor", "ceil",
    )
}
_FUNCTIONS.update(abs=abs, min=min, max=max)
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def eval_expr(value, names: dict) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    tree = ast.parse(str(value), mode="eval")

    def _visit(node):
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in names:
                return float(names[node.id])
            if node.id in ("pi", "e"):
                return float(getattr(math, node.id))
            raise KeyError(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](_visit(node.left), _visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _visit(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            return float(_FUNCTIONS[node.func.id](*(_visit(a) for a in node.args)))
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    return float(_visit(tree))


def n_silica_sellmeier(wl_um: float = 1.55) -> float:
    l2 = wl_um ** 2
    return math.sqrt(
        1.0
        + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
        + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
        + 0.8974794 * l2 / (l2 - 9.896161 ** 2)
    )


def capillary_shift_guess(wl_um: float, rc_um: float, bessel_root: float) -> tuple[float, float]:
    """Analytical Marcatili capillary effective index guess `nguess` and shift `sigma = -(k0*nguess)^2`."""
    k0 = 2.0 * math.pi / wl_um
    sq = 1.0 - (bessel_root / (k0 * max(rc_um, 1e-6))) ** 2
    if sq <= 0.0:
        return 0.99, -((k0 * 0.99) ** 2)
    nguess = math.sqrt(sq)
    sigma = -((k0 * nguess) ** 2)
    return nguess, sigma


def contact_chord_length(c1: tuple[float, float], r1: float, c2: tuple[float, float], r2: float) -> float:
    d = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
    if d <= 1e-12 or d >= r1 + r2 or d <= abs(r1 - r2):
        return 0.0
    a = (r1 ** 2 - r2 ** 2 + d ** 2) / (2.0 * d)
    h2 = r1 ** 2 - a ** 2
    return 2.0 * math.sqrt(max(0.0, h2))


def resolve_design_layout(definition: dict, param_overrides: dict | None = None) -> dict:
    """Resolve all parameters, derived expressions, and hierarchical components for a design."""
    names = {}
    for k, spec in definition["parameters"].items():
        names[k] = float(spec["value"])
    if param_overrides:
        for k, v in param_overrides.items():
            if k in names and v is not None and math.isfinite(float(v)):
                names[k] = float(v)
    for k, expr in definition.get("derived", {}).items():
        names[k] = eval_expr(expr, names)

    jacket_spec = definition["jacket"]
    r_in = eval_expr(jacket_spec["inner_radius"], names)
    t_sil = eval_expr(jacket_spec.get("silica_thickness", 4.0), names)
    t_pml = eval_expr(jacket_spec.get("pml_thickness", 3.5), names)
    r_sil = r_in + t_sil
    r_pml = r_sil + t_pml

    resolved_components = []

    def _expand_component(spec: dict, parent: dict | None, local_names: dict):
        has_repeat = "repeat" in spec and spec["repeat"] is not None
        repeat = spec.get("repeat", {"count": 1, "index": "_idx"})
        count = int(eval_expr(repeat.get("count", 1), local_names))
        idx_var = repeat.get("index", "k")
        for idx in range(count):
            env = dict(local_names)
            env[idx_var] = float(idx)
            if parent is not None:
                env["parent_x"] = parent["center"][0]
                env["parent_y"] = parent["center"][1]
                env["parent_angle_deg"] = parent["angle_deg"]
                env["parent_outer_radius"] = parent["r_outer"]
                env["parent_inner_radius"] = parent["r_inner"]

            pos = spec["position"]
            base_x = parent["center"][0] if parent else 0.0
            base_y = parent["center"][1] if parent else 0.0
            if "x" in pos and "y" in pos:
                ox = eval_expr(pos["x"], env)
                oy = eval_expr(pos["y"], env)
                cx = base_x + ox
                cy = base_y + oy
                ang = math.degrees(math.atan2(oy, ox))
            else:
                rad = eval_expr(pos["radius"], env)
                ang = eval_expr(pos["angle_deg"], env)
                ang_rad = math.radians(ang)
                cx = base_x + rad * math.cos(ang_rad)
                cy = base_y + rad * math.sin(ang_rad)

            kind = spec["kind"]
            if kind == "tube":
                ro = eval_expr(spec["outer_radius"], env)
                wall = eval_expr(spec["wall"], env)
                rin = ro - wall
            else:
                ro = eval_expr(spec["radius"], env)
                wall = ro
                rin = 0.0

            comp_id = f"{parent['id']}/{spec['id']}_{idx}" if parent else f"{spec['id']}_{idx}"
            canonical_leaf = f"{spec['id']}[{idx}]" if has_repeat else spec["id"]
            canonical_id = f"{parent['canonical_id']}/{canonical_leaf}" if parent else canonical_leaf
            comp = dict(
                id=comp_id,
                canonical_id=canonical_id,
                base_id=spec["id"],
                kind=kind,
                parent=parent["id"] if parent else None,
                center=(cx, cy),
                angle_deg=ang,
                r_outer=ro,
                r_inner=rin,
                wall=wall,
                contacts=list(spec.get("contacts", [])),
            )
            resolved_components.append(comp)
            for child_spec in spec.get("children", []):
                _expand_component(child_spec, comp, env)

    for top_spec in definition["components"]:
        _expand_component(top_spec, None, names)

    core_r = r_in
    for c in resolved_components:
        dist = math.hypot(c["center"][0], c["center"][1])
        if dist >= c["r_outer"]:
            candidate = dist - c["r_outer"]
        elif c["kind"] == "tube" and dist < c["r_inner"]:
            candidate = c["r_inner"] - dist
        else:
            candidate = 0.0
        core_r = min(core_r, candidate)

    def _pair_chord(a_comp: dict, b_comp: dict) -> float:
        c_oi = contact_chord_length(a_comp["center"], a_comp["r_outer"], b_comp["center"], b_comp["r_inner"])
        c_io = contact_chord_length(a_comp["center"], a_comp["r_inner"], b_comp["center"], b_comp["r_outer"])
        c_oo = contact_chord_length(a_comp["center"], a_comp["r_outer"], b_comp["center"], b_comp["r_outer"])
        return max(c_oi, c_io, c_oo)

    by_id = {c["id"]: c for c in resolved_components}
    chords = []
    for c in resolved_components:
        for target in c["contacts"]:
            if target == "jacket":
                chords.append(contact_chord_length(c["center"], c["r_outer"], (0.0, 0.0), r_in))
            elif target == "parent" and c["parent"] in by_id:
                chords.append(_pair_chord(c, by_id[c["parent"]]))
            elif target != "parent":
                regex = re.escape(target).replace(r"\*", ".*").replace(r"\?", ".")
                matches = [
                    other for other in resolved_components
                    if other["id"] != c["id"] and re.fullmatch(regex, other["canonical_id"])
                ]
                if matches:
                    chords.append(max(_pair_chord(c, other) for other in matches))
    min_bond = min(chords) if chords else 0.0

    return dict(
        parameters=names,
        core_radius=float(core_r),
        inner_radius=float(r_in),
        r_silica=float(r_sil),
        r_pml=float(r_pml),
        min_glued_contact_um=float(min_bond),
        components=resolved_components,
    )


def _compute_raycast_invariants(rc: float, r_in: float, components: list[dict]) -> tuple[float, float, float]:
    """Compute universal 360-degree azimuthal ray-cast optical confinement invariants:
      - `r_hm3`: L^-3 harmonic mean distance from core center to first silica boundary [um]
      - `mean_walls`: average number of silica interfaces intersected per radial ray
      - `frac_unshielded`: fraction of angles with an unobstructed inter-tube gap to the jacket
    """
    first_hit = np.full(len(_RAY_ANGLES), r_in, dtype=np.float64)
    wall_count = np.zeros(len(_RAY_ANGLES), dtype=np.float64)

    for c in components:
        cx, cy = float(c["center"][0]), float(c["center"][1])
        ro = float(c["r_outer"])
        perp = np.abs(cx * _RAY_SIN - cy * _RAY_COS)
        proj = cx * _RAY_COS + cy * _RAY_SIN
        hit = (perp < ro) & (proj > 0.0)
        if np.any(hit):
            d_hit = proj[hit] - np.sqrt(np.maximum(0.0, ro * ro - perp[hit] * perp[hit]))
            first_hit[hit] = np.minimum(first_hit[hit], np.maximum(rc, d_hit))
            wall_count[hit] += 2.0 if c["kind"] == "tube" else 1.0

    r_hm3 = float((np.mean(first_hit ** (-3.0))) ** (-1.0 / 3.0))
    mean_walls = float(np.mean(wall_count))
    frac_unshielded = float(np.mean(wall_count == 0.0))
    return r_hm3, mean_walls, frac_unshielded


def build_ar_hcf_graph(definition: dict, param_overrides: dict | None = None, wl_um: float = 1.55) -> dict:
    """Build the physical AR-HCF Graph for GNN message passing.

    Returns a dictionary containing:
      - node_features: float32 (N, 21)
      - edge_index: int64 (2, E)
      - edge_attr: float32 (E, 10)
      - global_features: float32 (16,)
      - node_names: list[str]
      - r_hm3_um: float (azimuthal L^-3 harmonic boundary radius)
      - layout: resolved geometric layout for plotting/inspection
    """
    layout = resolve_design_layout(definition, param_overrides)
    rc = max(layout["core_radius"], 1e-3)
    r_in = max(layout["inner_radius"], 1e-3)
    r_sil = layout["r_silica"]
    min_bond = layout["min_glued_contact_um"]
    components = layout["components"]

    k0 = 2.0 * math.pi / wl_um
    ns = n_silica_sellmeier(wl_um)
    na_glass = math.sqrt(max(ns ** 2 - 1.0, 1e-6))
    nguess_01, sigma_01 = capillary_shift_guess(wl_um, rc, U01_BESSEL_ROOT)
    nguess_11, sigma_11 = capillary_shift_guess(wl_um, rc, U11_BESSEL_ROOT)

    jacket_area = math.pi * (r_in ** 2)
    node_names = ["core", "jacket"] + [c["id"] for c in components]
    nodes = []

    # Node 0: Central Air Core
    nodes.append([
        0.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0,
        0.0, 0.0,
        1.0,
        0.0,
        (math.pi * rc ** 2) / jacket_area,
        0.0,
        1.0, 0.0, 0.0, 0.0, 0.0,
    ])

    # Node 1: Outer Silica Jacket
    jacket_wall = r_sil - r_in
    m_jacket = 2.0 * jacket_wall * na_glass / wl_um
    nodes.append([
        0.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 0.0,
        r_sil / rc, r_in / rc, jacket_wall,
        m_jacket, math.sin(math.pi * m_jacket),
        rc / r_in,
        (math.pi * (r_sil ** 2 - r_in ** 2)) / jacket_area,
        1.0,
        0.0,
        0.0, 1.0, 0.0, 0.0, 0.0,
    ])

    primary_centers_R = []
    total_glass_area = 0.0
    primary_sin_pi_m = []

    for c in components:
        cx, cy = float(c["center"][0]), float(c["center"][1])
        r_dist = math.hypot(cx, cy)
        cos_t = cx / r_dist if r_dist > 1e-9 else 1.0
        sin_t = cy / r_dist if r_dist > 1e-9 else 0.0
        cos_2t = cos_t * cos_t - sin_t * sin_t
        sin_2t = 2.0 * cos_t * sin_t

        ro = float(c["r_outer"])
        rin = float(c["r_inner"])
        wall = float(c["wall"])
        m_phase = 2.0 * wall * na_glass / wl_um
        sin_m = math.sin(math.pi * m_phase)
        curv_rc = rc / max(ro, 1e-3)
        g_area = math.pi * (ro ** 2 - rin ** 2)
        a_area = math.pi * (rin ** 2)
        total_glass_area += g_area

        depth = float(c["id"].count("/") + 1)
        is_rod = 1.0 if c["kind"] == "rod" else 0.0
        is_main = 1.0 if (c["kind"] == "tube" and c["parent"] is None) else 0.0
        is_nested = 1.0 if (c["kind"] == "tube" and c["parent"] is not None) else 0.0

        if c["parent"] is None:
            primary_centers_R.append((math.atan2(cy, cx) % (2.0 * math.pi), cx, cy, ro))
            if is_main > 0.5:
                primary_sin_pi_m.append(abs(sin_m))

        nodes.append([
            cx / r_in,
            cy / r_in,
            r_dist / r_in,
            cos_t,
            sin_t,
            cos_2t,
            sin_2t,
            ro / rc,
            rin / rc,
            wall,
            m_phase,
            sin_m,
            curv_rc,
            g_area / jacket_area,
            a_area / jacket_area,
            depth,
            0.0,
            0.0,
            is_main,
            is_nested,
            is_rod,
        ])

    node_features = np.asarray(nodes, dtype=np.float32)

    # Azimuthal gaps between adjacent primary elements around the ring
    primary_centers_R.sort(key=lambda item: item[0])
    az_gaps = []
    n_p = len(primary_centers_R)
    for idx in range(n_p):
        _, x1, y1, r1 = primary_centers_R[idx]
        _, x2, y2, r2 = primary_centers_R[(idx + 1) % n_p]
        gap = math.hypot(x2 - x1, y2 - y1) - r1 - r2
        az_gaps.append(gap)
    min_az_gap = float(min(az_gaps)) if az_gaps else 0.0
    mean_az_gap = float(np.mean(az_gaps)) if az_gaps else 0.0

    r_hm3_um, mean_walls_ray, frac_unshielded_ray = _compute_raycast_invariants(rc, r_in, components)

    # Directed Graph Edges
    src_list, dst_list, attr_list = [], [], []

    def _add_bidirectional_edge(u: int, v: int, dx: float, dy: float, dist: float, gap: float, chord: float, etype: int):
        ev_weight = math.exp(-max(0.0, gap) / 5.0)
        oh = [1.0 if etype == k else 0.0 for k in range(4)]
        src_list.extend([u, v])
        dst_list.extend([v, u])
        attr_list.append([dx / r_in, dy / r_in, dist / r_in, gap / rc, ev_weight, chord / rc, *oh])
        attr_list.append([-dx / r_in, -dy / r_in, dist / r_in, gap / rc, ev_weight, chord / rc, *oh])

    for i, c in enumerate(components):
        u = i + 2
        cx, cy = float(c["center"][0]), float(c["center"][1])
        ro, rin = float(c["r_outer"]), float(c["r_inner"])
        dist_origin = math.hypot(cx, cy)

        # 1. Edge to central core (node 0)
        core_gap = dist_origin - ro - rc
        _add_bidirectional_edge(0, u, cx, cy, dist_origin, core_gap, 0.0, etype=0)

        # 2. Edge to outer jacket (node 1)
        jacket_gap = r_in - dist_origin - ro
        jacket_chord = contact_chord_length((cx, cy), ro, (0.0, 0.0), r_in) if jacket_gap < 1e-3 else 0.0
        etype_j = 1 if jacket_chord > 0.0 else 3
        if etype_j == 1 or jacket_gap < 15.0:
            _add_bidirectional_edge(1, u, cx, cy, dist_origin, jacket_gap, jacket_chord, etype=etype_j)

        # 3. Pairwise edges between cladding components
        for j in range(i):
            other = components[j]
            v = j + 2
            ox, oy = float(other["center"][0]), float(other["center"][1])
            dx, dy = cx - ox, cy - oy
            d = math.hypot(dx, dy)
            glass_gap = max(
                d - ro - float(other["r_outer"]),
                rin - d - float(other["r_outer"]),
                float(other["r_inner"]) - d - ro,
            )
            c_oi = contact_chord_length((cx, cy), ro, (ox, oy), float(other["r_inner"]))
            c_io = contact_chord_length((cx, cy), rin, (ox, oy), float(other["r_outer"]))
            c_oo = contact_chord_length((cx, cy), ro, (ox, oy), float(other["r_outer"]))
            chord = max(c_oi, c_io, c_oo) if glass_gap < 1e-3 else 0.0

            if c["parent"] == other["id"] or other["parent"] == c["id"]:
                etype = 2  # Parent-child nesting contact
            else:
                etype = 3  # Sibling / inter-element clearance gap
            if etype == 2 or chord > 0.0 or glass_gap < 20.0:
                _add_bidirectional_edge(v, u, dx, dy, d, glass_gap, chord, etype=etype)

    edge_index = np.asarray([src_list, dst_list], dtype=np.int64)
    edge_attr = np.asarray(attr_list, dtype=np.float32)

    global_features = np.asarray([
        wl_um,
        k0,
        ns,
        rc,
        r_in,
        rc / r_in,
        min_bond,
        nguess_01,
        nguess_11,
        min_az_gap / rc,
        mean_az_gap / rc,
        r_hm3_um / rc,
        mean_walls_ray,
        frac_unshielded_ray,
        total_glass_area / jacket_area,
        float(np.mean(primary_sin_pi_m)) if primary_sin_pi_m else 0.0,
    ], dtype=np.float32)

    return dict(
        node_features=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        global_features=global_features,
        node_names=node_names,
        nguess_lp01=nguess_01,
        sigma_lp01=sigma_01,
        nguess_lp11=nguess_11,
        sigma_lp11=sigma_11,
        r_hm3_um=r_hm3_um,
        layout=layout,
    )
