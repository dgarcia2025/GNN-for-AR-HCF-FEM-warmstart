"""Exact circle/arc trimming for fused glass boundaries."""
import math

LAYER_ID = "ID"
LAYER_MAIN_OUTER = "Main outer"
LAYER_MAIN_INNER = "Main inner"
LAYER_NESTED_OUTER = "Nested outer"
LAYER_NESTED_INNER = "Nested inner"
LAYER_SUPPORT_OUTER = "Support outer"
LAYER_SUPPORT_INNER = "Support inner"
LAYER_ROD = "Rod"


def circle_intersection_angles(c1, r1, c2, r2, tol=1e-9):
    """Return the two angles (radians, 0-2pi) where circle (c2,r2) intersects (c1,r1)."""
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    d = math.hypot(dx, dy)
    if d > r1 + r2 + tol or d < abs(r1 - r2) - tol or d == 0:
        return []
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    a = max(-r1, min(r1, a))
    theta = math.atan2(dy, dx)
    alpha = math.acos(a / r1)
    return [(theta - alpha) % (2 * math.pi), (theta + alpha) % (2 * math.pi)]


def contact_chord_length(c1, r1, c2, r2):
    """Return exact chord length (um) of the intersection between two circles, or 0.0."""
    d = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
    if d <= 1e-12 or d >= r1 + r2 or d <= abs(r1 - r2):
        return 0.0
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h2 = r1**2 - a**2
    return 2.0 * math.sqrt(max(0.0, h2))


def contact_angle_deg(c1, r1, c2, r2, internal=False):
    """Return exact central angle (degrees, 0..360) of the smaller circle glued to the bigger circle."""
    d = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
    if r1 <= 0 or r2 <= 0 or d <= 1e-12 or d >= r1 + r2 or d <= abs(r1 - r2):
        return 0.0
    r_small = min(r1, r2)
    r_big = max(r1, r2)
    if internal:
        cos_half = (r_big**2 - d**2 - r_small**2) / (2.0 * d * r_small)
    else:
        cos_half = (d**2 + r_small**2 - r_big**2) / (2.0 * d * r_small)
    cos_half = max(-1.0, min(1.0, cos_half))
    return 2.0 * math.degrees(math.acos(cos_half))


def point_inside_circle(pt, center, radius):
    return math.hypot(pt[0] - center[0], pt[1] - center[1]) < radius


def point_in_annulus(pt, center, r_outer, r_inner):
    d = math.hypot(pt[0] - center[0], pt[1] - center[1])
    return r_inner < d < r_outer


def is_glass(pt, id_circle, groups_A, groups_B, groups_S, rods):
    """True when pt sits inside solid glass (cladding, tube walls, or rods)."""
    if id_circle is not None:
        if not point_inside_circle(pt, id_circle["center"], id_circle["radius"]):
            return True
    for g in groups_A:
        if point_in_annulus(pt, g["center"], g["r_outer"], g["r_inner"]):
            return True
    for g in groups_B:
        if point_in_annulus(pt, g["center"], g["r_outer"], g["r_inner"]):
            return True
    for g in groups_S:
        if point_in_annulus(pt, g["center"], g["r_outer"], g["r_inner"]):
            return True
    for rod in rods:
        if point_inside_circle(pt, rod["center"], rod["radius"]):
            return True
    return False


def is_boundary_arc(center, radius, mid_angle, id_circle, groups_A, groups_B, groups_S, rods):
    """An arc is a visible boundary when one side is glass and the other is air."""
    midpoint = (
        center[0] + radius * math.cos(mid_angle),
        center[1] + radius * math.sin(mid_angle),
    )
    circles = [(id_circle["center"], id_circle["radius"])] if id_circle else []
    for group in groups_A + groups_B + groups_S:
        circles.extend([(group["center"], group["r_outer"]), (group["center"], group["r_inner"])])
    circles.extend((rod["center"], rod["radius"]) for rod in rods)
    offset = min(0.02, radius * 0.01)
    for other_center, other_radius in circles:
        if (
            math.hypot(center[0] - other_center[0], center[1] - other_center[1]) < 1e-12
            and abs(radius - other_radius) < 1e-12
        ):
            continue
        clearance = abs(
            math.hypot(midpoint[0] - other_center[0], midpoint[1] - other_center[1]) - other_radius
        )
        offset = min(offset, clearance / 4)
    pt_out = (
        center[0] + (radius + offset) * math.cos(mid_angle),
        center[1] + (radius + offset) * math.sin(mid_angle),
    )
    pt_in = (
        center[0] + (radius - offset) * math.cos(mid_angle),
        center[1] + (radius - offset) * math.sin(mid_angle),
    )
    return is_glass(pt_out, id_circle, groups_A, groups_B, groups_S, rods) != is_glass(
        pt_in, id_circle, groups_A, groups_B, groups_S, rods
    )


def compute_arcs(center, radius, trimmer_circles, boundary_func):
    """Split a circle into arcs at intersection points with trimmer_circles."""
    angles = []
    for tc, tr in trimmer_circles:
        angles.extend(circle_intersection_angles(center, radius, tc, tr))
    if not angles:
        return (
            [("CIRCLE", center, radius)]
            if any(boundary_func(center, radius, a) for a in [0.0, math.pi / 2, math.pi, 3 * math.pi / 2])
            else []
        )
    angles.sort()
    unique = [angles[0]]
    for a in angles[1:]:
        if abs(a - unique[-1]) > 1e-6:
            unique.append(a)
    if abs(unique[0] + 2 * math.pi - unique[-1]) < 1e-6:
        unique.pop()
    if len(unique) < 2:
        test_a = (unique[0] + math.pi) % (2 * math.pi)
        return [("CIRCLE", center, radius)] if boundary_func(center, radius, test_a) else []
    arcs = []
    for i in range(len(unique)):
        a1 = unique[i]
        a2 = unique[(i + 1) % len(unique)]
        mid = a1 + ((a2 - a1) % (2 * math.pi)) / 2.0
        if boundary_func(center, radius, mid):
            arcs.append(("ARC", center, radius, math.degrees(a1), math.degrees(a2)))
    return arcs


def remove_dangling_arcs(geoms, tol=1e-3):
    """Iteratively remove arcs that have at least one unconnected endpoint."""
    current = list(geoms)
    while True:
        arc_endpoints = []
        for idx, g in enumerate(current):
            if g[0] == "ARC":
                _, center, r, sd, ed, _ = g
                p1 = (
                    center[0] + r * math.cos(math.radians(sd)),
                    center[1] + r * math.sin(math.radians(sd)),
                )
                p2 = (
                    center[0] + r * math.cos(math.radians(ed)),
                    center[1] + r * math.sin(math.radians(ed)),
                )
                arc_endpoints.append((idx, p1, p2))
        to_remove = set()
        for i, (idx1, p1a, p1b) in enumerate(arc_endpoints):
            a_ok = b_ok = False
            for j, (idx2, p2a, p2b) in enumerate(arc_endpoints):
                if i == j:
                    continue
                if not a_ok and (
                    math.hypot(p1a[0] - p2a[0], p1a[1] - p2a[1]) < tol
                    or math.hypot(p1a[0] - p2b[0], p1a[1] - p2b[1]) < tol
                ):
                    a_ok = True
                if not b_ok and (
                    math.hypot(p1b[0] - p2a[0], p1b[1] - p2a[1]) < tol
                    or math.hypot(p1b[0] - p2b[0], p1b[1] - p2b[1]) < tol
                ):
                    b_ok = True
                if a_ok and b_ok:
                    break
            if not (a_ok and b_ok):
                to_remove.add(idx1)
        if not to_remove:
            break
        current = [g for i, g in enumerate(current) if i not in to_remove]
    return current


def trim_circles(id_circle, groups_A, groups_B, groups_S, rods):
    """Return the exact boundary of the union of glass, without writing files."""
    all_circles = [id_circle]
    for prefix, groups in [("Main", groups_A), ("Nested", groups_B), ("Support", groups_S)]:
        for group in groups:
            for side in ("outer", "inner"):
                all_circles.append(
                    dict(center=group["center"], radius=group[f"r_{side}"], layer=f"{prefix} {side}")
                )
    all_circles.extend(rods)

    def boundary_check(center, radius, mid_angle):
        return is_boundary_arc(center, radius, mid_angle, id_circle, groups_A, groups_B, groups_S, rods)

    all_geoms = []
    for i, circle in enumerate(all_circles):
        trimmers = [(c["center"], c["radius"]) for j, c in enumerate(all_circles) if j != i]
        for geom in compute_arcs(circle["center"], circle["radius"], trimmers, boundary_check):
            all_geoms.append(geom + (circle.get("layer", LAYER_ID),))
    closed = remove_dangling_arcs(all_geoms, tol=1e-7)
    if len(closed) != len(all_geoms):
        raise ValueError("Trimming produced unconnected arcs; refusing to export incomplete geometry.")
    return closed
