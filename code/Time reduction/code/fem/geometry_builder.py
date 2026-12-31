"""Declarative circular AR-HCF geometry builder and fabrication validator.

Enforces fabrication rules across both Bayesian Optimization and Adjoint stages:
  1. Every hollow tube wall thickness must be in [1.1, 1.4] micrometers.
  2. Every declared fused contact must glue between 10 and 80 degrees of the smaller circle
     onto the bigger circle (or satisfy legacy min_contact_length when explicitly specified),
     without breaching the inner air bore of any tube.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import operator
from pathlib import Path
import re

from geometry_trimmer import contact_angle_deg, contact_chord_length, trim_circles

_DEFINITION = None
_FUNCTIONS = {
    name: getattr(math, name)
    for name in (
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "radians",
        "degrees",
        "exp",
        "log",
        "log10",
        "hypot",
        "floor",
        "ceil",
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
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RESERVED = set(_FUNCTIONS) | {
    "pi",
    "e",
    "parent_x",
    "parent_y",
    "parent_angle_deg",
    "parent_outer_radius",
    "parent_inner_radius",
}

MIN_TUBE_THICKNESS_UM = 1.1
MAX_TUBE_THICKNESS_UM = 1.4
MIN_CONTACT_LENGTH_UM = 3.0
MIN_CONTACT_ANGLE_DEG = 10.0
MAX_CONTACT_ANGLE_DEG = 80.0


def expression(value, names):
    """Interpret a numeric expression or a constraint comparison without eval."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("Nonfinite expression value")
        return value
    if not isinstance(value, str) or len(value) > 4096:
        raise ValueError("Expected a number or an arithmetic expression")
    tree = ast.parse(value, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 512:
        raise ValueError("Expression is too large")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            if node.id in ("pi", "e"):
                return getattr(math, node.id)
            raise KeyError(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 32:
                raise ValueError("Expression exponent must be between -32 and 32")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
            val = visit(node.operand)
            return (
                (not val)
                if isinstance(node.op, ast.Not)
                else (val if isinstance(node.op, ast.UAdd) else -val)
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and not node.keywords
        ):
            return _FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args))
        if isinstance(node, ast.Compare):
            left = visit(node.left)
            for op, right_node in zip(node.ops, node.comparators):
                if type(op) not in _COMPARE:
                    raise ValueError("Unsupported comparison")
                right = visit(right_node)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            for part in node.values:
                val = bool(visit(part))
                if isinstance(node.op, ast.And) and not val:
                    return False
                if isinstance(node.op, ast.Or) and val:
                    return True
            return isinstance(node.op, ast.And)
        if isinstance(node, ast.IfExp):
            return visit(node.body if visit(node.test) else node.orelse)
        raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")

    result = visit(tree)
    if not isinstance(result, (int, float, bool)) or not math.isfinite(result):
        raise ValueError("Expression did not produce a finite real number")
    return result


def _number(value, names, label):
    result = expression(value, names)
    if isinstance(result, bool):
        raise ValueError(f"{label} must be numeric, not boolean")
    return float(result)


def configure(definition):
    """Select an immutable-in-practice JSON definition for this process."""
    global _DEFINITION
    if not isinstance(definition, dict) or definition.get("schema_version") != 1:
        raise ValueError("Geometry schema_version must be 1")
    allowed_fields = {
        "schema_version",
        "name",
        "description",
        "patent_novelty_rationale",
        "parameters",
        "derived",
        "jacket",
        "min_core_radius",
        "min_clearance",
        "min_contact_length",
        "contact_angle_range",
        "tube_thickness_range",
        "components",
        "constraints",
        "best_parameters",
        "campaign_state",
    }
    unknown = set(definition) - allowed_fields
    if unknown:
        raise ValueError("Unknown geometry fields: " + ", ".join(sorted(unknown)))
    if "contact_angle_range" in definition:
        ang_pair = definition["contact_angle_range"]
        if (
            not isinstance(ang_pair, list)
            or len(ang_pair) != 2
            or any(type(v) not in (int, float) for v in ang_pair)
        ):
            raise ValueError("contact_angle_range must be [min_deg, max_deg]")
        a_lo, a_hi = float(ang_pair[0]), float(ang_pair[1])
        if not (0.0 < a_lo < a_hi < 360.0):
            raise ValueError("contact_angle_range requires 0 < min_deg < max_deg < 360")
    parameters = definition.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Geometry parameters must be a nonempty object")
    for name, setting in parameters.items():
        if not _NAME.fullmatch(name) or name in _RESERVED or name == "wavelength":
            raise ValueError(f"Invalid or reserved parameter name: {name}")
        if (
            not isinstance(setting, dict)
            or set(setting) - {"value", "bounds", "description"}
            or "value" not in setting
        ):
            raise ValueError(f"Parameter {name} requires value and optional bounds/description")
        if type(setting["value"]) not in (int, float):
            raise ValueError(f"Parameter {name} value must be a finite real number")
        _number(setting["value"], {}, name)
        if "bounds" in setting:
            pair = setting["bounds"]
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(f"Parameter {name} bounds must be [lower, upper]")
            if any(type(value) not in (int, float) for value in pair):
                raise ValueError(f"Parameter {name} bounds must be numeric")
            lo, hi = (_number(x, {}, name) for x in pair)
            if not lo < hi or not lo <= setting["value"] <= hi:
                raise ValueError(
                    f"Parameter {name} value must lie within strictly increasing bounds"
                )
    derived = definition.get("derived", {})
    if not isinstance(derived, dict):
        raise ValueError("derived must be an object of named expressions")
    for name in derived:
        if not _NAME.fullmatch(name) or name in _RESERVED or name in parameters:
            raise ValueError(f"Invalid, reserved, or duplicate derived name: {name}")
    if not isinstance(definition.get("jacket"), dict) or "inner_radius" not in definition["jacket"]:
        raise ValueError("Geometry requires jacket.inner_radius")
    if set(definition["jacket"]) - {"inner_radius", "silica_thickness", "pml_thickness"}:
        raise ValueError("Unknown jacket field")
    if not isinstance(definition.get("components"), list) or not definition["components"]:
        raise ValueError("Geometry requires a nonempty components list")
    previous = _DEFINITION
    _DEFINITION = copy.deepcopy(definition)
    try:
        resolved_layout({})
    except Exception:
        _DEFINITION = previous
        raise


def get_definition():
    if _DEFINITION is None:
        raise RuntimeError("Geometry definition has not been configured; call configure() first.")
    return copy.deepcopy(_DEFINITION)


def canonical_definition():
    """Return only the structural/mathematical definition (excluding runtime campaign_state)."""
    d = get_definition()
    d.pop("best_parameters", None)
    d.pop("campaign_state", None)
    return d


def geometry_fingerprint():
    return hashlib.sha256(
        json.dumps(canonical_definition(), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def default_parameters():
    return {name: setting["value"] for name, setting in get_definition()["parameters"].items()}


def variable_bounds():
    return {
        name: list(setting["bounds"])
        for name, setting in get_definition()["parameters"].items()
        if "bounds" in setting
    }


def _environment(parameters):
    definition = get_definition()
    unknown = set(parameters) - set(definition["parameters"]) - {"wavelength"}
    if unknown:
        raise ValueError("Unknown geometry parameters: " + ", ".join(sorted(unknown)))
    names = default_parameters()
    names.update({name: value for name, value in parameters.items() if name != "wavelength"})
    for name, value in names.items():
        names[name] = _number(value, {}, name)
    pending = dict(definition.get("derived", {}))
    while pending:
        before = len(pending)
        for name, formula in list(pending.items()):
            try:
                names[name] = _number(formula, names, name)
            except KeyError:
                continue
            del pending[name]
        if len(pending) == before:
            raise ValueError("Undefined or cyclic derived expressions: " + ", ".join(pending))
    return names


def resolved_layout(parameters=None):
    definition = get_definition()
    parameters = parameters or {}
    names = _environment(parameters)
    jacket = definition["jacket"]
    ri = _number(jacket["inner_radius"], names, "jacket.inner_radius")
    thickness = _number(jacket.get("silica_thickness", 3.0), names, "jacket.silica_thickness")
    pml = _number(jacket.get("pml_thickness", 3.0), names, "jacket.pml_thickness")
    if min(ri, thickness, pml) <= 0:
        raise ValueError("Jacket inner radius, silica thickness, and PML thickness must be positive")
    components, ids = [], set()

    def expand(specs, context, parent=None, prefix=""):
        sibling_names = set()
        for spec in specs:
            unknown = set(spec) - {
                "id",
                "kind",
                "repeat",
                "position",
                "outer_radius",
                "wall",
                "radius",
                "children",
                "contacts",
                "description",
            }
            if unknown:
                raise ValueError("Unknown component fields: " + ", ".join(sorted(unknown)))
            name = spec.get("id", "")
            if not isinstance(name, str) or not _NAME.fullmatch(name) or name in sibling_names:
                raise ValueError(f"Invalid or duplicate sibling component id: {name}")
            sibling_names.add(name)
            kind = spec.get("kind")
            if kind not in ("tube", "rod"):
                raise ValueError(f"{name}: kind must be tube or rod")
            repeat = spec.get("repeat")
            if repeat is None:
                count, index = 1, None
            elif isinstance(repeat, dict) and set(repeat) == {"count", "index"}:
                count, index = repeat["count"], repeat["index"]
                if type(count) is not int or not 1 <= count <= 1000:
                    raise ValueError(f"{name}: repeat.count must be a fixed integer from 1 to 1000")
                if (
                    not isinstance(index, str)
                    or not _NAME.fullmatch(index)
                    or index in context
                    or index in _RESERVED
                ):
                    raise ValueError(f"{name}: invalid or shadowed repeat index")
            else:
                raise ValueError(f"{name}: repeat requires count and index")
            for n in range(count):
                local = dict(context)
                if index:
                    local[index] = n
                label = prefix + name + (f"[{n}]" if repeat else "")
                if label in ids:
                    raise ValueError(f"Duplicate component id: {label}")
                ids.add(label)
                if len(ids) > 2000:
                    raise ValueError("Geometry expands to more than 2000 components")
                origin = parent["center"] if parent else (0.0, 0.0)
                if parent:
                    local.update(
                        parent_x=origin[0],
                        parent_y=origin[1],
                        parent_outer_radius=parent["r_outer"],
                        parent_inner_radius=parent["r_inner"],
                        parent_angle_deg=parent["angle_deg"],
                    )
                position = spec.get("position", {})
                if set(position) == {"x", "y"}:
                    x, y = (
                        _number(position[axis], local, label + ".position." + axis)
                        for axis in ("x", "y")
                    )
                    angle = math.degrees(math.atan2(y, x))
                elif set(position) == {"radius", "angle_deg"}:
                    rad = _number(position["radius"], local, label + ".position.radius")
                    angle = _number(position["angle_deg"], local, label + ".position.angle_deg")
                    if rad < 0:
                        raise ValueError(label + ": placement radius cannot be negative")
                    x = rad * math.cos(math.radians(angle))
                    y = rad * math.sin(math.radians(angle))
                else:
                    raise ValueError(label + ": position requires x/y or radius/angle_deg")
                ro = _number(
                    spec.get("outer_radius") if kind == "tube" else spec.get("radius"),
                    local,
                    label + ".radius",
                )
                wall = _number(spec.get("wall"), local, label + ".wall") if kind == "tube" else ro
                if ro <= 0 or not 0 < wall <= ro or (kind == "tube" and wall == ro):
                    raise ValueError(
                        label + ": positive radius and tube wall smaller than radius are required"
                    )
                contacts = spec.get("contacts", [])
                if not isinstance(contacts, list) or not all(
                    isinstance(item, str) for item in contacts
                ):
                    raise ValueError(label + ": contacts must be a list of component-id patterns")
                component = dict(
                    id=label,
                    kind=kind,
                    center=[origin[0] + x, origin[1] + y],
                    r_outer=ro,
                    r_inner=ro - wall,
                    wall=wall,
                    angle_deg=angle,
                    parent=parent["id"] if parent else None,
                    contacts=list(contacts),
                )
                components.append(component)
                children = spec.get("children", [])
                if not isinstance(children, list):
                    raise ValueError(label + ": children must be a list")
                expand(children, local, component, label + "/")

    expand(definition["components"], names)
    radius = ri
    for item in components:
        distance = math.hypot(*item["center"])
        if distance >= item["r_outer"]:
            candidate = distance - item["r_outer"]
        elif item["kind"] == "tube" and distance < item["r_inner"]:
            candidate = item["r_inner"] - distance
        else:
            candidate = 0.0
        radius = min(radius, candidate)
    return dict(
        parameters={name: names[name] for name in definition["parameters"]},
        derived={name: names[name] for name in definition.get("derived", {})},
        components=components,
        inner_radius=ri,
        r_silica=ri + thickness,
        r_pml=ri + thickness + pml,
        core_radius=radius,
    )


def _contact_matches(pattern, component, other_id):
    if pattern == "parent":
        return other_id == component["parent"]
    regex = re.escape(pattern).replace(r"\*", ".*").replace(r"\?", ".")
    return bool(re.fullmatch(regex, other_id))


def _declares_contact(component, other_id):
    return any(_contact_matches(pattern, component, other_id) for pattern in component["contacts"])


def _pair_contact_chord(item, other_Or_jacket, inner_radius=None):
    """Compute fused surface contact chord length (um) between item and jacket or another component."""
    if other_Or_jacket == "jacket":
        return contact_chord_length(item["center"], item["r_outer"], (0.0, 0.0), inner_radius)
    other = other_Or_jacket
    # Check outer-to-inner (nested inside parent) or outer-to-outer (external contact)
    c_oi = contact_chord_length(item["center"], item["r_outer"], other["center"], other["r_inner"])
    c_io = contact_chord_length(item["center"], item["r_inner"], other["center"], other["r_outer"])
    c_oo = contact_chord_length(item["center"], item["r_outer"], other["center"], other["r_outer"])
    return max(c_oi, c_io, c_oo)


def _pair_contact_angle_deg(item, other_Or_jacket, inner_radius=None):
    """Compute central angle (deg) of the smaller circle glued onto the bigger circle."""
    if other_Or_jacket == "jacket":
        if item["r_outer"] >= inner_radius:
            return 0.0
        return contact_angle_deg(
            item["center"], item["r_outer"], (0.0, 0.0), inner_radius, internal=True
        )
    other = other_Or_jacket
    if item["parent"] == other["id"]:
        if other["kind"] != "tube" or item["r_outer"] >= other["r_inner"]:
            return 0.0
        return contact_angle_deg(
            item["center"], item["r_outer"], other["center"], other["r_inner"], internal=True
        )
    if other["parent"] == item["id"]:
        if item["kind"] != "tube" or other["r_outer"] >= item["r_inner"]:
            return 0.0
        return contact_angle_deg(
            other["center"], other["r_outer"], item["center"], item["r_inner"], internal=True
        )
    a_oo = contact_angle_deg(
        item["center"], item["r_outer"], other["center"], other["r_outer"], internal=False
    )
    a_oi = (
        contact_angle_deg(
            item["center"], item["r_outer"], other["center"], other["r_inner"], internal=True
        )
        if other["r_inner"] > item["r_outer"]
        else 0.0
    )
    a_io = (
        contact_angle_deg(
            other["center"], other["r_outer"], item["center"], item["r_inner"], internal=True
        )
        if item["r_inner"] > other["r_outer"]
        else 0.0
    )
    return max(a_oo, a_oi, a_io)


def validate_geometry(**parameters):
    """Return feasibility and fabrication errors."""
    try:
        layout = resolved_layout(parameters)
        definition = get_definition()
        names = {**layout["parameters"], **layout["derived"]}
        errors = []
        minimum_core = _number(definition.get("min_core_radius", 10.0), names, "min_core_radius")
        clearance = _number(definition.get("min_clearance", 0.25), names, "min_clearance")
        use_angle_rule = "contact_angle_range" in definition or "min_contact_length" not in definition
        if use_angle_rule:
            ang_range = definition.get(
                "contact_angle_range", [MIN_CONTACT_ANGLE_DEG, MAX_CONTACT_ANGLE_DEG]
            )
            min_angle_deg, max_angle_deg = float(ang_range[0]), float(ang_range[1])
            min_contact = None
        else:
            min_angle_deg = max_angle_deg = None
            min_contact = _number(
                definition.get("min_contact_length", MIN_CONTACT_LENGTH_UM),
                names,
                "min_contact_length",
            )
        t_range = definition.get(
            "tube_thickness_range", [MIN_TUBE_THICKNESS_UM, MAX_TUBE_THICKNESS_UM]
        )
        t_min_allowed, t_max_allowed = float(t_range[0]), float(t_range[1])

        if minimum_core <= 0 or clearance < 0:
            errors.append("min_core_radius must be positive and min_clearance nonnegative")
        if layout["core_radius"] < minimum_core:
            errors.append(
                f"Inscribed core radius {layout['core_radius']:.6g} um is below {minimum_core:g} um"
            )
        components = layout["components"]
        by_id = {item["id"]: item for item in components}
        graph = {item["id"]: set() for item in components}
        graph["jacket"] = set()
        contact_lengths = {}
        contact_angles = {}

        for i, item in enumerate(components):
            name, ro, rin, wall = item["id"], item["r_outer"], item["r_inner"], item["wall"]
            # Fabrication Rule 1: Tube thickness between 1.1 and 1.4 um (allow 1e-3 margin for adjoint step)
            if item["kind"] == "tube":
                if not (t_min_allowed - 1e-3 <= wall <= t_max_allowed + 1e-3):
                    errors.append(
                        f"{name}: tube wall thickness {wall:.5g} um must be within [{t_min_allowed}, {t_max_allowed}] um"
                    )
            distance = math.hypot(*item["center"])
            if distance + ro >= layout["r_silica"] - 1e-7:
                errors.append(name + ": component reaches the outer computational silica boundary")
            if item["kind"] == "tube" and distance + rin >= layout["inner_radius"] - 1e-5:
                errors.append(name + ": tube inner bore breaches the jacket inner surface")
            if distance < 1e-7 and any(
                abs(radius - layout["inner_radius"]) < 1e-7 for radius in (ro, rin) if radius > 0
            ):
                errors.append(name + ": source circle coincides with the jacket ID")
            gap = layout["inner_radius"] - distance - ro
            if gap < clearance:
                if not _declares_contact(item, "jacket"):
                    errors.append(name + ": approaches or overlaps jacket without a declared contact")
            if gap < -1e-7:
                graph[name].add("jacket")
                graph["jacket"].add(name)
                chord = _pair_contact_chord(item, "jacket", layout["inner_radius"])
                ang = _pair_contact_angle_deg(item, "jacket", layout["inner_radius"])
                contact_lengths[(name, "jacket")] = chord
                contact_lengths[("jacket", name)] = chord
                contact_angles[(name, "jacket")] = ang
                contact_angles[("jacket", name)] = ang

            for other in components[:i]:
                d = math.dist(item["center"], other["center"])
                glass_gap = max(
                    d - ro - other["r_outer"],
                    rin - d - other["r_outer"],
                    other["r_inner"] - d - ro,
                )
                declared = _declares_contact(item, other["id"]) or _declares_contact(other, name)
                if glass_gap < clearance and not declared:
                    errors.append(
                        f"{name} and {other['id']}: glass gap {glass_gap:.6g} um is below {clearance:g} um; declare intended contacts"
                    )
                if glass_gap < -1e-7:
                    graph[name].add(other["id"])
                    graph[other["id"]].add(name)
                    chord = _pair_contact_chord(item, other)
                    ang = _pair_contact_angle_deg(item, other)
                    contact_lengths[(name, other["id"])] = chord
                    contact_lengths[(other["id"], name)] = chord
                    contact_angles[(name, other["id"])] = ang
                    contact_angles[(other["id"], name)] = ang
                    # Check that internal nesting does not breach parent wall or child bore
                    if item["parent"] == other["id"] or other["parent"] == name:
                        child = item if item["parent"] == other["id"] else other
                        parent = other if child is item else item
                        if d + child["r_outer"] >= parent["r_outer"] - 1e-5:
                            errors.append(f"{child['id']}: outer wall breaches parent {parent['id']} outer wall")
                        if child["kind"] == "tube" and d + child["r_inner"] >= parent["r_inner"] - 1e-5:
                            errors.append(f"{child['id']}: inner bore breaches parent {parent['id']} inner wall")
                if d < 1e-7 and any(
                    abs(a - b) < 1e-7
                    for a in (ro, rin)
                    if a > 0
                    for b in (other["r_outer"], other["r_inner"])
                    if b > 0
                ):
                    errors.append(f"{name} and {other['id']}: coincident source circles are unsupported")

        for item in components:
            for pattern in item["contacts"]:
                targets = {
                    target
                    for target in graph
                    if target != item["id"] and _contact_matches(pattern, item, target)
                }
                if not targets:
                    errors.append(f"{item['id']}: declared contact {pattern!r} matches no other component")
                else:
                    matched = graph[item["id"]].intersection(targets)
                    if not matched:
                        errors.append(
                            f"{item['id']}: declared contact {pattern!r} requires positive glass overlap"
                        )
                    elif use_angle_rule:
                        # Fabrication Rule 2: Glued arc angle of smaller circle in [min_angle_deg, max_angle_deg]
                        angles_matched = [contact_angles.get((item["id"], t), 0.0) for t in matched]
                        best_ang = max(angles_matched)
                        if best_ang < min_angle_deg - 1e-3:
                            errors.append(
                                f"{item['id']}: glued contact angle {best_ang:.4g} deg with {pattern!r} is below minimum {min_angle_deg:g} deg"
                            )
                        for ang_val in angles_matched:
                            if ang_val > max_angle_deg + 1e-3:
                                errors.append(
                                    f"{item['id']}: glued contact angle {ang_val:.4g} deg with {pattern!r} exceeds maximum {max_angle_deg:g} deg"
                                )
                    else:
                        # Legacy Fabrication Rule 2 (Design 01): Glued to a surface by at least min_contact um
                        best_chord = max(contact_lengths.get((item["id"], t), 0.0) for t in matched)
                        if best_chord < min_contact - 1e-3:
                            errors.append(
                                f"{item['id']}: glued contact width {best_chord:.4g} um with {pattern!r} is below minimum {min_contact:g} um"
                            )

        visited, pending = {"jacket"}, ["jacket"]
        while pending:
            for neighbor in graph[pending.pop()] - visited:
                visited.add(neighbor)
                pending.append(neighbor)
        floating = set(graph) - visited
        if floating:
            errors.append(
                "Glass components are not fused to the jacket: " + ", ".join(sorted(floating))
            )
        for constraint in definition.get("constraints", []):
            if not isinstance(constraint, dict) or set(constraint) != {"expression", "message"}:
                errors.append("Each constraint requires expression and message")
            elif not expression(constraint["expression"], names):
                errors.append(str(constraint["message"]))
        return errors
    except (ValueError, KeyError, TypeError, ArithmeticError, SyntaxError) as exc:
        return [f"{type(exc).__name__}: {exc}"]


def min_glued_contact_um(parameters=None):
    """Return the minimum glued surface chord length (um) across all declared contacts."""
    layout = resolved_layout(parameters)
    components = layout["components"]
    chords = []
    for item in components:
        for pattern in item["contacts"]:
            if pattern == "jacket":
                chords.append(_pair_contact_chord(item, "jacket", layout["inner_radius"]))
            else:
                matches = [
                    other
                    for other in components
                    if other["id"] != item["id"] and _contact_matches(pattern, item, other["id"])
                ]
                if matches:
                    chords.append(max(_pair_contact_chord(item, other) for other in matches))
    return min(chords) if chords else 0.0


def glued_contact_angles_deg(parameters=None):
    """Return all declared glued contact angles (degrees of smaller circle) across the layout."""
    layout = resolved_layout(parameters)
    components = layout["components"]
    angles = []
    for item in components:
        for pattern in item["contacts"]:
            if pattern == "jacket":
                angles.append(_pair_contact_angle_deg(item, "jacket", layout["inner_radius"]))
            else:
                matches = [
                    other
                    for other in components
                    if other["id"] != item["id"] and _contact_matches(pattern, item, other["id"])
                ]
                if matches:
                    angles.append(max(_pair_contact_angle_deg(item, other) for other in matches))
    return angles


def min_glued_contact_deg(parameters=None):
    """Return minimum declared glued contact angle (deg of smaller circle)."""
    angles = glued_contact_angles_deg(parameters)
    return min(angles) if angles else 0.0


def max_glued_contact_deg(parameters=None):
    """Return maximum declared glued contact angle (deg of smaller circle)."""
    angles = glued_contact_angles_deg(parameters)
    return max(angles) if angles else 0.0


def core_radius(parameters):
    return resolved_layout(parameters)["core_radius"]


def computational_radii(parameters):
    layout = resolved_layout(parameters)
    return layout["r_silica"], layout["r_pml"]


def build_geometry(output_dir=None, dxf_filename=None, write_aux=True, **parameters):
    """Write fused solver DXF (and optional raw/trimmed auxiliary DXFs for solver workdirs)."""
    import ezdxf

    errors = validate_geometry(**parameters)
    if errors:
        raise ValueError("Invalid geometry: " + "; ".join(errors))
    layout = resolved_layout(parameters)
    folder = Path(output_dir or Path(__file__).parent / "preview").resolve()
    folder.mkdir(parents=True, exist_ok=True)

    tubes, rods = [], []
    for item in layout["components"]:
        if item["kind"] == "tube":
            tubes.append(item)
        else:
            rods.append(dict(center=item["center"], radius=item["r_outer"], layer="Rod"))

    if write_aux:
        doc = ezdxf.new("R2010")
        doc.units = 13
        for name in ("ID", "Main outer", "Main inner", "Rod"):
            doc.layers.new(name)
        raw = doc.modelspace()
        raw.add_circle((0.0, 0.0), layout["inner_radius"], dxfattribs={"layer": "ID"})
        for item in layout["components"]:
            if item["kind"] == "tube":
                raw.add_circle(item["center"], item["r_outer"], dxfattribs={"layer": "Main outer"})
                raw.add_circle(item["center"], item["r_inner"], dxfattribs={"layer": "Main inner"})
            else:
                raw.add_circle(item["center"], item["r_outer"], dxfattribs={"layer": "Rod"})
        doc.saveas(folder / "geometry.dxf")

    contours = trim_circles(
        dict(center=(0.0, 0.0), radius=layout["inner_radius"]), tubes, [], [], rods
    )
    if not contours:
        raise ValueError("Trimming produced no glass/air contours")

    def add_contours(msp, silica=False):
        for geom in contours:
            layer = "Silica" if silica else geom[-1]
            if geom[0] == "CIRCLE":
                _, center, radius, _ = geom
                msp.add_circle(center, radius, dxfattribs={"layer": layer})
            else:
                _, center, radius, start, end, _ = geom
                msp.add_arc(center, radius, start, end, dxfattribs={"layer": layer})

    if write_aux:
        trimmed = ezdxf.new("R2010")
        trimmed.units = 13
        for name in ("ID", "Main outer", "Main inner", "Rod"):
            trimmed.layers.new(name)
        add_contours(trimmed.modelspace())
        trimmed.saveas(folder / "geometry_trimmed.dxf")

    ready = ezdxf.new("R2010")
    ready.units = 13
    ready.layers.new("Silica")
    ready.layers.new("PML")
    msp = ready.modelspace()
    add_contours(msp, silica=True)
    rs, rp = layout["r_silica"], layout["r_pml"]
    msp.add_circle((0.0, 0.0), rs, dxfattribs={"layer": "Silica"})
    msp.add_circle((0.0, 0.0), rp, dxfattribs={"layer": "PML"})
    for x, y in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
        msp.add_line((rs * x, rs * y), (rp * x, rp * y), dxfattribs={"layer": "PML"})
    target_name = dxf_filename or "geometry_comsol.dxf"
    path = folder / target_name
    ready.saveas(path)
    return path


def plot_geometry(output_path, subtitle=None, **parameters):
    """Render a clean cross-section figure of the AR-HCF design."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge
    import textwrap

    layout = resolved_layout(parameters)
    min_bond = min_glued_contact_um(parameters)
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    ax.set_facecolor("#f8fafc")

    # Jacket silica ring
    ax.add_patch(
        Wedge(
            (0.0, 0.0),
            layout["r_silica"],
            0,
            360,
            width=layout["r_silica"] - layout["inner_radius"],
            facecolor="#64748b",
            edgecolor="#334155",
            lw=0.8,
            label="Silica Jacket",
        )
    )
    # Interior air region
    ax.add_patch(Circle((0.0, 0.0), layout["inner_radius"], facecolor="#ffffff", edgecolor="none"))

    # Draw tubes and rods
    for item in layout["components"]:
        if item["kind"] == "tube":
            color = "#0284c7" if item["parent"] is None else "#0ea5e9"
            if item["parent"] and "/" in item["parent"]:
                color = "#38bdf8"
            ax.add_patch(
                Wedge(
                    item["center"],
                    item["r_outer"],
                    0,
                    360,
                    width=item["r_outer"] - item["r_inner"],
                    facecolor=color,
                    edgecolor="#0369a1",
                    lw=0.4,
                )
            )
        else:
            ax.add_patch(
                Circle(
                    item["center"],
                    item["r_outer"],
                    facecolor="#0d9488",
                    edgecolor="#115e59",
                    lw=0.5,
                )
            )

    # Inscribed core disk
    ax.add_patch(
        Circle(
            (0.0, 0.0),
            layout["core_radius"],
            fill=False,
            edgecolor="#dc2626",
            linestyle="--",
            lw=1.3,
            label=f"Inscribed Core (R = {layout['core_radius']:.2f} um)",
        )
    )

    limit = layout["r_silica"] * 1.05
    ax.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect="equal",
        xlabel="x (um)",
        ylabel="y (um)",
    )
    defn = get_definition()
    title = defn.get("name", "AR-HCF Design")
    if "contact_angle_range" in defn or "min_contact_length" not in defn:
        min_ang = min_glued_contact_deg(parameters)
        max_ang = max_glued_contact_deg(parameters)
        bond_str = f"Glued Arc = {min_ang:.1f}-{max_ang:.1f} deg"
    else:
        bond_str = f"Min Glued Contact = {min_bond:.2f} um"
    info_line = (
        f"Core R = {layout['core_radius']:.2f} um | Jacket ID = {2*layout['inner_radius']:.1f} um | "
        f"{bond_str}"
    )
    if subtitle:
        info_line += f"\n{subtitle}"
    ax.set_title(
        textwrap.fill(title, 65) + "\n" + info_line,
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
