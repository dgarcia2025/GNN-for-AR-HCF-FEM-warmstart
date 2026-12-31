"""Conservative LP-family qualification from complex transverse electric fields.

Projects complex transverse FEM electric fields (Ex, Ey) onto orthonormal Bessel
subspaces for competing LP families (LP01, LP11, LP21, LP02, LP31, LP12, LP03)
across two distinct radial/angular Gauss-Legendre quadratures inside the air core.
"""
import math
import numpy as np
from scipy.special import jn_zeros, jv

IDENTIFICATION_VERSION = "complex-vector-bessel-subspace-v1"
DEFAULT_IDENTIFICATION = dict(
    min_purity=0.70,
    min_margin=0.20,
    min_coverage=0.70,
    min_independence=0.10,
    radial_points=24,
    angular_points=80,
)
FAMILIES = {
    "LP01": (0, 1),
    "LP11": (1, 1),
    "LP21": (2, 1),
    "LP02": (0, 2),
    "LP31": (3, 1),
    "LP12": (1, 2),
    "LP03": (0, 3),
}


def identification_settings(settings=None):
    settings = {**DEFAULT_IDENTIFICATION, **(settings or {})}
    if set(settings) != set(DEFAULT_IDENTIFICATION):
        raise ValueError("Unknown mode identification setting")
    for key in ("min_purity", "min_margin", "min_coverage", "min_independence"):
        value = settings[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"identification.{key} must lie in (0, 1]")
    if settings["min_purity"] <= 0.5 or settings["min_coverage"] <= 0.5:
        raise ValueError("Mode purity and coverage must exceed 0.5")
    for key, minimum in (("radial_points", 16), ("angular_points", 48)):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"identification.{key} must be an integer >= {minimum}")
    return settings


def inscribed_core_radius(parameters):
    """Origin-centered air disk computed from the configured material geometry."""
    from geometry_builder import core_radius

    radius = core_radius({k: v for k, v in parameters.items() if k != "wavelength"})
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Nonpositive identification disk radius")
    return radius


class LPProjector:
    def __init__(self, radius, center=(0.0, 0.0), settings=None):
        self.settings = identification_settings(settings)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Identification radius must be finite and positive")
        self.radius = radius
        nodes, weights = np.polynomial.legendre.leggauss(self.settings["radial_points"])
        radial = (nodes + 1) / 2
        theta = np.arange(self.settings["angular_points"]) * 2 * np.pi / self.settings["angular_points"]
        self.r, self.theta = np.meshgrid(radial, theta, indexing="ij")
        self.r, self.theta = self.r.ravel(), self.theta.ravel()
        self.x = center[0] + radius * self.r * np.cos(self.theta)
        self.y = center[1] + radius * self.r * np.sin(self.theta)
        self.weights = np.repeat(weights / 2 * radial, len(theta)) * 2 * np.pi / len(theta)
        self.sqrt_weights = np.repeat(np.sqrt(self.weights), 2)
        self.bases = {}
        for family, (ell, radial_index) in FAMILIES.items():
            envelope = jv(ell, jn_zeros(ell, radial_index)[-1] * self.r)
            angular = [np.cos(ell * self.theta)]
            if ell:
                angular.append(np.sin(ell * self.theta))
            vectors = []
            for angle in angular:
                for component in range(2):
                    field = np.zeros((len(self.r), 2))
                    field[:, component] = envelope * angle
                    vectors.append(field.ravel() * self.sqrt_weights)
            self.bases[family] = np.linalg.qr(np.asarray(vectors).T)[0].T

    def classify(self, fields, eligible=None):
        """fields[mode, point, Cartesian component]; phase/polarisation invariant."""
        fields = np.asarray(fields, complex)
        if fields.ndim != 3 or fields.shape[1:] != (len(self.r), 2):
            raise ValueError("Expected transverse fields of shape (modes, points, 2)")
        weighted = fields.reshape(len(fields), -1) * self.sqrt_weights
        norms = np.linalg.norm(weighted, axis=1)
        valid = np.isfinite(weighted).all(axis=1) & np.isfinite(norms) & (norms > 0)
        eligible = valid if eligible is None else valid & np.asarray(eligible, bool)
        normalized = np.zeros_like(weighted)
        normalized[valid] = weighted[valid] / norms[valid, None]
        scores = {
            name: np.clip(np.sum(abs(normalized @ basis.conj().T) ** 2, axis=1), 0, 1)
            for name, basis in self.bases.items()
        }
        reports = []
        for i in range(len(fields)):
            ranked = sorted(scores, key=lambda name: scores[name][i], reverse=True)
            family, other = ranked[:2]
            purity = float(scores[family][i])
            margin = purity - float(scores[other][i])
            qualified = bool(
                valid[i]
                and purity >= self.settings["min_purity"]
                and margin >= self.settings["min_margin"]
            )
            reports.append(
                dict(
                    method=IDENTIFICATION_VERSION,
                    family=family if qualified else "unresolved",
                    best_family=family,
                    purity=purity,
                    margin=margin,
                    scores={name: float(values[i]) for name, values in scores.items()},
                    qualified=qualified,
                    family_complete=False,
                )
            )
        for family, dimension in (("LP01", 2), ("LP11", 4)):
            indices = [i for i, report in enumerate(reports) if eligible[i] and report["family"] == family]
            coverage, independence = 0.0, 0.0
            if len(indices) == dimension:
                _, singular, vh = np.linalg.svd(normalized[indices], full_matrices=False)
                independence = float((singular[-1] / singular[0]) ** 2)
                overlaps = self.bases[family].conj() @ vh.T
                coverage = float(np.clip(np.linalg.svd(overlaps, compute_uv=False)[-1] ** 2, 0, 1))
            complete = (
                len(indices) == dimension
                and coverage >= self.settings["min_coverage"]
                and independence >= self.settings["min_independence"]
            )
            for i in indices:
                reports[i].update(
                    family_complete=bool(complete),
                    family_size=len(indices),
                    coverage=coverage,
                    independence=independence,
                )
        return reports


def annotate_modes(
    rows,
    mesh,
    space,
    vectors,
    radius,
    center=(0.0, 0.0),
    settings=None,
    p_core_threshold=0.4,
    residual_tol=1e-7,
):
    """Sample actual FEM fields on two disk quadratures; never use intensity only."""
    import ngsolve as ng

    settings = identification_settings(settings)
    if len(rows) != len(vectors):
        raise ValueError("Mode rows and field vectors have different lengths")
    eligible = []
    for row in rows:
        values = [row.get(k) for k in ("re", "CL", "pcore", "residual")]
        finite = all(isinstance(v, (float, int)) and math.isfinite(v) for v in values)
        eligible.append(
            bool(
                finite
                and 0.98 <= values[0] <= 1.0
                and values[1] > 0
                and p_core_threshold <= values[2] <= 1.001
                and 0 <= values[3] <= residual_tol
            )
        )
    reports = []
    for refinement in (0, 1):
        sampling = {
            **settings,
            "radial_points": settings["radial_points"] + 8 * refinement,
            "angular_points": settings["angular_points"] + 16 * refinement,
        }
        projector = LPProjector(radius, center, sampling)
        points = mesh(projector.x, projector.y)
        air = mesh.MaterialCF({"air": 1.0}, default=0.0)
        if not np.all(np.asarray(air(points)) > 0.5):
            raise ValueError("Identification disk contains non-air points")
        gf = ng.GridFunction(space)
        fields = []
        for vector in vectors:
            gf.vec.FV().NumPy()[:] = vector
            fields.append(np.asarray(gf.components[0](points)).reshape(-1, 2))
        reports.append(projector.classify(fields, eligible))
    for row, coarse, fine in zip(rows, *reports):
        stable = (
            coarse["family"] == fine["family"]
            and coarse["qualified"]
            and fine["qualified"]
            and abs(coarse["purity"] - fine["purity"]) <= 0.03
        )
        fine.update(
            sampling_stable=bool(stable),
            disk_radius_um=radius,
            family_complete=bool(stable and coarse["family_complete"] and fine["family_complete"]),
        )
        if not stable:
            fine.update(qualified=False, family="unresolved")
        row["lp"] = fine
    for family, dimension in (("LP01", 2), ("LP11", 4)):
        members = [r for r, candidate in zip(rows, eligible) if candidate and r["lp"]["family"] == family]
        complete = len(members) == dimension and all(r["lp"]["family_complete"] for r in members)
        for row in members:
            row["lp"]["family_complete"] = bool(complete)
    return rows


def verified_metrics(metrics):
    return bool(
        metrics
        and metrics.get("lp11_verified") is True
        and metrics.get("identification") == IDENTIFICATION_VERSION
        and len(metrics.get("lp11_modes", [])) == 4
        and len(set(metrics.get("fm_modes", []) + metrics.get("lp11_modes", []))) == 6
        and metrics.get("independent_searches_verified") is True
    )
