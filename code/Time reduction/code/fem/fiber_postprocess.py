#!/usr/bin/env python
"""
fiber_postprocess.py -- STEP 3/3 of the open-source FEM modal solver.
Provides FieldEvaluator for Poynting vector Sz and electric field integration.
"""
import math
import numpy as np
from ngsolve import (
    Mesh,
    GridFunction,
    CoefficientFunction,
    Integrate,
    Conj,
    grad,
    TaskManager,
)
from fiber_solve import build_space

EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
Y0 = math.sqrt(EPS0 / MU0)


class FieldEvaluator:
    """Builds NGSolve coefficient functions for one eigenvector (real coordinates, no PML)."""

    def __init__(self, run):
        self.run = run
        self.mesh = Mesh(run["mesh"])
        self.X = build_space(self.mesh, run["order"], run["order_z"])
        self.gf = GridFunction(self.X)
        self.intorder = 2 * run["order"] + 2
        self._pt_cache = {}

    def set(self, vec, neff_c, k0):
        self.gf.vec.FV().NumPy()[:] = vec
        Et, ez = self.gf.components
        neff_p = np.conj(neff_c)
        beta = complex(k0 * neff_p)
        Ez = -1j * beta * ez
        W = Et + grad(ez)
        self.Ex, self.Ey, self.Ez = Et[0], Et[1], Ez
        self.E2 = (Et[0] * Conj(Et[0]) + Et[1] * Conj(Et[1]) + Ez * Conj(Ez)).real
        self.Sz = (
            0.5 * Y0 * complex(np.conj(neff_p)) * (Et[0] * Conj(W[0]) + Et[1] * Conj(W[1]))
        ).real
        self.fields_c = CoefficientFunction((Conj(Et[0]), Conj(Et[1]), Conj(Ez)))

    def integrate(self, cf, mats):
        with TaskManager():
            return float(
                np.real(
                    Integrate(
                        cf, self.mesh, order=self.intorder, definedon=self.mesh.Materials(mats)
                    )
                )
            )
