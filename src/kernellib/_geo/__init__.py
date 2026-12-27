"""Kernels and tools for data on the Earth.

Geographic inputs are ``(N, 2)`` arrays of ``(lon, lat)``, longitude first, in
degrees by default. See ``docs/api/geo.md`` and the distances in
`kernellib.functional` (`great_circle_distance`, `chordal_distance`).
"""

from __future__ import annotations

from kernellib._geo._advection import Advected, RandomAdvectionRBF
from kernellib._geo._anisotropy import GeometricAnisotropy, LinearTransform
from kernellib._geo._axial import JunStein, LatitudeScaled, LegendreLatitudeFn
from kernellib._geo._chordal import Chordal
from kernellib._geo._great_circle import (
    AbstractGreatCircleKernel,
    GreatCircleAskey,
    GreatCircleCauchy,
    GreatCircleExponential,
    GreatCirclePoweredExponential,
    GreatCircleSpherical,
    GreatCircleWendland,
)
from kernellib._geo._linear_model import LinearModelKernel
from kernellib._geo._localization import localization_matrix
from kernellib._geo._mesh import (
    AbstractMeshKernel,
    MeshHeat,
    MeshMatern,
    mesh_fem_matrices,
    mesh_fem_projector,
)
from kernellib._geo._models import (
    Cubic,
    GeneralizedCauchy,
    HoleEffect,
    Pentaspherical,
    Spherical,
    Stable,
    Wendland,
)
from kernellib._geo._nonstationary import Gibbs, PaciorekSchervish
from kernellib._geo._spacetime import Gneiting
from kernellib._geo._sphere_series import (
    AbstractSphereSeriesKernel,
    SphereHeat,
    SphereMatern,
    SphereSeries,
)
from kernellib._geo._taper import Tapered, tapered_operator
from kernellib._geo._variogram import Variogram, empirical_variogram, fit_variogram
from kernellib._geo._vector import CurlFree, DivergenceFree, Helmholtz, vector_inputs


__all__ = [
    "AbstractGreatCircleKernel",
    "AbstractMeshKernel",
    "AbstractSphereSeriesKernel",
    "Advected",
    "Chordal",
    "Cubic",
    "CurlFree",
    "DivergenceFree",
    "GeneralizedCauchy",
    "GeometricAnisotropy",
    "Gibbs",
    "Gneiting",
    "GreatCircleAskey",
    "GreatCircleCauchy",
    "GreatCircleExponential",
    "GreatCirclePoweredExponential",
    "GreatCircleSpherical",
    "GreatCircleWendland",
    "Helmholtz",
    "HoleEffect",
    "JunStein",
    "LatitudeScaled",
    "LegendreLatitudeFn",
    "LinearModelKernel",
    "LinearTransform",
    "MeshHeat",
    "MeshMatern",
    "PaciorekSchervish",
    "Pentaspherical",
    "RandomAdvectionRBF",
    "SphereHeat",
    "SphereMatern",
    "SphereSeries",
    "Spherical",
    "Stable",
    "Tapered",
    "Variogram",
    "Wendland",
    "empirical_variogram",
    "fit_variogram",
    "localization_matrix",
    "mesh_fem_matrices",
    "mesh_fem_projector",
    "tapered_operator",
    "vector_inputs",
]
