"""Kernel objects: the abstract contract, concrete kernels, composition."""

from __future__ import annotations

from kernellib._kernels._additive import (
    Additive,
    EmpiricalDensity,
    GaussianDensity,
    Orthogonal,
    sobol_shares,
)
from kernellib._kernels._base import (
    AbstractKernel,
    AbstractPointwiseKernel,
    AbstractStationaryKernel,
)
from kernellib._kernels._compose import (
    ActiveDims,
    Periodised,
    Product,
    Scaled,
    Shift,
    Stretch,
    Sum,
    Warped,
)
from kernellib._kernels._derivative import (
    Derivative,
    DerivativeIndexed,
    derivative_inputs,
)
from kernellib._kernels._feature import ChangePoints, FeatureKernel, Modulated
from kernellib._kernels._nonstationary import (
    Distance,
    Index,
    Linear,
    Polynomial,
    SphericalLinear,
    Tanh,
)
from kernellib._kernels._residual import Residual, nystrom_kernel
from kernellib._kernels._spectral_mixture import SpectralMixture
from kernellib._kernels._stationary import (
    RBF,
    Constant,
    Cosine,
    Matern,
    Periodic,
    RationalQuadratic,
    White,
)


__all__ = [
    "RBF",
    "AbstractKernel",
    "AbstractPointwiseKernel",
    "AbstractStationaryKernel",
    "ActiveDims",
    "Additive",
    "ChangePoints",
    "Constant",
    "Cosine",
    "Derivative",
    "DerivativeIndexed",
    "Distance",
    "EmpiricalDensity",
    "FeatureKernel",
    "GaussianDensity",
    "Index",
    "Linear",
    "Matern",
    "Modulated",
    "Orthogonal",
    "Periodic",
    "Periodised",
    "Polynomial",
    "Product",
    "RationalQuadratic",
    "Residual",
    "Scaled",
    "Shift",
    "SpectralMixture",
    "SphericalLinear",
    "Stretch",
    "Sum",
    "Tanh",
    "Warped",
    "White",
    "derivative_inputs",
    "nystrom_kernel",
    "sobol_shares",
]
