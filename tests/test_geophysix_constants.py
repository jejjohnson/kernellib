"""kernellib's Earth radius equals geophysix's.

`import kernellib` does not load geophysix (its array backend stays out of the
import, ``tests/test_imports.py``), so kernellib repeats the constant, and this
test keeps the copy equal.
"""

from __future__ import annotations

import math

import kernellib as kl


def test_earth_radius_km_is_the_iugg_mean_radius() -> None:
    from geophysix import earth

    assert math.isclose(
        kl.EARTH_RADIUS_KM * 1000.0, earth.SPHERE.semi_major, rel_tol=1e-12
    )
    assert math.isclose(
        kl.EARTH_RADIUS_KM * 1000.0, earth.WGS84.mean_radius, rel_tol=1e-12
    )
