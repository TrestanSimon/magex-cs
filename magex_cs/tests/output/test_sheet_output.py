import numpy as np

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs.tests.models import scs_of

R_CUSP, R_OUTER, NR = 2.5, 21.5, 40


def test_get_bvec_and_footpoints():
    out = scs_of('from_cusp_br', 0, NR, R_CUSP, R_OUTER)
    c = SkyCoord([30] * u.deg, [10] * u.deg, [5] * u.R_sun, frame=out.coordinate_frame)
    b = out.get_bvec(c)
    assert b.shape == (1, 3)
    assert b[0, 0] > 0

    feet = out.footpoints
    assert feet.shape == out.bg.shape[:3]
    np.testing.assert_allclose(feet.radius.to_value(u.R_sun), R_CUSP)
    np.testing.assert_allclose(
        np.sin(feet[:, 1:-1, 0].lat.to_value(u.rad)),
        np.broadcast_to(out.grid.sg[1:-1], feet[:, 1:-1, 0].shape),
        atol=1e-12
    )
    # Dipole field lines bend toward the equator:
    j = np.searchsorted(out.grid.sg, np.sin(np.deg2rad(20)))
    assert feet[0, j, -1].lat > np.arcsin(out.grid.sg[j]) * u.rad
