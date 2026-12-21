import numpy as np
import pytest

import astropy.units as u

from magex_cs.tests.maps import combos, get_map
from magex_cs.tests.models import ALL, PHOTOSPHERE_LIMITS, build


@pytest.mark.parametrize(('name', 'case'), combos(ALL))
def test_photospheric_br_is_restored(name, case):
    data = get_map(case).data
    got = build(name, case).br_map(1 * u.R_sun).data
    scale = np.abs(data).max()
    error = np.abs(got - (data - data.mean())).max() / scale
    assert error < PHOTOSPHERE_LIMITS[case], (
        f'max |difference| = {error * scale:.3g} (scale {scale:.3g}); the map mean, removed by the '
        f'solver, is {data.mean():.3g}'
    )
