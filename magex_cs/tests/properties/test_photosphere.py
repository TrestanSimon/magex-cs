import numpy as np

import astropy.units as u

from magex_cs.tests.models import PHOTOSPHERE_LIMITS


def test_photospheric_br_is_restored(model):
    got = model.out.br_map(1 * u.R_sun).data
    scale = np.abs(model.map.data).max()
    assert np.abs(got - model.map.data).max() / scale < PHOTOSPHERE_LIMITS[model.case]
