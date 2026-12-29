import functools

import numpy as np
import pytest

from magex_cs import scs
from magex_cs.tests import analytic
from magex_cs.tests.maps import dipole_map

R_CUSP, R_SS = 2.5, 15.0
NMAX = 23
LEVELS = [48, 96, 192]

CASES = [(0.0, 'radial'), (1.0, 'radial'), (0.5, 'vector')]
IDS = ['a0-radial', 'a1-radial', 'a0.5-vector']


@functools.cache
def errors(a, fit, tilt):
    """{region name: [rms error of each level]}."""
    result = {'region1': [], 'region2': []}
    for nphi in LEVELS:
        out = scs.scs(scs.Input.from_csss(
            dipole_map(tilt, nphi, nphi // 2), nphi // 2, R_CUSP, R_SS, a, cusp_fit=fit, nmax_cusp=NMAX
        ))
        for name in result:
            region = getattr(out, name)
            above = name == 'region2'
            expected, cos_psi, S = analytic.csss_on_grid(
                region.grid, tilt, a, above_cusp=above, cusp_fit=fit, r_cusp=R_CUSP, r_ss2=R_SS, nmax_cusp=NMAX
            )
            r = np.exp(region.grid.rg)[None, None, :] * np.ones_like(S)
            keep = (np.abs(S) < 0.95) & (np.abs(cos_psi) > 0.1)
            if above:
                keep &= r > 1.05 * R_CUSP
            diff = np.linalg.norm(region.bg.value - expected, axis=-1)[keep]
            size = np.linalg.norm(expected, axis=-1)[keep]
            result[name].append(np.sqrt(np.mean(diff**2) / np.mean(size**2)))
    return result


@pytest.mark.parametrize('tilt', [0, 30])
@pytest.mark.parametrize(('a', 'fit'), CASES, ids=IDS)
def test_the_model_converges_to_the_exact_dipole(a, fit, tilt):
    for name, e in errors(a, fit, tilt).items():
        assert e[0] / e[1] > 3.0, (name, e)
        assert e[1] / e[2] > 3.0, (name, e)
        assert e[2] < 2e-3, (name, e)
