import numpy as np
import pytest

import astropy.units as u

from magex_cs import scs
from magex_cs.tests.helpers import scs_on_grid
from magex_cs.utils import dipole_map

R_CUSP = 2.5
R_OUTER = 21.5
NR = 40


@pytest.fixture(scope='module', params=[0, 30], ids=['aligned', 'tilted30'])
def dipole_case(request):
    tilt = request.param
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(tilt), NR, R_CUSP, R_OUTER, outer='radial'))
    unsigned, cos_psi, S = scs_on_grid(out.grid, tilt, signed=False)
    return tilt, out, unsigned, cos_psi, S


def test_unsigned_field_matches_analytic(dipole_case):
    _, out, expected, _, S = dipole_case
    got = out.bg_unsigned.value
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.02 if k == 0 else 0.006), (k, err)


def test_polarity_matches_analytic(dipole_case):
    _, out, _, cos_psi, _ = dipole_case
    sign = np.sign(out.bg.value[..., 2])
    expected = np.where(cos_psi >= 0, 1, -1)
    away = np.abs(cos_psi) > 0.03
    assert np.all(sign[away] == expected[away])
    assert np.mean(sign != expected) < 0.012


def test_cusp_surface_br_is_restored(dipole_case):
    tilt, out = dipole_case[:2]
    expected = dipole_map(tilt).data
    got = out.br_map(R_CUSP * u.R_sun).data
    assert np.abs(got - expected).max() < 0.03


def test_unsigned_flux_is_conserved(dipole_case):
    out = dipole_case[1]
    br = out.bg.value[:-1, :, :, 2]
    flux = np.abs(br).mean(axis=(0, 1)) * np.exp(2 * out.grid.rg)
    assert np.ptp(flux) / flux.mean() < 0.015


def test_outer_field_is_nearly_uniform(dipole_case):
    _, out, _, cos_psi, _ = dipole_case
    br = np.abs(out.bg.value[..., -1, 2])
    away = np.abs(cos_psi[..., -1]) > 0.03
    assert br[away].max() / br[away].min() < 1.08


def test_current_sheet_in_dipole_equator_cusp():
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(0), NR, R_CUSP, R_OUTER))
    for r in (3, 10, 20) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3
        # I.e., within one cell of the equator


@pytest.mark.parametrize('tilt', [0, 30])
def test_infinity_outer_matches_analytic(tilt):
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(tilt), NR, R_CUSP, R_OUTER))
    assert out.outer == 'infinity'
    expected, _, S = scs_on_grid(out.grid, tilt, signed=False, r_outer=np.inf)
    got = out.bg_unsigned.value
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.02 if k == 0 else 0.006), (k, err)
