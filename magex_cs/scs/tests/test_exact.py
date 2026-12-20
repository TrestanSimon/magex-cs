import numpy as np
import pytest

import astropy.units as u

from magex_cs import scs
from magex_cs.tests import analytic
from magex_cs.tests.helpers import csss_on_grid, scs_on_grid
from magex_cs.tests.maps import dipole_map

R_CS = R_CUSP = 2.5
R_SS = R_OUT = 15.0
R_OUTER = 21.5
NR = 60
NR_CUSP_BR = 40


CASES = [
    (0.0, 0, 'radial'),
    (1.0, 0, 'radial'),
    (0.5, 30, 'radial'),
    (0.5, 30, 'vector'),
    (0.2, 0, 'vector'),
]


@pytest.fixture(scope='module', params=CASES, ids=['a0', 'a1', 'a0.5-tilt30', 'a0.5-tilt30-vector', 'a0.2-vector'])
def case(request):
    a, tilt, fit = request.param
    out = scs.scs(scs.Input.from_csss(dipole_map(tilt), NR, R_CS, R_SS, a, cusp_fit=fit))
    regions = {}
    for name in ('region_inner', 'region_outer'):
        reg = getattr(out, name)
        regions[name] = (reg,) + csss_on_grid(
            reg.grid, tilt, a, above_cusp=name == 'region_outer', cusp_fit=fit
        )
    return a, tilt, out, regions, fit


@pytest.mark.parametrize('name', ['region_inner', 'region_outer'])
def test_field_matches_analytic(case, name):
    reg, expected, cos_psi, S = case[3][name]
    fit = case[4]
    got = reg.bg.value
    keep = (np.abs(S) < 0.98) & (np.abs(cos_psi) > 0.05)
    for k in range(reg.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        near_cusp = np.exp(reg.grid.rg[k]) < 1.1 * R_CS
        tol = 0.04 if (fit == 'vector' and name == 'region_outer' and near_cusp) else 0.012
        assert err < tol, (name, k, err)


def test_polarity_above_cusp(case):
    reg, _, cos_psi, _ = case[3]['region_outer']
    sign = np.sign(reg.bg.value[..., 2])
    bg_unsigned = reg.bg_unsigned.value
    # The vector fit makes the unsigned field point inward just above the
    # cusp next to the sheet (field lines there close back down). Polarity is
    # undefined there.
    outward = bg_unsigned[..., 2] > 0.05 * np.linalg.norm(bg_unsigned, axis=-1)
    away = (np.abs(cos_psi) > 0.03) & outward
    assert np.all(sign[away] == np.where(cos_psi >= 0, 1, -1)[away])


def test_output_grid_samples_regions(case):
    a, tilt, out, _, fit = case
    expected, cos_psi, S = csss_on_grid(out.grid, tilt, a, cusp_fit=fit)
    keep = (np.abs(S) < 0.98) & (np.abs(cos_psi) > 0.05)
    if fit == 'vector':
        keep &= (np.exp(out.grid.rg) > out.region_outer.grid.r_inner * 1.1) | (np.exp(out.grid.rg) < R_CS)
    err = np.abs(out.bg.value[..., 2] - expected[..., 2])
    scale = np.abs(expected[..., 2]).max(axis=(0, 1))
    rel = [
        err[:, :, k][keep[:, :, k]].max() / scale[k]
        for k in range(out.grid.nr + 1) if keep[:, :, k].any()
    ]
    assert max(rel) < 0.012


@pytest.mark.parametrize('r_ss', [R_OUT, None], ids=['source-surface', 'infinity'])
def test_matches_analytic_dipole_vector_fit(r_ss):
    tilt = 30
    out = scs.scs(scs.Input.from_photosphere(dipole_map(tilt), NR, R_CUSP, R_OUT, nmax_cusp=30, r_ss=r_ss))
    for name, tol in (('region_inner', 0.012), ('region_outer', 0.012)):
        reg = getattr(out, name)
        expected, cos_psi, S = csss_on_grid(
            reg.grid, tilt, 0.0,
            above_cusp=name == 'region_outer',
            cusp_fit='vector',
            r_ss=np.inf if r_ss is None else r_ss
        )
        keep = (np.abs(S) < 0.98) & (np.abs(cos_psi) > 0.05)
        got = reg.bg.value
        for k in range(reg.grid.nr + 1):
            if name == 'region_outer' and np.exp(reg.grid.rg[k]) < 1.3 * R_CUSP:
                continue  # the vector fit rings next to the kinks here
            scale = np.abs(expected[:, :, k, 2]).max()
            err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
            assert err < tol, (name, k, err)


def test_analytic_vector_coefficients_a0():
    # K_n for a = 0 and an infinitely distant outer boundary is 1/(n+1).
    from magex_cs.scs.cusp_fit import cusp_K
    np.testing.assert_allclose(cusp_K(10, 0.0, 2.5, 1e9), 1 / (np.arange(11) + 1), rtol=1e-6)
    assert analytic.vector_fit_coefficients(2.5, 15.0, 0.0, 10)[2] != 0


@pytest.fixture(scope='module', params=[0, 30], ids=['aligned', 'tilted30'])
def cusp_br_case(request):
    tilt = request.param
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(tilt), NR_CUSP_BR, R_CUSP, R_OUTER, r_ss=R_OUTER))
    unsigned, cos_psi, S = scs_on_grid(out.grid, tilt, signed=False)
    return tilt, out, unsigned, cos_psi, S


def test_unsigned_field_matches_analytic(cusp_br_case):
    _, out, expected, _, S = cusp_br_case
    got = out.bg_unsigned.value
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.02 if k == 0 else 0.006), (k, err)


def test_polarity_matches_analytic(cusp_br_case):
    _, out, _, cos_psi, _ = cusp_br_case
    sign = np.sign(out.bg.value[..., 2])
    expected = np.where(cos_psi >= 0, 1, -1)
    away = np.abs(cos_psi) > 0.03
    assert np.all(sign[away] == expected[away])
    assert np.mean(sign != expected) < 0.012


def test_cusp_surface_br_is_restored(cusp_br_case):
    tilt, out = cusp_br_case[:2]
    expected = dipole_map(tilt).data
    got = out.br_map(R_CUSP * u.R_sun).data
    assert np.abs(got - expected).max() < 0.03


def test_outer_field_is_nearly_uniform(cusp_br_case):
    _, out, _, cos_psi, _ = cusp_br_case
    br = np.abs(out.bg.value[..., -1, 2])
    away = np.abs(cos_psi[..., -1]) > 0.03
    assert br[away].max() / br[away].min() < 1.08


@pytest.mark.parametrize('tilt', [0, 30])
def test_infinity_outer_matches_analytic(tilt):
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(tilt), NR_CUSP_BR, R_CUSP, R_OUTER))
    assert out.r_ss is None
    expected, _, S = scs_on_grid(out.grid, tilt, signed=False, r_outer=np.inf)
    got = out.bg_unsigned.value
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(got[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.02 if k == 0 else 0.006), (k, err)
