"""
Tests of the Schatten procedure, `magex_cs.scs.scs`
"""
import numpy as np
import pytest

from magex_cs import scs
from magex_cs.diagnostics import shell_flux
from magex_cs.tests.maps import dipole_map, quadrupole_map
from magex_cs.tests.models import scs_of

R_CUSP, R_OUTER = 2.5, 15.0
NR = 60


@pytest.fixture(scope='module')
def tilted():
    return scs_of('from_schatten', 30, NR, R_CUSP, R_OUTER)


def test_inner_field_is_a_potential_field_not_radial_at_cusp(tilted):
    b = tilted.region1.bg.value[..., -1, :]
    bt = np.hypot(b[..., 0], b[..., 1])
    assert np.abs(bt).max() > 0.2 * np.abs(b[..., 2]).max()


def _signed_flux_drift(fit, n):
    """
    Largest change of the net signed flux with radius, and
    the net flux on the cusp surface.
    """
    m = quadrupole_map(30, 45 * n, 22 * n)
    out = scs.scs(scs.Input.from_schatten(m, 15 * n, R_CUSP, R_OUTER, cusp_fit=fit, nmax_cusp=min(30, 45 * n // 2 - 1)))
    region = out.region2
    flux = shell_flux(region.bg.value, region.grid)
    scale = np.abs(region.bg.value[..., 2]).mean() * 4 * np.pi * R_CUSP**2
    return np.abs(flux - flux[0]).max() / scale, flux[0] / scale


def test_signed_flux_is_conserved_and_converges():
    coarse, net_coarse = _signed_flux_drift('radial', 1)
    fine, net_fine = _signed_flux_drift('radial', 2)
    assert abs(net_coarse) < 1e-3
    assert abs(net_fine) < 1e-3
    assert fine < 0.6 * coarse
    assert fine < 0.04


def test_vector_fit_flux_imbalance_is_small():
    """
    The least-squares fit matches B_r only approximately, so
    the polarity-weighted flux on the cusp surface is not exactly zero.
    """
    drift, net = _signed_flux_drift('vector', 2)
    assert abs(net) < 0.08
    assert drift < 0.1


def test_larger_a_gives_more_open_flux():
    flux = []
    input_args = (dipole_map(0, 90, 45), 30, R_CUSP, R_OUTER)
    for a in (0.0, 0.5, 2.0):
        out = scs.scs(scs.Input.from_csss(*input_args, a))
        flux.append(np.abs(out.cusp_surface_br.data).mean())
    assert flux[0] < flux[1] < flux[2]


def test_vector_fit_differs_from_radial_fit():
    input_args = (dipole_map(30), NR, R_CUSP, R_OUTER)
    out = scs.scs(scs.Input.from_schatten(*input_args))
    wsa = scs.scs(scs.Input.from_schatten(*input_args, cusp_fit='radial'))
    d = np.abs(
        out.region2.bg_unsigned.value[..., 0, 2] -
        wsa.region2.bg_unsigned.value[..., 0, 2]
    ).max()
    assert d > 0.01 * np.abs(wsa.region2.bg_unsigned.value[..., 0, 2]).max()
