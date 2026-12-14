import numpy as np
import pytest
from sunkit_magex import pfss
from sunkit_magex.pfss.tracing import PythonTracer

import astropy.units as u
from astropy.coordinates import SkyCoord

import sunpy.map

from magex_cs import potential, scs
from magex_cs.diagnostics import curl_error, divergence_error, shell_flux
from magex_cs.tests.helpers import potential_dipole_on_grid
from magex_cs.tracing import ShellPerformanceTracer
from magex_cs.utils import dipole_map, quadrupole_map

R_MAX = 15.0
NPHI, NS, NR = 180, 90, 60


@pytest.fixture(scope='module', params=[0, 30], ids=['aligned', 'tilted30'])
def case(request):
    tilt = request.param
    return tilt, potential.potential(potential.Input(dipole_map(tilt), NR, R_MAX))


def test_matches_exact_decaying_dipole(case):
    tilt, out = case
    expected, _, S = potential_dipole_on_grid(out.grid, tilt)
    keep = np.abs(S) < 0.98
    for k in range(out.grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(out.bg.value[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < 0.006, (k, err)


def test_matches_pfss_with_distant_source_surface(case):
    tilt, out = case
    ref = pfss.pfss(pfss.Input(dipole_map(tilt), 80, 40.0))

    def at(bg, rg, r):
        rho = np.log(r)
        k = min(int((rho - rg[0]) / (rg[1] - rg[0])), len(rg) - 2)
        w = (rho - rg[k]) / (rg[k + 1] - rg[k])
        return (1 - w) * bg[:, :, k] + w * bg[:, :, k + 1]

    keep = np.abs(np.arcsin(out.grid.sg)) < np.deg2rad(80)
    for r in (1.5, 3.0, 6.0):
        mine = at(out.bg.value, out.grid.rg, r)
        theirs = at(ref.bg.value, ref.grid.rg, r)
        scale = np.abs(theirs[..., 2]).max()
        assert np.abs(mine - theirs)[:, keep].max() / scale < 0.03, r


def test_br_map_and_photosphere(case):
    tilt, out = case
    assert np.abs(out.br_map(1 * u.R_sun).data - dipole_map(tilt).data).max() < 0.03
    assert out.source_surface_br.data.shape == (NS, NPHI)


def test_current_sheet_is_polarity_inversion_line():
    out = potential.potential(potential.Input(dipole_map(0), NR, R_MAX))
    for r in (2, 8) * u.R_sun:
        sheets = out.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3


@pytest.mark.parametrize('tracer', [ShellPerformanceTracer(), PythonTracer()], ids=['performance', 'python'])
def test_tracing_open_and_closed(tracer):
    out = potential.potential(potential.Input(dipole_map(0), NR, R_MAX))
    lat = [80, 10, -10, -80] * u.deg
    seeds = SkyCoord([0] * 4 * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
    flines = out.trace(tracer, seeds)
    assert [fl.is_open for fl in flines] == [True, False, False, True]
    assert [fl.polarity for fl in flines] == [1, 0, 0, -1]


def test_scs_region1_is_this_potential_field():
    r_cusp = 2.5
    out = scs.scs(scs.Input.from_schatten(dipole_map(30), NR, r_cusp, R_MAX))
    reg = out.region1
    pot = potential.potential(potential.Input(dipole_map(30), reg.grid.nr, r_cusp))
    np.testing.assert_allclose(reg.bg.value, pot.bg.value, atol=1e-12)


def test_divergence_free(potential_out):
    err, keep = divergence_error(potential_out.bg.value, potential_out.grid)
    assert np.median(err[keep]) < 4e-3
    assert np.percentile(err[keep], 95) < 1e-2


def test_curl_free(potential_out):
    errors, keep = curl_error(potential_out.bg.value, potential_out.grid)
    for err in errors:
        assert np.percentile(err[keep], 95) < 3e-2


def test_no_net_flux_through_any_shell(potential_out):
    flux = shell_flux(potential_out.bg.value, potential_out.grid)
    scale = np.abs(potential_out.bg.value[..., 2]).mean() * 4 * np.pi
    np.testing.assert_allclose(flux / scale, 0, atol=1e-10)


def test_superposition(physics_map):
    other = quadrupole_map(70, 90, 45, weight=0.9)
    total = sunpy.map.Map((physics_map.data + other.data, physics_map.meta))
    a, b, ab = (
        potential.potential(potential.Input(m, 30, R_MAX)).bg.value
        for m in (physics_map, other, total)
    )
    np.testing.assert_allclose(ab, a + b, atol=1e-10 * np.abs(ab).max())


def test_divergence_converges_at_second_order():
    errors = []
    for n in (1, 2):
        m = quadrupole_map(30, 60 * n, 30 * n)
        out = potential.potential(potential.Input(m, 20 * n, R_MAX))
        err, keep = divergence_error(out.bg.value, out.grid)
        errors.append(np.percentile(err[keep], 95))
    assert errors[0] / errors[1] > 3
