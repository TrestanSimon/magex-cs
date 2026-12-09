import numpy as np
import pytest
from sunkit_magex import pfss
from sunkit_magex.pfss.tracing import PythonTracer

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import sunpy.map

from magex_cs import potential
from magex_cs.tracing import ShellPerformanceTracer

R_MAX = 15.0
NPHI, NS, NR = 180, 90, 60


def cell_centers(nphi, ns):
    phi = np.linspace(0, 2 * np.pi, nphi + 1)
    s = np.linspace(-1, 1, ns + 1)
    return 0.5 * (phi[1:] + phi[:-1]), 0.5 * (s[1:] + s[:-1])


def dipole_map(tilt_deg, nphi=NPHI, ns=NS):
    phi, s = cell_centers(nphi, ns)
    S, P = np.meshgrid(s, phi, indexing='ij')
    sin_th = np.sqrt(1 - S**2)
    n = np.stack((
        sin_th * np.cos(P),
        sin_th * np.sin(P),
        S,
    ), axis=-1)
    axis = dipole_axis(tilt_deg)
    header = pfss.utils.carr_cea_wcs_header(Time('2020-01-01'), (nphi, ns))
    return sunpy.map.Map((n @ axis, header))


def dipole_axis(tilt_deg):
    t = np.deg2rad(tilt_deg)
    return np.array([np.sin(t), 0, np.cos(t)])


def grid_geometry(grid):
    P, S, RHO = np.meshgrid(grid.pg, grid.sg, grid.rg, indexing='ij')
    sin_th = np.sqrt(np.clip(1 - S**2, 0, None))
    sin_ph, cos_ph = np.sin(P), np.cos(P)
    n = np.stack((
        sin_th * cos_ph,
        sin_th * sin_ph,
        S,
    ), axis=-1)
    th_hat = np.stack((
        S * cos_ph,
        S * sin_ph,
        -sin_th,
    ), axis=-1)
    ph_hat = np.stack((
        -sin_ph,
        cos_ph,
        np.zeros_like(P)
    ), axis=-1)
    return n, th_hat, ph_hat, S, np.exp(RHO)


def exact_dipole(grid, tilt_deg):
    n, th_hat, ph_hat, S, r = grid_geometry(grid)
    axis = dipole_axis(tilt_deg)
    cos_psi = np.clip(n @ axis, -1, 1)
    sin_psi = np.sqrt(1 - cos_psi**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        psi_hat = np.nan_to_num((n * cos_psi[..., None] - axis) / sin_psi[..., None])
    br = cos_psi / r**3
    bpsi = sin_psi / (2 * r**3)
    bp = bpsi * np.sum(psi_hat * ph_hat, axis=-1)
    bt = bpsi * np.sum(psi_hat * th_hat, axis=-1)
    return np.stack((bp, bt, br), axis=-1), S


@pytest.fixture(scope='module', params=[0, 30], ids=['aligned', 'tilted30'])
def case(request):
    tilt = request.param
    return tilt, potential.potential(potential.Input(dipole_map(tilt), NR, R_MAX))


def test_matches_exact_decaying_dipole(case):
    tilt, out = case
    expected, S = exact_dipole(out.grid, tilt)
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
