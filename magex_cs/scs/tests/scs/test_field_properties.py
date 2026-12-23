import numpy as np
import pytest

import astropy.units as u

from magex_cs.diagnostics import divergence_error
from magex_cs.tests.maps import combos, get_map
from magex_cs.tests.measures import field_energy, near_sheet_mask
from magex_cs.tests.models import (
    ALL,
    FLUX_LIMITS,
    LIMITS,
    PHOTOSPHERE_LIMITS,
    R_MIN_DIVERGENCE,
    R_OUTER,
    VECTOR_FIT,
    WITH_SHEET,
    build,
    rebuild,
)

SKIP_LAYERS = 3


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


@pytest.mark.parametrize('name', WITH_SHEET)
def test_br_is_carried_across_the_cusp_surface(name):
    out = build(name)
    if out.region1 is None:
        pytest.skip('no field below the cusp surface')
    below = np.abs(out.region1.bg.value[:, 1:-1, -1, 2])
    above = np.abs(out.region2.bg.value[:, 1:-1, 0, 2])
    rms = np.sqrt(np.mean((below - above) ** 2)) / np.sqrt(np.mean(below ** 2))
    assert rms < (0.25 if name in VECTOR_FIT else 0.02)


@pytest.mark.parametrize(('name', 'case'), combos(WITH_SHEET))
def test_signed_field_is_divergence_free_away_from_the_sheet(name, case):
    median, p95 = LIMITS[case]
    region = build(name, case).region2
    near = near_sheet_mask(region.bg.value, cells=2)
    err, keep = divergence_error(region.bg.value, region.grid, ~near, r_min=R_MIN_DIVERGENCE)
    keep[..., :SKIP_LAYERS] = False
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < 1.5 * p95


@pytest.mark.parametrize('name', ALL)
def test_potential_field_has_the_least_energy(name):
    pot, out = build('potential'), build(name)
    ratio = field_energy(out.bg.value, out.grid) / field_energy(pot.bg.value, pot.grid)
    assert 1 - 1e-9 < ratio < 1.5


def _open_flux(out):
    return np.abs(out.br_map(R_OUTER * u.R_sun).data).mean() * R_OUTER**2


@pytest.mark.parametrize(('name', 'case'), combos(ALL))
def test_open_flux_is_stable_under_coarsening(name, case):
    coarse = get_map(case).superpixel([2, 2] * u.pix, func=np.mean)
    assert abs(_open_flux(rebuild(name, coarse)) / _open_flux(build(name, case)) - 1) < FLUX_LIMITS[case]
