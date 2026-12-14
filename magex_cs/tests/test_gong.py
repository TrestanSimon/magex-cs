import numpy as np
import pytest

import astropy.units as u

import sunpy.map

from magex_cs import potential, scs
from magex_cs.diagnostics import divergence_error, shell_flux
from magex_cs.utils import quadrupole_map

R_CUSP, R_OUTER = 2.5, 15.0
NR = 30
R_MIN_DIVERGENCE = 1.5

#: (divergence median, divergence 95th percentile, open flux change)
LIMITS = {'synthetic': (2e-3, 9e-3, 2.2e-2), 'gong': (8e-3, 1.2e-2, 1.2e-2)}


def _gong_map():
    from sunkit_magex.pfss.sample_data import get_gong_map
    try:
        m = sunpy.map.Map(get_gong_map())
    except Exception as exc:
        pytest.skip(f'GONG sample map unavailable: {exc}')
    m = m.resample([180, 90] * u.pix)
    return sunpy.map.Map((np.nan_to_num(m.data), m.meta))


@pytest.fixture(scope='module', params=['synthetic', pytest.param('gong', marks=pytest.mark.remote_data)])
def case(request):
    m = quadrupole_map(30, 96, 48) if request.param == 'synthetic' else _gong_map()
    return request.param, m


@pytest.fixture(scope='module')
def models(case):
    _, m = case
    return {
        'potential': potential.potential(potential.Input(m, NR, R_OUTER)),
        'scs': scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER)),
        'wsa': scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER, cusp_fit='radial')),
    }


def test_potential_field_is_divergence_free(case, models):
    median, p95, _ = LIMITS[case[0]]
    out = models['potential']
    err, keep = divergence_error(out.bg.value, out.grid, r_min=R_MIN_DIVERGENCE)
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < p95


def test_divergence_converges_with_layers(case):
    # Over all layers, ivergence is dominated by the first layers,
    # where the radial differences cannot follow the decay of the small scales.
    name, m = case
    if name == 'synthetic':
        pytest.skip("this map has no small-scale structure")
    p95 = []
    for nr in (NR, 2 * NR):
        out = potential.potential(potential.Input(m, nr, R_OUTER))
        err, keep = divergence_error(out.bg.value, out.grid)
        p95.append(np.percentile(err[keep], 95))
    assert p95[1] < p95[0] / 2


@pytest.mark.parametrize('model', ['scs', 'wsa'])
def test_unsigned_field_is_divergence_free(case, models, model):
    median, p95, _ = LIMITS[case[0]]
    region = models[model].region2
    err, keep = divergence_error(region.bg_unsigned.value, region.grid)
    keep[..., :3] = False  # next to the cusp surface the fit has rung
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < 2 * p95


def test_flux_through_shells(case, models):
    # No net flux through any shell of the potential field,
    # and Gauss's law for the unsigned field above the cusp surface.
    out = models['potential']
    scale = np.abs(out.bg.value[..., 2]).mean() * 4 * np.pi
    assert np.abs(shell_flux(out.bg.value, out.grid) / scale).max() < 1e-9

    for model in ('scs', 'wsa'):
        region = models[model].region2
        flux = shell_flux(region.bg_unsigned.value, region.grid)
        assert np.ptp(flux) / np.abs(flux).max() < 1e-6


@pytest.mark.parametrize('model', ['scs', 'wsa'])
def test_reversing_the_map_reverses_the_field(case, models, model):
    _, m = case
    flipped = sunpy.map.Map((-m.data, m.meta))
    out = scs.scs(scs.Input.from_schatten(
        flipped, NR, R_CUSP, R_OUTER,
        cusp_fit='vector' if model == 'scs' else 'radial')
    )
    base = models[model].bg.value
    np.testing.assert_allclose(out.bg.value, -base, atol=1e-10 * np.abs(base).max())


@pytest.mark.parametrize('model', ['scs', 'wsa'])
def test_open_flux_is_stable_under_coarsening(case, models, model):
    # Halving the resolution changes the open flux (mean |B_r| r^2 at the outer boundary) little
    _, _, limit = LIMITS[case[0]]
    _, m = case
    ns, nphi = m.data.shape
    coarse_map = m.superpixel([2, 2] * u.pix, func=np.mean)
    kwargs = dict(
        cusp_fit='vector' if model == 'scs' else 'radial', nmax_cusp=min(30, nphi // 4 - 1)
    )
    out = scs.scs(scs.Input.from_schatten(coarse_map, NR, R_CUSP, R_OUTER, **kwargs))

    def open_flux(o):
        return np.abs(o.br_map(R_OUTER * u.R_sun).data).mean() * R_OUTER**2
    assert abs(open_flux(out) / open_flux(models[model]) - 1) < limit
