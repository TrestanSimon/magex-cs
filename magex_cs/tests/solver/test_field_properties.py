import functools

import numpy as np
import pytest

import sunpy.map

from magex_cs.diagnostics import divergence_error, shell_flux
from magex_cs.solver import solve
from magex_cs.tests.maps import combos, get_map, quadrupole_map
from magex_cs.tests.measures import curl_error, field_energy

NR = 30
R_OUTER = 15.0
R_MIN_DIVERGENCE = 1.5

#: ``(a, r_ss)``
CONFIGS = {
    'a0-infinity': (0.0, None),
    'a0-pfss': (0.0, R_OUTER),
    'a0-far-source-surface': (0.0, 40.0),
    'a1-infinity': (1.0, None),
    'a1-source-surface': (1.0, R_OUTER),
}
ALL = list(CONFIGS)
CURL_FREE = [n for n, (a, _) in CONFIGS.items() if a == 0]
CURRENTS = [n for n, (a, _) in CONFIGS.items() if a > 0]
DECAYS = ['a0-infinity']
UNBOUNDED_CURRENTS = ['a1-infinity']

#: |div B| r / |B| (median, 95th percentile) above ``R_MIN_DIVERGENCE``.
DIVERGENCE_LIMITS = {'smooth': (5e-3, 1.2e-2), 'two_sheets': (1e-2, 4e-2), 'gong': (1e-2, 5e-2)}
#: |curl B| r / |B|, 95th percentile, for the components that vanish.
CURL_LIMITS = {'smooth': 5e-2, 'two_sheets': 1e-1, 'gong': 2e-1}
#: Largest difference of B_r at the photosphere and the map, over the largest |B_r|.
PHOTOSPHERE_LIMIT = 1e-6


def solve_config(config, photosphere, nr=NR, **kwargs):
    """``(grid, b, br_centers)`` of `~magex_cs.solver.solve` for a configuration."""
    a, r_ss = CONFIGS[config]
    out = solve(photosphere, nr, R_OUTER, a, r_ss, **kwargs)
    return out.grid, out.bg.value, out.br_centers.value


@functools.cache
def solved(config, case):
    """`solve_config` on the map of a case, made once."""
    return solve_config(config, get_map(case))


def with_data(m, data):
    return sunpy.map.Map((data, m.meta))


@pytest.mark.parametrize(('config', 'case'), combos(ALL))
def test_divergence_free(config, case):
    grid, b, _ = solved(config, case)
    err, keep = divergence_error(b, grid, r_min=R_MIN_DIVERGENCE)
    median, p95 = DIVERGENCE_LIMITS[case]
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < p95


# Setting these levels explicitly to avoid overflow in pfss.pfss
DIVERGENCE_LEVELS = {
    'a0-infinity': (1, 2, 4),
    'a0-pfss': (1, 2, 4),
    'a0-far-source-surface': (1, 3),
    'a1-infinity': (1, 2, 4),
    'a1-source-surface': (1, 3),
}


@pytest.mark.filterwarnings('error:.*overflows with this many radial layers')
@pytest.mark.parametrize('config', ALL)
def test_divergence_converges_with_cells(config):
    levels = DIVERGENCE_LEVELS[config]
    errors = []
    for n in levels:
        grid, b, _ = solve_config(config, quadrupole_map(30, 60 * n, 30 * n), nr=20 * n)
        err, keep = divergence_error(b, grid)
        errors.append(np.percentile(err[keep], 95))
    orders = -np.diff(np.log(errors)) / np.diff(np.log(levels))
    assert np.all((orders > 1.9) & (orders < 2.15)), (orders, errors)


@pytest.mark.parametrize(('config', 'case'), combos(CURL_FREE))
def test_no_currents_for_a_equal_zero(config, case):
    grid, b, _ = solved(config, case)
    errors, keep = curl_error(b, grid, r_min=R_MIN_DIVERGENCE)
    for err in errors:
        assert np.percentile(err[keep], 95) < CURL_LIMITS[case]


@pytest.mark.parametrize(('config', 'case'), combos(CURRENTS))
def test_currents_are_horizontal(config, case):
    grid, b, _ = solved(config, case)
    errors, keep = curl_error(b, grid, r_min=R_MIN_DIVERGENCE)
    radial, theta, phi = (np.percentile(e[keep], 95) for e in errors)
    assert radial < CURL_LIMITS[case]
    assert min(theta, phi) > 0.1


@pytest.mark.parametrize(('config', 'case'), combos(ALL))
def test_no_net_flux_through_any_shell(config, case):
    grid, b, _ = solved(config, case)
    flux = shell_flux(b, grid)
    scale = np.abs(b[..., 2]).mean() * 4 * np.pi
    assert np.abs(flux / scale).max() < 1e-9


@pytest.mark.parametrize(('config', 'case'), combos(UNBOUNDED_CURRENTS, ('smooth', 'two_sheets')))
def test_currents_add_energy(config, case):
    grid, b, _ = solved(config, case)
    pot_grid, pot_b, _ = solved('a0-infinity', case)
    ratio = field_energy(b, grid) / field_energy(pot_b, pot_grid)
    assert 1 < ratio < 1.5


NR_ENERGY = 240


@pytest.mark.parametrize(('config', 'case'), combos(UNBOUNDED_CURRENTS, ('gong',)))
def test_currents_add_energy_fine_layers(config, case):
    m = get_map(case)
    grid, b, _ = solve_config(config, m, nr=NR_ENERGY)
    pot_grid, pot_b, _ = solve_config('a0-infinity', m, nr=NR_ENERGY)
    ratio = field_energy(b, grid) / field_energy(pot_b, pot_grid)
    assert 1 < ratio < 1.5


@pytest.mark.parametrize(('config', 'case'), combos(DECAYS))
def test_r_br_has_no_maximum_away_from_the_inner_boundary(config, case):
    # r B_r is an exterior harmonic function, so it has no extremum above the photosphere.
    grid, b, _ = solved(config, case)
    peak = np.abs(b[..., 2] * np.exp(grid.rg)).max(axis=(0, 1))
    assert np.all(np.diff(peak) < 1e-3 * peak[0])


@pytest.mark.parametrize(('config', 'case'), combos(ALL))
def test_photospheric_br_is_the_map_without_its_monopole(config, case):
    data = get_map(case).data
    br_centers = solved(config, case)[2]
    error = np.abs(br_centers[..., 0].T - (data - data.mean())).max() / np.abs(data).max()
    assert error < PHOTOSPHERE_LIMIT


@pytest.mark.parametrize('config', ALL)
def test_linear_in_the_map(config, physics_map):
    ns, nphi = physics_map.data.shape
    other = quadrupole_map(70, nphi, ns, weight=0.9)
    solve_data = lambda data: solve_config(config, with_data(physics_map, data), nr=20)[1]   # noqa: E731
    b1, b2, b12 = solve_data(physics_map.data), solve_data(other.data), solve_data(physics_map.data + other.data)
    np.testing.assert_allclose(b12, b1 + b2, atol=1e-10 * np.abs(b12).max())
    for factor in (3.7, -1.0):
        np.testing.assert_allclose(solve_data(factor * physics_map.data), factor * b1, atol=1e-9 * np.abs(b1).max())


@pytest.mark.parametrize('config', ALL)
def test_rotation_in_longitude(config, physics_map):
    base = solve_config(config, physics_map, nr=20)[1]
    k = 17
    shifted = solve_config(config, with_data(physics_map, np.roll(physics_map.data, k, axis=1)), nr=20)[1]
    np.testing.assert_allclose(shifted[:-1], np.roll(base[:-1], k, axis=0), atol=1e-9 * np.abs(base).max())


@pytest.mark.parametrize('config', ALL)
def test_reflection_in_latitude(config, physics_map):
    base = solve_config(config, physics_map, nr=20)[1]
    reflected = solve_config(config, with_data(physics_map, physics_map.data[::-1]), nr=20)[1]
    np.testing.assert_allclose(reflected, base[:, ::-1] * np.array([1, -1, 1]), atol=1e-9 * np.abs(base).max())
