import numpy as np
import pytest

import sunpy.map

from magex_cs.diagnostics import curl_error, divergence_error, field_energy, shell_flux
from magex_cs.tests.maps import quadrupole_map
from magex_cs.tests.solver.conftest import (
    CURL_LIMITS,
    DIVERGENCE_LIMITS,
    PHOTOSPHERE_LIMIT,
    R_MIN_DIVERGENCE,
    without_currents,
)


def with_data(m, data):
    return sunpy.map.Map((data, m.meta))


def test_divergence_free(shell_case):
    err, keep = divergence_error(shell_case.b, shell_case.grid, r_min=R_MIN_DIVERGENCE)
    median, p95 = DIVERGENCE_LIMITS[shell_case.case]
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < p95


def test_divergence_converges_with_cells(shell_config):
    errors = []
    for n in (1, 2):
        m = quadrupole_map(30, 60 * n, 30 * n)
        grid, b, _ = shell_config.solve(m, nr=20 * n)
        err, keep = divergence_error(b, grid)
        errors.append(np.percentile(err[keep], 95))
    assert errors[0] / errors[1] > (2.5 if shell_config.currents else 3)


@pytest.mark.applies_when('curl_free')
def test_no_currents_for_a_equal_zero(shell_case):
    errors, keep = curl_error(shell_case.b, shell_case.grid, r_min=R_MIN_DIVERGENCE)
    for err in errors:
        assert np.percentile(err[keep], 95) < CURL_LIMITS[shell_case.case]


@pytest.mark.applies_when('currents')
def test_currents_are_horizontal(shell_case):
    errors, keep = curl_error(shell_case.b, shell_case.grid, r_min=R_MIN_DIVERGENCE)
    radial, theta, phi = (np.percentile(e[keep], 95) for e in errors)
    assert radial < CURL_LIMITS[shell_case.case]
    assert min(theta, phi) > 0.1


def test_no_net_flux_through_any_shell(shell_case):
    flux = shell_flux(shell_case.b, shell_case.grid)
    scale = np.abs(shell_case.b[..., 2]).mean() * 4 * np.pi
    assert np.abs(flux / scale).max() < 1e-9


@pytest.mark.applies_when('currents', 'unbounded')
def test_currents_add_energy(shell_case, get_shell):
    potential = get_shell(without_currents(shell_case.config).name, shell_case.case)
    ratio = (field_energy(shell_case.b, shell_case.grid) / field_energy(potential.b, potential.grid))
    assert 1 < ratio < 1.5


@pytest.mark.applies_when('decays')
def test_r_br_has_no_maximum_away_from_the_inner_boundary(shell_case):
    r = np.exp(shell_case.grid.rg)
    peak = np.abs(shell_case.b[..., 2] * r).max(axis=(0, 1))
    assert np.all(np.diff(peak) < 1e-3 * peak[0])


def test_photospheric_br_is_the_map_without_its_monopole(shell_case):
    data = shell_case.map.data
    error = np.abs(shell_case.br_centers[..., 0].T - (data - data.mean())).max() / np.abs(data).max()
    assert error < PHOTOSPHERE_LIMIT


def test_linear_in_the_map(shell_config, physics_map):
    ns, nphi = physics_map.data.shape
    other = quadrupole_map(70, nphi, ns, weight=0.9)
    solve = lambda data: shell_config.solve(with_data(physics_map, data), nr=20)[1]   # noqa: E731
    b1, b2, b12 = solve(physics_map.data), solve(other.data), solve(physics_map.data + other.data)
    np.testing.assert_allclose(b12, b1 + b2, atol=1e-10 * np.abs(b12).max())
    for factor in (3.7, -1.0):
        np.testing.assert_allclose(
            solve(factor * physics_map.data), factor * b1,
            atol=1e-9 * np.abs(b1).max()
        )


def test_rotation_in_longitude(shell_config, physics_map):
    base = shell_config.solve(physics_map, nr=20)[1]
    k = 17
    shifted = shell_config.solve(with_data(physics_map, np.roll(physics_map.data, k, axis=1)), nr=20)[1]
    np.testing.assert_allclose(shifted[:-1], np.roll(base[:-1], k, axis=0), atol=1e-9 * np.abs(base).max())


def test_reflection_in_latitude(shell_config, physics_map):
    base = shell_config.solve(physics_map, nr=20)[1]
    reflected = shell_config.solve(with_data(physics_map, physics_map.data[::-1]), nr=20)[1]
    np.testing.assert_allclose(reflected, base[:, ::-1] * np.array([1, -1, 1]), atol=1e-9 * np.abs(base).max())
