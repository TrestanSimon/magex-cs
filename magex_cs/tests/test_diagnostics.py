import numpy as np

from magex_cs.diagnostics import curl, divergence_error, field_energy, shell_flux
from magex_cs.grid import RegionGrid
from magex_cs.tests.analytic import dipole_on_grid


def _grid(ns=40, nphi=80, nr=30, r_in=1.0, r_out=8.0):
    return RegionGrid(ns, nphi, nr, r_in, r_out)


def _radial(grid, power, amplitude=1.0):
    """
    A radial field B_r = amplitude / r^power on the grid points.
    """
    b = np.zeros((grid.nphi + 1, grid.ns + 1, grid.nr + 1, 3))
    b[..., 2] = amplitude / np.exp(grid.rg)[None, None, :] ** power
    return b


def test_monopole_is_divergence_free_and_curl_free():
    grid = _grid()
    b = _radial(grid, 2)
    err, keep = divergence_error(b, grid)
    assert err[keep].max() < 1e-3
    for component in curl(b, grid):
        assert np.abs(component[:, 5:-5, 3:-3]).max() < 1e-9


def test_a_field_that_has_sources_is_not_divergence_free():
    grid = _grid()
    err, keep = divergence_error(_radial(grid, 1), grid)
    assert np.median(err[keep]) > 0.3


def test_exact_dipole_is_divergence_free_and_curl_free():
    grid = _grid(ns=80, nphi=160, nr=60)
    def field(r, psi):
        return np.cos(psi) / r**3, np.sin(psi) / (2 * r**3)
    dipole, _, _ = dipole_on_grid(grid, 30, field)

    err, keep = divergence_error(dipole, grid)
    assert np.percentile(err[keep], 95) < 1e-2

    r = np.exp(grid.rg)[None, None, :]
    mag = np.linalg.norm(dipole, axis=-1) / r
    interior = (slice(None), slice(8, -8), slice(3, -3))
    for component in curl(dipole, grid):
        assert np.percentile((np.abs(component) / mag)[interior], 95) < 2e-2


def test_shell_flux_and_energy_of_a_monopole():
    grid = _grid()
    b = _radial(grid, 2, amplitude=3.0)
    flux = shell_flux(b, grid)
    np.testing.assert_allclose(flux, 4 * np.pi * 3.0, rtol=1e-3)

    # integral of B^2 dV = int (9 / r^4) 4 pi r^2 dr
    expected = 4 * np.pi * 9.0 * (1 / grid.r_inner - 1 / grid.r_outer)
    assert (
        field_energy(b, grid) == expected
        or abs(field_energy(b, grid) / expected - 1) < 5e-3
    )
