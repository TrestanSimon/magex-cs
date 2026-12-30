
import numpy as np
import pytest
from sunkit_magex import pfss

from magex_cs.solver import solve
from magex_cs.tests import analytic
from magex_cs.tests.analytic import decaying_dipole_on_grid
from magex_cs.tests.maps import dipole_map, harmonic_map

R_OUTER = 15.0
NR = 60


def solve_arrays(*args, **kwargs):
    """`magex_cs.solver.solve` as ``(grid, b, br_centers)``."""
    out = solve(*args, **kwargs)
    return out.grid, out.bg.value, out.br_centers.value


#: (tilt of the dipole [degrees], current scale length).
CASES = [(0, 0.0), (30, 0.0), (0, 1.0), (30, 0.5)]
IDS = ['aligned', 'tilted30', 'aligned-a1', 'tilted30-a0.5']


@pytest.fixture(scope='module', params=CASES, ids=IDS)
def case(request):
    tilt, a = request.param
    grid, b, br_c = solve_arrays(dipole_map(tilt), NR, R_OUTER, a)
    return tilt, a, grid, b


def test_matches_exact_decaying_dipole(case):
    tilt, a, grid, b = case
    expected, _, S = decaying_dipole_on_grid(grid, tilt, a)
    keep = np.abs(S) < 0.98
    for k in range(grid.nr + 1):
        scale = np.abs(expected[:, :, k, 2]).max()
        err = np.abs(b[:, :, k] - expected[:, :, k])[keep[:, :, k]].max() / scale
        assert err < (0.006 if a == 0 else 0.012), (k, err)


def test_matches_pfss_with_distant_source_surface(case):
    tilt, a, grid, b = case
    if a:
        pytest.skip('PFSS has no horizontal currents')
    ref = pfss.pfss(pfss.Input(dipole_map(tilt), 80, 40.0))

    def at(bg, rg, r):
        rho = np.log(r)
        k = min(int((rho - rg[0]) / (rg[1] - rg[0])), len(rg) - 2)
        w = (rho - rg[k]) / (rg[k + 1] - rg[k])
        return (1 - w) * bg[:, :, k] + w * bg[:, :, k + 1]

    keep = np.abs(np.arcsin(grid.sg)) < np.deg2rad(80)
    for r in (1.5, 3.0, 6.0):
        mine = at(b, grid.rg, r)
        theirs = at(ref.bg.value, ref.grid.rg, r)
        scale = np.abs(theirs[..., 2]).max()
        assert np.abs(mine - theirs)[:, keep].max() / scale < 0.03, r


def test_source_surface_at_the_top_is_pfss():
    m = dipole_map(30, 90, 45)
    _, b, _ = solve_arrays(m, 30, 2.5, r_ss=2.5)
    ref = pfss.pfss(pfss.Input(m, 30, 2.5))
    np.testing.assert_allclose(b, ref.bg.value, atol=1e-12)


def test_source_surface_above_the_top_is_radial_there():
    m = dipole_map(30, 90, 45)
    _, b, _ = solve_arrays(m, 30, 2.3, r_ss=2.6)
    assert np.abs(b[..., -1, :2]).max() > 0.05 * np.abs(b[..., -1, 2]).max()
    _, b_far, _ = solve_arrays(m, 30, 2.3, r_ss=60.0)
    _, b_inf, _ = solve_arrays(m, 30, 2.3)
    # (they are different finite-difference solves, so agree to the discretization error)
    np.testing.assert_allclose(b_far, b_inf, atol=1.5e-2 * np.abs(b_inf).max())


def test_source_surface_below_the_top_is_an_error():
    with pytest.raises(ValueError, match='r_ss'):
        solve_arrays(dipole_map(0, 90, 45), 30, 2.5, r_ss=2.0)


#: (degree, order, current scale length)
HARMONICS = [(2, 0, 0.0), (2, 1, 0.0), (3, 2, 0.5), (4, 3, 0.0), (6, 5, 1.0)]


def _harmonic_error(degree, order, a, n=2, r_outer=8.0):
    """Largest error over the layers, in units of the largest B_r of the layer (``n`` = 1 is 48 x 24 cells)."""
    grid, b, _ = solve_arrays(harmonic_map(degree, order, 48 * n, 24 * n), 10 * n, r_outer, a)
    expected = analytic.decaying_harmonic_field(grid, degree, order, a)
    keep = np.abs(grid.sg) < 0.9
    scale = np.abs(expected[..., 2]).max(axis=(0, 1))
    return max(
        np.abs(b[:, keep, k] - expected[:, keep, k]).max() / scale[k]
        for k in range(grid.nr + 1)
    )


@pytest.mark.parametrize(('degree', 'order', 'a'), HARMONICS)
def test_matches_the_exact_field_of_a_harmonic(degree, order, a):
    assert _harmonic_error(degree, order, a, n=4) < 1e-2


@pytest.mark.parametrize(('degree', 'order', 'a'), [(2, 1, 0.0), (3, 2, 0.5), (1, 0, 1.0)])
def test_error_falls_at_second_order(degree, order, a):
    errors = [_harmonic_error(degree, order, a, n) for n in (2, 4, 8)]
    coarse, fine = errors[0] / errors[1], errors[1] / errors[2]
    assert coarse > 2.9, errors
    assert 3.6 < fine < 4.4, errors
