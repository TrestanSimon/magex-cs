import numpy as np
import pytest

from magex_cs.grid import RegionGrid
from magex_cs.solver import region_field, solve

R_OUTER = 10.0


def test_solve_is_the_decaying_region_field(physics_map):
    out = solve(physics_map, 20, 8.0, a=0.5)
    grid, b, br_c = out.grid, out.bg.value, out.br_centers.value
    assert (grid.nr, grid.r_inner, grid.r_outer) == (20, 1.0, 8.0)
    ns, nphi = physics_map.data.shape
    assert b.shape == (nphi + 1, ns + 1, 21, 3)
    assert br_c.shape == (nphi, ns, 21)
    ref, ref_br = region_field(
        physics_map.data, physics_map.meta, 1.0, 8.0, 0.5, grid.rg, outer='infinity'
    )
    np.testing.assert_array_equal(b, ref)
    np.testing.assert_array_equal(br_c, ref_br.transpose(1, 0, 2))
    np.testing.assert_allclose(
        br_c[..., 0].T, physics_map.data, atol=0.02 * np.abs(physics_map.data).max()
    )


@pytest.mark.parametrize(('outer', 'r_top'), [('infinity', 5.0), ('radial', 4.9)])
def test_the_solution_is_continuous_in_a_at_zero(physics_map, outer, r_top):
    grid = RegionGrid(*physics_map.data.shape, 20, 1.0, r_top)
    input_leading_args = (physics_map.data, physics_map.meta, 1.0, 5.0)
    b0, br0 = region_field(*input_leading_args, 0.0, grid.rg, outer=outer, oversample=4)
    b1, br1 = region_field(*input_leading_args, 1e-9, grid.rg, outer=outer, oversample=4)
    np.testing.assert_allclose(b1, b0, atol=1e-6 * np.abs(b0).max())
    np.testing.assert_allclose(br1, br0, atol=1e-6 * np.abs(br0).max())
