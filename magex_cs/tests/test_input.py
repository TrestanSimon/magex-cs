import numpy as np
import pytest

from magex_cs._input import ShellInput, check_current_scale, check_cusp_fit, check_cusp_radius, validate_br_map
from magex_cs.utils import dipole_map


def test_rejects_non_finite():
    m = dipole_map(0)
    m.data[0, 0] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        validate_br_map(m)


def test_rejects_non_map():
    with pytest.raises(ValueError, match='sunpy Map'):
        validate_br_map(np.zeros((90, 180)))


def test_shell_input_copies_the_map_and_builds_the_grid():
    m = dipole_map(0, 40, 20)
    inp = ShellInput(m, 10, 5.0)
    assert inp.map is not m
    np.testing.assert_array_equal(inp.br, m.data)
    assert (inp.grid.ns, inp.grid.nphi, inp.grid.nr) == (20, 40, 10)
    assert inp.grid.r_inner == 1.0
    assert inp.grid.r_outer == 5.0


def test_check_helpers():
    check_current_scale(0)
    with pytest.raises(ValueError, match='a must be'):
        check_current_scale(-0.1)
    check_cusp_radius(2.0)
    check_cusp_radius(2.0, 5.0, 'r_ss')
    with pytest.raises(ValueError, match='r_cusp must be'):
        check_cusp_radius(1.0)
    with pytest.raises(ValueError, match='r_cusp < r_ss'):
        check_cusp_radius(6.0, 5.0, 'r_ss')
    check_cusp_fit('vector', 30, 180)
    check_cusp_fit('radial', 1000, 180)
    with pytest.raises(ValueError, match='cusp_fit'):
        check_cusp_fit('other', 30, 180)
    with pytest.raises(ValueError, match='nmax_cusp'):
        check_cusp_fit('vector', 90, 180)
