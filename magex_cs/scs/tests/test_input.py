import numpy as np
import pytest
from sunkit_magex import pfss

from magex_cs import scs
from magex_cs.scs.input import _pfss_layers
from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map
from magex_cs.tests.models import scs_of, solve_of

R_CUSP, R_OUTER, NR = 2.5, 15.0, 60


@pytest.mark.parametrize(('kwargs', 'match'), [
    (dict(r_cusp=3, r_ss2=2), 'Need 1 < r_cusp'),
    (dict(r_cusp=0.5, r_ss2=2), 'Need 1 < r_cusp'),
    (dict(r_cusp=R_CUSP, r_ss2=R_CUSP, r_outer=R_OUTER), 'r_cusp < r_ss2'),
    (dict(r_cusp=R_CUSP, r_ss2=2.0, r_outer=R_OUTER), 'r_cusp < r_ss2'),
    (dict(r_cusp=R_CUSP, r_ss2=R_OUTER + 1, r_outer=R_OUTER), 'r_cusp < r_ss2'),
    (dict(r_cusp=2, r_ss2=5, a1=-1), 'a must be'),
    (dict(r_cusp=2, r_ss2=5, a2=-1), 'a must be'),
    (dict(r_cusp=2, r_ss2=5, cusp_fit='other'), 'cusp_fit'),
    (dict(r_cusp=2, r_ss2=5, nmax_cusp=90), 'nmax_cusp'),
])
def test_from_photosphere_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        scs.Input.from_photosphere(dipole_map(0), NR, **kwargs)


def test_input_takes_the_current_scale_from_the_inner_solution():
    m = dipole_map(30, 90, 45)
    inner = solve(m, 20, R_CUSP)
    assert inner.a == 0.0
    assert scs.Input(inner, 20, r_outer=R_OUTER).a1 == 0.0
    with_currents = solve(m, 20, R_CUSP, 0.5)
    taken = scs.Input(with_currents, 20, r_outer=R_OUTER)
    assert with_currents.a == 0.5
    assert taken.a1 == 0.5
    assert taken.a2 == 0.5
    assert scs.scs(scs.Input(with_currents, 20, r_outer=R_OUTER)).region1.a == 0.5


def test_current_scales_above_and_below_are_independent():
    m = dipole_map(30, 90, 45)
    a1, a2 = 0.5, 1.5
    out = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUTER, a1=a1, a2=a2))
    assert out.a1 == a1
    assert out.a2 == a2
    assert out.region1.a == a1
    assert out.region2.a == a2
    with pytest.raises(ValueError, match='a1 and a2'):
        out.a
    # a2 defaults to a1, and each changes only its own region
    same = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUTER, a1=a1))
    assert same.a == a1
    np.testing.assert_array_equal(same.region1.bg.value, out.region1.bg.value)
    assert np.abs(same.region2.bg.value - out.region2.bg.value).max() > 1e-3
    only_outer = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUTER, a2=a2))
    assert not np.allclose(only_outer.region1.bg.value, out.region1.bg.value)


def _same(a, b, atol=1e-12):
    np.testing.assert_allclose(a.bg.value, b.bg.value, atol=atol)
    np.testing.assert_allclose(a.region2.bg.value, b.region2.bg.value, atol=atol)


def test_schatten_below_the_cusp_surface_is_the_potential_field():
    out = scs_of('from_schatten', 30, NR, R_CUSP, R_OUTER)
    reg = out.region1
    pot = solve_of(30, reg.grid.nr, R_CUSP)
    np.testing.assert_allclose(reg.bg.value, pot.bg.value, atol=1e-12)


def test_csss_without_currents_is_schatten_with_a_source_surface():
    _same(
        scs_of('from_csss', 30, NR, R_CUSP, R_OUTER, 0.0),
        scs_of('from_photosphere', 30, NR, R_CUSP, R_OUTER, r_ss2=R_OUTER)
    )


def test_csss_is_the_schatten_procedure_on_the_inner_solution_with_currents():
    a = 0.5
    m = dipole_map(30, 90, 45)
    ref = scs.scs(scs.Input.from_csss(m, 30, R_CUSP, R_OUTER, a))
    nr_inner = max(int(np.ceil(30 * np.log(R_CUSP) / np.log(R_OUTER))), 2)
    inner = solve(m, nr_inner, R_CUSP, a)
    out = scs.scs(scs.Input(inner, 30, r_outer=R_OUTER, r_ss2=R_OUTER))
    assert out.a1 == out.a2 == a
    np.testing.assert_array_equal(out.bg.value, ref.bg.value)


def test_wsa_is_schatten_on_pfss_with_the_source_surface_at_the_cusp_surface():
    input_args = (dipole_map(30, 90, 45), 40, R_CUSP)
    pfss_out = pfss.pfss(pfss.Input(*input_args))
    inner = solve(*input_args, r_ss=R_CUSP)
    np.testing.assert_allclose(inner.bg.value, pfss_out.bg.value, atol=1e-12)
    _same(
        scs.scs(scs.Input(inner, 30, r_outer=R_OUTER, cusp_fit='radial')),
        scs.scs(scs.Input.from_pfss(pfss_out, 30, r_outer=R_OUTER))
    )


def test_a0_region2_is_wsa_scs():
    out = scs_of('from_csss', 20, NR, R_CUSP, R_OUTER, 0.0, cusp_fit='radial')
    reg2 = out.region2
    ref = scs.scs(scs.Input.from_cusp_br(reg2.input_map, reg2.grid.nr, R_CUSP, R_OUTER, r_ss2=R_OUTER))
    np.testing.assert_allclose(
        reg2.bg.value, ref.bg.value,
        atol=1e-12
    )


def test_pfss_with_the_source_surface_above_the_cusp_surface_is_pfss_on_its_own_layers():
    m = dipole_map(30, 90, 45)
    n = _pfss_layers(2.3, 2.6)
    pfss_out = pfss.pfss(pfss.Input(m, n, 2.6))
    _same(
        scs.scs(scs.Input.from_photosphere(m, 30, 2.3, R_OUTER, r_ss1=2.6, cusp_fit='radial')),
        scs.scs(scs.Input.from_pfss(pfss_out, 30, r_cusp=2.3, r_outer=R_OUTER))
    )
