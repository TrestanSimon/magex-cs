import numpy as np
import pytest
from sunkit_magex import pfss

from magex_cs import scs
from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map

R_CUSP, R_OUT = 2.5, 15.0
NR = 60


@pytest.mark.parametrize(('kwargs', 'match'), [
    (dict(r_cusp=3, r_ss=2), 'Need 1 < r_cusp'),
    (dict(r_cusp=0.5, r_ss=2), 'Need 1 < r_cusp'),
    (dict(r_cusp=R_CUSP, r_ss=R_CUSP, r_outer=R_OUT), 'r_cusp < r_ss'),
    (dict(r_cusp=R_CUSP, r_ss=2.0, r_outer=R_OUT), 'r_cusp < r_ss'),
    (dict(r_cusp=R_CUSP, r_ss=R_OUT + 1, r_outer=R_OUT), 'r_cusp < r_ss'),
    (dict(r_cusp=2, r_ss=5, a_inner=-1), 'a must be'),
    (dict(r_cusp=2, r_ss=5, a_outer=-1), 'a must be'),
    (dict(r_cusp=2, r_ss=5, cusp_fit='other'), 'cusp_fit'),
    (dict(r_cusp=2, r_ss=5, nmax_cusp=90), 'nmax_cusp'),
])
def test_from_photosphere_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        scs.Input.from_photosphere(dipole_map(0), NR, **kwargs)


def test_vector_fit_needs_interior():
    m = dipole_map(0)
    with pytest.raises(ValueError, match='below the cusp surface'):
        scs.Input(scs.InnerField.from_cusp_br(m, R_CUSP), NR, r_outer=R_OUT)


def test_input_takes_the_current_scale_from_the_inner_solution():
    m = dipole_map(30, 90, 45)
    inner = solve(m, 20, R_CUSP)
    assert inner.a == 0.0
    assert scs.Input(inner, 20, r_outer=R_OUT).a_inner == 0.0
    with_currents = solve(m, 20, R_CUSP, 0.5)
    taken = scs.Input(with_currents, 20, r_outer=R_OUT)
    assert with_currents.a == 0.5
    assert taken.a_inner == 0.5
    assert taken.a_outer == 0.5
    assert scs.scs(scs.Input(with_currents, 20, r_outer=R_OUT)).region_inner.a == 0.5


def test_current_scales_above_and_below_are_independent():
    m = dipole_map(30, 90, 45)
    out = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUT, a_inner=0.5, a_outer=1.5))
    assert out.a_inner == 0.5
    assert out.a_outer == 1.5
    assert out.region_inner.a == 0.5
    assert out.region_outer.a == 1.5
    with pytest.raises(ValueError, match='a_inner and a_outer'):
        out.a
    # a_outer defaults to a_inner, and each changes only its own region
    same = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUT, a_inner=0.5))
    assert same.a == 0.5
    np.testing.assert_array_equal(same.region_inner.bg.value, out.region_inner.bg.value)
    assert np.abs(same.region_outer.bg.value - out.region_outer.bg.value).max() > 1e-3
    only_outer = scs.scs(scs.Input.from_photosphere(m, 30, R_CUSP, R_OUT, a_outer=1.5))
    assert not np.allclose(only_outer.region_inner.bg.value, out.region_inner.bg.value)


def test_scs_on_a_pfss_field_with_a_higher_source_surface():
    # A PFSS inner field whose source surface is above the cusp surface.
    m = dipole_map(30, 90, 45)
    pfss_out = pfss.pfss(pfss.Input(m, 40, 4.0))
    out = scs.scs(scs.Input.from_pfss(pfss_out, 30, r_cusp=R_CUSP, r_outer=R_OUT, cusp_fit='vector', nmax_cusp=20))
    assert out.r_cusp == R_CUSP
    assert np.all(np.isfinite(out.bg.value))
    top = out.region_inner.bg.value[:, :, -1]
    assert np.abs(top[..., :2]).max() > 0.05 * np.abs(top[..., 2]).max()
    rho = np.log(R_CUSP)
    k = np.searchsorted(pfss_out.grid.rg, rho) - 1
    w = (rho - pfss_out.grid.rg[k]) / (pfss_out.grid.rg[k + 1] - pfss_out.grid.rg[k])
    expected = (1 - w) * pfss_out.bg.value[:, :, k] + w * pfss_out.bg.value[:, :, k + 1]
    np.testing.assert_allclose(top, expected, rtol=1e-6, atol=1e-12)
