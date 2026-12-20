"""
Equivalences between models.
"""
import numpy as np
from sunkit_magex import pfss

import astropy.units as u

import sunpy.map

from magex_cs import scs
from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map

R_CUSP, R_OUTER, NR = 2.5, 15.0, 60


def _same(a, b, atol=1e-12):
    np.testing.assert_allclose(a.bg.value, b.bg.value, atol=atol)
    np.testing.assert_allclose(a.region_outer.bg.value, b.region_outer.bg.value, atol=atol)


def test_schatten_below_the_cusp_surface_is_the_potential_field():
    out = scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))
    reg = out.region_inner
    pot = solve(dipole_map(30), reg.grid.nr, R_CUSP)
    np.testing.assert_allclose(reg.bg.value, pot.bg.value, atol=1e-12)


def test_csss_without_currents_is_schatten_with_a_source_surface():
    input_args = (dipole_map(30), NR, R_CUSP, R_OUTER)
    _same(
        scs.scs(scs.Input.from_csss(*input_args, 0.0)),
        scs.scs(scs.Input.from_photosphere(*input_args, r_ss=R_OUTER))
    )


def test_csss_is_the_schatten_procedure_on_the_inner_solution_with_currents():
    a = 0.5
    m = dipole_map(30, 90, 45)
    ref = scs.scs(scs.Input.from_csss(m, 30, R_CUSP, R_OUTER, a))
    nr_inner = max(int(np.ceil(30 * np.log(R_CUSP) / np.log(R_OUTER))), 2)
    inner = solve(m, nr_inner, R_CUSP, a)
    out = scs.scs(scs.Input(inner, 30, r_outer=R_OUTER, r_ss=R_OUTER))
    assert out.a_inner == out.a_outer == a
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


def test_wsa_interface_with_equal_radii_is_wsa():
    m = dipole_map(30, 90, 45)
    pfss_out = pfss.pfss(pfss.Input(m, 40, R_CUSP))
    _same(
        scs.scs(scs.Input.from_wsa_interface(m, NR, R_CUSP, R_CUSP, nr_pfss=40)),
        scs.scs(scs.Input.from_pfss(pfss_out, NR))
    )


def test_wsa_interface_is_schatten_on_pfss_with_the_source_surface_above_the_cusp_surface():
    # `from_wsa_interface` puts a PFSS layer on the interface surface,
    # `from_photosphere` interpolates its solution there. So they agree only as well as the
    # radial resolution.
    m = dipole_map(30, 90, 45)
    a = scs.scs(scs.Input.from_wsa_interface(m, 30, 2.3, 2.6))
    ref = np.abs(a.region_outer.bg.value[:, :, 0]).max()
    d = []
    for nr in (30, 60):
        b = scs.scs(scs.Input.from_photosphere(m, nr, 2.3, R_OUTER, r_ss_inner=2.6, cusp_fit='radial'))
        d.append(np.abs(a.region_outer.bg.value[:, :, 0] - b.region_outer.bg.value[:, :, 0]).max() / ref)
    assert d[1] < d[0]
    assert d[1] < 0.01


def test_pfss_inner_equals_cusp_only():
    ph = dipole_map(0)
    pfss_out = pfss.pfss(pfss.Input(sunpy.map.Map((2 * ph.data, ph.meta)), 30, R_CUSP))
    full = scs.scs(scs.Input.from_pfss(pfss_out, 40, r_outer=21.5))
    cusp_only = scs.scs(scs.Input.from_cusp_br(pfss_out.source_surface_br, full.region_outer.grid.nr, R_CUSP, 21.5))
    assert full.region_inner is not None
    assert cusp_only.region_inner is None
    assert full.r_cusp == pfss_out.grid.rss
    np.testing.assert_allclose(
        full.region_outer.bg.value, cusp_only.region_outer.bg.value,
        atol=1e-9 * np.abs(cusp_only.region_outer.bg.value).max()
    )
    np.testing.assert_allclose(
        full.region_inner.bg.value, pfss_out.bg.value,
        rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        full.br_map(R_CUSP * u.R_sun).data, pfss_out.source_surface_br.data,
        atol=0.03 * np.abs(pfss_out.source_surface_br.data).max()
    )


def test_a0_region_outer_is_wsa_scs():
    out = scs.scs(scs.Input.from_csss(dipole_map(20), NR, R_CUSP, R_OUTER, 0.0, cusp_fit='radial'))
    reg2 = out.region_outer
    ref = scs.scs(scs.Input.from_cusp_br(reg2.input_map, reg2.grid.nr, R_CUSP, R_OUTER, r_ss=R_OUTER))
    np.testing.assert_allclose(
        reg2.bg.value, ref.bg.value,
        atol=1e-12
    )
