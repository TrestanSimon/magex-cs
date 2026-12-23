import numpy as np
from scipy.interpolate import CubicSpline
from sunkit_magex import pfss

import astropy.units as u

import sunpy.map

from magex_cs import scs
from magex_cs.tests.maps import dipole_map

R_CUSP, R_OUTER = 2.5, 15.0


def test_scs_on_a_pfss_field_with_a_higher_source_surface():
    # A PFSS inner field whose source surface is above the cusp surface.
    m = dipole_map(30, 90, 45)
    pfss_out = pfss.pfss(pfss.Input(m, 40, 4.0))
    out = scs.scs(scs.Input.from_pfss(pfss_out, 30, r_cusp=R_CUSP, r_outer=R_OUTER, cusp_fit='vector', nmax_cusp=20))
    assert out.r_cusp == R_CUSP
    assert np.all(np.isfinite(out.bg.value))
    top = out.region1.bg.value[:, :, -1]
    assert np.abs(top[..., :2]).max() > 0.05 * np.abs(top[..., 2]).max()
    expected = CubicSpline(pfss_out.grid.rg, pfss_out.bg.value, axis=2)(np.log(R_CUSP))
    np.testing.assert_allclose(top, expected, rtol=1e-6, atol=1e-12)


def test_pfss_inner_equals_cusp_only():
    ph = dipole_map(0)
    pfss_out = pfss.pfss(pfss.Input(sunpy.map.Map((2 * ph.data, ph.meta)), 30, R_CUSP))
    full = scs.scs(scs.Input.from_pfss(pfss_out, 40, r_outer=21.5))
    cusp_only = scs.scs(scs.Input.from_cusp_br(pfss_out.source_surface_br, full.region2.grid.nr, R_CUSP, 21.5))
    assert full.region1 is not None
    assert cusp_only.region1 is None
    assert full.r_cusp == pfss_out.grid.rss
    np.testing.assert_allclose(
        full.region2.bg.value, cusp_only.region2.bg.value,
        atol=1e-9 * np.abs(cusp_only.region2.bg.value).max()
    )
    np.testing.assert_allclose(
        full.region1.bg.value, pfss_out.bg.value,
        rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        full.br_map(R_CUSP * u.R_sun).data, pfss_out.source_surface_br.data,
        atol=0.03 * np.abs(pfss_out.source_surface_br.data).max()
    )
