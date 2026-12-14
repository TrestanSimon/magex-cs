import numpy as np
from sunkit_magex import pfss

import astropy.units as u

import sunpy.map

from magex_cs import scs
from magex_cs.utils import dipole_map

R_CUSP = 2.5
R_OUTER = 21.5
NR = 40


def test_pfss_inner_equals_cusp_only():
    ph = dipole_map(0)
    pfss_out = pfss.pfss(pfss.Input(sunpy.map.Map((2 * ph.data, ph.meta)), 30, R_CUSP))
    full = scs.scs(scs.Input.from_wsa(pfss_out, NR, r_outer=R_OUTER))
    cusp_only = scs.scs(scs.Input.from_cusp_br(pfss_out.source_surface_br, full.region2.grid.nr, R_CUSP, R_OUTER))
    assert full.region1 is not None
    assert cusp_only.region1 is None
    assert full.r_cusp == pfss_out.grid.rss
    np.testing.assert_allclose(full.region2.bg.value, cusp_only.region2.bg.value,
        atol=0.03 * np.abs(pfss_out.source_surface_br.data).max())
    np.testing.assert_allclose(full.region1.bg.value, pfss_out.bg.value,
        rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(full.br_map(R_CUSP * u.R_sun).data, pfss_out.source_surface_br.data,
        atol=0.03 * np.abs(pfss_out.source_surface_br.data).max())


def test_vector_fit_differs_from_wsa():
    ph = dipole_map(30)
    pfss_out = pfss.pfss(pfss.Input(sunpy.map.Map((2 * ph.data, ph.meta)), 30, R_CUSP))
    out = scs.scs(scs.Input.from_schatten(dipole_map(30), NR, R_CUSP, R_OUTER))
    wsa = scs.scs(scs.Input.from_wsa(pfss_out, NR, r_cusp=R_CUSP, r_outer=R_OUTER))
    d = np.abs(
        out.region2.bg_unsigned.value[..., 0, 2] -
        wsa.region2.bg_unsigned.value[..., 0, 2]).max()
    assert d > 0.01 * np.abs(wsa.region2.bg_unsigned.value[..., 0, 2]).max()
