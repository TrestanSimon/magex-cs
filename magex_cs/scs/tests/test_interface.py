"""
Tests of the interface surface of the WSA-style model (McGregor et al. 2008).
"""
import numpy as np
import pytest
from sunkit_magex import pfss

from magex_cs import scs
from magex_cs.utils import dipole_map

NR = 40


@pytest.fixture(scope='module')
def photosphere():
    return dipole_map(30, 90, 45)


@pytest.mark.parametrize(('r_i', 'r_b'), [(2.3, 2.6), (2.0, 3.0), (2.5, 2.5), (1.9, 2.7)])
def test_pfss_layers_puts_a_layer_near_the_interface(r_i, r_b):
    n = scs.pfss_layers(r_i, r_b, 40)
    assert 40 <= n <= 80
    x = n * np.log(r_i) / np.log(r_b)
    assert abs(x - round(x)) < 0.05


def test_equal_radii_is_the_usual_wsa_style_model(photosphere):
    out = scs.scs(scs.Input.from_wsa_interface(photosphere, NR, 2.5, 2.5, nr_pfss=40))
    ref = scs.scs(scs.Input.from_pfss(pfss.pfss(pfss.Input(photosphere, 40, 2.5)), NR))
    np.testing.assert_allclose(out.bg.value, ref.bg.value, atol=1e-12)


def test_interface_below_the_source_surface(photosphere):
    ref = scs.scs(scs.Input.from_wsa_interface(photosphere, NR, 2.5, 2.5))
    out = scs.scs(scs.Input.from_wsa_interface(photosphere, NR, 2.3, 2.6))
    assert out.r_cusp == 2.3
    top = out.region1.bg.value[:, :, -1]
    assert np.abs(top[..., :2]).max() > 0.05 * np.abs(top[..., 2]).max()
    assert out.interface_current().data.mean() < ref.interface_current().data.mean()
    flux = [np.abs(o.source_surface_br.data).mean() for o in (out, ref)]
    assert abs(flux[0] / flux[1] - 1) < 0.07


def test_interface_current_needs_a_field_below():
    out = scs.scs(scs.Input.from_cusp_br(dipole_map(0, 90, 45), NR, 2.5))
    with pytest.raises(ValueError, match='no field below'):
        out.interface_current()


def test_interface_radii_validated(photosphere):
    with pytest.raises(ValueError, match='r_interface <= r_source_surface'):
        scs.Input.from_wsa_interface(photosphere, NR, 2.7, 2.6)


def test_scan_interface(photosphere):
    res = scs.scan_interface(photosphere, [2.3, 2.6], [2.5, 2.6], nr=NR, nr_pfss=30)
    assert res['open_flux'].shape == (2, 2)
    assert np.isnan(res['open_flux'][1, 0])
    assert np.all(np.isfinite(res['open_flux'][[0, 0, 1], [0, 1, 1]]))
    ref = scs.scan_interface(photosphere, [2.5], [2.5], nr=NR, nr_pfss=30)
    assert ref['relative_open_flux'][0, 0] == pytest.approx(1.0)
    assert np.all(res['interface_current'][~np.isnan(res['interface_current'])] > 0)
