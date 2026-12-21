import importlib

from magex_cs.tests.models import build, scs_of

scs_module = importlib.import_module('magex_cs.scs.scs')


def test_diagnostics_wsa_style():
    wsa_out = build('wsa')
    d = wsa_out.diagnostics()
    assert abs(d['net_flux_fraction']) < 1e-3
    assert d['gauss_flux_error'] < 1e-10
    assert d['divergence']['median'] < 2e-3
    assert d['divergence']['p95'] < 1.2e-2
    assert d['negative_unsigned_br_fraction'] == 0
    assert d['near_sheet']['fraction_inward'] == 0
    assert d['signed_flux_drift'] < 0.04
    assert 0 < d['interface_current'] < 1


def test_diagnostics_vector_fit(physics_map):
    scs_out = build('scs')
    d = scs_out.diagnostics()
    assert abs(d['net_flux_fraction']) < 0.08
    assert d['gauss_flux_error'] < 1e-10
    assert d['divergence']['p95'] < 1.2e-2
    assert 0 < d['negative_unsigned_br_fraction'] < 0.02
    assert d['near_sheet']['fraction_inward'] > 0


def test_diagnostics_without_a_field_below_the_cusp_surface():
    out = scs_of('from_cusp_br', 0, 30, 2.5, 15.0, nphi=90, ns=45)
    d = out.diagnostics()
    assert d['interface_current'] is None
    assert abs(d['net_flux_fraction']) < 1e-3
