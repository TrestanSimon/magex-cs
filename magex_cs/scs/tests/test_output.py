import importlib

import numpy as np
import pytest

from magex_cs import scs
from magex_cs.tests.maps import dipole_map
from magex_cs.tests.models import DEFAULT_GAUSS_TOLERANCE, GAUSS_TOLERANCE, VECTOR_FIT, WITH_SHEET, build, scs_of

scs_module = importlib.import_module('magex_cs.scs.scs')


R_CUSP, R_OUTER = 2.5, 15.0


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


def test_near_sheet_report():
    wsa = scs_of('from_wsa', 0, 80, R_CUSP, R_OUTER)
    rep = wsa.near_sheet_report()
    assert set(rep) == {'fraction_near_horizontal', 'fraction_inward', 'min_br_over_b'}
    assert rep['fraction_inward'] == 0
    assert 0 <= rep['fraction_near_horizontal'] < 0.05
    csss_out = scs.scs(scs.Input.from_schatten(dipole_map(0, 90, 45), 40, R_CUSP, R_OUTER))
    assert 0 <= csss_out.near_sheet_report(br_fraction=0.2)['fraction_near_horizontal'] <= 1


@pytest.mark.parametrize('name', WITH_SHEET)
def test_diagnostics_report_a_healthy_field(name):
    out = build(name)
    d = out.diagnostics()
    assert d['parameters']['r_cusp'] == pytest.approx(out.r_cusp)
    assert abs(d['gauss_flux_error']) < max(GAUSS_TOLERANCE.get(name, DEFAULT_GAUSS_TOLERANCE), 1e-9)
    assert d['divergence']['median'] < 1e-2
    assert 0 < d['open_flux'] < np.inf
    assert d['negative_unsigned_br_fraction'] < (0.02 if name in VECTOR_FIT else 1e-9)
