import numpy as np
import pytest

from magex_cs.tests.models import DEFAULT_GAUSS_TOLERANCE, GAUSS_TOLERANCE, VECTOR_FIT, WITH_SHEET, build


@pytest.mark.parametrize('name', WITH_SHEET)
def test_br_is_carried_across_the_cusp_surface(name):
    out = build(name)
    if out.region1 is None:
        pytest.skip('no field below the cusp surface')
    below = np.abs(out.region1.bg.value[:, 1:-1, -1, 2])
    above = np.abs(out.region2.bg.value[:, 1:-1, 0, 2])
    rms = np.sqrt(np.mean((below - above) ** 2)) / np.sqrt(np.mean(below ** 2))
    assert rms < (0.25 if name in VECTOR_FIT else 0.02)


@pytest.mark.parametrize('name', WITH_SHEET)
def test_diagnostics_report_a_healthy_field(name):
    out = build(name)
    d = out.diagnostics()
    assert d['parameters']['r_cusp'] == pytest.approx(out.r_cusp)
    assert abs(d['gauss_flux_error']) < max(GAUSS_TOLERANCE.get(name, DEFAULT_GAUSS_TOLERANCE), 1e-9)
    assert d['divergence']['median'] < 1e-2
    assert 0 < d['open_flux'] < np.inf
    assert d['negative_unsigned_br_fraction'] < (0.02 if name in VECTOR_FIT else 1e-9)
