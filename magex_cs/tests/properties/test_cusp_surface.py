import numpy as np
import pytest


@pytest.mark.applies_when('has_sheet')
def test_br_is_carried_across_the_cusp_surface(physics_model):
    out = physics_model.out
    if out.region_inner is None:
        pytest.skip('no field below the cusp surface')
    below = np.abs(out.region_inner.bg.value[:, 1:-1, -1, 2])
    above = np.abs(out.region_outer.bg.value[:, 1:-1, 0, 2])
    rms = np.sqrt(np.mean((below - above) ** 2)) / np.sqrt(np.mean(below ** 2))
    assert rms < (0.25 if physics_model.spec.vector_fit else 0.02)


@pytest.mark.applies_when('has_sheet')
def test_diagnostics_report_a_healthy_field(physics_model):
    d = physics_model.out.diagnostics()
    assert d['parameters']['r_cusp'] == pytest.approx(physics_model.out.r_cusp)
    assert abs(d['gauss_flux_error']) < max(physics_model.spec.gauss_tolerance, 1e-9)
    assert d['divergence']['median'] < 1e-2
    assert 0 < d['open_flux'] < np.inf
    assert d['negative_unsigned_br_fraction'] < (0.02 if physics_model.spec.vector_fit else 1e-9)
