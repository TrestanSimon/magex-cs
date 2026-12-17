import numpy as np
import pytest

from magex_cs.diagnostics import divergence_error, near_sheet_mask
from magex_cs.tests.models import LIMITS, R_MIN_DIVERGENCE

SKIP_LAYERS = 3


def _errors(region, **kwargs):
    err, keep = divergence_error(region.b, region.grid, r_min=R_MIN_DIVERGENCE, **kwargs)
    if region.above_cusp:
        keep[..., :SKIP_LAYERS] = False
    return err[keep]


def test_every_region_is_divergence_free(model):
    median, p95 = LIMITS[model.case]
    for region in model.regions:
        e = _errors(region)
        assert np.median(e) < median, region.label
        assert np.percentile(e, 95) < p95, region.label


@pytest.mark.applies_when('has_sheet')
def test_signed_field_is_divergence_free_away_from_the_sheet(model):
    median, p95 = LIMITS[model.case]
    region = model.out.region2
    near = near_sheet_mask(region.bg.value, cells=2)
    err, keep = divergence_error(region.bg.value, region.grid, ~near, r_min=R_MIN_DIVERGENCE)
    keep[..., :SKIP_LAYERS] = False
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < 1.5 * p95
