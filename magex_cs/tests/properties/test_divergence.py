import numpy as np
import pytest

from magex_cs.diagnostics import divergence_error
from magex_cs.tests.maps import combos
from magex_cs.tests.measures import near_sheet_mask
from magex_cs.tests.models import LIMITS, R_MIN_DIVERGENCE, WITH_SHEET, build

SKIP_LAYERS = 3


@pytest.mark.parametrize(('name', 'case'), combos(WITH_SHEET))
def test_signed_field_is_divergence_free_away_from_the_sheet(name, case):
    median, p95 = LIMITS[case]
    region = build(name, case).region2
    near = near_sheet_mask(region.bg.value, cells=2)
    err, keep = divergence_error(region.bg.value, region.grid, ~near, r_min=R_MIN_DIVERGENCE)
    keep[..., :SKIP_LAYERS] = False
    assert np.median(err[keep]) < median
    assert np.percentile(err[keep], 95) < 1.5 * p95
