import numpy as np

from magex_cs.tests.models import CURL_LIMITS, R_MIN_DIVERGENCE


def test_curl_free_regions_have_no_current(model):
    for region in model.regions:
        if not region.curl_free:
            continue
        errors, keep = curl_error_of(region)
        for err in errors:
            assert np.percentile(err[keep], 95) < CURL_LIMITS[model.case], region.label


def curl_error_of(region):
    from magex_cs.diagnostics import curl_error
    return curl_error(
        region.b, region.grid,
        skip_layers=3 if region.above_cusp else 0,
        r_min=R_MIN_DIVERGENCE,
    )
