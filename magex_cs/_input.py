import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

__all__ = ["validate_br_map"]


def validate_br_map(br):
    if not isinstance(br, sunpy.map.GenericMap):
        raise ValueError("br must be a sunpy Map")
    if np.any(~np.isfinite(br.data)):
        raise ValueError("At least one value in the input is NaN or non-finite. The input must consist solely of finite values.")
    pfss_utils.is_cea_map(br, error=True)
    pfss_utils.is_full_sun_synoptic_map(br, error=True)
