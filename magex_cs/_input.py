import copy

import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

from magex_cs.grid import ShellGrid

__all__ = ["validate_br_map"]


def validate_br_map(br):
    if not isinstance(br, sunpy.map.GenericMap):
        raise ValueError("br must be a sunpy Map")
    if np.any(~np.isfinite(br.data)):
        raise ValueError("At least one value in the input is NaN or non-finite. The input must consist solely of finite values.")
    pfss_utils.is_cea_map(br, error=True)
    pfss_utils.is_full_sun_synoptic_map(br, error=True)


class ShellInput:
    def __init__(self, br, nr, r_outer):
        validate_br_map(br)
        self._map_in = copy.deepcopy(br)
        self.br = self._map_in.data
        ns, nphi = self.br.shape
        self._grid = ShellGrid(ns, nphi, nr, 1.0, r_outer)

    @property
    def map(self):
        return self._map_in

    @property
    def grid(self):
        return self._grid
