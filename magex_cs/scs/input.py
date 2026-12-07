import copy

import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

from magex_cs.grid import ShellGrid

__all__ = ["Input"]

DEFAULT_R_OUTER = 21.5


class Input:
    def __init__(self, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER):
        if not isinstance(br, sunpy.map.GenericMap):
            raise ValueError("br must be a sunpy Map")
        if np.any(~np.isfinite(br.data)):
            raise ValueError("At least one value in the input is NaN or non-finite. The input must consist solely of finite values.")

        pfss_utils.is_cea_map(br, error=True)
        pfss_utils.is_full_sun_synoptic_map(br, error=True)

        self._map_in = copy.deepcopy(br)
        self.br = self._map_in.data
        ns, nphi = self.br.shape
        self._grid = ShellGrid(ns, nphi, nr, r_cusp, r_outer)

    @classmethod
    def from_pfss(cls, pfss_output, nr, r_outer=DEFAULT_R_OUTER):
        return cls(pfss_output.source_surface_br, nr, pfss_output.grid.rss, r_outer)

    @property
    def map(self):
        return self._map_in

    @property
    def grid(self):
        return self._grid

    @property
    def r_cusp(self):
        return self._grid.r_inner

    @property
    def r_outer(self):
        return self._grid.r_outer
