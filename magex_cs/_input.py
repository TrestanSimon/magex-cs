import copy

import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

from magex_cs.grid import ShellGrid

__all__ = ["ShellInput", "check_cusp_fit", "check_cusp_radius", "check_current_scale", "validate_br_map"]


def validate_br_map(br):
    if not isinstance(br, sunpy.map.GenericMap):
        raise ValueError("br must be a sunpy Map")
    if np.any(~np.isfinite(br.data)):
        raise ValueError("At least one value in the input is NaN or non-finite. The input must consist solely of finite values.")
    pfss_utils.is_cea_map(br, error=True)
    pfss_utils.is_full_sun_synoptic_map(br, error=True)


def check_current_scale(a):
    if a < 0:
        raise ValueError(f"a must be >= 0, got {a}.")


def check_cusp_radius(r_cusp, r_outer=None, outer_name='r_outer'):
    if r_outer is None:
        if not r_cusp > 1:
            raise ValueError(f"r_cusp must be > 1, got {r_cusp}.")
    elif not 1 < r_cusp < r_outer:
        raise ValueError(f"Need 1 < r_cusp < {outer_name}, got r_cusp={r_cusp}, {outer_name}={r_outer}.")


def check_cusp_fit(cusp_fit, nmax_cusp, nphi):
    if cusp_fit not in ('vector', 'radial'):
        raise ValueError("cusp_fit must be 'vector' or 'radial'.")
    if cusp_fit == 'vector' and not 0 <= nmax_cusp < nphi / 2:
        raise ValueError("nmax_cusp must be less than half the number of longitudes.")


class ShellInput:
    def __init__(self, br, nr, r_outer):
        validate_br_map(br)
        self._map_in = copy.deepcopy(br)
        self.br = self._map_in.data
        ns, nphi = self.br.shape
        self._grid = ShellGrid(ns, nphi, nr, 1.0, r_outer)

    @property
    def map(self):
        """:class:`sunpy.map.GenericMap` of the photospheric field."""
        return self._map_in

    @property
    def grid(self):
        """`~magex_cs.grid.ShellGrid` from 1 to the outer radius on which the input is given."""
        return self._grid
