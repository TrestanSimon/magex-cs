import copy

import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

from magex_cs.grid import ShellGrid

__all__ = ["Input"]


class Input:
    """
    Input to the open-boundary potential field model.

    Parameters
    ----------
    br : sunpy.map.GenericMap
        Photospheric radial magnetic field.
    nr : int
        Number of cells in :math:`\rho = \\ln r`.
    r_max : float
        Where the output stops, in solar radii.
    """
    def __init__(self, br, nr, r_max):
        if not isinstance(br, sunpy.map.GenericMap):
            raise ValueError("br must be a sunpy Map")
        if np.any(~np.isfinite(br.data)):
            raise ValueError("At least one value in the input is NaN or non-finite. The input must consist solely of finite values.")

        pfss_utils.is_cea_map(br, error=True)
        pfss_utils.is_full_sun_synoptic_map(br, error=True)

        self._map_in = copy.deepcopy(br)
        self.br = self._map_in.data
        ns, nphi = self.br.shape
        self._grid = ShellGrid(ns, nphi, nr, 1.0, r_max)

    @property
    def map(self):
        """
        :class:`sunpy.map.GenericMap` of the photospheric field.
        """
        return self._map_in

    @property
    def grid(self):
        """
        `~magex_cs.grid.ShellGrid` from 1 to ``r_max`` the field is given on.
        """
        return self._grid

    @property
    def r_max(self):
        return self._grid.r_outer
