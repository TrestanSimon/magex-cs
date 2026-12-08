import copy

import numpy as np
from sunkit_magex.pfss import utils as pfss_utils

import sunpy.map

from magex_cs.grid import ShellGrid

__all__ = ["Input"]

#: Default outer radius, in solar radii (0.1 AU)
DEFAULT_R_OUTER = 21.5


class Input:
    r"""
    Input to the Schatten current sheet (SCS) model.

    Parameters
    ----------
    br : sunpy.map.GenericMap
        Radial magnetic field on the cusp surface (the inner boundary of the SCS domain), as a full-Sun cylindrical equal area (CEA) map. For a PFSS+SCS model, this is the PFSS source surface field.
    nr : int
        Number of cells in :math:`\rho = \ln r` between ``r_cusp`` and ``r_outer``.
    r_cusp : float
        Radius of the cusp surface, in solar radii
    r_outer : float, optional
        Outer radius of the SCS domain, in solar radii. Default 21.5 (0.1 AU).
    """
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
        """
        Build an SCS input from a PFSS solution, using its source surface as the cusp surface.

        Parameters
        ----------
        pfss_output : sunkit_magex.pfss.Output
        nr : int
            Number of radial cells in the SCS domain
        r_outer : float, optional
            Outer radius of the SCS domain, in solar radii. Default 21.5 (0.1 AU).
        """
        return cls(pfss_output.source_surface_br, nr, pfss_output.grid.rss, r_outer)

    @property
    def map(self):
        """
        :class:`sunpy.map.GenericMap` of the cusp surface radial field.
        """
        return self._map_in

    @property
    def grid(self):
        """
        `~magex_cs.grid.ShellGrid` the SCS solution is calculated on.
        """
        return self._grid

    @property
    def r_cusp(self):
        return self._grid.r_inner

    @property
    def r_outer(self):
        return self._grid.r_outer
