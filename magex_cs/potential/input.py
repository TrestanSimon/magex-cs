import copy

from magex_cs._input import validate_br_map
from magex_cs.grid import ShellGrid

__all__ = ["Input"]


class Input:
    r"""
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
        validate_br_map(br)
        if not r_max > 1:
            raise ValueError(f"r_max must be > 1, got {r_max}.")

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
