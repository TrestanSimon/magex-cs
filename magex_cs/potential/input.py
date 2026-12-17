from magex_cs._input import ShellInput

__all__ = ["Input"]


class Input(ShellInput):
    r"""
    Input to the open-boundary potential field model.

    Parameters
    ----------
    br : sunpy.map.GenericMap
        Photospheric radial magnetic field.
    nr : int
        Number of cells in :math:`\rho = \ln r`.
    r_max : float
        Where the output stops, in solar radii.
    """
    def __init__(self, br, nr, r_max):
        if not r_max > 1:
            raise ValueError(f"r_max must be > 1, got {r_max}.")
        super().__init__(br, nr, r_max)


    @property
    def r_max(self):
        return self._grid.r_outer
