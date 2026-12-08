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
