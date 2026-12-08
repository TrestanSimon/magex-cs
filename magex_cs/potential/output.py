__all__ = ["Output"]


class Output:
    """
    Output of the open-boundary potential field model.

    Parameters
    ----------
    b : numpy.ndarray
        Field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    grid : magex_cs.grid.ShellGrid
    input_map : sunpy.map.GenericMap
        Cusp surface radial field.
    unit : astropy.units.Unit, optional
    """
