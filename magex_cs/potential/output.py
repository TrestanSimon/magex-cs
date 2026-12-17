from magex_cs.output import ShellOutput

__all__ = ["Output"]


class Output(ShellOutput):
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
    def __init__(self, b, grid, input_map, unit=None, br_centers=None):
        super().__init__(b, grid, input_map, unit=unit, br_centers=br_centers)
