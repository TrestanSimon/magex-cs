from magex_cs.output import ShellOutput

__all__ = ["ShellOutput", "Output"]


class Output(ShellOutput):
    r"""
    Output of the Schatten current sheet (SCS) model.

    Parameters
    ----------
    b : numpy.ndarray
        Signed field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    b_unsigned : numpy.ndarray
        The potential field of :math:`|B_r|` (before polarity is restored).
    footpoints : numpy.ndarray
        Unit vectors of each grid point's footpoint on the cusp surface, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    grid : magex_cs.grid.ShellGrid
    input_map : sunpy.map.GenericMap
        Cusp surface radial field.
    unit : astropy.units.Unit, optional
    """
