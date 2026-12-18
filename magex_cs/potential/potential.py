from magex_cs.potential.output import Output
from magex_cs.shell import photospheric_field

__all__ = ["potential"]


def potential(input):
    r"""
    Compute the potential field of the photospheric :math:`B_r`, decaying to infinity.

    This is the field that `sunkit_magex.pfss.pfss` gives as its source surface :math:`r_{ss} \to \infty`,
    which that solver cannot reach directly.

    Parameters
    ----------
    input : magex_cs.potential.Input

    Returns
    -------
    magex_cs.potential.Output
    """
    grid = input.grid
    grid, b, br_c = photospheric_field(input.map, input.grid.nr, input.r_max)
    return Output(b, grid, input.map, unit=input.map.unit, br_centers=br_c)
