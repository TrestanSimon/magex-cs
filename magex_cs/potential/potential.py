import numpy as np

from magex_cs.potential.output import Output
from magex_cs.potential.solver import shell_field

__all__ = ["potential"]


def potential(input):
    r"""
    Compute the potential field of the photospheric :math:`B_r`, decaying to infinity.

    Parameters
    ----------
    input : magex_cs.potential.Input

    Returns
    -------
    magex_cs.potential.Output
    """
    grid = input.grid
    b, _ = shell_field(np.asarray(input.br, dtype=float), input.map.meta, 1.0, grid.r_outer, 0.0, grid.rg, outer='infinity')
    return Output(b, None, None, grid, input.map, unit=input.map.unit)
