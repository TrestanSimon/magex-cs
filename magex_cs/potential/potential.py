import numpy as np

from magex_cs.potential.output import Output
from magex_cs.shell.solver import shell_field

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
    b, br_c = shell_field(np.asarray(input.br, dtype=float), input.map.meta, 1.0, grid.r_outer, 0.0, grid.rg, outer='infinity')
    return Output(b, None, None, grid, input.map, unit=input.map.unit, br_centers=br_c.transpose(1, 0, 2))
