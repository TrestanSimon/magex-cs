import numpy as np

import sunpy.map

from magex_cs.grid import ShellGrid
from magex_cs.output import ShellOutput
from magex_cs.scs.cusp_fit import vector_fit_boundary
from magex_cs.scs.output import Output
from magex_cs.scs.reorient import reoriented_shell
from magex_cs.shell import resample_layers

__all__ = ["scs"]


def scs(input):
    r"""
    Compute a Schatten current sheet (SCS) model.

    Parameters
    ----------
    input : magex_cs.scs.Input

    Returns
    -------
    magex_cs.scs.Output
    """
    grid = input.grid
    inner = input.inner
    a = input.a
    meta = input.map.meta
    ns, nphi = input.map.data.shape
    r_cs, r_out = input.r_cusp, input.r_outer
    unit = inner.unit

    if inner.has_interior:
        nr2 = max(int(np.ceil(np.log(r_out / r_cs) / grid.dr)), 2)
        grid2 = ShellGrid(ns, nphi, nr2, r_cs, r_out)
    else:
        grid2 = grid

    if inner.has_interior:
        nr1 = max(int(np.ceil(np.log(r_cs) / grid.dr)), 2)
        grid1, b1, br_cusp = inner.interior(ns, nphi, nr1)
    else:
        grid1, b1, br_cusp = None, None, inner.br_cusp

    br_unsigned = None
    if input.cusp_fit == 'vector':
        br_unsigned = vector_fit_boundary(b1[:, :, -1], br_cusp, grid2, a, input.nmax_cusp, input.outer)
    b2, b2_unsigned, feet = reoriented_shell(br_cusp, meta, grid2, a, br_unsigned, input.outer)

    cusp_map = sunpy.map.Map((br_cusp, meta.copy()))
    region2 = ShellOutput(b2, b2_unsigned, feet, grid2, cusp_map, unit=unit)

    rho = grid.rg
    if inner.has_interior:
        below = rho <= np.log(r_cs)
        b = np.empty(b1.shape[:2] + (len(rho), 3))
        b[:, :, below] = resample_layers(b1, grid1.rg, rho[below])
        b[:, :, ~below] = resample_layers(b2, grid2.rg, rho[~below])
        region1 = ShellOutput(b1, None, None, grid1, input.map, unit=unit)
    else:
        b = b2
        region1 = None

    return Output(b, grid, input.map, region1, region2, a=a, unit=unit, outer=input.outer)
