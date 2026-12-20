import numpy as np

import sunpy.map

from magex_cs.grid import ShellGrid, resample_layers
from magex_cs.output import SheetOutput, ShellOutput
from magex_cs.scs.cusp_fit import vector_fit_boundary
from magex_cs.scs.output import Output
from magex_cs.scs.reorient import reoriented_shell

__all__ = ["scs"]


def scs(input, output_class=Output):
    r"""
    Compute a Schatten current sheet (SCS) model.

    Parameters
    ----------
    input : magex_cs.scs.Input
    output_class : type, optional
        The class of the result, `magex_cs.scs.Output` or a subclass.

    Returns
    -------
    magex_cs.scs.Output
    """
    grid = input.grid
    inner = input.inner
    a_inner, a_outer, r_ss = input.a_inner, input.a_outer, input.r_ss
    meta = input.map.meta
    ns, nphi = input.map.data.shape
    r_cusp, r_outer = input.r_cusp, input.r_outer
    unit = inner.unit

    if inner.has_interior:
        grid2 = ShellGrid(ns, nphi, grid.layers_between(r_cusp, r_outer), r_cusp, r_outer)
        grid1, b1, br_cusp, br_centers1 = inner.interior(ns, nphi, grid.layers_between(1.0, r_cusp))
    else:
        grid2 = grid
        grid1, b1, br_cusp, br_centers1 = None, None, inner.br_cusp, None

    br_unsigned = None
    if input.cusp_fit == 'vector':
        br_unsigned = vector_fit_boundary(b1[:, :, -1], br_cusp, grid2, a_outer, input.nmax_cusp, r_ss)
    b2, b2_unsigned, feet = reoriented_shell(br_cusp, meta, grid2, a_outer, br_unsigned, r_ss)

    cusp_map = sunpy.map.Map((br_cusp, meta.copy()))
    region_outer = SheetOutput(b2, b2_unsigned, feet, grid2, cusp_map, unit=unit, a=a_outer)

    rho = grid.rg
    if inner.has_interior:
        below = rho <= np.log(r_cusp)
        b = np.empty(b1.shape[:2] + (len(rho), 3))
        b[:, :, below] = resample_layers(b1, grid1.rg, rho[below])
        b[:, :, ~below] = resample_layers(b2, grid2.rg, rho[~below])
        region_inner = ShellOutput(b1, grid1, input.map, unit=unit, br_centers=br_centers1, a=a_inner)
    else:
        b = b2
        region_inner = None

    return output_class(b, grid, input.map, region_inner, region_outer, a_inner=a_inner, a_outer=a_outer, r_ss=r_ss, unit=unit)
