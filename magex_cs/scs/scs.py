import numpy as np

import sunpy.map

from magex_cs._threads import single_threaded_blas
from magex_cs.grid import RegionGrid, resample_layers
from magex_cs.output import RegionOutput, SheetOutput
from magex_cs.scs._cusp_fit import vector_fit_boundary
from magex_cs.scs._reorient import reoriented_region
from magex_cs.scs.output import Output

__all__ = ["scs"]


@single_threaded_blas
def scs(input):
    """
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
    a1, a2 = input.a1, input.a2
    meta = input.map.meta
    ns, nphi = input.map.data.shape
    r_cusp, r_outer, r_ss2 = input.r_cusp, input.r_outer, input.r_ss2
    unit = inner.unit

    if inner.has_interior:
        grid2 = RegionGrid(ns, nphi, grid.layers_between(r_cusp, r_outer), r_cusp, r_outer)
        grid1, b1, br_cusp, br_centers1 = inner.interior(ns, nphi, grid.layers_between(1.0, r_cusp))
    else:
        grid2 = grid
        grid1, b1, br_cusp, br_centers1 = None, None, inner.br_cusp, None

    br_unsigned = None
    if input.cusp_fit == 'vector':
        br_unsigned = vector_fit_boundary(b1[:, :, -1], br_cusp, grid2, a2, input.nmax_cusp, r_ss2)

    b2, b2_unsigned, feet = reoriented_region(br_cusp, meta, grid2, a2, br_unsigned, r_ss2)

    cusp_map = sunpy.map.Map((br_cusp, meta.copy()))
    region2 = SheetOutput(b2, b2_unsigned, feet, grid2, cusp_map, unit=unit, a=a2)

    rho = grid.rg
    if inner.has_interior:
        below = rho <= np.log(r_cusp)
        b = np.empty(b1.shape[:2] + (len(rho), 3))
        b[:, :, below] = resample_layers(b1, grid1.rg, rho[below])
        b[:, :, ~below] = resample_layers(b2, grid2.rg, rho[~below])
        region1 = RegionOutput(b1, grid1, input.map, unit=unit, br_centers=br_centers1, a=a1)
    else:
        b = b2
        region1 = None

    return Output(b, grid, input.map, region1, region2, a1=a1, a2=a2, r_ss2=r_ss2, unit=unit)
