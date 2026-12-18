from magex_cs import scs
from magex_cs.csss.output import Output

__all__ = ["csss"]


def csss(input):
    grid = input.grid
    inner = scs.inner_solution(
        input.map, grid.layers_between(1.0, input.r_cusp), input.r_cusp, input.a
    )
    return scs.scs(scs.Input(
        inner, grid.nr, r_outer=input.r_ss, cusp_fit=input.cusp_fit, nmax_cusp=input.nmax_cusp, outer='radial'
    ), output_class=Output)
