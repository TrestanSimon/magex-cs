from magex_cs.scs.output import Output as _SCSOutput

__all__ = ["Output"]


class Output(_SCSOutput):
    r"""
    Output of the current-sheet source-surface (CSSS) model.
    """
    def __init__(self, b, grid, input_map, region1, region2, a, unit=None, outer='radial'):
        if outer != 'radial':
            raise ValueError("A CSSS field is radial at its source surface; `outer` must be 'radial'")
        super().__init__(b, grid, input_map, region1, region2, a, unit=unit, outer=outer)
