import numpy as np

import astropy.units as u

import sunpy.map

from magex_cs.output import ShellOutput
from magex_cs.tracing import SCSTracer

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
    def __init__(self, b, grid, input_map, region1, region2, a, unit=None, outer='radial'):
        super().__init__(b, None, None, grid, input_map, unit=unit)
        self.region1 = region1
        self.region2 = region2
        self.a = a
        self.outer = outer

    def _default_tracer(self):
        return SCSTracer()

    @property
    def r_cusp(self):
        return self.region2.grid.r_inner

    @property
    def r_ss(self):
        return self.grid.r_outer

    @property
    def bg_unsigned(self):
        if self.region1 is None:
            return self.region2.bg_unsigned
        raise NotImplementedError("Use region2.bg_unsigned for the field above the cusp surface.")

    @property
    def footpoints(self):
        return self.region2.footpoints

    def near_sheet_report(self, br_fraction=0.05):
        b = self.region2.bg_unsigned.value[:, 1:-1]
        ratio = b[..., 2] / np.linalg.norm(b, axis=-1)
        return {
            'fraction_near_horizon': float(np.mean(ratio <= br_fraction)),
            'fraction_inward': float(np.mean(ratio < 0)),
            'min_br_over_b': float(ratio.min()),
        }

    @property
    def cusp_surface_br(self):
        return self.region2.br_map(self.r_cusp * u.R_sun)

    @u.quantity_input
    def br_map(self, radius: u.R_sun):
        r = radius.to_value(u.R_sun)
        if r > self.r_ss:
            if self.outer == 'infinity':
                raise ValueError(f"The domain ends at {self.r_ss} R_sun; there is no source surface from which to extend a radial field.")
            m = self.region2.br_map(self.r_ss * u.R_sun)
            out = sunpy.map.Map((m.data * (self.r_ss / r) ** 2, m.meta))
            out.plot_settings = m.plot_settings
            return out
        if self.region1 is None:
            if r < self.r_cusp * (1 - 1e-12):
                raise ValueError("There is no field below the cusp surface in this model.")
            return self.region2.br_map(radius)
        region = self.region1 if r <= self.r_cusp else self.region2
        return region.br_map(radius)
