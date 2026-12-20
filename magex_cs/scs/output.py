import numpy as np

import astropy.units as u

import sunpy.map

from magex_cs.diagnostics import divergence_error, shell_flux
from magex_cs.output import ShellOutput
from magex_cs.tracing import SCSTracer

__all__ = ["Output"]


class Output(ShellOutput):
    """
    Output of the Schatten current sheet (SCS) model.

    Parameters
    ----------
    b : numpy.ndarray
        Field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    grid : magex_cs.grid.ShellGrid
    input_map : sunpy.map.GenericMap
        Photospheric field.
    region_inner, region_outer : magex_cs.output.SheetOutput
        Regions below and above the cusp surface.
    a_inner : float
        Current scale lengths above and below the cusp surface.
    unit : astropy.units.Unit, optional
    """
    def __init__(self, b, grid, input_map, region_inner, region_outer, a_inner, a_outer, r_ss=None, unit=None):
        super().__init__(b, grid, input_map, unit=unit)
        self.region_inner = region_inner
        self.region_outer = region_outer
        self.a_inner = float(a_inner)
        self.a_outer = float(a_outer)
        self.r_ss = None if r_ss is None else float(r_ss)

    @property
    def a(self):
        if self.a_inner != self.a_outer:
            raise ValueError("a differs below and above the cusp surface: use a_inner and a_outer.")
        return self.a_inner

    def _default_tracer(self):
        return SCSTracer()

    @property
    def r_cusp(self):
        return self.region_outer.grid.r_inner

    @property
    def r_outer(self):
        return self.grid.r_outer

    @property
    def bg_unsigned(self):
        if self.region_inner is None:
            return self.region_outer.bg_unsigned
        raise NotImplementedError("Use region_outer.bg_unsigned for the field above the cusp surface.")

    def unsigned(self):
        if self.region_inner is None:
            return self.region_outer.unsigned()
        raise NotImplementedError("Use region_outer.bg_unsigned for the field above the cusp surface.")

    @property
    def footpoints(self):
        return self.region_outer.footpoints

    def near_sheet_report(self, br_fraction=0.05):
        b = self.region_outer.bg_unsigned.value[:, 1:-1]
        ratio = b[..., 2] / np.linalg.norm(b, axis=-1)
        return {
            'fraction_near_horizontal': float(np.mean(ratio <= br_fraction)),
            'fraction_inward': float(np.mean(ratio < 0)),
            'min_br_over_b': float(ratio.min()),
        }

    def diagnostics(self):
        region = self.region_outer
        grid = region.grid
        signed, unsigned = region.bg.value, region.bg_unsigned.value
        open_flux = shell_flux(np.abs(signed), grid)[-1]
        flux = shell_flux(signed, grid)
        err, keep = divergence_error(unsigned, grid)
        keep[..., :3] = False
        sheet = self.near_sheet_report()
        interface = None
        if self.region_inner is not None:
            b_cusp = np.linalg.norm(unsigned[:, :, 0], axis=-1).mean()
            interface = float(self.interface_current().data.mean() / b_cusp)
        interior = np.s_[:-1, 1:-1]
        return {
            'parameters': {
                'r_cusp': self.r_cusp, 'r_outer': self.r_outer, 'r_ss': self.r_ss, 'a_inner': self.a_inner, 'a_outer': self.a_outer,
            },
            'open_flux': float(open_flux),
            'net_flux_fraction': float(flux[0] / open_flux),
            'signed_flux_drift': float(np.abs(flux - flux[0]).max() / open_flux),
            'gauss_flux_error': float(np.ptp(shell_flux(unsigned, grid)) / open_flux),
            'divergence': {
                'median': float(np.median(err[keep])), 'p95': float(np.percentile(err[keep], 95))
            },
            'near_sheet': sheet,
            'negative_unsigned_br_fraction': float(np.mean(unsigned[interior][..., 2] <= 0)),
            'interface_current': interface,
        }

    def interface_current(self):
        if self.region_inner is None:
            raise ValueError("There is no field below the cusp surface in this model.")
        jump = self.region_outer.bg.value[:, :, 0, :2] - self.region_inner.bg.value[:, :, -1, :2]
        return self.region_outer.map_from_grid_values(
            np.linalg.norm(jump, axis=-1), 'Tangential field jump at the cusp surface'
        )

    @property
    def cusp_surface_br(self):
        return self.region_outer.br_map(self.r_cusp * u.R_sun)

    @u.quantity_input
    def br_map(self, radius: u.R_sun):
        r = radius.to_value(u.R_sun)
        if r > self.r_outer:
            if self.r_ss is None:
                raise ValueError(f"The domain ends at {self.r_outer} R_sun; there is no source surface from which to extend a radial field.")
            m = self.region_outer.br_map(self.r_outer * u.R_sun)
            out = sunpy.map.Map((m.data * (self.r_outer / r) ** 2, m.meta))
            out.plot_settings = m.plot_settings
            return out
        if self.region_inner is None:
            if r < self.r_cusp * (1 - 1e-12):
                raise ValueError("There is no field below the cusp surface in this model.")
            return self.region_outer.br_map(radius)
        region = self.region_inner if r <= self.r_cusp else self.region_outer
        return region.br_map(radius)
