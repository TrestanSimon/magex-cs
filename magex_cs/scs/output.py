import numpy as np

import astropy.units as u

import sunpy.map

from magex_cs.diagnostics import divergence_error, shell_flux
from magex_cs.output import RegionOutput
from magex_cs.tracing import SCSTracer

__all__ = ["Output"]


class Output(RegionOutput):
    """
    Output of the Schatten current sheet model (`magex_cs.scs.scs`).

    Parameters
    ----------
    b : numpy.ndarray
        Field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``,
        components (B_phi, B_theta, B_r).
    grid : magex_cs.grid.RegionGrid
    input_map : sunpy.map.GenericMap
        Photospheric field.
    region1 : magex_cs.output.RegionOutput
        Region below the cusp surface.
    region2 : magex_cs.output.SheetOutput
        Region above the cusp surface. None if the model was built from the
        cusp surface field alone.
    a1, a2 : float
        Current scale lengths above and below the cusp surface.
        (0 for a potential field).
    r_ss2 : float
        Source surface radius of the field above the cusp surface, or None if
        it decays to infinity.
    unit : astropy.units.Unit, optional
    """
    def __init__(self, b, grid, input_map, region1, region2, a1, a2, r_ss2=None, unit=None):
        super().__init__(b, grid, input_map, unit=unit)
        self.region1 = region1
        self.region2 = region2
        self.a1 = float(a1)
        self.a2 = float(a2)
        self.r_ss2 = None if r_ss2 is None else float(r_ss2)

    @property
    def a(self):
        if self.a1 != self.a2:
            raise ValueError("a differs below and above the cusp surface: use a1 and a2.")
        return self.a1

    def _default_tracer(self):
        return SCSTracer()

    @property
    def r_cusp(self):
        return self.region2.grid.r_inner

    @property
    def r_outer(self):
        return self.grid.r_outer

    @property
    def bg_unsigned(self):
        if self.region1 is None:
            return self.region2.bg_unsigned
        raise NotImplementedError("Use region2.bg_unsigned for the field above the cusp surface.")

    def unsigned(self):
        if self.region1 is None:
            return self.region2.unsigned()
        raise NotImplementedError("Use region2.bg_unsigned for the field above the cusp surface.")

    @property
    def footpoints(self):
        """
        Cusp-surface footpoints of the region above the cusp surface on
        ``region2.grid``.
        """
        return self.region2.footpoints

    def near_sheet_report(self, br_fraction=0.05):
        b = self.region2.bg_unsigned.value[:, 1:-1]
        ratio = b[..., 2] / np.linalg.norm(b, axis=-1)
        return {
            'fraction_near_horizontal': float(np.mean(ratio <= br_fraction)),
            'fraction_inward': float(np.mean(ratio < 0)),
            'min_br_over_b': float(ratio.min()),
        }

    def diagnostics(self):
        region = self.region2
        grid = region.grid
        signed, unsigned = region.bg.value, region.bg_unsigned.value
        open_flux = shell_flux(np.abs(signed), grid)[-1]
        flux = shell_flux(signed, grid)
        err, keep = divergence_error(unsigned, grid)
        keep[..., :3] = False
        sheet = self.near_sheet_report()
        interface = None
        if self.region1 is not None:
            b_cusp = np.linalg.norm(unsigned[:, :, 0], axis=-1).mean()
            interface = float(self.interface_current().data.mean() / b_cusp)
        interior = np.s_[:-1, 1:-1]
        return {
            'parameters': {
                'r_cusp': self.r_cusp, 'r_outer': self.r_outer, 'r_ss2': self.r_ss2, 'a1': self.a1, 'a2': self.a2,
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
        """
        Jump in the tangential field across the cusp surface, as a map
        in the units of the field.
        """
        if self.region1 is None:
            raise ValueError("There is no field below the cusp surface in this model.")
        jump = self.region2.bg.value[:, :, 0, :2] - self.region1.bg.value[:, :, -1, :2]
        return self.region2.map_from_grid_values(
            np.linalg.norm(jump, axis=-1), 'Tangential field jump at the cusp surface'
        )

    @property
    def cusp_surface_br(self):
        """
        :math:`B_r` on the cusp surface.
        """
        return self.region2.br_map(self.r_cusp * u.R_sun)

    @u.quantity_input
    def br_map(self, radius: u.R_sun):
        """
        Radial field at ``radius``. Above the outer boundary the field is
        radial with :math:`B_r \\propto r^{-2}` if there is a source surface.
        """
        r = radius.to_value(u.R_sun)
        if r > self.r_outer:
            if self.r_ss2 is None:
                raise ValueError(f"The domain ends at {self.r_outer} R_sun; there is no source surface from which to extend a radial field.")
            m = self.region2.br_map(self.r_outer * u.R_sun)
            out = sunpy.map.Map((m.data * (self.r_outer / r) ** 2, m.meta))
            out.plot_settings = m.plot_settings
            return out
        if self.region1 is None:
            if r < self.r_cusp * (1 - 1e-12):
                raise ValueError("There is no field below the cusp surface in this model.")
            return self.region2.br_map(radius)
        region = self.region1 if r <= self.r_cusp else self.region2
        return region.br_map(radius)
