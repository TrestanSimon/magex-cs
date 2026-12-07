"""
Field line tracers for shell domains.

`sunkit_magex.pfss.tracing.PythonTracer` works unchanged.
"""
import warnings

import numpy as np
from streamtracer.streamline import VectorGrid
from sunkit_magex.pfss import coords, fieldline
from sunkit_magex.pfss.tracing import PerformanceTracer, PythonTracer

import astropy.coordinates as astrocoords
import astropy.units as u

__all__ = ["ShellPerformanceTracer", "PythonTracer"]


class ShellPerformanceTracer(PerformanceTracer):
    """
    `~sunkit_magex.pfss.tracing.PerformanceTracer` for an output defined on a `~magex_cs.grid.ShellGrid`.

    Takes the same arguments as the parent class.
    """
    @staticmethod
    def vector_grid(output):
        """
        Same as parent except for radial origin of the grid
        """
        vectors = output.bg.copy()
        sqrtsg = output.grid._sqrtsg_correction
        with np.errstate(divide='ignore', invalid='ignore'):
            vectors[..., 0] /= sqrtsg
        vectors[:, 0, :, 0] = 0
        vectors[:, -1, :, 0] = 0
        vectors[..., 1] *= -sqrtsg

        return VectorGrid(vectors, output.grid._grid_spacing, cyclic=[True, False, False], origin_coord=[0, -1, output.grid.rg[0]])

    def trace(self, seeds, output):
        if self.max_steps == 'auto':
            self.tracer.max_steps = int(4 * output.grid.nr / self.step_size)

        self.validate_seeds(seeds)
        xyz = self.coords_to_xyz(seeds, output)
        r, lat, phi = astrocoords.cartesian_to_spherical(*xyz)
        phi = astrocoords.Longitude(phi).to_value(u.rad)
        s = np.sin(lat).to_value(u.dimensionless_unscaled)
        rho = np.log(r)
        seeds = np.atleast_2d(np.stack((phi, s, rho), axis=-1))

        self.tracer.ds = self.step_size * output.grid._grid_spacing[2]
        self.tracer.trace(seeds, self.vector_grid(output))
        xs = self.tracer.xs

        rho_in, rho_out = output.grid.rg[0], output.grid.rg[-1]
        xs = [x[(x[:, 2] <= rho_out) & (x[:, 2] >= rho_in) & (np.abs(x[:, 1]) < 1), :] for x in xs]

        if np.any(self.tracer.ROT == 1):
            warnings.warn("At least one field line ran out of steps during tracing.")

        xs = [np.stack(coords.strum2cart(x[:, 2], x[:, 1], x[:, 0]), axis=-1) for x in xs]
        flines = [fieldline.FieldLine(x[:, 0], x[:, 1], x[:, 2], output) for x in xs]
        return fieldline.FieldLines(flines)
