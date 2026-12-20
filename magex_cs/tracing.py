"""
Field line tracers for shell domains.

`sunkit_magex.pfss.tracing.PythonTracer` works unchanged.
"""
import warnings

import numpy as np
from streamtracer.streamline import VectorGrid
from sunkit_magex.pfss import coords, fieldline
from sunkit_magex.pfss.tracing import PerformanceTracer, PythonTracer, Tracer

import astropy.coordinates as astrocoords
import astropy.units as u

__all__ = ["ShellPerformanceTracer", "PythonTracer", "SCSTracer", "b_magnitude", "grid_frame_skycoord", "grid_frame_xyz"]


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


def grid_frame_xyz(coords_, output):
    x, y, z = Tracer.coords_to_xyz(coords_.copy(), output)
    return np.stack((np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(z)), axis=-1)


def grid_frame_skycoord(xyz, output):
    fl = fieldline.FieldLine(xyz[:, 0], xyz[:, 1], xyz[:, 2], output)
    return fl.coords


class SCSTracer(Tracer):
    def __init__(self, max_steps='auto', step_size=0.5):
        self.max_steps = max_steps
        self.step_size = step_size

    def _sub(self):
        return ShellPerformanceTracer(max_steps=self.max_steps, step_size=self.step_size)

    def trace(self, seeds, output):
        self.validate_seeds(seeds)
        if getattr(output, 'region_inner', None) is None or not hasattr(output, 'region_outer'):
            return self._sub().trace(seeds, output)
        r_cusp = output.r_cusp
        r1, r2 = output.region_inner, output.region_outer
        un = r2.unsigned()
        tol = 4 * self.step_size * output.region_inner.grid.dr * r_cusp
        lines = []
        for seed in np.atleast_1d(seeds):
            xyz_seed = grid_frame_xyz(seed, output)[0]
            if np.linalg.norm(xyz_seed) > r_cusp * (1 + 1e-9):
                up = self._outward(seed, un, output)
                end = up[0]
                down = self._down(end, r1, output, r_cusp)
                full = np.vstack((up[::-1], down))
            else:
                line = self._sub().trace(seed, r1)[0]
                pts = grid_frame_xyz(line.coords, output)
                r = np.linalg.norm(pts, axis=1)
                pieces = [pts]
                if r[-1] >= r_cusp - tol:
                    pieces = [pts] + [self._outward_from(pts[-1], un, output, r_cusp)]
                if r[0] >= r_cusp - tol:
                    pieces = [self._outward_from(pts[0], un, output, r_cusp)[::-1]] + pieces
                full = np.vstack(pieces)
            full = self._orient_along_b(full, r1, r_cusp)
            lines.append(fieldline.FieldLine(full[:, 0], full[:, 1], full[:, 2], output))
        return fieldline.FieldLines(lines)

    @staticmethod
    def _orient_along_b(full, r1, r_cusp):
        r = np.linalg.norm(full, axis=1)
        below = np.flatnonzero(r < 0.98 * r_cusp)
        if len(below) == 0 or len(full) < 3:
            return full
        k = min(below[len(below) // 2], len(full) - 2)
        b = r1.bvec_xyz(full[k]).value[0]
        return full if np.dot(full[k + 1] - full[k], b) > 0 else full[::-1]

    def _outward(self, sky, un, output):
        line = self._sub().trace(sky, un)[0]
        pts = grid_frame_xyz(line.coords, output)
        return pts[np.argsort(np.linalg.norm(pts, axis=1), kind='stable')]

    def _outward_from(self, xyz, un, output, r_cusp):
        r = np.linalg.norm(xyz)
        start = xyz * (r_cusp * (1 - 1e-6) / r)
        pts = self._outward(grid_frame_skycoord(start[None], output), un, output)
        return pts[1:] if len(pts) > 1 else pts

    def _down(self, end, r1, output, r_cusp):
        r = np.linalg.norm(end)
        start = end * (r_cusp * (1 - 1e-6) / r)
        line = self._sub().trace(grid_frame_skycoord(start[None], output), r1)[0]
        pts = grid_frame_xyz(line.coords, output)
        if np.linalg.norm(pts[0] - start) > np.linalg.norm(pts[-1] - start):
            pts = pts[::-1]
        return pts


def b_magnitude(fline, output):
    xyz = grid_frame_xyz(fline.coords, output)
    r = np.linalg.norm(xyz, axis=1)
    unit = output.bunit
    above = r > output.r_cusp
    if np.any(~above) and output.region_inner is None:
        raise ValueError("There is no field below the cusp surface in this model.")
    out = np.empty(len(r))
    for mask, region in (
        (~above, output.region_inner),
        (above, output.region_outer.unsigned()),
    ):
        if np.any(mask) and region is not None:
            out[mask] = np.linalg.norm(region.bvec_xyz(xyz[mask]).value, axis=1)
    return out * unit
