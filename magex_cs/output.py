from functools import cached_property

import numpy as np
from sunkit_magex import pfss as _pfss

import astropy.units as u
from astropy.coordinates import SkyCoord

import sunpy.map

from magex_cs import tracing as _tracing
from magex_cs.grid import corners_to_centers, resample_layers

__all__ = ["RegionOutput", "SheetOutput"]

_MAG_CMAP = 'RdBu'


class RegionOutput(_pfss.Output):
    r"""
    A magnetic field on a `~magex_cs.grid.RegionGrid`.

    Subclasses `sunkit_magex.pfss.Output`.

    Parameters
    ----------
    b : numpy.ndarray
        Signed field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``,
        components (B_phi, B_theta, B_r) as in `sunkit_magex.pfss.Output.bg`.
    grid : magex_cs.grid.RegionGrid
    input_map : sunpy.map.GenericMap
        Radial field on the inner boundary.
    unit : astropy.units.Unit, optional
    br_centers : numpy.ndarray, optional
        :math:`B_r` on cell centers, shape ``(nphi, ns, nr + 1)``.
    a : float, optional
        Current length scale, in solar radii.
    """
    def __init__(self, b, grid, input_map, unit=None, br_centers=None, a=0.0):
        super().__init__(None, None, None, grid, input_map)
        self._b = b
        self._br_centers = br_centers
        self._unit = unit
        self._a = float(a)

    @property
    def a(self):
        return self._a

    @property
    def bunit(self):
        unit = self._unit if self._unit is not None else self.input_map.unit
        return u.dimensionless_unscaled if unit is None else unit

    @cached_property
    def coordinate_frame(self):
        """Coordinate frame of the input map, as for `sunkit_magex.pfss.Output`."""
        return super().coordinate_frame

    @cached_property
    def _lon0(self):
        return super()._lon0

    @property
    def bg(self):
        out = self._b.view()
        out.flags.writeable = False
        return out * self.bunit

    @property
    def _modbg(self):
        return np.linalg.norm(self.bg, axis=-1)

    @property
    def bc(self):
        raise NotImplementedError("This field is only defined on grid points.")

    @property
    def br_centers(self):
        """
        :math:`B_r` on the centers of the cell faces of constant radius, as
        ``bc[0]`` of `sunkit_magex.pfss.Output`, shape ``(nphi, ns, nr + 1)``.
        """
        if self._br_centers is None:
            raise NotImplementedError("B_r on cell centers not available for this input.")
        return self._br_centers * self.bunit

    def map_from_grid_values(self, grid_values, name):
        """
        Average a ``(nphi + 1, ns + 1)`` grid-point array to cell centers
        and wrap it in a map with the same WCS as the input.

        Parameters
        ----------
        grid_values : numpy.ndarray
        name : str
            The map's ``content`` metadata.
        """
        return self._map_from_centers(corners_to_centers(grid_values), name)

    def _map_from_centers(self, v, name):
        """
        A map of values ``(nphi, ns)`` at cell centers, with the input's WCS.
        """
        m = sunpy.map.Map((v.T, self.input_map.wcs))
        if 'bunit' in self.input_map.meta:
            m.meta['bunit'] = self.input_map.meta['bunit']
        m.meta['content'] = name
        vlim = np.nanmax(np.abs(v))
        m.plot_settings.update(cmap=_MAG_CMAP, vmin=-vlim, vmax=vlim)
        return m

    @u.quantity_input
    def br_map(self, radius: u.R_sun):
        """
        Radial field at ``radius`` as a map with the input's WCS.
        """
        rho = np.log(radius.to_value(u.R_sun))
        rg = self.grid.rg
        if not rg[0] <= rho <= rg[-1]:
            raise ValueError(f"radius must be within [{self.grid.r_inner}, "
                             f"{self.grid.r_outer}] R_sun")
        name = f'SCS Br at {radius:.2f}'
        if self._br_centers is not None:
            br = resample_layers(self._br_centers[..., np.newaxis], rg, np.array([rho]))[:, :, 0, 0]
            return self._map_from_centers(br, name)
        br = resample_layers(self._b[..., 2:], rg, np.array([rho]))[:, :, 0, 0]
        return self.map_from_grid_values(br, name)

    @property
    def source_surface_br(self):
        """
        Radial field on the outer boundary of the SCS domain.
        """
        return self.map_from_grid_values(self._b[:, :, -1, 2], 'Br at outer boundary')

    @u.quantity_input
    def current_sheet(self, radius: u.R_sun):
        """
        Coordinates of the current sheet at ``radius``.

        Returns
        -------
        list of astropy.coordinates.SkyCoord
        """
        from skimage import measure
        m = self.br_map(radius)
        contours = measure.find_contours(m.data, 0)
        return [m.wcs.pixel_to_world(c[:, 1], c[:, 0]) for c in contours]

    def _default_tracer(self):
        return _tracing.RegionPerformanceTracer()

    def trace(self, tracer=None, seeds=None):
        """
        Trace magnetic field lines.

        Parameters
        ----------
        tracer : sunkit_magex.pfss.tracing.Tracer, optional
        seeds : astropy.coordinates.SkyCoord
        """
        if seeds is None:
            tracer, seeds = None, tracer
        if seeds is None:
            raise TypeError("trace() needs seeds")
        if tracer is None:
            tracer = self._default_tracer()
        radii = np.atleast_1d(seeds.radius.to_value(u.R_sun))
        r_in, r_out = self.grid.r_inner, self.grid.r_outer
        if np.any(radii < r_in * (1 - 1e-9)) or np.any(radii > r_out * (1 + 1e-9)):
            raise ValueError(
                f"Seeds must lie within the domain, {r_in:.4g} to {r_out:.4g} R_sun, "
                f"got radii from {radii.min():.4g} to {radii.max():.4g} R_sun"
            )
        return super().trace(tracer, seeds)

    def bvec_xyz(self, xyz):
        """
        Cartesian field at points given in the frame of the grid.

        Parameters
        ----------
        xyz : array-like
            Points, in solar radii, shape ``(3,)`` or ``(N, 3)``. Use
            `magex_cs.tracing.grid_frame_xyz` for the coordinates of a field line or
            a `~astropy.coordinates.SkyCoord`.

        Returns
        -------
        astropy.units.Quantity
            Shape ``(N, 3)``, in the field's unit.
        """
        xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
        rho, s, phi = _pfss.coords.cart2strum(*xyz.T)
        return np.asarray(self._brgi(np.stack((phi, s, rho), axis=-1)), dtype=float) * self.bunit

    def _bTrace(self, t, coord, direction):
        rho, s, phi = _pfss.coords.cart2strum(*coord)
        if (rho < self.grid.rho_inner) or (rho > self.grid.rho_outer):
            return np.array([0, 0, 0])
        b1 = self._brgi(np.stack((phi, s, rho)))[0]
        return direction * b1 / np.linalg.norm(b1)

    def _integrate_one_way(self, dt, start_point, rtol, atol):
        import scipy.integrate

        direction = np.sign(dt)

        def finish_integration(t, coord):
            r = np.linalg.norm(coord)
            return (r - self.grid.r_inner) * (r - self.grid.r_outer)

        finish_integration.terminal = True

        def fun(t, y):
            return self._bTrace(t, y, direction)

        res = scipy.integrate.solve_ivp(
            fun, (0, 1e4), start_point, method='RK23',
            rtol=rtol, atol=atol, events=finish_integration)
        return res.y


class SheetOutput(RegionOutput):
    """
    A `RegionOutput` for the region above a cusp surface.

    Parameters
    ----------
    b : numpy.ndarray
        Signed field on grid points, shape ``(nphi + 1, ns + 1, nr + 1, 3)``,
        components (B_phi, B_theta, B_r).
    b_unsigned : numpy.ndarray
        The field before polarity is restored (no current sheet), same shape.
    footpoints : numpy.ndarray
        Unit vectors of each grid point's footpoint on the cusp surface,
        shape ``(nphi + 1, ns + 1, nr + 1, 3)``.
    grid : magex_cs.grid.RegionGrid
    input_map : sunpy.map.GenericMap
        Cusp surface radial field.
    unit : astropy.units.Unit, optional
    br_centers : numpy.ndarray, optional
    a : float, optional
        Current scale length, as for `RegionOutput`.
    """
    def __init__(self, b, b_unsigned, footpoints, grid, input_map, unit=None, br_centers=None, a=0.0):
        super().__init__(b, grid, input_map, unit=unit, br_centers=br_centers, a=a)
        self._b_unsigned = b_unsigned
        self._footpoints = footpoints
        self._unsigned = None

    @property
    def bg_unsigned(self):
        out = self._b_unsigned.view()
        out.flags.writeable = False
        return out * self.bunit

    def unsigned(self):
        """
        The unsigned field (`bg_unsigned`) as a `RegionOutput` of its own.
        """
        if self._unsigned is None:
            self._unsigned = RegionOutput(self.bg_unsigned.value, self.grid, self.input_map, unit=self.bunit, a=self.a)
        return self._unsigned

    @property
    def footpoints(self):
        """
        Footpoint of every grid point on the cusp surface, as a
        `~astropy.coordinates.SkyCoord` of shape ``(nphi + 1, ns + 1, nr + 1)``.

        Returns
        -------
        astropy.coordinates.SkyCoord
        """
        f = self._footpoints
        phi = np.arctan2(f[..., 1], f[..., 0]) * u.rad
        lat = np.arcsin(np.clip(f[..., 2], -1, 1)) * u.rad
        lon = phi + self._lon0 + 180 * u.deg
        return SkyCoord(lon, lat, self.grid.r_inner * u.R_sun, frame=self.coordinate_frame)
