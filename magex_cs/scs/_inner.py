"""
The field below the cusp surface (private: `magex_cs.scs.Input` wraps
the output it is given).
"""
import numpy as np

from magex_cs._checks import check_current_scale, check_cusp_radius, validate_br_map
from magex_cs.grid import RegionGrid, resample_layers


class _InnerField:
    r"""
    Field of an inner solution, evaluated on the cusp surface and below.

    Parameters
    ----------
    output : sunkit_magex.pfss.Output or magex_cs.output.RegionOutput
        Inner solution whose grid starts at :math:`r = 1`, for example,the
        result of `magex_cs.solver.solve`.
    r_cusp : float, optional
        Cusp surface radius, no larger than the outer radius of ``output``.
        Default: the outer radius of ``output``. If it falls between layers
        of ``output``, the field is interpolated linearly in :math:`\ln r`.
    a : float, optional
        Current scale length of the field, in solar radii.
        Default: ``output.a`` if it has one, else 0 (potential field)
    """
    def __init__(self, output, r_cusp=None, a=None):
        rg = np.asarray(output.grid.rg, dtype=float)
        r_top = float(np.exp(rg[-1]))
        if r_cusp is None:
            r_cusp = r_top
        a = getattr(output, 'a', 0.0) if a is None else a
        check_current_scale(a)
        self.output = output
        self.r_cusp = min(float(r_cusp), r_top)
        self.a = float(a)
        self.map = output.input_map
        self.unit = output.bunit
        self._br_cusp = None

    @classmethod
    def from_cusp_br(cls, br, r_cusp):
        """
        :math:`B_r` on the cusp surface (a `sunpy.map.GenericMap`).
        """
        validate_br_map(br)
        check_cusp_radius(r_cusp)
        self = cls.__new__(cls)
        self.output = None
        self.r_cusp = float(r_cusp)
        self.a = 0.0
        self.map = br
        self.unit = br.unit
        self._br_cusp = np.asarray(br.data, dtype=float)
        return self

    @property
    def has_interior(self):
        return self.output is not None

    @property
    def r_inner(self):
        """
        Radius at which the domain of the model starts.
        """
        return 1.0 if self.has_interior else self.r_cusp

    def interior(self, ns, nphi, nr):
        r"""
        The field from :math:`r = 1` to ``r_cusp`` on ``nr`` equal layers in
        :math:`\ln r`.

        Returns
        -------
        grid : magex_cs.grid.RegionGrid
        b : numpy.ndarray
            Field on grid points, ``(nphi + 1, ns + 1, nr + 1, 3)``, components
            (B_phi, B_theta, B_r).
        br_cusp : numpy.ndarray
            :math:`B_r` on the cusp surface at cell centers, ``(ns, nphi)``.
        br_centers : numpy.ndarray
            :math:`B_r` at cell centers on every layer, ``(nphi, ns, nr + 1)``,
            which is the photospheric map on the first layer.
        """
        out = self.output
        src = np.asarray(out.grid.rg, dtype=float)
        top_matches = np.isclose(src[-1], np.log(self.r_cusp), atol=1e-12)
        if top_matches:
            nr = out.grid.nr
        grid = RegionGrid(ns, nphi, nr, 1.0, self.r_cusp)
        b_src = np.asarray(out.bg.to_value(self.unit), dtype=float)
        try:
            br_src = out.bc[0]
        except NotImplementedError:
            br_src = out.br_centers
        br_src = np.asarray(br_src.to_value(self.unit), dtype=float)

        if top_matches:
            return grid, b_src, br_src[:, :, -1].T, br_src

        b = resample_layers(b_src, src, grid.rg)
        br_cusp = resample_layers(br_src[..., np.newaxis], src, np.array([np.log(self.r_cusp)]))[:, :, 0, 0].T
        br_centers = resample_layers(br_src[..., np.newaxis], src, grid.rg)[..., 0]
        return grid, b, br_cusp, br_centers

    @property
    def br_cusp(self):
        """
        :math:`B_r` on the cusp surface at cell centers, ``(ns, nphi)``.
        """
        if self._br_cusp is None:
            ns, nphi = self.map.data.shape
            _, _, self._br_cusp, _ = self.interior(ns, nphi, 2)
        return self._br_cusp
