
import numpy as np

from magex_cs._checks import check_current_scale, check_cusp_fit, check_cusp_radius
from magex_cs.grid import ShellGrid, layers_between
from magex_cs.scs.inner import InnerField
from magex_cs.solver import solve

__all__ = ["Input"]

#: Default outer radius, in solar radii (0.1 AU)
DEFAULT_R_OUTER = 21.5


def _pfss_layers(r_interface, r_source_surface, n_min=40):
    r"""
    Number of radial cells for a PFSS solution (uniform in :math:`\ln r` from 1 to `r_source_surface`)
    that puts a layer closest to ``r_interface``, searcing from ``n_min`` to ``2 * n_min``.
    """
    x = np.log(r_interface) / np.log(r_source_surface)
    n = np.arange(n_min, 2 * n_min + 1)
    miss = np.abs(n * x - np.round(n * x))  # distance to layer, in number of cells
    return int(n[np.argmin(miss)])


class Input:
    r"""
    Input to the two-region field model of Schatten (1971) given the inner field.

    Parameters
    ----------
    inner : sunkit_magex.pfss.Output, magex_cs.output.ShellOutput, or InnerField
        The field below the cusp surface.
    nr : int
        Number of cells in :math:`\rho = \ln r` between the base of the model and ``r_outer``.
    r_cusp : float, optional
        Cusp surface radius, in solar radii. Field lines that reach it are open.
    r_outer : float, optional
        Outer radius of the domain, in solar radii. Default 21.5 (0.1 AU).
    cusp_fit : {`vector`, `radial`}
        How the field above the cusp surface is matched to the reoriented field below it.
        - ``'vector'`` (default; Schatten 1971 and Zhao & Hoeksema 1995):
        least-squares fit of a spherical harmonic series to all three components of the reoriented field,
        up to degree ``nmax_cusp``
        - ``'radial'``: :math:`B_r` above the cusp equals :math:`|B_r|` below it exactly, at full grid resolution.
        the tangential field is not matched. This is the WSA-style model (Wang & Sheeley 1988).
    nmax_cusp : int
        Highest harmonic degree of the ``''vector''`` fit. Default 30.
    r_ss : float, optional
        Source surface of the outer field, where its tangential field vanishes.
    a_inner : float, optional
        Current scale length of ``inner``, in solar radii. Default: ``inner.a`` if it has one, else 0.
    a_outer : float, optional
        Current scale length of the field above the cusp surface, in solar radii. Default: ``a_inner``.
    """
    def __init__(self, inner, nr, r_cusp=None, r_outer=None, cusp_fit='vector', nmax_cusp=30, r_ss=None, *, a_inner=None, a_outer=None):
        if isinstance(inner, InnerField):
            if r_cusp is not None or a_inner is not None:
                raise ValueError("r_cusp and a_inner are set by the InnerField.")
        else:
            inner = InnerField(inner, r_cusp, a_inner)
        if r_outer is None:
            r_outer = DEFAULT_R_OUTER if r_ss is None else r_ss
        if not inner.r_cusp < r_outer:
            raise ValueError(f"Need r_cusp < r_outer, got r_cusp={inner.r_cusp}, r_outer={r_outer}.")
        if r_ss is not None and not inner.r_cusp < r_ss <= r_outer * (1 + 1e-12):
            raise ValueError(f'Need r_cusp < r_ss <= r_outer, got r_cusp={inner.r_cusp}, r_ss={r_ss}, r_outer={r_outer}')

        a_outer = inner.a if a_outer is None else float(a_outer)
        check_current_scale(a_outer)
        ns, nphi = inner.map.data.shape
        check_cusp_fit(cusp_fit, nmax_cusp, nphi)
        if cusp_fit == 'vector' and not inner.has_interior:
            raise ValueError("cusp_fit='vector' needs the field below the cusp surface.")

        self.inner = inner
        self.cusp_fit = cusp_fit
        self.nmax_cusp = int(nmax_cusp)
        self.r_ss = None if r_ss is None else float(r_ss)
        self.a_outer = a_outer
        self._grid = ShellGrid(ns, nphi, nr, inner.r_inner, r_outer)

    @classmethod
    def from_photosphere(cls, br, nr, r_cusp, r_outer=None, *, a_inner=0.0, r_ss_inner=None, a_outer=None, r_ss=None, cusp_fit='vector', nmax_cusp=30):
        if r_outer is None:
            r_outer = DEFAULT_R_OUTER if r_ss is None else r_ss
        check_cusp_radius(r_cusp, r_outer)
        nr_inner = layers_between(1.0, r_cusp, np.log(r_outer) / nr)
        if a_inner == 0 and r_ss_inner is not None and np.isclose(r_ss_inner, r_cusp):
            nr_inner *= 2
        inner = solve(br, nr_inner, r_cusp, a_inner, r_ss_inner)
        return cls(inner, nr, r_outer=r_outer, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp, r_ss=r_ss, a_outer=a_outer)

    @classmethod
    def from_schatten(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, cusp_fit='vector', nmax_cusp=30):
        return cls.from_photosphere(br, nr, r_cusp, r_outer, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp)

    @classmethod
    def from_wsa(cls, br, nr, r_cusp=2.5, r_outer=DEFAULT_R_OUTER, nmax_cusp=30):
        return cls.from_photosphere(br, nr, r_cusp, r_outer, r_ss_inner=r_cusp, cusp_fit='radial', nmax_cusp=nmax_cusp)

    @classmethod
    def from_wsa_interface(cls, br, nr, r_interface=2.3, r_source_surface=2.6, r_outer=DEFAULT_R_OUTER, nr_pfss=40):
        from sunkit_magex import pfss
        if not 1 < r_interface <= r_source_surface:
            raise ValueError(f"Need 1 < r_interface <= r_source_surface, got {r_interface} and {r_source_surface}.")
        n = _pfss_layers(r_interface, r_source_surface, nr_pfss)
        pfss_out = pfss.pfss(pfss.Input(br, n, r_source_surface))
        return cls(pfss_out, nr, r_interface, r_outer, 'radial')

    @classmethod
    def from_csss(cls, br, nr, r_cusp, r_ss, a, cusp_fit='vector', nmax_cusp=30):
        check_cusp_radius(r_cusp, r_ss, 'r_ss')
        return cls.from_photosphere(br, nr, r_cusp, r_ss, a_inner=a, a_outer=a, r_ss=r_ss, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp)

    @classmethod
    def from_pfss(cls, pfss_output, nr, r_cusp=None, r_outer=DEFAULT_R_OUTER, cusp_fit='radial', nmax_cusp=30, r_ss=None, a_outer=None):
        return cls(pfss_output, nr, r_cusp, r_outer, cusp_fit, nmax_cusp, r_ss, a_outer=a_outer)

    @classmethod
    def from_cusp_br(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, r_ss=None, a_outer=0.0):
        """
        SCS from :math:`B_r` on the cusp surface alone (a full-Sun CEA map).
        """
        return cls(InnerField.from_cusp_br(br, r_cusp), nr, r_outer=r_outer, cusp_fit='radial', r_ss=r_ss, a_outer=a_outer)

    @property
    def map(self):
        """
        :class:`sunpy.map.GenericMap` of the cusp surface radial field.
        """
        return self.inner.map

    @property
    def grid(self):
        """
        `~magex_cs.grid.ShellGrid` the SCS solution is calculated on.
        """
        return self._grid

    @property
    def r_cusp(self):
        return self.inner.r_cusp

    @property
    def r_outer(self):
        return self._grid.r_outer

    @property
    def a_inner(self):
        return self.inner.a
