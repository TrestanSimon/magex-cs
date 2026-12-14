
import numpy as np

from magex_cs._input import check_cusp_fit
from magex_cs.grid import ShellGrid
from magex_cs.scs.inner import InnerField

__all__ = ["Input", "pfss_layers"]

#: Default outer radius, in solar radii (0.1 AU)
DEFAULT_R_OUTER = 21.5


def pfss_layers(r_interface, r_source_surface, n_min=40):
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
    Input to the Schatten current sheet (SCS) model.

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
    outer : {'infinity', 'radial'}
        Outer condition of the field above the cusp surface.
    a : float, optional
        Current scale length of the field above the cusp surface. Default: that of ``inner``.
    """
    def __init__(self, inner, nr, r_cusp=None, r_outer=DEFAULT_R_OUTER, cusp_fit='vector', nmax_cusp=30, outer='infinity', *, a=None):
        if isinstance(inner, InnerField):
            if r_cusp is not None or a is not None:
                raise ValueError("r_cusp and a are set by the InnerField.")
        else:
            inner = InnerField(inner, r_cusp, a)
        if not inner.r_cusp < r_outer:
            raise ValueError(f"Need r_cusp < r_outer, got r_cusp={inner.r_cusp}, r_outer={r_outer}.")

        ns, nphi = inner.map.data.shape
        check_cusp_fit(cusp_fit, nmax_cusp, nphi)
        if outer not in ('infinity', 'radial'):
            raise ValueError("outer must be 'infinity' or 'radial'.")
        if cusp_fit == 'vector' and not inner.has_interior:
            raise ValueError("cusp_fit='vector' needs the field below the cusp surface.")

        self.inner = inner
        self.cusp_fit = cusp_fit
        self.nmax_cusp = int(nmax_cusp)
        self.outer = outer
        self._grid = ShellGrid(ns, nphi, nr, inner.r_inner, r_outer)

    @classmethod
    def from_schatten(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, cusp_fit='vector', nmax_cusp=30, outer='infinity'):
        from magex_cs import potential
        if not 1 < r_cusp < r_outer:
            raise ValueError(f"Need 1 < r_cusp < r_outer, got r_cusp={r_cusp}, r_outer={r_outer}")
        nr_inner = max(int(np.ceil(nr * np.log(r_cusp) / np.log(r_outer))), 2)
        inner = potential.potential(potential.Input(br, nr_inner, r_cusp))
        return cls(inner, nr, r_outer=r_outer, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp, outer=outer)

    @classmethod
    def from_wsa(cls, pfss_output, nr, r_cusp=None, r_outer=DEFAULT_R_OUTER, cusp_fit='radial', nmax_cusp=30, outer='infinity'):
        """
        WSA model (Wang & Sheeley 1988), i.e., SCS from :math:`B_r` on the PFSS source surface.
        """
        return cls(pfss_output, nr, r_cusp, r_outer, cusp_fit, nmax_cusp, outer)

    @classmethod
    def from_wsa_interface(cls, br, nr, r_interface=2.3, r_source_surface=2.6, r_outer=DEFAULT_R_OUTER, nr_pfss=40, outer='infinity'):
        """
        WSA model with an interface below the PFSS source surface (McGregor et al. 2008).
        """
        from sunkit_magex import pfss
        if not 1 < r_interface <= r_source_surface:
            raise ValueError(f"Need 1 < r_interface <= r_source_surface, got {r_interface} and {r_source_surface}.")
        n = pfss_layers(r_interface, r_source_surface, nr_pfss)
        pfss_out = pfss.pfss(pfss.Input(br, n, r_source_surface))
        return cls(pfss_out, nr, r_interface, r_outer, 'radial', outer=outer)

    @classmethod
    def from_cusp_br(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, outer='infinity'):
        """
        SCS from :math:`B_r` on the cusp surface alone (a full-Sun CEA map).
        """
        return cls(InnerField.from_cusp_br(br, r_cusp), nr, r_outer=r_outer, cusp_fit='radial', outer=outer)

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
    def a(self):
        return self.inner.a
