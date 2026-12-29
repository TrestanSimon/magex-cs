import numpy as np
from sunkit_magex import pfss as _pfss

from magex_cs._checks import check_current_scale, check_cusp_fit, check_cusp_radius, validate_br_map
from magex_cs.grid import RegionGrid, layers_between
from magex_cs.scs._inner import _InnerField
from magex_cs.solver import solve

__all__ = ["Input"]

#: Default outer radius, in solar radii (0.1 AU)
DEFAULT_R_OUTER = 21.5


def _check_outer(r_cusp, r_outer, r_ss2, a, cusp_fit, nmax_cusp, nphi):
    """
    The arguments of the field above the cusp surface.
    """
    if not r_cusp < r_outer:
        raise ValueError(f'Need r_cusp < r_outer, got r_cusp={r_cusp}, r_outer={r_outer}')
    if (r_ss2 is not None) and not (r_cusp < r_ss2 <= r_outer * (1 + 1e-12)):
        raise ValueError(f'Need r_cusp < r_ss2 <= r_outer, got r_cusp={r_cusp}, r_ss2={r_ss2}, r_outer={r_outer}')
    check_current_scale(a)
    check_cusp_fit(cusp_fit, nmax_cusp, nphi)


def _default_r_outer(r_outer, r_ss2):
    """
    The end of the grid: ``r_outer``, else the source surface, else `DEFAULT_R_OUTER`.
    """
    return r_outer if r_outer is not None else (DEFAULT_R_OUTER if r_ss2 is None else r_ss2)


def _pfss_layers(r_interface, r_ss1, n_min=40):
    r"""
    Number of radial cells for a PFSS solution (uniform in :math:`\ln r` from 1 to `r_ss1`)
    that puts a layer closest to ``r_interface``, searching from ``n_min`` to ``2 * n_min``.
    """
    x = np.log(r_interface) / np.log(r_ss1)
    n = np.arange(n_min, 2 * n_min + 1)
    miss = np.abs(n * x - np.round(n * x))  # distance to layer, in number of cells
    return int(n[np.argmin(miss)])


class Input:
    r"""
    Input to the two-region field model of Schatten (1971) given the inner field.

    Parameters
    ----------
    inner : sunkit_magex.pfss.Output or magex_cs.output.RegionOutput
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
          least-squares fit of a spherical harmonic series to all three components of the
          reoriented field, up to degree ``nmax_cusp``
        - ``'radial'``: :math:`B_r` above the cusp equals :math:`|B_r|` below it exactly,
          at full grid resolution; the tangential field is not matched. This is the WSA-style
          model (Wang & Sheeley 1988).
    nmax_cusp : int
        Highest harmonic degree of the ``''vector''`` fit. Default 30.
    r_ss2 : float, optional
        Source surface radius of the outer field, where its tangential field vanishes
        (``r_cusp < r_ss2 <= r_outer``). Default: no source surface, the outer
        field decays to infinity, as in the original model.
    a1 : float, optional
        Current scale length of ``inner``, in solar radii.
        Default: ``inner.a`` if it has one, else 0.
    a2 : float, optional
        Current scale length of the field above the cusp surface, in solar radii.
        Default: ``a1``.
    """
    def __init__(self, inner, nr, r_cusp=None, r_outer=None, cusp_fit='vector', nmax_cusp=30, r_ss2=None, *, a1=None, a2=None):
        if isinstance(inner, _InnerField):
            if r_cusp is not None or a1 is not None:
                raise ValueError("r_cusp and a1 are set by the InnerField.")
        else:
            inner = _InnerField(inner, r_cusp, a1)
        r_outer = _default_r_outer(r_outer, r_ss2)
        a2 = inner.a if a2 is None else float(a2)
        ns, nphi = inner.map.data.shape
        _check_outer(inner.r_cusp, r_outer, r_ss2, a2, cusp_fit, nmax_cusp, nphi)

        self.inner = inner
        self.cusp_fit = cusp_fit
        self.nmax_cusp = int(nmax_cusp)
        self.r_ss2 = None if r_ss2 is None else float(r_ss2)
        self.a2 = a2
        self._grid = RegionGrid(ns, nphi, nr, inner.r_inner, r_outer)

    @classmethod
    def from_photosphere(cls, br, nr, r_cusp, r_outer=None, *, a1=0.0, r_ss1=None, a2=None, r_ss2=None, cusp_fit='vector', nmax_cusp=30):
        r"""
        Input from the photospheric :math:`B_r`.

        Parameters
        ----------
        br : sunpy.map.GenericMap
            Photospheric radial field, a full-Sun CEA map.
        nr, r_cusp, r_outer, r_ss2, a2, cusp_fit, nmax_cusp
            As for `Input`. ``a2`` defaults to ``a1``.
        a1 : float
            Current scale length of the inner field.
        r_ss1 : float, optional
            Source surface of the inner field, at or above ``r_cusp``.
            Default: none, the inner field decays to infinity.
        """
        validate_br_map(br)
        r_outer = _default_r_outer(r_outer, r_ss2)
        check_cusp_radius(r_cusp, r_outer)
        check_current_scale(a1)
        _check_outer(
            r_cusp, r_outer, r_ss2,
            a1 if a2 is None else a2,
            cusp_fit, nmax_cusp, br.data.shape[1]
        )

        if (a1 == 0) and (r_ss1 is not None) and (r_ss1 > r_cusp * (1 + 1e-9)):
            pfss_out = _pfss.pfss(_pfss.Input(br, _pfss_layers(r_cusp, r_ss1), r_ss1))
            return cls(
                pfss_out, nr, r_cusp=r_cusp, r_outer=r_outer, cusp_fit=cusp_fit,
                nmax_cusp=nmax_cusp, r_ss2=r_ss2, a2=a2
            )

        nr_inner = layers_between(1.0, r_cusp, np.log(r_outer) / nr)
        if (a1 == 0) and (r_ss1 is not None):
            nr_inner *= 2
        inner = solve(br, nr_inner, r_cusp, a1, r_ss1)
        return cls(
            inner, nr, r_outer=r_outer, cusp_fit=cusp_fit,
            nmax_cusp=nmax_cusp, r_ss2=r_ss2, a2=a2
        )

    @classmethod
    def from_schatten(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, cusp_fit='vector', nmax_cusp=30):
        """
        The potential field current sheet (PFCS) model of Schatten (1971). The inner field
        is the potential field decaying to infinity, and the outer field is fitted to all three
        components at the cusp surface and decays to infinity.

        Parameters
        ----------
        br : sunpy.map.GenericMap
            Photospheric radial field.
        nr, r_cusp, r_outer, cusp_fit, nmax_cusp
            As for `Input`.
        """
        return cls.from_photosphere(br, nr, r_cusp, r_outer, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp)

    @classmethod
    def from_wsa(cls, br, nr, r_cusp=2.5, r_outer=DEFAULT_R_OUTER, nmax_cusp=30):
        """
        The WSA coronal reconstruction model (Wang & Sheeley 1988). The inner field is
        a potential field with its source surface on the cusp surface, and the outer field
        is fitted to :math:`|B_r|` of the potential field on the cusp surface and decays to
        infinity. Only :math:`B_r` is matched.

        Parameters
        ----------
        br : sunpy.map.GenericMap
            Photospheric radial field.
        nr, r_cusp, r_outer
            As for `Input`.
        """
        return cls.from_photosphere(br, nr, r_cusp, r_outer, r_ss1=r_cusp, cusp_fit='radial', nmax_cusp=nmax_cusp)

    @classmethod
    def from_wsa_interface(cls, br, nr, r_interface=2.3, r_source_surface=2.6, r_outer=DEFAULT_R_OUTER, nr_pfss=40):
        from sunkit_magex import pfss
        if not 1 < r_interface <= r_source_surface:
            raise ValueError(f"Need 1 < r_interface <= r_source_surface, got {r_interface} and {r_source_surface}.")
        n = _pfss_layers(r_interface, r_source_surface, nr_pfss)
        pfss_out = pfss.pfss(pfss.Input(br, n, r_source_surface))
        return cls(pfss_out, nr, r_interface, r_outer, 'radial')

    @classmethod
    def from_csss(cls, br, nr, r_cusp, r_ss2, a, cusp_fit='vector', nmax_cusp=30):
        r"""
        The current sheet source surface model (Zhao & Hoeksema 1995). The
        inner field has horizontal currents of scale length ``a`` and decays to
        infinity; and the outer field has the same ``a``, is fitted to all
        three components at the cusp surface, and is radial at ``r_ss2``.

        With ``a = 0`` this is `from_schatten` with an outer source surface.

        Parameters
        ----------
        br : sunpy.map.GenericMap
            Photospheric radial field.
        nr : int
            Number of cells in :math:`\ln r` between the photosphere and the
            source surface, for the output grid.
        r_cusp, r_ss2 : float
            Cusp surface and source surface radii, in solar radii,
            :math:`1 < r_{cusp} < r_{ss}`.
        a : float
            Length scale of the horizontal volume currents, in solar radii.
        cusp_fit, nmax_cusp
            As for `Input`.
        """
        check_cusp_radius(r_cusp, r_ss2, 'r_ss2')
        return cls.from_photosphere(br, nr, r_cusp, r_ss2, a1=a, a2=a, r_ss2=r_ss2, cusp_fit=cusp_fit, nmax_cusp=nmax_cusp)

    @classmethod
    def from_pfss(cls, pfss_output, nr, r_cusp=None, r_outer=DEFAULT_R_OUTER, cusp_fit='radial', nmax_cusp=30, r_ss2=None, a2=None):
        """
        SCS above a PFSS solution (`sunkit_magex.pfss.pfss`). By default the
        cusp surface is the PFSS source surface and only :math:`|B_r|` is
        matched, which is the WSA model.
        """
        return cls(pfss_output, nr, r_cusp, r_outer, cusp_fit, nmax_cusp, r_ss2=r_ss2, a2=a2)

    @classmethod
    def from_cusp_br(cls, br, nr, r_cusp, r_outer=DEFAULT_R_OUTER, r_ss2=None, a2=0.0):
        """
        SCS from :math:`B_r` on the cusp surface alone (a full-Sun CEA map).
        """
        return cls(_InnerField.from_cusp_br(br, r_cusp), nr, r_outer=r_outer, cusp_fit='radial', r_ss2=r_ss2, a2=a2)

    @property
    def map(self):
        """
        :class:`sunpy.map.GenericMap` of the inner solution's input.
        """
        return self.inner.map

    @property
    def grid(self):
        """
        `~magex_cs.grid.RegionGrid` on which the output is given.
        """
        return self._grid

    @property
    def r_cusp(self):
        return self.inner.r_cusp

    @property
    def r_outer(self):
        return self._grid.r_outer

    @property
    def a1(self):
        return self.inner.a
