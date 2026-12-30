"""
Grids for models whose domain is a spherical shell that does not start at the photosphere.

If `sunkit_magex.pfss.grid.Grid` gained an ``r_inner`` argument, this subclass could be deleted.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from sunkit_magex.pfss.grid import Grid

__all__ = ["corners_to_centers", "RegionGrid", "layers_between", "resample_layers"]


def layers_between(r_in, r_out, dr):
    """
    Number of radial cells, at least 2, of size ``dr`` in
    :math:`\\ln r` between ``r_in`` and ``r_out``.
    """
    return max(int(np.ceil(np.log(r_out / r_in) / dr)), 2)


class RegionGrid(Grid):
    r"""
    Strumfric grid on the shell :math:`r_{inner} \le r \le r_{outer}`.

    Parameters
    ----------
    ns : int
        Number of cells in :math:`s = \cos\theta`.
    nphi : int
        Number of cells in :math:`\phi`.
    nr : int
        Number of cells in :math:`\rho = \ln r`.
    r_inner : float
        Inner radius of the shell, in solar radii.
    r_outer : float
        Outer radius of the shell, in solar radii.

    Notes
    -----
    ``rss`` is set to ``r_outer`` so that code inherited from
    `sunkit_magex.pfss` that means "outer boundary" when it says ``rss``
    keeps working.
    """
    def __init__(self, ns, nphi, nr, r_inner, r_outer):
        if not (0 < r_inner < r_outer):
            raise ValueError(f"Need 0 < r_inner < r_outer, got r_inner={r_inner}, r_outer={r_outer}.")
        super().__init__(ns, nphi, nr, r_outer)
        self.r_inner = float(r_inner)
        self.r_outer = float(r_outer)

    def layers_between(self, r_in, r_out):
        return layers_between(r_in, r_out, self.dr)

    def unit_vectors(self):
        phi, s = np.meshgrid(self.pg, self.sg, indexing='ij')
        sin_th = np.sqrt(np.clip(1 - s**2, 0, None))
        n = np.stack((
            sin_th * np.cos(phi),
            sin_th * np.sin(phi),
            s,
        ), axis=-1)
        th_hat = np.stack((
            s * np.cos(phi),
            s * np.sin(phi),
            -sin_th,
        ), axis=-1)
        ph_hat = np.stack((
            -np.sin(phi),
            np.cos(phi),
            np.zeros_like(phi)
        ), axis=-1)
        return n, th_hat, ph_hat

    @property
    def rho_inner(self):
        r"""
        :math:`\ln r_{inner}`.
        """
        return np.log(self.r_inner)

    @property
    def rho_outer(self):
        r"""
        :math:`\ln r_{outer}`.
        """
        return np.log(self.r_outer)

    @property
    def dr(self):
        return (self.rho_outer - self.rho_inner) / self.nr

    @property
    def rc(self):
        return np.linspace(
            self.rho_inner + 0.5 * self.dr,
            self.rho_outer - 0.5 * self.dr,
            self.nr
        )

    @property
    def rg(self):
        return np.linspace(
            self.rho_inner,
            self.rho_outer,
            self.nr + 1
        )


def resample_layers(b, src, dst, method='cubic'):
    """
    Interpolate ``b`` from coordinates ``src`` to ``dst``.

    Parameters
    ----------
    method : {'cubic', 'linear'}
        ``'cubic'``: a cubic spline through the layers (not-a-knot ends), which keeps the
        finite-difference divergence of the interpolated field second order in the layer
        spacing. ``'linear'``: piecewise linear, whose error in the radial derivative falls only
        as the layer spacing. Cubic reproduces the layers themselves to round-off.
    """
    if method not in ('cubic', 'linear'):
        raise ValueError("method must be 'cubic' or 'linear'")
    dst = np.clip(dst, src[0], src[-1])
    if method == 'cubic' and len(src) > 2:
        return np.matmul(CubicSpline(src, np.eye(len(src)))(dst), b)
    k = np.clip(np.searchsorted(src, dst) - 1, 0, len(src) - 2)
    w = (dst - src[k]) / (src[k + 1] - src[k])
    return (
        b[:, :, k] * (1 - w)[None, None, :, None] +
        b[:, :, k + 1] * w[None, None, :, None]
    )


def corners_to_centers(v):
    """
    Average a grid-point array to cell centers.
    ``(nphi + 1, ns + 1, ...)`` to ``(nphi, ns, ...)``.
    """
    return 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])
