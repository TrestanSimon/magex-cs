"""
Grids for models whose domain is a spherical shell that does not start at the photosphere.

If `sunkit_magex.pfss.grid.Grid` gained an ``r_inner`` argument, this subclass could be deleted.
"""
import numpy as np
from sunkit_magex.pfss.grid import Grid

__all__ = ["ShellGrid"]


class ShellGrid(Grid):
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
    """

    def __init__(self, ns, nphi, nr, r_inner, r_outer):
        if not (0 < r_inner < r_outer):
            raise ValueError(f"Need 0 < r_inner < r_outer, got r_inner={r_inner}, r_outer={r_outer}.")
        super().__init__(ns, nphi, nr, r_outer)
        self.r_inner = float(r_inner)
        self.r_outer = float(r_outer)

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
        return np.linspace(self.rho_inner + 0.5 * self.dr, self.rho_outer - 0.5 * self.dr, self.nr)

    @property
    def rg(self):
        return np.linspace(self.rho_inner, self.rho_outer, self.nr + 1)
