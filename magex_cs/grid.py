import numpy as np
from sunkit_magex.pfss.grid import Grid

__all__ = ["ShellGrid"]


class ShellGrid(Grid):

    def __init__(self, ns, nphi, nr, r_inner, r_outer):
        super().__init__(ns, nphi, nr, r_outer)
        self.r_inner = float(r_inner)
        self.r_outer = float(r_outer)

    @property
    def rho_inner(self):
        return np.log(self.r_inner)

    @property
    def rho_outer(self):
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
