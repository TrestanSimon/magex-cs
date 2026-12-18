from magex_cs._input import ShellInput, check_current_scale, check_cusp_fit, check_cusp_radius

__all__ = ["Input"]


class Input(ShellInput):
    def __init__(self, br, nr, r_cusp, r_ss, a, cusp_fit='vector', nmax_cusp=30):
        check_cusp_radius(r_cusp, r_ss, 'r_ss')
        check_current_scale(a)
        super().__init__(br, nr, r_ss)
        check_cusp_fit(cusp_fit, nmax_cusp, self.br.shape[1])
        self.r_cusp = float(r_cusp)
        self.a = float(a)
        self.cusp_fit = cusp_fit
        self.nmax_cusp = int(nmax_cusp)

    @property
    def r_ss(self):
        return self._grid.r_outer
