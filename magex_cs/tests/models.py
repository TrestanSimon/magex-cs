import functools
from dataclasses import dataclass

from magex_cs import scs
from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map, get_map

NR = 30
R_CUSP, R_OUTER = 2.5, 15.0
R_MIN_DIVERGENCE = 1.5


def _nmax(photosphere):
    """Order of the cusp fit."""
    return min(30, photosphere.data.shape[1] // 2 - 1)


BUILDERS = {
    'potential': lambda m: solve(m, NR, R_OUTER),
    'scs': lambda m: scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER, nmax_cusp=_nmax(m))),
    'wsa': lambda m: scs.scs(scs.Input.from_wsa(m, NR, R_CUSP, R_OUTER)),
    'mcgregor': lambda m: scs.scs(scs.Input.from_photosphere(m, NR, 2.3, R_OUTER, r_ss1=2.6, cusp_fit='radial')),
    'csss': lambda m: scs.scs(scs.Input.from_csss(m, NR, R_CUSP, R_OUTER, 1.0, nmax_cusp=_nmax(m))),
}

ALL = list(BUILDERS)
WITH_SHEET = ['scs', 'wsa', 'mcgregor', 'csss']
VECTOR_FIT = ['scs', 'csss']
RADIAL_FIT = ['wsa', 'mcgregor']

#: Largest relative change of the unsigned flux with radius above the cusp surface.
GAUSS_TOLERANCE = {'csss': 2e-3}
DEFAULT_GAUSS_TOLERANCE = 1e-6


def build(name, case='smooth'):
    return _build(name, case)


@functools.cache
def _build(name, case):
    return BUILDERS[name](get_map(case))


def rebuild(name, photosphere):
    return BUILDERS[name](photosphere)


#: Divergence (median, 95th percentile), measured above R_MIN_DIVERGENCE.
LIMITS = {'smooth': (3e-3, 1.2e-2), 'two_sheets': (1e-2, 3e-2), 'gong': (2e-2, 1e-1)}
#: Largest change of the open flux at the outer boundary when the map is coarsened 2 x 2.
FLUX_LIMITS = {'smooth': 0.10, 'two_sheets': 0.10, 'gong': 0.25}
#: Largest difference between B_r at the photosphere and the map, over the largest B_r.
PHOTOSPHERE_LIMITS = {'smooth': 2e-3, 'two_sheets': 2e-3, 'gong': 2e-3}


@dataclass(frozen=True)
class Region:
    """
    A part of a model's field where it is smooth.
    """
    label: str
    output: object
    unsigned: bool = False
    above_cusp: bool = False

    @property
    def grid(self):
        return self.output.grid

    @property
    def b(self):
        return (self.output.bg_unsigned if self.unsigned else self.output.bg).value


def regions(name, out):
    """
    The parts of the output of model ``name`` where the field is smooth.
    """
    if name not in WITH_SHEET:
        return [Region('field', out)]
    parts = [Region('above the cusp surface', out.region2, unsigned=True, above_cusp=True)]
    if out.region1 is not None:
        parts.append(Region('below the cusp surface', out.region1))
    return parts


@functools.cache
def _scs(constructor, tilt, nphi, ns, args, kwargs):
    br = dipole_map(tilt, nphi, ns)
    return scs.scs(getattr(scs.Input, constructor)(br, *args, **dict(kwargs)))


def scs_of(constructor, tilt, *args, nphi=180, ns=90, **kwargs):
    return _scs(constructor, tilt, nphi, ns, args, tuple(sorted(kwargs.items())))


@functools.cache
def _solve(tilt, nphi, ns, args):
    return solve(dipole_map(tilt, nphi, ns), *args)


def solve_of(tilt, *args, nphi=180, ns=90):
    return _solve(tilt, nphi, ns, args)
