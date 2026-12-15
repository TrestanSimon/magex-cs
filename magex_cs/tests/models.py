from collections.abc import Callable
from dataclasses import dataclass

from magex_cs import potential, scs

__all__ = [
    "CASES",
    "CURL_LIMITS",
    "FLUX_LIMITS",
    "LIMITS",
    "MODELS",
    "Model",
    "ModelSpec",
    "NR",
    "PHOTOSPHERE_LIMITS",
    "R_CUSP",
    "R_MIN_DIVERGENCE",
    "R_OUTER",
    "Region"
]

NR = 30
R_CUSP, R_OUTER = 2.5, 15.0
R_MIN_DIVERGENCE = 1.5

CASES = ('synthetic', 'gong')


#: Limits for each map
LIMITS = {'synthetic': (2e-3, 8.1e-3), 'gong': (1.6e-2, 6.2e-2)}
CURL_LIMITS = {'synthetic': 5e-2, 'gong': 1e-1}
FLUX_LIMITS = {'synthetic': 3e-2, 'gong': 2e-2}
PHOTOSPHERE_LIMITS = {'synthetic': 2e-3, 'gong': 2e-3}


@dataclass(frozen=True)
class Region:
    label: str
    output: object
    unsigned: bool = False
    above_cusp: bool = False
    curl_free: bool = True

    @property
    def grid(self):
        return self.output.grid

    @property
    def b(self):
        return (self.output.bg_unsigned if self.unsigned else self.output.bg).value


@dataclass(frozen=True)
class ModelSpec:
    name: str
    build: Callable
    has_sheet: bool = True
    curl_free_above: bool = True
    curl_free_below: bool = True
    gauss_tolerance: float = 1e-6
    vector_fit: bool = False

    def regions(self, out):
        """
        The parts of ``out`` where the field is smooth, with the grids they are on.
        """
        if not self.has_sheet:
            return [Region('field', out, curl_free=self.curl_free_below)]
        regions = [
            Region(
                'above the cusp surface',
                out.region2, unsigned=True, above_cusp=True, curl_free=self.curl_free_above
            )
        ]
        if out.region1 is not None:
            regions.append(
                Region('below the cusp surface', out.region1, curl_free=self.curl_free_below)
            )
        return regions


def _nmax(photosphere):
    """
    Order of the cusp fit: 30 or less for a map with too few longitudes.
    """
    return min(30, photosphere.data.shape[1] // 2 - 1)


MODELS = {spec.name: spec for spec in (
    ModelSpec(
        'potential',
        lambda m: potential.potential(potential.Input(m, NR, R_OUTER)),
        has_sheet=False
    ),
    ModelSpec(
        'scs',
        lambda m: scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER, nmax_cusp=_nmax(m))),
        vector_fit=True
    ),
    ModelSpec(
        'wsa',
        lambda m: scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER, cusp_fit='radial', nmax_cusp=_nmax(m))),
    ),
    ModelSpec(
        'mcgregor',
        lambda m: scs.scs(scs.Input.from_wsa_interface(m, NR, r_interface=2.3, r_source_surface=2.6, r_outer=R_OUTER)),
    ),
)}


class Model:
    def __init__(self, spec, case, photosphere):
        self.spec, self.case, self.map = spec, case, photosphere
        self._out = None

    @property
    def name(self):
        return self.spec.name

    @property
    def out(self):
        if self._out is None:
            self._out = self.spec.build(self.map)
        return self._out

    @property
    def regions(self):
        return self.spec.regions(self.out)

    def rebuild(self, photosphere):
        return self.spec.build(photosphere)

    def __repr__(self):
        return f'Model({self.name!r}, {self.case!r})'
