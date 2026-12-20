from dataclasses import dataclass

import pytest

from magex_cs.tests.helpers import solve_arrays

NR = 30
R_OUTER = 15.0
R_MIN_DIVERGENCE = 1.5

CASES = ('synthetic', 'gong')

DIVERGENCE_LIMITS = {'synthetic': (5e-3, 1.2e-2), 'gong': (1e-2, 5e-2)}
CURL_LIMITS = {'synthetic': 5e-2, 'gong': 2e-1}
PHOTOSPHERE_LIMIT = 1e-6


@dataclass(frozen=True)
class ShellConfig:
    name: str
    a: float
    r_ss: float = None

    @property
    def currents(self):
        return self.a > 0

    @property
    def unbounded(self):
        return self.r_ss is None

    @property
    def curl_free(self):
        return self.a == 0

    @property
    def decays(self):
        return self.a == 0 and self.unbounded

    def solve(self, photosphere, nr=NR, r_outer=R_OUTER):
        return solve_arrays(photosphere, nr, r_outer, self.a, self.r_ss)


CONFIGS = {c.name: c for c in (
    ShellConfig('a0-infinity', 0.0),
    ShellConfig('a0-pfss', 0.0, R_OUTER),
    ShellConfig('a0-far-source-surface', 0.0, 40.0),
    ShellConfig('a1-infinity', 1.0),
    ShellConfig('a1-source-surface', 1.0, R_OUTER),
)}


def without_currents(config):
    return next(c for c in CONFIGS.values() if c.a == 0 and c.r_ss == config.r_ss)


class ShellCase:
    def __init__(self, config, case, photosphere):
        self.config, self.case, self.map = config, case, photosphere
        self._solution = None

    def _solve(self):
        if self._solution is None:
            self._solution = self.config.solve(self.map)
        return self._solution

    grid = property(lambda self: self._solve()[0])
    b = property(lambda self: self._solve()[1])
    br_centers = property(lambda self: self._solve()[2])

    def __repr__(self):
        return f'ShellCase({self.config.name!r}, {self.case!r})'


@pytest.fixture(scope='session')
def get_shell(case_maps):
    cache = {}

    def get(name, case='synthetic'):
        if (name, case) not in cache:
            cache[name, case] = ShellCase(CONFIGS[name], case, case_maps(case))
        return cache[name, case]
    return get


@pytest.fixture(scope='session')
def shell_case(request, get_shell):
    return get_shell(*request.param)


@pytest.fixture(scope='session')
def shell_config(request):
    return CONFIGS[request.param]


def pytest_generate_tests(metafunc):
    for fixture in ('shell_case', 'shell_config'):
        if fixture not in metafunc.fixturenames:
            continue
        marker = metafunc.definition.get_closest_marker('applies_when')
        needs = marker.args if marker else ()
        names = [n for n, c in CONFIGS.items() if all(getattr(c, k) for k in needs)]
        if not names:
            raise pytest.UsageError(f'no configuration has all of {needs}, needed by {metafunc.function.__name__}')
        if fixture == 'shell_config':
            params = [pytest.param(n, id=n) for n in names]
        else:
            on = metafunc.definition.get_closest_marker('on_cases')
            cases = [c for c in CASES if on is None or c in on.args]
            params = [
                pytest.param(
                    (n, c), id=f'{n}-{c}',
                    marks=[pytest.mark.remote_data] if c == 'gong' else []
                ) for n in names for c in cases
            ]
        metafunc.parametrize(fixture, params, indirect=True)
