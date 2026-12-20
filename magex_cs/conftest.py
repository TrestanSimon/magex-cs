import numpy as np
import pytest

import astropy.units as u

import sunpy.map

from magex_cs.tests.maps import quadrupole_map
from magex_cs.tests.models import CASES, MODELS, Model

NPHI, NS = 96, 48


def _gong_map():
    from sunkit_magex.pfss.sample_data import get_gong_map
    try:
        m = sunpy.map.Map(get_gong_map())
    except Exception as exc:
        pytest.skip(f'GONG sample map unavailable: {exc}')
    m = m.resample([180, 90] * u.pix)
    return sunpy.map.Map((np.nan_to_num(m.data), m.meta))


@pytest.fixture(scope='session')
def physics_map():
    """
    Tilted dipole plus quadrupole (no symmetry, zero net flux) on NPHI x NR cells.
    """
    return quadrupole_map(30, NPHI, NS)


@pytest.fixture(scope='session')
def case_maps(physics_map):
    makers = {
        'synthetic': lambda: physics_map,
        'gong': _gong_map,
    }
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = makers[case]()
        return cache[case]
    return get


@pytest.fixture(scope='session')
def get_model(case_maps):
    cache = {}

    def get(name, case='synthetic'):
        if (name, case) not in cache:
            cache[name, case] = Model(MODELS[name], case, case_maps(case))
        return cache[name, case]
    return get


@pytest.fixture(scope='session')
def model(request, get_model):
    return get_model(*request.param)


@pytest.fixture(scope='session')
def physics_model(request, get_model):
    return get_model(request.param)


def pytest_generate_tests(metafunc):
    for fixture in ('model', 'physics_model'):
        if fixture not in metafunc.fixturenames:
            continue
        marker = metafunc.definition.get_closest_marker('applies_when')
        needs = marker.args if marker else ()
        names = [n for n, spec in MODELS.items() if all(getattr(spec, c) for c in needs)]
        if fixture == 'model':
            on = metafunc.definition.get_closest_marker('on_cases')
            cases = [c for c in CASES if on is None or c in on.args]
            params = [
                pytest.param((n, c), id=f'{n}-{c}',
                marks=[pytest.mark.remote_data] if c == 'gong' else [])
                for n in names for c in cases
            ]
        else:
            params = [pytest.param(n, id=n) for n in names]
        metafunc.parametrize(fixture, params, indirect=True)


def _output(name):
    @pytest.fixture(scope='session')
    def fixture(get_model):
        return get_model(name).out
    fixture.__name__ = f'{name}_out'
    return fixture


# Outputs on ``physics_map``, for tests that look at one model.
potential_out = _output('potential')
scs_out = _output('scs')
wsa_out = _output('wsa')
mcgregor_out = _output('mcgregor')
csss_out = _output('csss')
