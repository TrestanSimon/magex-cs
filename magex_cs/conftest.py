import pytest
from threadpoolctl import threadpool_limits

from magex_cs.tests.maps import get_map


@pytest.fixture(scope='session')
def physics_map():
    return get_map('smooth')


def pytest_configure(config):
    config._blas_limits = threadpool_limits(limits=1)
    config.addinivalue_line('markers', 'remote_data: tests that download data and are skipped if they cannot')
