"""
Exact symmetries every model must have, checked on an asymmetric map.
"""
import numpy as np
import pytest

import sunpy.map

from magex_cs.tests.maps import combos, get_map
from magex_cs.tests.models import WITH_SHEET, build, rebuild


def with_data(m, data):
    return sunpy.map.Map((data, m.meta))


@pytest.mark.parametrize(('name', 'case'), combos(WITH_SHEET))
def test_odd_in_br(name, case):
    m = get_map(case)
    base = build(name, case).bg.value
    flipped = rebuild(name, with_data(m, -m.data)).bg.value
    np.testing.assert_allclose(flipped, -base, atol=1e-10 * np.abs(base).max())


@pytest.mark.parametrize('name', WITH_SHEET)
def test_homogeneous_of_degree_one(name):
    base = build(name).bg.value
    m = get_map('smooth')
    scaled = rebuild(name, with_data(m, 3.7 * m.data)).bg.value
    np.testing.assert_allclose(scaled, 3.7 * base, atol=1e-9 * np.abs(base).max())


@pytest.mark.parametrize('name', WITH_SHEET)
def test_rotation_in_longitude(name):
    base = build(name).bg.value
    m = get_map('smooth')
    k = 17
    shifted = rebuild(name, with_data(m, np.roll(m.data, k, axis=1))).bg.value
    np.testing.assert_allclose(
        shifted[:-1], np.roll(base[:-1], k, axis=0), atol=1e-9 * np.abs(base).max()
    )


@pytest.mark.parametrize('name', WITH_SHEET)
def test_reflection_in_latitude(name):
    base = build(name).bg.value
    m = get_map('smooth')
    reflected = rebuild(name, with_data(m, m.data[::-1])).bg.value
    expected = base[:, ::-1] * np.array([1, -1, 1])
    np.testing.assert_allclose(reflected, expected, atol=1e-9 * np.abs(base).max())
