"""
Exact symmetries every model must have, checked on an asymmetric map.
"""
import numpy as np

import sunpy.map


def with_data(m, data):
    return sunpy.map.Map((data, m.meta))


def test_odd_in_br(model):
    """
    Reversing every polarity reverses the field. SCS is not linear, but its
    unsigned field and footpoints do not depend on the sign.
    """
    base = model.out.bg.value
    flipped = model.rebuild(with_data(model.map, -model.map.data)).bg.value
    np.testing.assert_allclose(
        flipped, -base,
        atol=1e-10 * np.abs(base).max()
    )


def test_homogeneous_of_degree_one(physics_model):
    base = physics_model.out.bg.value
    m = physics_model.map
    scaled = physics_model.rebuild(with_data(m, 3.7 * m.data)).bg.value
    np.testing.assert_allclose(
        scaled, 3.7 * base,
        atol=1e-9 * np.abs(base).max()
    )


def test_rotation_in_longitude(physics_model):
    """
    Shifting the map by whole cells shifts the field by the same cells.
    The last column of the grid repeats the first.
    """
    base = physics_model.out.bg.value
    m = physics_model.map
    k = 17
    shifted = physics_model.rebuild(with_data(m, np.roll(m.data, k, axis=1))).bg.value
    np.testing.assert_allclose(
        shifted[:-1], np.roll(base[:-1], k, axis=0),
        atol=1e-9 * np.abs(base).max()
    )


def test_reflection_in_latitude(physics_model):
    base = physics_model.out.bg.value
    m = physics_model.map
    reflected = physics_model.rebuild(with_data(m, m.data[::-1])).bg.value
    expected = base[:, ::-1] * np.array([1, -1, 1])
    np.testing.assert_allclose(
        reflected, expected,
        atol=1e-9 * np.abs(base).max()
    )
