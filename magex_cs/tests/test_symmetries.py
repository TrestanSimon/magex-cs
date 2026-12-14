import numpy as np
import pytest

import sunpy.map

from magex_cs import potential, scs

NR = 30
R_CUSP, R_OUTER = 2.5, 15.0

MODELS = {
    'potential': lambda m: potential.potential(potential.Input(m, NR, R_OUTER)),
    'scs': lambda m: scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER)),
    'wsa-style': lambda m: scs.scs(scs.Input.from_schatten(m, NR, R_CUSP, R_OUTER, cusp_fit='radial')),
}


def with_data(m, data):
    return sunpy.map.Map((data, m.meta))


@pytest.fixture(scope='module', params=list(MODELS))
def model(request, physics_map):
    out = MODELS[request.param](physics_map)
    return MODELS[request.param], out.bg.value


def test_odd_in_br(model, physics_map):
    # Reversing every polarity reverses the field. SCS is not linear, but its
    # unsigned field and footpoints do not depend on the sign.
    build, base = model
    flipped = build(with_data(physics_map, -physics_map.data)).bg.value
    np.testing.assert_allclose(flipped, -base, atol=1e-10 * np.abs(base).max())


def test_homogeneous_of_degree_one(model, physics_map):
    build, base = model
    scaled = build(with_data(physics_map, 3.7 * physics_map.data)).bg.value
    np.testing.assert_allclose(scaled, 3.7 * base, atol=1e-9 * np.abs(base).max())


def test_rotation_in_longitude(model, physics_map):
    # Shifting the map by whole cells shifts the field by the same cells.
    # The last column of the grid repeats the first.
    build, base = model
    k = 17
    shifted = build(with_data(physics_map, np.roll(physics_map.data, k, axis=1))).bg.value
    np.testing.assert_allclose(
        shifted[:-1], np.roll(base[:-1], k, axis=0), atol=1e-9 * np.abs(base).max()
    )


def test_reflection_in_latitude(model, physics_map):
    # theta -> pi - theta: B_r and B_phi are reflected, B_theta changes sign too.
    build, base = model
    reflected = build(with_data(physics_map, physics_map.data[::-1])).bg.value
    expected = base[:, ::-1].copy()
    expected[..., 1] *= -1
    np.testing.assert_allclose(reflected, expected, atol=1e-9 * np.abs(base).max())
