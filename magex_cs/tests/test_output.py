import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs import potential
from magex_cs.tracing import ShellPerformanceTracer, grid_frame_skycoord, grid_frame_xyz


@pytest.fixture(scope='module')
def seeds(potential_out):
    return SkyCoord(
        [20, 200] * u.deg, [40, -40] * u.deg, 1.01 * u.R_sun,
        frame=potential_out.coordinate_frame
    )


def test_grid_frame_round_trip(potential_out, seeds):
    xyz = grid_frame_xyz(seeds, potential_out)
    assert xyz.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 1.01)
    back = grid_frame_skycoord(xyz, potential_out)
    np.testing.assert_allclose(back.lon.to_value(u.deg) % 360, seeds.lon.to_value(u.deg) % 360)
    np.testing.assert_allclose(back.lat.to_value(u.deg), seeds.lat.to_value(u.deg))


def test_bvec_xyz_is_the_field_at_the_point(potential_out, seeds):
    xyz = grid_frame_xyz(seeds, potential_out)
    b = potential_out.bvec_xyz(xyz)
    assert b.shape == (2, 3)
    assert b.unit == potential_out.bunit

    radial = np.sum(b.value * xyz, axis=1) / np.linalg.norm(xyz, axis=1)
    assert np.sign(radial[0]) != np.sign(radial[1])

    assert potential_out.bvec_xyz(xyz[0]).shape == (1, 3)


def test_default_tracer_of_a_shell_output(potential_out, seeds):
    default = potential_out.trace(seeds)
    explicit = potential_out.trace(ShellPerformanceTracer(), seeds)
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a.coords.radius.value, b.coords.radius.value)
    assert potential_out._default_tracer().__class__ is ShellPerformanceTracer


def test_tracer_can_still_be_given_first_or_by_keyword(scs_out, seeds):
    lines = scs_out.trace(ShellPerformanceTracer(), seeds)
    assert len(lines) == 2
    assert len(scs_out.trace(seeds=seeds)) == 2
    assert len(scs_out.trace(tracer=ShellPerformanceTracer(), seeds=seeds)) == 2
    with pytest.raises(TypeError, match='seeds'):
        scs_out.trace()


def test_potential_output_is_a_shell_output(potential_out):
    assert isinstance(potential_out, potential.Output)
