import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs.solver import solve
from magex_cs.tests.maps import dipole_map
from magex_cs.tests.models import build
from magex_cs.tracing import RegionPerformanceTracer, grid_frame_xyz


@pytest.fixture(scope='module')
def seeds():
    potential_out = build('potential')
    return SkyCoord(
        [20, 200] * u.deg, [40, -40] * u.deg, 1.01 * u.R_sun,
        frame=potential_out.coordinate_frame
    )


def test_bvec_xyz_is_the_field_at_the_point(seeds):
    potential_out = build('potential')
    xyz = grid_frame_xyz(seeds, potential_out)
    b = potential_out.bvec_xyz(xyz)
    assert b.shape == (2, 3)
    assert b.unit == potential_out.bunit

    radial = np.sum(b.value * xyz, axis=1) / np.linalg.norm(xyz, axis=1)
    assert np.sign(radial[0]) != np.sign(radial[1])

    assert potential_out.bvec_xyz(xyz[0]).shape == (1, 3)


@pytest.fixture(scope='module')
def aligned_dipole():
    return solve(dipole_map(0), 60, 15.0)


def test_br_map_and_the_source_surface_map(aligned_dipole):
    out = aligned_dipole
    assert np.abs(out.br_map(1 * u.R_sun).data - dipole_map(0).data).max() < 0.03
    assert out.source_surface_br.data.shape == dipole_map(0).data.shape


def test_current_sheet_is_the_polarity_inversion_line(aligned_dipole):
    for r in (2, 8) * u.R_sun:
        sheets = aligned_dipole.current_sheet(r)
        assert len(sheets) == 1
        assert np.abs(sheets[0].lat.to_value(u.deg)).max() < 1.3


def test_default_tracer_of_a_region_output(seeds):
    potential_out = build('potential')
    default = potential_out.trace(seeds)
    explicit = potential_out.trace(RegionPerformanceTracer(), seeds)
    for a, b in zip(default, explicit):
        np.testing.assert_array_equal(a.coords.radius.value, b.coords.radius.value)
    assert potential_out._default_tracer().__class__ is RegionPerformanceTracer
