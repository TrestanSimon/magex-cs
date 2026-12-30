import warnings

import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord

from magex_cs.tests.models import ALL, R_OUTER, WITH_SHEET, build
from magex_cs.tracing import RegionPerformanceTracer, grid_frame_xyz

LON = np.array([0, 20, 100, 200, 300, 40, 250]) * u.deg
LAT = np.array([80, 25, 45, 65, -30, -55, -70]) * u.deg


def _seeds(out, lat=None):
    lat = LAT if lat is None else lat
    return SkyCoord(np.resize(LON.value, len(lat)) * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)


@pytest.mark.parametrize('name', ALL)
def test_lines_end_at_the_photosphere_or_the_outer_boundary(name):
    warnings.simplefilter('error')
    warnings.filterwarnings('ignore', '.* follows them along the cusp surface')
    out = build(name)
    lat = np.linspace(-85, 85, 35) * u.deg
    done = []
    for fl in out.trace(_seeds(out, lat)):
        r = fl.coords.radius.to_value(u.R_sun)
        done.append(r[-1] < 1.1 or r.max() > 0.9 * R_OUTER)
    assert all(done)


@pytest.mark.parametrize('tracer', ['default', 'performance'])
@pytest.mark.parametrize('name', ALL)
def test_field_lines_follow_the_field(name, tracer):
    # That is, a field line is everywhere tangent to B.
    out = build(name)
    cosines = []
    lines = (out.trace(_seeds(out)) if tracer == 'default' else out.trace(RegionPerformanceTracer(), _seeds(out)))
    for fl in lines:
        xyz = grid_frame_xyz(fl.coords, out)
        mid = 0.5 * (xyz[1:] + xyz[:-1])
        seg = np.diff(xyz, axis=0)
        b = out.bvec_xyz(mid).value
        ok = np.linalg.norm(seg, axis=1) > 0
        cosines.append(
            np.abs(np.sum(seg * b, axis=1)[ok] /
            (np.linalg.norm(seg, axis=1)[ok] * np.linalg.norm(b, axis=1)[ok]))
        )
    cosines = np.concatenate(cosines)
    assert np.median(cosines) > 0.999
    assert np.mean(cosines > 0.98) > 0.95


@pytest.mark.parametrize('name', WITH_SHEET)
def test_polarity_is_constant_along_a_line(name):
    out = build(name)
    n_open = 0
    for fl in out.trace(_seeds(out)):
        xyz = grid_frame_xyz(fl.coords, out)
        r = np.linalg.norm(xyz, axis=1)
        above = xyz[r > 1.02 * out.r_cusp]
        if len(above) == 0:
            continue
        n_open += 1
        b = out.bvec_xyz(above).value
        radial = np.sum(b * above, axis=1) / np.linalg.norm(above, axis=1)
        assert np.all(np.sign(radial) == np.sign(radial[0]))
    assert n_open >= 2
