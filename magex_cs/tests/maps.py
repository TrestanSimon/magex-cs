import functools

import numpy as np
import pytest
from scipy.special import sph_harm_y
from sunkit_magex import pfss

import astropy.units as u
from astropy.time import Time

import sunpy.map

__all__ = ["CASES", "combos", "dipole_axis", "dipole_map", "get_map", "quadrupole_map", "two_sheet_map"]


def dipole_axis(tilt_deg=0.0, center_longitude_deg=0.0):
    """Unit vector of a dipole axis tilted by ``tilt_deg`` from the pole, in the x-z plane."""
    t = np.deg2rad(tilt_deg)
    phi = np.deg2rad(360.0 - center_longitude_deg)
    return np.array([np.sin(t) * np.cos(phi), np.sin(t) * np.sin(phi), np.cos(t)])


def dipole_map(tilt_deg=0.0, nphi=180, ns=90, time='2020-1-1', center_longitude_deg=0.0):
    r"""
    A tilted dipole map.

    Returns
    -------
    sunpy.map.GenericMap
        A full-Sun CEA map (the input `sunkit_magex.pfss.Input` takes).
    """
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    sin_th = np.sqrt(1 - S**2)
    n = np.stack((sin_th * np.cos(P), sin_th * np.sin(P), S), axis=-1)
    header = pfss.utils.carr_cea_wcs_header(Time(time), (nphi, ns))
    return sunpy.map.Map((n @ dipole_axis(tilt_deg, center_longitude_deg), header))


def harmonic_map(degree, order, nphi=180, ns=90, time='2020-1-1'):
    r"""
    The radial field :math:`B_r = \mathrm{Re}\,Y_\ell^m(\theta, \phi)` of one spherical harmonic.

    The exact field it gives is `magex_cs.tests.analytic.decaying_harmonic_field`).

    Returns
    -------
    sunpy.map.GenericMap
        A full-Sun CEA map (the input `sunkit_magex.pfss.Input` takes).
    """
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    theta = np.arccos(-1 + (np.arange(ns) + 0.5) * 2 / ns)
    T, P = np.meshgrid(theta, phi, indexing='ij')
    header = pfss.utils.carr_cea_wcs_header(Time(time), (nphi, ns))
    return sunpy.map.Map((np.real(sph_harm_y(degree, order, T, P)), header))


def quadrupole_map(tilt_deg=30.0, nphi=96, ns=48, weight=0.4):
    """
    A tilted dipole plus a weaker, tilted quadrupole.
    """
    base = dipole_map(tilt_deg, nphi, ns)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    quad = 1.5 * S**2 - 0.5 + 0.8 * np.sqrt(1 - S**2) * S * np.cos(P - 1.0)
    return sunpy.map.Map((base.data + weight * quad, base.meta))


def two_sheet_map(nphi=96, ns=48, tilt_deg=15.0, quad_tilt_deg=50.0, quad_azimuth_deg=40.0, quad_weight=4.0, time='2020-1-1'):
    """
    A map with two polarity inversion lines at the cusp surface.

    Parameters
    ----------
    nphi, ns : int
    tilt_deg : float
        Tilt of the dipole from the rotation axis, in the x-z plane.
    quad_tilt_deg, quad_azimuth_deg : float
        Polar angle and azimuth of the quadrupole axis.
    quad_weight : float
        Ratio of the photospheric quadrupole to the dipole amplitude.

    Returns
    -------
    sunpy.map.GenericMap
    """
    base = dipole_map(tilt_deg, nphi, ns, time)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    sin_th = np.sqrt(1 - S**2)
    n = np.stack((sin_th * np.cos(P), sin_th * np.sin(P), S), axis=-1)
    t, a = np.deg2rad(quad_tilt_deg), np.deg2rad(quad_azimuth_deg)
    axis = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
    cos_psi = n @ axis
    data = base.data + quad_weight * (1.5 * cos_psi**2 - 0.5)
    return sunpy.map.Map((data - data.mean(), base.meta))


def _gong_map():
    from sunkit_magex.pfss.sample_data import get_gong_map
    try:
        m = sunpy.map.Map(get_gong_map())
    except Exception as exc:    # no network, or the sample data are unavailable
        pytest.skip(f'GONG sample map unavailable: {exc}')
    m = m.resample([180, 90] * u.pix)
    return sunpy.map.Map((np.nan_to_num(m.data), m.meta))


_MAKERS = {
    'smooth': quadrupole_map,
    'two_sheets': two_sheet_map,
    'gong': _gong_map
}
CASES = tuple(_MAKERS)


@functools.cache
def get_map(case):
    return _MAKERS[case]()


def combos(names, cases=CASES):
    """
    Parameters for ``pytest.mark.parametrize('name, case', combos(names))``.
    """
    return [pytest.param(
        n, c, id=f'{n}-{c}',
        marks=[pytest.mark.remote_data] if c == 'gong' else []
    ) for n in names for c in cases]
