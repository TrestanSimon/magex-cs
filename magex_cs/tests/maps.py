"""
Synthetic maps for testing.
"""
import numpy as np
from sunkit_magex import pfss

from astropy.time import Time

import sunpy.map

__all__ = ["dipole_axis", "dipole_map", "quadrupole_map", "two_sheet_map"]


def dipole_axis(tilt_deg=0.0):
    """Unit vector of a dipole axis tilted by ``tilt_deg`` from the pole, in the x-z plane."""
    t = np.deg2rad(tilt_deg)
    return np.array([np.sin(t), 0, np.cos(t)])


def dipole_map(tilt_deg=0.0, nphi=180, ns=90, time='2020-1-1'):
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
    return sunpy.map.Map((n @ dipole_axis(tilt_deg), header))


def quadrupole_map(tilt_deg=30.0, nphi=180, ns=90, weight=0.4):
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
