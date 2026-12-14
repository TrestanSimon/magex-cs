import numpy as np
from sunkit_magex import pfss

from astropy.time import Time

import sunpy.map

__all__ = ["corners_to_centers", "dipole_axis", "dipole_map"]


def corners_to_centers(v):
    return 0.25 * (v[:,-1, :-1] + v[1:, :-1], + v[:-1, 1:] + v[1:, 1:])


def dipole_axis(tilt_deg):
    t = np.deg2rad(tilt_deg)
    return np.array([np.sin(t), 0, np.cos(t)])


def dipole_map(tilt_deg=0.0, nphi=180, ns=90, time='2020-01-01'):
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    sin_th = np.sqrt(1 - S**2)
    n = np.stack((
        sin_th * np.cos(P),
        sin_th * np.sin(P),
        S,
    ), axis=-1)
    header = pfss.utils.carr_cea_wcs_header(Time(time), (nphi, ns))
    return sunpy.map.Map((n @ dipole_axis(tilt_deg), header))


def quadrupole_map(tilt_deg=30, nphi=180, ns=90, weight=0.4):
    base = dipole_map(tilt_deg, nphi, ns)
    phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = -1 + (np.arange(ns) + 0.5) * 2 / ns
    S, P = np.meshgrid(s, phi, indexing='ij')
    quad = 1.5 * S**2 - 0.5 + 0.8 * np.sqrt(1 - S**2) * S * np.cos(P - 1.0)
    return sunpy.map.Map((base.data + weight * quad, base.meta))
