"""
Potential field with an open outer boundary vs PFSS
===================================================
"""
import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss
from sunkit_magex.pfss.tracing import PerformanceTracer

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import sunpy.map

from magex_cs.solver import solve
from magex_cs.tracing import SCSTracer

R_END = 2.5

nphi, ns = 180, 90
tilt = np.deg2rad(0)
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
S, P = np.meshgrid(s, phi, indexing='ij')
header = pfss.utils.carr_cea_wcs_header(Time('2020-1-1'), (nphi, ns))
dipole = sunpy.map.Map((np.sqrt(1 - S**2) * np.cos(P) * np.sin(tilt) + S * np.cos(tilt), header))

pfss_out = pfss.pfss(pfss.Input(dipole, nr=40, rss=R_END))
open_out = solve(dipole, nr=40, r_outer=R_END)

lat = np.linspace(-85, 85, 35) * u.deg
fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
for ax, out, tracer, title in (
    (axs[0], pfss_out, PerformanceTracer(), f'PFSS, $r_{{ss}} = {R_END}~R_\\odot$'),
    (axs[1], open_out, SCSTracer(), f'Potential field, $r_{{ss}} \\to \\infty$, output to ${R_END}~R_\\odot$')
):
    for lon in (0, 180) * u.deg:
        seeds = SkyCoord(np.full(len(lat), lon.value) * u.deg, lat, 1.01 * u.R_sun,
                         frame=out.coordinate_frame)
        for fl in out.trace(tracer, seeds):
            xyz = fl.coords.cartesian.xyz.to_value(u.R_sun)
            colour = {1: 'tab:red', -1: 'tab:blue', 0: 'k'}[int(fl.polarity)]
            ax.plot(xyz[0], xyz[2], color=colour, lw=0.7)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='0.4'))
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.add_patch(plt.Circle((0, 0), R_END, fill=False, color='0.7', ls='--'))
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlabel('$x$ [$R_\\odot$]')
axs[0].set_ylabel('$z$ [$R_\\odot$]')
plt.show()
