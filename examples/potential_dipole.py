import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss
from sunkit_magex.pfss.tracing import PerformanceTracer

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

import sunpy.map

from magex_cs import potential
from magex_cs.tracing import ShellPerformanceTracer

R_END = 2.5

nphi, ns = 180, 90
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
br = np.repeat(s[:, None], nphi, axis=1)
header = pfss.utils.carr_cea_wcs_header(Time('2020-01-01'), (nphi, ns))
dipole = sunpy.map.Map((br, header))

pfss_out = pfss.pfss(pfss.Input(dipole, nr=40, rss=R_END))
open_out = potential.potential(potential.Input(dipole, nr=40, r_max=R_END))

lat = np.linspace(-85, 85, 35) * u.deg

fig, axs = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
for ax, out, tracer, title in (
        (axs[0], pfss_out, PerformanceTracer(), f"PFSS, $r_{{ss}}$ = {R_END} $R_\\odot$"),
        (axs[1], open_out, ShellPerformanceTracer(), f"PF open boundary, output to {R_END} $R_\\odot$")
    ):
    for lon in (0, 180):
        seeds = SkyCoord(np.full(len(lat), lon) * u.deg, lat, 1.01 * u.R_sun, frame=out.coordinate_frame)
        for fl in out.trace(tracer, seeds):
            xyz = fl.coords.cartesian.xyz.to_value(u.R_sun)
            color = {1: 'tab:red', -1: 'tab:blue', 0: 'k'}[int(fl.polarity)]
            ax.plot(xyz[0], xyz[2], color=color, lw=0.7)

    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color='0.7', ls='--'))
    ax.add_patch(plt.Circle((0, 0), R_END, fill=False, color='0.4', ls='--'))
    ax.set_aspect('equal')
    ax.set(
        xlim=(-3, 3),
        ylim=(-3, 3),
        title=title,
        xlabel="x [$R_\\odot$]",
    )
axs[0].set_ylabel("z [$R_\\odot$]")

plt.show()
