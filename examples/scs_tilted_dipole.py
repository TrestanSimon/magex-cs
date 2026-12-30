"""
SCS for a tilted dipole
=======================
"""
import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss

import astropy.units as u
from astropy.time import Time

import sunpy.map

from magex_cs import scs

nphi, ns, tilt = 180, 90, np.deg2rad(30)
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
s = -1 + (np.arange(ns) + 0.5) * 2 / ns
S, P = np.meshgrid(s, phi, indexing='ij')
br = np.sqrt(1 - S**2) * np.cos(P) * np.sin(tilt) + S * np.cos(tilt)
header = pfss.utils.carr_cea_wcs_header(Time('2020-01-01'), (nphi, ns))
cusp_map = sunpy.map.Map((br, header))

out = scs.scs(scs.Input.from_schatten(cusp_map, nr=40, r_cusp=2.5, r_outer=21.5))

fig = plt.figure(figsize=(10, 7))
for i, r in enumerate([2.5, 21.5] * u.R_sun):
    m = out.br_map(r)
    ax = fig.add_subplot(2, 1, i + 1, projection=m)
    m.plot(axes=ax, title=f"SCS $B_r$ at {r:.1f}")
    for sheet in out.current_sheet(r):
        ax.plot_coord(sheet, color='k')
    plt.colorbar(ax.images[0], ax=ax, fraction=0.02)
plt.tight_layout()

fig, ax = plt.subplots()
lat = np.rad2deg(np.arcsin(out.grid.sg))
for r_target in [2.4, 4.3, 7.3, 21.5]:
    k = np.argmin(np.abs(np.exp(out.grid.rg) - r_target))
    r = np.exp(out.grid.rg[k])
    ax.plot(lat, np.abs(out.bg[0, :, k, 2].value) * r**2 / 2.5**2, label=f"$r = {r:.1f}~R_\\odot$")
ax.set(
    xlabel="Latitude [$\\degree$] at $0\\degree$ longitude",
    ylabel=r"$|B_r| (r/r_c)^2$",
)
ax.legend()
plt.show()
