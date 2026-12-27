"""
SCS from a GONG magnetogram
===========================
"""
import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss
from sunkit_magex.pfss.sample_data import get_gong_map

import astropy.units as u
from astropy.coordinates import SkyCoord

import sunpy.map

from magex_cs import scs
from magex_cs.tracing import SCSTracer

gong_map = sunpy.map.Map(get_gong_map())
gong_map = gong_map.resample([360, 180] * u.pix)
pfss_out = pfss.pfss(pfss.Input(gong_map, nr=50, rss=2.5))

wsa_out = scs.scs(scs.Input.from_pfss(pfss_out, nr=60, r_outer=21.5))

m = wsa_out.source_surface_br
fig = plt.figure(figsize=(10, 5))
ax = fig.add_subplot(projection=m)
m.plot(axes=ax, title="SCS $B_r$ at 21.5 $R_\\odot$")
for c in pfss_out.source_surface_pils:
    ax.plot_coord(c, color='k', lw=1)
for c in wsa_out.current_sheet(21.5 * u.R_sun):
    ax.plot_coord(c, color='tab:green', lw=1.5)
plt.colorbar(ax.images[0], ax=ax, fraction=0.02)

lon, lat = np.meshgrid(np.linspace(0, 360, 24, endpoint=False), np.linspace(-80, 80, 12))
seeds = SkyCoord(lon.ravel() * u.deg, lat.ravel() * u.deg, 2.55 * u.R_sun, frame=wsa_out.coordinate_frame)
flines = wsa_out.trace(SCSTracer(), seeds)

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
for fl in flines:
    xyz = fl.coords.cartesian.xyz.to_value(u.R_sun)
    ax.plot(*xyz, color={1: 'tab:red', -1: 'tab:blue'}.get(fl.polarity, 'k'), lw=0.5)
ax.set_box_aspect([1, 1, 1])
ax.set_title("SCS field lines (red: outward, blue: inward)")
plt.show()
