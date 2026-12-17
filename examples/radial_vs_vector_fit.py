import matplotlib.pyplot as plt
import numpy as np
from sunkit_magex import pfss

from magex_cs import scs
from magex_cs.utils import quadrupole_map

R_CUSP, R_OUTER, NMAX = 2.5, 15.0, 30

photosphere = quadrupole_map(30, 180, 90)


def build(cusp_fit):
    return scs.scs(scs.Input.from_schatten(
        photosphere, nr=60, r_cusp=R_CUSP, r_outer=R_OUTER,
        cusp_fit=cusp_fit, nmax_cusp=NMAX,
    ))

pfss_out = pfss.pfss(pfss.Input(photosphere, nr=50, rss=R_CUSP))

outs = {'radial': build('radial'), 'vector': build('vector')}


below = outs['radial'].region1.bg.value[:, :, -1]
flip = np.where(below[..., 2] < 0, -1.0, 1.0)[..., None]
target = flip * below
above = {name: out.region2.bg_unsigned.value[:, :, 0] for name, out in outs.items()}

# The same potential field is below the cusp surface for both fits.
assert np.allclose(outs['vector'].region1.bg.value[:, :, -1], below)

grid = outs['radial'].region2.grid
lon = np.degrees(grid.pg)
lat = np.degrees(np.arcsin(grid.sg))
sheet = below[..., 2]

b_r_scale = np.abs(target[..., 2]).max()
b_t_scale = np.hypot(target[..., 0], target[..., 1]).max()


def mismatch(name):
    """Fractions of the largest B_r and tangential field of the target."""
    d = above[name] - target
    return d[..., 2] / b_r_scale, np.hypot(d[..., 0], d[..., 1]) / b_t_scale


fig, axs = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True, constrained_layout=True)
for j, name in enumerate(('radial', 'vector')):
    err_r, err_t = mismatch(name)
    im_r = axs[0, j].pcolormesh(lon, lat, err_r.T, cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    im_t = axs[1, j].pcolormesh(lon, lat, err_t.T, cmap='magma', vmin=0, vmax=0.6)
    axs[0, j].set_title(f"{name} fit")
    for ax in axs[:, j]:
        ax.contour(lon, lat, sheet.T, levels=[0], colors='k', linewidths=1)
    for ax in axs[:, 0]:
        ax.set_ylabel('Latitude [$\\degree$]')
        ax.set_ylim(-90, 90)
    axs[1, j].set_xlabel('Longitude [$\\degree$]')
fig.colorbar(im_r, ax=axs[0], label=r'$\Delta B_r / \max |B_{r,{\rm target}}|$')
fig.colorbar(im_t, ax=axs[1], label=r'$|\Delta B_t| / \max |B_{t,{\rm target}}|$')
fig.suptitle(f'Mismatch on the cusp surface ($r = {R_CUSP}~R_\\odot$, $N = {NMAX}$)')


i = int(np.argmin(np.abs(lon - 100)))
fig, axs = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True, constrained_layout=True)
labels = ['\\phi', '\\theta', 'r']
crossings = lat[:-1][np.diff(np.sign(sheet[i])) != 0]
for k, ax in enumerate(axs):
    scale = np.abs(target[i, :, k]).max()
    ax.plot(lat, target[i, :, k] / scale, 'k', lw=2, label='Target (reversed field below)')
    ax.plot(lat, above['radial'][i, :, k] / scale, 'C0--', label='Radial fit')
    ax.plot(lat, above['vector'][i, :, k] / scale, 'C3', label='Vector fit')
    for c in crossings:
        ax.axvline(c, color='0.6', ls=':', label='Current sheet crossing')
    ax.axhline(0, color='0.8', lw=0.5)
    ax.set_ylabel(f'$B_{labels[k]} / \\max |B_{{{labels[k]},{{\\rm target}}}}|$')
    ax.set_xlim(-90, 90)
axs[0].legend(loc='best')
axs[-1].set_xlabel('Latitude [$\\degree$]')
fig.suptitle(f'Cut along longitude {lon[i]:.0f}$\\degree$')


plt.show()
