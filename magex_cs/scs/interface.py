import numpy as np

import astropy.units as u

from magex_cs.scs.input import DEFAULT_R_OUTER, Input
from magex_cs.scs.scs import scs

__all__ = ["scan_interface"]


def scan_interface(br, r_interface, r_source_surface, nr=60, r_outer=DEFAULT_R_OUTER, reference=(2.5, 2.5), nr_pfss=40, outer='infinity'):
    r_i = np.asarray(r_interface, dtype=float)
    r_b = np.asarray(r_source_surface, dtype=float)

    def run(ri, rb):
        out = scs(Input.from_pfss_interface(br, nr, ri, rb, r_outer, nr_pfss, outer))
        flux = (np.abs(out.br_map(r_outer * u.R_sun).data).mean() * 4 * np.pi * r_outer**2)
        jump = out.interface_current().data.mean()
        b_mag = np.linalg.norm(out.region1.bg.value[:, :, -1], axis=-1).mean()
        return flux, jump, jump / b_mag

    ref_flux = run(*reference)[0]
    result = {
        name: np.full((len(r_i), len(r_b)), np.nan) for name in (
            'open_flux', 'relative_open_flux', 'interface_current', 'relative_interface_current'
        )}
    for i, ri in enumerate(r_i):
        for j, rb in enumerate(r_b):
            if ri > rb:
                continue
            flux, jump, rel = run(ri, rb)
            result['open_flux'][i, j] = flux
            result['relative_open_flux'][i, j] = flux / ref_flux
            result['interface_current'][i, j] = jump
            result['relative_interface_current'][i, j] = rel
    result['r_interface'] = r_i
    result['r_source_surface'] = r_b
    return result
