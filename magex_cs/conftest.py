import pytest

from magex_cs import potential, scs
from magex_cs.utils import quadrupole_map

NPHI, NS, NR = 90, 45, 30
R_CUSP, R_OUTER, A = 2.5, 15.0, 1.0


@pytest.fixture(scope='session')
def physics_map():
    """Tilted dipole plus quadrupole (no symmetry, zero net flux) on 90 x 45 cells."""
    return quadrupole_map(30, NPHI, NS)


@pytest.fixture(scope='session')
def potential_out(physics_map):
    return potential.potential(potential.Input(physics_map, NR, R_OUTER))


@pytest.fixture(scope='session')
def scs_out(physics_map):
    """Original Schatten model: potential field below, vector fit at the cusp surface."""
    return scs.scs(scs.Input.from_schatten(physics_map, NR, R_CUSP, R_OUTER))


@pytest.fixture(scope='session')
def wsa_out(physics_map):
    """WSA-style: the same with the radial |B_r| match at the cusp surface."""
    return scs.scs(scs.Input.from_schatten(physics_map, NR, R_CUSP, R_OUTER, cusp_fit='radial'))
