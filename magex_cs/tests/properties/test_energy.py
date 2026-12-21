import pytest

from magex_cs.tests.measures import field_energy
from magex_cs.tests.models import ALL, build


@pytest.mark.parametrize('name', ALL)
def test_potential_field_has_the_least_energy(name):
    pot, out = build('potential'), build(name)
    ratio = field_energy(out.bg.value, out.grid) / field_energy(pot.bg.value, pot.grid)
    assert 1 - 1e-9 < ratio < 1.5
