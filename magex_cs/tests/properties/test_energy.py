from magex_cs.diagnostics import field_energy


def test_potential_field_has_the_least_energy(physics_model, get_model):
    pot = get_model('potential').out
    out = physics_model.out
    ratio = field_energy(out.bg.value, out.grid) / field_energy(pot.bg.value, pot.grid)
    assert 1 - 1e-9 < ratio < 1.5
