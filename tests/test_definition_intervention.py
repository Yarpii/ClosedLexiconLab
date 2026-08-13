from experiments.exp15_definition_intervention.run import deranged_assignment


def test_derangement_is_deterministic_complete_and_has_no_fixed_points():
    indices=tuple(range(20)); first=deranged_assignment(indices,7)
    assert first == deranged_assignment(indices,7)
    assert set(first)==set(indices)
    assert set(first.values())==set(indices)
    assert all(target!=donor for target,donor in first.items())
