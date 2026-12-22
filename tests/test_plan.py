import pytest

from tailor.plan import DoesntFit, Line, Side, choose, step_time


def side(fixed, per_layer, limit, step_fixed=0.0, step_per=0.1, slack=0.0):
    return Side(Line(fixed, per_layer), Line(step_fixed, step_per), limit, slack)


def test_gives_more_layers_to_the_faster_machine():
    fast_far = choose([side(1, 1, 100, step_per=0.4), side(2, 1, 100, step_per=0.1)], 40)
    assert fast_far.layers == [0, 40]
    fast_near = choose([side(1, 1, 100, step_per=0.1), side(2, 1, 100, step_per=0.4)], 40)
    assert fast_near.layers == [40, 0]


def test_splits_when_neither_holds_the_whole_model():
    p = choose([side(2, 1, 20, step_per=0.4), side(3, 1, 30, step_per=0.1)], 40)
    # The far one is faster, so it gets all it can hold (27); this one the rest.
    assert p.layers == [13, 27] and p.need_bytes[1] <= 30 and p.need_bytes[0] <= 20


def test_counts_the_uncertain_part_against_the_limit():
    p = choose([side(2, 1, 20, slack=4, step_per=0.4), side(3, 1, 30, step_per=0.1)], 40)
    assert p.layers == [13, 27] and p.need_bytes[0] == 2 + 13 + 4
    with pytest.raises(DoesntFit):
        choose([side(2, 1, 20, slack=6), side(3, 1, 30)], 40)


def test_says_how_far_off_it_is():
    with pytest.raises(DoesntFit, match="about 35 of 60 layers"):
        choose([side(2, 1, 20), side(3, 1, 20)], 60)


def test_three_machines_hold_what_two_cannot():
    with pytest.raises(DoesntFit):
        choose([side(1, 1, 15), side(1, 1, 15)], 40)
    p = choose([side(1, 1, 15), side(0, 1, 15), side(1, 1, 15)], 40)
    assert sum(p.layers) == 40 and all(b <= 15 for b in p.need_bytes)


def test_pipelining_balances_the_machines():
    # Equal machines, plenty of memory: one micro-batch doesn't care how it's split,
    # several want the work even, so no machine holds the others up.
    eq = [side(0, 1, 100) for _ in range(3)]
    assert step_time(eq, [30, 0, 0]) == pytest.approx(step_time(eq, [10, 10, 10]))
    assert choose(eq, 30, m=4).layers == [10, 10, 10]


def test_leaves_out_a_machine_whose_hop_costs_more_than_it_gives():
    sides = [side(0, 1, 100), side(0, 1, 100), side(0, 1, 100)]
    p = choose(sides, 30, m=4, hop_s=[0, 5.0, 0.1])
    assert p.layers[1] == 0 and not p.used(1) and p.used(2)
    assert choose(sides, 30, m=4, hop_s=[0, 0.1, 0.1]).layers[1] > 0


def test_a_middle_machine_costs_two_uploads():
    sides = [side(0, 1, 100, step_per=0.0) for _ in range(3)]
    # Activations to both, and gradients back to the middle one: 1 + 2 + 1.
    assert step_time(sides, [10, 10, 10], hop_s=[0, 1.0, 2.0]) == pytest.approx(4.0)
    assert step_time(sides, [15, 0, 15], hop_s=[0, 1.0, 2.0]) == pytest.approx(2.0)
