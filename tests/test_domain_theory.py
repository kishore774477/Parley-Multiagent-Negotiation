import numpy as np
import pytest

from parley.domain import (balanced_scenarios, ground_truth, linear_values, nash_solution, pareto_frontier,
                           pareto_frontier_bruteforce, preset, random_scenario, zopa)
from parley.theory import convergence_table, finite_horizon_share, infinite_horizon_share


def test_utilities_are_in_unit_range_and_weights_sum_to_one():
    for sc in [preset("overlap"), preset("no_overlap")] + [random_scenario(s) for s in range(10)]:
        for p in (sc.buyer, sc.seller):
            assert sum(p.weights) == pytest.approx(1.0, abs=1e-3)
        ub, us = sc.utilities()
        assert ub.min() >= -1e-9 and ub.max() <= 1 + 1e-3
        assert us.min() >= -1e-9 and us.max() <= 1 + 1e-3


def test_outcome_space_is_enumerated():
    sc = preset("overlap")
    assert len(sc.outcomes) == 10 * 4 * 4 * 3 == 480
    assert len(set(sc.outcomes)) == 480


def test_linear_values():
    assert linear_values(3, True) == [0.0, 0.5, 1.0]
    assert linear_values(3, False) == [1.0, 0.5, 0.0]
    assert linear_values(1, True) == [1.0]


def test_presets_have_and_lack_a_zopa():
    assert ground_truth(preset("overlap"))["zopa_exists"]
    g = ground_truth(preset("no_overlap"))
    assert not g["zopa_exists"] and g["nash"] is None and g["zopa_size"] == 0


@pytest.mark.parametrize("seed", range(8))
def test_fast_pareto_sweep_equals_bruteforce(seed):
    sc = random_scenario(seed)
    ub, us = sc.utilities()
    assert pareto_frontier(ub, us) == pareto_frontier_bruteforce(ub, us)


def test_nash_solution_maximises_the_nash_product_over_the_zopa():
    sc = preset("overlap")
    ub, us = sc.utilities()
    rb, rs = sc.buyer.reservation, sc.seller.reservation
    k = nash_solution(sc)
    best = max((ub[j] - rb) * (us[j] - rs) for j in zopa(sc))
    assert (ub[k] - rb) * (us[k] - rs) == pytest.approx(best)
    assert k in pareto_frontier(ub, us)          # a Nash solution is always Pareto-optimal


def test_balanced_scenarios_are_half_with_zopa():
    scs = balanced_scenarios(10, 0)
    has = [bool(zopa(s)) for s in scs]
    assert sum(has) == 5 and len(scs) == 10


def test_rubinstein_small_horizons_by_hand():
    d1, d2 = 0.8, 0.6
    assert finite_horizon_share(d1, d2, 1) == 1.0
    assert finite_horizon_share(d1, d2, 2) == pytest.approx(1 - d2)
    assert finite_horizon_share(d1, d2, 3) == pytest.approx(1 - d2 * (1 - d1))
    with pytest.raises(ValueError):
        finite_horizon_share(d1, d2, 0)


def test_rubinstein_converges_to_closed_form():
    d1, d2 = 0.9, 0.85
    limit = infinite_horizon_share(d1, d2)
    assert finite_horizon_share(d1, d2, 400) == pytest.approx(limit, abs=1e-9)
    gaps = [r["gap_to_limit"] for r in convergence_table(d1, d2, 40)]
    assert gaps[-1] < gaps[0]
    assert infinite_horizon_share(0.9, 0.9) == pytest.approx(1 / 1.9)
