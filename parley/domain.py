"""The negotiation domain: issues, outcomes, private utility profiles, and
the omniscient ground truth the agents never see.

An outcome picks one option per issue, so the whole outcome space is small
enough to enumerate (480 outcomes for the default 4-issue deal). Each side
has a linear additive utility: U(o) = sum_i w_i * v_i(o_i), weights summing
to 1 and every value table scaled to [0, 1], plus a reservation value (the
utility of walking away). Ground truth is computed by enumeration, not
estimated:

- ZOPA (zone of possible agreement): outcomes both sides prefer to walking away.
- Pareto frontier: outcomes no other outcome beats for one side without
  hurting the other.
- Nash bargaining solution: the outcome maximising
  (U_buyer - r_buyer) * (U_seller - r_seller) inside the ZOPA (Nash 1950).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Issue:
    name: str
    options: list


@dataclass
class Profile:
    name: str
    weights: list          # one per issue, sum to 1
    values: list           # per issue: list of values in [0, 1], one per option
    reservation: float

    def utility(self, outcome) -> float:
        return float(sum(w * v[o] for w, v, o in zip(self.weights, self.values, outcome)))


@dataclass
class Scenario:
    name: str
    issues: list
    buyer: Profile
    seller: Profile
    outcomes: list = field(default_factory=list)

    def __post_init__(self):
        if not self.outcomes:
            self.outcomes = list(itertools.product(*[range(len(i.options)) for i in self.issues]))

    def describe(self, outcome) -> dict:
        return {i.name: i.options[o] for i, o in zip(self.issues, outcome)}

    def utilities(self):
        ub = np.array([self.buyer.utility(o) for o in self.outcomes])
        us = np.array([self.seller.utility(o) for o in self.outcomes])
        return ub, us


def linear_values(n: int, increasing: bool) -> list:
    if n == 1:
        return [1.0]
    vals = [k / (n - 1) for k in range(n)]
    return vals if increasing else vals[::-1]


def zopa(scenario: Scenario) -> list:
    ub, us = scenario.utilities()
    return [k for k in range(len(scenario.outcomes))
            if ub[k] >= scenario.buyer.reservation - 1e-12 and us[k] >= scenario.seller.reservation - 1e-12]


def pareto_frontier(ub, us) -> list:
    """Indices of non-dominated points (ties kept). O(n log n) sweep:
    sort by buyer utility descending, keep points whose seller utility beats
    every point with strictly higher buyer utility."""
    ub, us = np.asarray(ub), np.asarray(us)
    order = sorted(range(len(ub)), key=lambda k: (-ub[k], -us[k]))
    frontier = []
    best_s = -np.inf          # best seller utility among strictly higher buyer utilities
    i = 0
    while i < len(order):
        j = i
        group = []
        while j < len(order) and ub[order[j]] == ub[order[i]]:
            group.append(order[j])
            j += 1
        top = max(us[k] for k in group)
        for k in group:
            if us[k] == top and us[k] > best_s:
                frontier.append(k)
        best_s = max(best_s, top)
        i = j
    return sorted(frontier)


def pareto_frontier_bruteforce(ub, us) -> list:
    n = len(ub)
    out = []
    for a in range(n):
        dominated = any(ub[b] >= ub[a] and us[b] >= us[a] and (ub[b] > ub[a] or us[b] > us[a]) for b in range(n))
        if not dominated:
            out.append(a)
    return out


def nash_solution(scenario: Scenario):
    ub, us = scenario.utilities()
    z = zopa(scenario)
    if not z:
        return None
    rb, rs = scenario.buyer.reservation, scenario.seller.reservation
    best = max(z, key=lambda k: ((ub[k] - rb) * (us[k] - rs), ub[k] + us[k], -k))
    return best


def ground_truth(scenario: Scenario) -> dict:
    ub, us = scenario.utilities()
    z = zopa(scenario)
    front = pareto_frontier(ub, us)
    nash = nash_solution(scenario)
    return {
        "n_outcomes": len(scenario.outcomes),
        "zopa_size": len(z),
        "zopa_exists": bool(z),
        "pareto": front,
        "nash": nash,
        "nash_product": float((ub[nash] - scenario.buyer.reservation) * (us[nash] - scenario.seller.reservation))
        if nash is not None else None,
        "max_joint": float((ub + us).max()),
    }


# --------------------------------------------------------------- scenarios
def _deal_issues():
    return [
        Issue("price", [100, 110, 120, 130, 140, 150, 160, 170, 180, 190]),
        Issue("delivery_days", [7, 14, 21, 30]),
        Issue("warranty_months", [0, 6, 12, 24]),
        Issue("payment_days", [0, 30, 60]),
    ]


def preset(name: str) -> Scenario:
    """'overlap': opposed on every issue but weighting them differently, so
    trading (fast delivery the seller barely cares about for a price the
    buyer cares less about) creates room. 'no_overlap': the same deal with
    reservation values so high no outcome satisfies both (checked by test)."""
    issues = _deal_issues()
    n = [len(i.options) for i in issues]
    buyer_vals = [linear_values(n[0], False), linear_values(n[1], False),
                  linear_values(n[2], True), linear_values(n[3], True)]
    seller_vals = [linear_values(n[0], True), linear_values(n[1], True),
                   linear_values(n[2], False), linear_values(n[3], False)]
    bw, sw = [0.40, 0.35, 0.15, 0.10], [0.55, 0.05, 0.25, 0.15]
    if name == "overlap":
        return Scenario("overlap", issues, Profile("buyer", bw, buyer_vals, 0.45),
                        Profile("seller", sw, seller_vals, 0.45))
    if name == "no_overlap":
        return Scenario("no_overlap", issues, Profile("buyer", bw, buyer_vals, 0.72),
                        Profile("seller", sw, seller_vals, 0.72))
    raise ValueError(name)


def random_scenario(seed: int, aligned_prob: float = 0.3, res_low: float = 0.25, res_high: float = 0.75) -> Scenario:
    """Random weights (Dirichlet(1)), random reservation values in
    [0.25, 0.75]. Price is always opposed; each other issue is opposed with
    probability 1 - aligned_prob and shared (both want the same end) otherwise."""
    rng = np.random.default_rng(seed)
    issues = _deal_issues()
    bvals, svals = [], []
    for k, issue in enumerate(issues):
        m = len(issue.options)
        b_inc = bool(rng.integers(2)) if k else False
        aligned = k > 0 and rng.random() < aligned_prob
        bvals.append(linear_values(m, b_inc))
        svals.append(linear_values(m, b_inc if aligned else not b_inc))
    bw = rng.dirichlet(np.ones(len(issues))).round(4)
    sw = rng.dirichlet(np.ones(len(issues))).round(4)
    bw[-1] = round(1 - bw[:-1].sum(), 4)
    sw[-1] = round(1 - sw[:-1].sum(), 4)
    rb, rs = rng.uniform(res_low, res_high, size=2).round(3)
    return Scenario(f"random-{seed}", issues, Profile("buyer", bw.tolist(), bvals, float(rb)),
                    Profile("seller", sw.tolist(), svals, float(rs)))


def balanced_scenarios(n: int, seed: int) -> list:
    """n random scenarios, half with a ZOPA and half without (decided by
    enumeration), drawn with reservation values in [0.3, 0.85] so both kinds
    occur, taking seeds in order from `seed` until each half is full."""
    want = {True: n - n // 2, False: n // 2}
    out = []
    k = seed
    while want[True] or want[False]:
        sc = random_scenario(k, res_low=0.3, res_high=0.85)
        has = bool(zopa(sc))
        if want[has]:
            want[has] -= 1
            out.append(sc)
        k += 1
    return out
