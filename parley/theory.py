"""Rubinstein (1982) alternating-offers bargaining over a pie of size 1, solved
by backward induction, as a reference point for the protocol.

With a horizon of T offers and discount factors d1 (first proposer) and d2,
the proposer at the last offer takes everything; one step earlier the
proposer must offer the responder exactly the discounted value of being
proposer next round, and so on back to the start. As T grows the first
proposer's share converges to the closed form (1 - d2) / (1 - d1 * d2).
Tests check both the small-T values by hand and the limit.
"""


def finite_horizon_share(d1: float, d2: float, horizon: int) -> float:
    """Share of the pie the FIRST proposer gets in the subgame-perfect
    equilibrium of a game with `horizon` offers (agreement on the first)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    # work backwards: x = share the current proposer keeps
    x = 1.0
    for step in range(horizon - 1, 0, -1):
        # proposer at `step` is party (step-1) % 2; responder's discount factor:
        responder_d = d2 if (step - 1) % 2 == 0 else d1
        x = 1.0 - responder_d * x
    return x


def infinite_horizon_share(d1: float, d2: float) -> float:
    return (1.0 - d2) / (1.0 - d1 * d2)


def convergence_table(d1: float, d2: float, max_horizon: int = 30) -> list:
    limit = infinite_horizon_share(d1, d2)
    return [{"horizon": t, "share": round(finite_horizon_share(d1, d2, t), 6),
             "gap_to_limit": round(abs(finite_horizon_share(d1, d2, t) - limit), 6)}
            for t in range(1, max_horizon + 1)]
