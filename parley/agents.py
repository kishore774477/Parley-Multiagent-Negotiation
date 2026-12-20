"""Negotiating agents. Each one sees only its own profile and the offers it
receives, never the other side's utility.

Concession: the time-dependent tactics of Faratin, Sierra & Jennings
(1998). At normalised time t in [0, 1] the agent aims for
    target(t) = 1 - (1 - r) * t ** (1 / e)
from its best possible utility (1.0) down to its reservation value r.
e < 1 is Boulware (holds firm, concedes late), e = 1 linear, e > 1 Conceder.

Bid choice: among outcomes whose own utility is at least the target and
within `band` of it, pick the one the opponent model rates highest (that is
how logrolling happens). Without a model, pick the one closest to the
target.

Opponent model: the frequency model (as in Hindriks & Tykhonov 2008 / the
HardHeaded agent). Options the opponent offers often are taken as ones it
likes; issues whose option it rarely changes are taken as ones it weights
heavily.

Acceptance: AC_next (Baarslag et al. 2014). Accept an offer if it is worth
at least what the agent's own next bid would be worth; near the deadline,
accept anything above the reservation value.

Deadlock detection (projection): once at least `min_t` of the time has
passed, the agent fits its own utility of every offer received so far,
u(tau) = a + b * tau ** p with b >= 0, for p in {1, 2, 5} (the curve shapes
time-dependent tactics produce), and takes the MOST optimistic of the three
values at the deadline (tau = 1). If even that is below its reservation
value, and nothing received so far reaches it, the agent declares deadlock
and leaves. Its own concession does not enter the test: at best it concedes
to its reservation value, so the opponent must come up to meet it. A
Boulware opponent that is flat now and concedes late can still fool it; the
tournament measures how often, instead of assuming it never does.
(Extrapolating a straight line through the last six offers instead, with
the same min_t, ends 19.4% of the reporting runs that had a deal available
in a false deadlock, against 9.4% for this fit; see the README.)
"""
from dataclasses import dataclass, field

import numpy as np

PROJECTION_POWERS = (1.0, 2.0, 5.0)


@dataclass
class Action:
    kind: str                # "offer" | "accept" | "end"
    bid: tuple = None
    reason: str = ""


class FrequencyModel:
    def __init__(self, scenario):
        self.sizes = [len(i.options) for i in scenario.issues]
        self.counts = [np.zeros(n) for n in self.sizes]
        self.unchanged = np.ones(len(self.sizes))
        self.last = None

    def observe(self, bid):
        for k, o in enumerate(bid):
            self.counts[k][o] += 1
        if self.last is not None:
            for k, (a, b) in enumerate(zip(self.last, bid)):
                if a == b:
                    self.unchanged[k] += 1
        self.last = bid

    def weights(self):
        return self.unchanged / self.unchanged.sum()

    def utility(self, outcome) -> float:
        w = self.weights()
        u = 0.0
        for k, o in enumerate(outcome):
            c = self.counts[k]
            u += w[k] * (c[o] / c.max() if c.max() > 0 else 0.0)
        return float(u)


@dataclass
class TimeDependentAgent:
    profile: object
    scenario: object
    e: float = 1.0
    use_model: bool = True
    detect_deadlock: bool = True
    band: float = 0.05
    window: int = 6
    min_t: float = 0.85             # chosen on dev seeds, see tournament.tune
    max_rounds: int = 60           # the public deadline; the session sets it
    final_accept_t: float = 0.95
    label: str = ""
    received: list = field(default_factory=list)
    received_t: list = field(default_factory=list)

    def __post_init__(self):
        self.own = np.array([self.profile.utility(o) for o in self.scenario.outcomes])
        self.model = FrequencyModel(self.scenario) if self.use_model else None
        self.best_u = float(self.own.max())
        self.last_target = None

    def target(self, t: float) -> float:
        r = self.profile.reservation
        top = self.best_u
        return top - (top - r) * (min(max(t, 0.0), 1.0) ** (1.0 / self.e))

    def choose_bid(self, t: float):
        tgt = max(self.target(t), self.profile.reservation)
        self.last_target = tgt
        ok = np.where(self.own >= tgt - 1e-12)[0]
        if len(ok) == 0:
            ok = np.array([int(self.own.argmax())])
        lowest = self.own[ok].min()
        window = ok[self.own[ok] <= lowest + self.band]
        if self.model is not None and len(self.received):
            scores = [(self.model.utility(self.scenario.outcomes[k]), -self.own[k], -k) for k in window]
            k = window[int(max(range(len(window)), key=lambda i: scores[i]))]
        else:
            k = window[int(np.argmin(self.own[window]))] if len(window) else ok[0]
        return self.scenario.outcomes[int(k)]

    def projected_final_offer(self, t: float):
        """Most optimistic own utility of the opponent's offer at the
        deadline, over power-curve fits to every offer received so far."""
        if len(self.received) < self.window or len(self.received_t) != len(self.received):
            return None
        y = np.array([self.profile.utility(b) for b in self.received])
        tau = np.array(self.received_t)
        best = -np.inf
        for p in PROJECTION_POWERS:
            x = tau ** p
            xc = x - x.mean()
            denom = float(xc @ xc)
            b = max(0.0, float(xc @ (y - y.mean())) / denom) if denom > 0 else 0.0
            a = float(y.mean() - b * x.mean())
            best = max(best, a + b)            # value at tau = 1
        return float(best)

    def deadlocked(self, t: float) -> bool:
        if not self.detect_deadlock or t < self.min_t:
            return False
        proj = self.projected_final_offer(t)
        if proj is None:
            return False
        r = self.profile.reservation
        best = max(self.profile.utility(b) for b in self.received)
        return proj < r and best < r

    def respond(self, offer, t: float) -> Action:
        if offer is not None:
            self.received.append(offer)
            self.received_t.append(t)
            if self.model is not None:
                self.model.observe(offer)
            u = self.profile.utility(offer)
            nxt = self.choose_bid(t)
            if u >= self.profile.utility(nxt) - 1e-12 and u >= self.profile.reservation:
                return Action("accept")
            if t >= self.final_accept_t and u >= self.profile.reservation:
                return Action("accept")
            if self.deadlocked(t):
                return Action("end", reason=(
                    f"deadlock: opponent's trend projects a final offer worth "
                    f"{self.projected_final_offer(t):.3f} to me, below my reservation value "
                    f"{self.profile.reservation:.3f}"))
            return Action("offer", nxt)
        return Action("offer", self.choose_bid(t))


@dataclass
class StubbornAgent:
    """Repeats its single best outcome forever and never detects anything.
    Used to show the protocol's own stalemate guard, independent of agents."""
    profile: object
    scenario: object
    label: str = "stubborn"

    def respond(self, offer, t: float) -> Action:
        best = max(self.scenario.outcomes, key=self.profile.utility)
        if offer is not None and self.profile.utility(offer) >= self.profile.utility(best) - 1e-12:
            return Action("accept")
        return Action("offer", best)


STRATEGIES = {"boulware": 0.2, "linear": 1.0, "conceder": 3.0}


def make_agent(kind: str, profile, scenario, use_model: bool = True, detect_deadlock: bool = True,
               min_t: float = None):
    if kind == "stubborn":
        return StubbornAgent(profile, scenario)
    agent = TimeDependentAgent(profile, scenario, e=STRATEGIES[kind], use_model=use_model,
                               detect_deadlock=detect_deadlock, label=kind)
    if min_t is not None:
        agent.min_t = min_t
    return agent
