# Parley — Multi-agent Negotiation Protocol

**Day 41 of 48** — Week 7 of Phase 2 (Agentic & Security Frontier). Bazaar (Day 6) was a task
*marketplace*: agents were matched to work, and nobody bargained. Parley asks the harder
multi-agent question: can two agents with opposing goals reach agreement through structured
back-and-forth, and can they tell when they never will? A buyer agent and a seller agent negotiate
a four-issue deal (price, delivery, warranty, payment terms). Each sees only its own preferences.
A protocol state machine checks every message. Every run is scored against the ground truth, which
is computed by enumerating all 480 possible deals. Plain Python and numpy, no LLM; see "The AI
question".

Open: http://127.0.0.1:8500 · API docs: http://127.0.0.1:8500/docs

## What makes it different

| | A typical "two agents negotiate" demo | Parley |
|---|---|---|
| Who decides a deal was good | The two agents, or a prompt asking an LLM | Ground truth by enumeration: the zone of possible agreement (ZOPA), the Pareto frontier and the Nash bargaining solution, computed over all 480 deals |
| Ending | "Stop after N turns" | Four ways to end, each checked by tests: agreement, deadlock declared by an agent, stalemate called by the protocol, or the hard deadline |
| Deadlock detection | Claimed | Measured on 40 deals, half of which have no possible deal, *with its cost*: it also cuts off some runs that would have succeeded |
| Rules | Trusted | Enforced: out-of-turn messages, accepting with nothing on the table, malformed bids and talking after the end all raise errors |
| Settings | Tuned on the demo | Detector settings chosen on separate dev deals (seeds from 10,000); numbers reported on seed-0 deals |

## What you build (per the plan card)

- `parley/protocol.py` — the alternating-offers protocol (Rubinstein 1982, in the multi-issue form
  the ANAC agent competitions use) as a state machine with a full transcript. It guarantees an end: a
  stalemate guard (no new bid from either side for 80 turns) plus a hard deadline.
- `parley/agents.py` — time-dependent concession agents (Faratin, Sierra & Jennings 1998: Boulware,
  linear, Conceder). Each has:
  - a frequency-based opponent model (as in Hindriks & Tykhonov 2008), used to pick, among offers
    worth the same to itself, the one the opponent probably likes best;
  - AC_next acceptance (Baarslag et al. 2014);
  - a deadlock detector that fits the opponent's offers so far to three curve shapes and leaves only
    if even the most optimistic projection stays below its own walk-away value.

  There is also a "stubborn" agent that never moves, to exercise the protocol's guard.
- `parley/domain.py` — the deal, additive utilities in [0, 1], walk-away (reservation) values, and the
  enumerated ground truth: ZOPA, Pareto frontier (an O(n log n) sweep, tested against brute force)
  and the Nash solution. Two presets ("overlap", "no overlap") and seeded random deals.
- `parley/tournament.py` + `precompute.py` — every strategy pairing, with and without opponent
  modelling, over 40 deals (20 with a ZOPA, 20 without), run with the detector on and off. The results
  ship in `parley/data/tournament.json`; a test re-runs both and checks they are identical.
- `parley/theory.py` — Rubinstein's bargaining solution by backward induction, with its closed-form
  limit, as the textbook reference point.
- `parley/server.py` + `web/` — four tabs:
  - **Negotiate:** every possible deal plotted by its value to each side, with the ZOPA, the Pareto
    frontier, the Nash point and both agents' offer paths, plus the round-by-round transcript.
  - **Tournament**
  - **Detector tuning:** the dev-deal table the defaults came from.
  - **Theory**

## The AI question

Phase 2 projects use the local `qwen3.5:2b` model, then cloud Qwen, then a fixed fallback, but only
where a language model genuinely helps. Here it doesn't:
- The project is about the protocol and the agents' strategies, and both must be measured exactly.
  An LLM negotiator would make each run non-reproducible.
- It would add nothing a utility function doesn't already say.
- It would make "did they detect deadlock correctly?" depend on prompt wording.

A natural extension would be an LLM that only *phrases* each offer as a message, outside the scoring
loop. It is not built.

## Quickstart

```powershell
start.bat
```
or
```powershell
cd "Parley-Multiagent-Negotiation"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```
To regenerate the shipped tournament: `python -m parley.precompute` (about 50 s). To regenerate the
dev-deal tuning table: `python -m parley.tournament` (about 2 minutes).

## Run the tests

```powershell
python -m pytest -q
```
33 tests (about 30 s, mostly one test that re-runs the whole tournament). They cover:
- **Domain:** utilities stay in range, the outcome space is complete, and the fast Pareto sweep
  equals brute force on 8 random deals. The Nash solution maximises the Nash product over the ZOPA
  and lies on the frontier. The presets do and don't have a ZOPA.
- **Theory:** Rubinstein shares match hand-worked values for 1–3 offers and converge to the closed form.
- **Protocol:** each illegal move raises its own error. The deadline and the stalemate guard both stop
  two stubborn agents.
- **Agents:**
  - Every strategy pair agrees on the overlap preset and detects deadlock on the no-overlap one
    before the deadline.
  - No agent ever accepts a deal below its walk-away value.
  - Boulware holds firm longer than Conceder.
  - The opponent model learns the direction of the opponent's preferences.
- **Results:** the shipped tournament equals a fresh run.
- **API:** every endpoint, including input validation.

## What this project found, including the parts that were less clean than hoped

All numbers are from `parley/data/tournament.json`: 40 deals (20 with a ZOPA), 60 rounds, 3 × 3
strategy pairings. Each row below covers 180 runs with a possible deal and 180 runs without one.

**The headline demo works.**
- **Overlap preset:** every one of the 9 strategy pairs reaches a deal, inside the ZOPA and close
  to the Pareto frontier. Conceder vs Conceder takes 27 rounds, linear vs linear 46, Boulware vs
  Boulware 57.
- **No-overlap preset:** all three like-for-like pairs declare deadlock at round 52–54 of 60 rather
  than running out the clock.
- **Rationality:** across the whole tournament, no agent ever accepted a deal worse than walking
  away, and no deal was ever reached on a no-ZOPA deal.

| | Deal reached (ZOPA exists) | False deadlock | No-ZOPA runs ended early | Round ended | Pareto-optimal deals | Nash product / best |
|---|---|---|---|---|---|---|
| Detector on, opponent model | **90.0%** | 9.4% | 93.3% | 53.1 | 92.0% | 0.78 |
| Detector on, no model | 81.1% | 17.8% | 100% | 52.4 | 86.3% | 0.76 |
| Detector off, opponent model | **96.1%** | 0% | 0% | (60) | 91.3% | 0.76 |
| Detector off, no model | 95.0% | 0% | 0% | (60) | 82.5% | 0.71 |

**Deadlock detection is a real trade-off, and on these settings a modest one.**
- **What it buys:** with the detector on, 93% of the runs with no possible deal end early instead
  of using the whole clock.
- **When:** only around round 53 of 60, so it saves about 7 rounds, or 12% of the time.
- **What it costs:** 6 points of deals that did exist (96.1% → 90.0%). Those runs were cut off as
  "deadlocked" when the other side would still have come round.
- **What the dev deals show:** they make the tension explicit. Allowing detection earlier
  (min_t = 0.5) ends no-deal runs around round 37, but false deadlocks rise to 33% and deals fall to
  67%. The default, min_t = 0.85, was picked on those dev deals as the setting that loses the fewest
  real deals.
- **Who it fails against:** most of the cost is in pairings with a Boulware agent. A Boulware agent
  looks flat until late, which is exactly what fools a projection: Boulware vs Boulware had 20% false
  deadlocks.

**The projection method matters.** Replacing the detector's fit (three curve shapes over every offer
received, keeping the most optimistic) with a straight line through the last six offers, everything
else the same, doubles the false-deadlock rate:

| Detector fit | False deadlock (reporting deals) | False deadlock (dev deals) |
|---|---|---|
| Straight line, last 6 offers | 19.4% | 14.4% |
| Best of 3 curve shapes, all offers (shipped) | 9.4% | 6.1% |

An earlier comment in the code claimed 46% for the straight line. Re-measured at the current
settings it is 19.4%, and the comment now says so.

**Opponent modelling helps, mostly by preventing walk-outs.**
- **With the detector on:** the model raises deals reached from 81% to 90% and halves false
  deadlocks (17.8% → 9.4%). Offers chosen to suit the opponent read as concessions, so the
  opponent's projection looks less hopeless.
- **With the detector off:** the gain shrinks to about one point (95.0% → 96.1%). What remains is
  better deal *quality*: Pareto-optimal deals rise from 82.5% to 91.3%.
- **How good the model is:** it is crude. Its estimate correlates with the opponent's true utility
  at r = 0.58 on average, and 0.41/0.38 in the overlap preset demo.

**Strategy matters for who wins, not just whether there is a deal.** The Nash ratio is lowest when a
Conceder meets a Boulware agent: 0.53 for a Conceder buyer, 0.59 for a Conceder seller. The Conceder
gives ground early and the Boulware agent pockets it.

**Theory, for reference.** With both discount factors at 0.9, Rubinstein's first proposer keeps
1/1.9 = 0.526 of the pie in the limit. With a finite number of offers the share swings between
proposer-favouring and responder-favouring answers, and after 40 offers it is still 0.008 away. That
is a reminder that a known deadline changes the game, which is why every agent here knows it.

## Limitations

- Linear additive utilities over a small discrete deal (480 outcomes), so the ground truth can be
  enumerated. Real negotiations have non-linear preferences, continuous issues and far bigger
  spaces, where the Pareto frontier can only be estimated.
- Only one family of agents (time-dependent concession) plus a stubborn one. There are no learning
  agents (Bayesian or reinforcement-learning), and none that bluff or misreport their walk-away value.
- The deadlock detector projects the opponent's *past* behaviour. An agent that deliberately stays
  flat and then concedes at the last moment will cause false deadlocks, which Boulware already
  partly does.
- 40 deals per run and a single reporting seed. The differences in the tables are a few runs out of
  180, so the smaller gaps (for example 95.0% vs 96.1%) are within noise.
- Two parties only. Multilateral negotiation, coalitions and mediators are out of scope.
- A deadline that both sides know and share. Rubinstein's model shows a known deadline already
  changes the outcome; a private deadline would change it again.
