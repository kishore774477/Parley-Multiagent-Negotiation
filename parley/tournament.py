"""Runs every strategy pairing, with and without opponent modelling, over a
set of seeded random scenarios, and scores each run against the omniscient
ground truth from `domain.py`.

Measured, per configuration:
- scenarios with a ZOPA: agreement rate; how many runs wrongly ended in
  deadlock or stalemate (a deal existed); rounds used; whether the deal is
  Pareto-optimal; its distance to the Pareto frontier in utility space; its
  Nash product as a fraction of the best achievable;
- scenarios without a ZOPA: whether the run ended early (deadlock or
  stalemate) rather than running out the clock, and when;
- the opponent model: correlation between its final estimate and the
  opponent's true utility over every outcome.
"""
import numpy as np

from .agents import STRATEGIES, TimeDependentAgent, make_agent
from .domain import balanced_scenarios, ground_truth
from .protocol import negotiate


def pareto_distance(scenario, ub_val, us_val, front_idx, ub, us) -> float:
    return float(min(np.hypot(ub[k] - ub_val, us[k] - us_val) for k in front_idx))


def model_correlation(agent, opponent_profile, scenario):
    if not isinstance(agent, TimeDependentAgent) or agent.model is None or not agent.received:
        return None
    est = np.array([agent.model.utility(o) for o in scenario.outcomes])
    true = np.array([opponent_profile.utility(o) for o in scenario.outcomes])
    if est.std() == 0:
        return None
    return float(np.corrcoef(est, true)[0, 1])


def run_one(scenario, buyer_kind, seller_kind, use_model, max_rounds=60, stall_turns=80, truth=None, min_t=None):
    truth = truth or ground_truth(scenario)
    b = make_agent(buyer_kind, scenario.buyer, scenario, use_model, min_t=min_t)
    s = make_agent(seller_kind, scenario.seller, scenario, use_model, min_t=min_t)
    out = negotiate(scenario, b, s, max_rounds=max_rounds, stall_turns=stall_turns)
    res = out["result"]
    ub, us = scenario.utilities()
    rec = {"outcome": res["outcome"], "rounds": res["rounds"], "zopa": truth["zopa_exists"]}
    if res["outcome"] == "agreement":
        k = scenario.outcomes.index(tuple(res["bid"]))
        rec["pareto_optimal"] = k in set(truth["pareto"])
        rec["pareto_distance"] = pareto_distance(scenario, ub[k], us[k], truth["pareto"], ub, us)
        rec["individually_rational"] = bool(ub[k] >= scenario.buyer.reservation - 1e-12
                                            and us[k] >= scenario.seller.reservation - 1e-12)
        if truth["nash_product"]:
            rec["nash_ratio"] = float((ub[k] - scenario.buyer.reservation) * (us[k] - scenario.seller.reservation)
                                      / truth["nash_product"])
    cb = model_correlation(b, scenario.seller, scenario)
    cs = model_correlation(s, scenario.buyer, scenario)
    rec["model_corr"] = [c for c in (cb, cs) if c is not None]
    return rec


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def summarize(records: list) -> dict:
    z = [r for r in records if r["zopa"]]
    nz = [r for r in records if not r["zopa"]]
    agreed = [r for r in z if r["outcome"] == "agreement"]
    early = [r for r in nz if r["outcome"] in ("deadlock", "stalemate")]
    return {
        "runs": len(records),
        "zopa_runs": len(z),
        "agreement_rate": round(len(agreed) / len(z), 3) if z else None,
        "false_deadlock_rate": round(sum(r["outcome"] == "deadlock" for r in z) / len(z), 3) if z else None,
        "false_stalemate_rate": round(sum(r["outcome"] == "stalemate" for r in z) / len(z), 3) if z else None,
        "deadline_with_zopa_rate": round(sum(r["outcome"] == "deadline" for r in z) / len(z), 3) if z else None,
        "mean_rounds_to_agreement": _mean([r["rounds"] for r in agreed]),
        "pareto_optimal_rate": round(sum(r["pareto_optimal"] for r in agreed) / len(agreed), 3) if agreed else None,
        "mean_pareto_distance": _mean([r["pareto_distance"] for r in agreed]),
        "mean_nash_ratio": _mean([r.get("nash_ratio") for r in agreed]),
        "all_agreements_rational": all(r["individually_rational"] for r in agreed),
        "no_zopa_runs": len(nz),
        "no_zopa_agreements": sum(r["outcome"] == "agreement" for r in nz),
        "no_zopa_detected_early_rate": round(len(early) / len(nz), 3) if nz else None,
        "no_zopa_mean_rounds_to_detection": _mean([r["rounds"] for r in early]),
        "mean_model_correlation": _mean([c for r in records for c in r["model_corr"]]),
    }


def tournament(n_scenarios: int = 40, seed: int = 0, max_rounds: int = 60, stall_turns: int = 80,
               min_t: float = None) -> dict:
    """Default seed 0 is the reporting set. Detector settings were chosen on
    seeds from DEV_SEED instead (see `tune`), so they are not fitted to it."""
    scenarios = balanced_scenarios(n_scenarios, seed)
    truths = [ground_truth(s) for s in scenarios]
    kinds = list(STRATEGIES)
    configs = []
    by_model = {True: [], False: []}
    for use_model in (True, False):
        for bk in kinds:
            for sk in kinds:
                recs = [run_one(s, bk, sk, use_model, max_rounds, stall_turns, t, min_t) for s, t in zip(scenarios, truths)]
                by_model[use_model].extend(recs)
                configs.append({"buyer": bk, "seller": sk, "model": use_model, **summarize(recs)})
    return {
        "n_scenarios": n_scenarios,
        "scenarios_with_zopa": sum(t["zopa_exists"] for t in truths),
        "max_rounds": max_rounds,
        "stall_turns": stall_turns,
        "min_t": min_t,
        "configs": configs,
        "overall": {"with_model": summarize(by_model[True]), "without_model": summarize(by_model[False])},
    }


DEV_SEED = 10_000


def tune(n_scenarios: int = 40, min_ts=(0.3, 0.5, 0.7, 0.85), stalls=(20, 40, 80, 10_000)) -> list:
    """The detector/guard trade-off on DEV scenarios (seeds from DEV_SEED),
    used to pick the defaults; reported numbers come from seed 0."""
    rows = []
    for mt in min_ts:
        for st in stalls:
            o = tournament(n_scenarios, DEV_SEED, stall_turns=st, min_t=mt)["overall"]["with_model"]
            rows.append({"min_t": mt, "stall_turns": st, "agreement_rate": o["agreement_rate"],
                         "false_deadlock_rate": o["false_deadlock_rate"],
                         "false_stalemate_rate": o["false_stalemate_rate"],
                         "no_zopa_detected_early_rate": o["no_zopa_detected_early_rate"],
                         "no_zopa_mean_rounds_to_detection": o["no_zopa_mean_rounds_to_detection"]})
    return rows


if __name__ == "__main__":
    # Regenerates the saved dev-seed tuning table the dashboard shows (about 2 minutes).
    import json
    from pathlib import Path
    out = Path(__file__).resolve().parent / "data" / "tune_dev.json"
    out.write_text(json.dumps({"dev_seed": DEV_SEED, "n_scenarios": 40, "rows": tune()}, indent=1), encoding="utf-8")
    print(f"wrote {out}")
