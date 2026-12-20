import json

import numpy as np
import pytest

from parley.agents import Action, FrequencyModel, TimeDependentAgent, make_agent
from parley.domain import ground_truth, preset, random_scenario
from parley.precompute import TOURNAMENT_JSON, build
from parley.protocol import ProtocolError, Session, negotiate
from parley.tournament import run_one, summarize


def _session(name="overlap", max_rounds=60):
    sc = preset(name)
    return sc, Session(sc, (make_agent("linear", sc.buyer, sc), make_agent("linear", sc.seller, sc)), max_rounds=max_rounds)


def test_protocol_rejects_illegal_moves():
    sc, s = _session()
    with pytest.raises(ProtocolError, match="nothing to accept"):
        s.submit(0, Action("accept"))
    with pytest.raises(ProtocolError, match="out of turn"):
        s.submit(1, Action("offer", sc.outcomes[0]))
    with pytest.raises(ProtocolError, match="not an outcome"):
        s.submit(0, Action("offer", (99, 0, 0, 0)))
    with pytest.raises(ProtocolError, match="not an outcome"):
        s.submit(0, Action("offer", (0, 0)))
    with pytest.raises(ProtocolError, match="unknown action"):
        s.submit(0, Action("shout"))
    s.submit(0, Action("offer", sc.outcomes[0]))
    s.submit(1, Action("accept"))
    assert s.result["outcome"] == "agreement" and list(s.result["bid"]) == list(sc.outcomes[0])
    with pytest.raises(ProtocolError, match="already ended"):
        s.submit(0, Action("offer", sc.outcomes[1]))


def test_deadline_is_a_hard_backstop():
    sc = preset("overlap")
    b = make_agent("stubborn", sc.buyer, sc)
    s = make_agent("stubborn", sc.seller, sc)
    out = negotiate(sc, b, s, max_rounds=10, stall_turns=10_000)
    assert out["result"]["outcome"] == "deadline"
    assert len(out["transcript"]) == 20


def test_stalemate_guard_stops_two_stubborn_agents():
    sc = preset("overlap")
    out = negotiate(sc, make_agent("stubborn", sc.buyer, sc), make_agent("stubborn", sc.seller, sc),
                    max_rounds=60, stall_turns=20)
    r = out["result"]
    assert r["outcome"] == "stalemate" and r["rounds"] < 60


def test_overlap_preset_reaches_a_rational_deal_for_every_strategy_pair():
    sc = preset("overlap")
    for bk in ("boulware", "linear", "conceder"):
        for sk in ("boulware", "linear", "conceder"):
            r = negotiate(sc, make_agent(bk, sc.buyer, sc), make_agent(sk, sc.seller, sc))["result"]
            assert r["outcome"] == "agreement", (bk, sk)
            assert r["u_buyer"] >= sc.buyer.reservation and r["u_seller"] >= sc.seller.reservation


def test_no_overlap_preset_detects_deadlock_before_the_deadline():
    sc = preset("no_overlap")
    for bk in ("boulware", "linear", "conceder"):
        r = negotiate(sc, make_agent(bk, sc.buyer, sc), make_agent(bk, sc.seller, sc), max_rounds=60)["result"]
        assert r["outcome"] == "deadlock", bk
        assert r["rounds"] < 60
        assert "below my reservation" in r["reason"]


def test_no_agent_ever_accepts_below_its_reservation():
    for seed in range(15):
        sc = random_scenario(seed)
        rec = run_one(sc, "conceder", "boulware", True)
        if rec["outcome"] == "agreement":
            assert rec["individually_rational"]
        if not ground_truth(sc)["zopa_exists"]:
            assert rec["outcome"] != "agreement"


def test_concession_curve_shapes():
    sc = preset("overlap")
    bw = make_agent("boulware", sc.buyer, sc)
    cc = make_agent("conceder", sc.buyer, sc)
    r = sc.buyer.reservation
    for a in (bw, cc):
        assert a.target(0) == pytest.approx(a.best_u)
        assert a.target(1) == pytest.approx(r)
    # Boulware holds firm in the middle; Conceder gives ground early.
    assert bw.target(0.5) > cc.target(0.5)


def test_frequency_model_learns_the_opponents_preference_direction():
    sc = preset("overlap")
    m = FrequencyModel(sc)
    best_for_seller = max(sc.outcomes, key=sc.seller.utility)
    for _ in range(5):
        m.observe(best_for_seller)
    est = np.array([m.utility(o) for o in sc.outcomes])
    true = np.array([sc.seller.utility(o) for o in sc.outcomes])
    assert np.corrcoef(est, true)[0, 1] > 0.3


def test_summary_counts():
    recs = [{"outcome": "agreement", "rounds": 10, "zopa": True, "pareto_optimal": True, "pareto_distance": 0.0,
             "individually_rational": True, "nash_ratio": 1.0, "model_corr": [0.5]},
            {"outcome": "deadlock", "rounds": 50, "zopa": True, "model_corr": []},
            {"outcome": "deadlock", "rounds": 52, "zopa": False, "model_corr": []},
            {"outcome": "deadline", "rounds": 60, "zopa": False, "model_corr": []}]
    s = summarize(recs)
    assert s["agreement_rate"] == 0.5 and s["false_deadlock_rate"] == 0.5
    assert s["no_zopa_detected_early_rate"] == 0.5 and s["no_zopa_mean_rounds_to_detection"] == 52


def test_shipped_tournament_is_exactly_a_fresh_run():
    shipped = json.loads(TOURNAMENT_JSON.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(build()))
    assert fresh == shipped


def test_detector_trade_off_in_the_shipped_tournament():
    t = json.loads(TOURNAMENT_JSON.read_text(encoding="utf-8"))
    on, off = t["with_detector"]["overall"]["with_model"], t["without_detector"]["overall"]["with_model"]
    assert off["no_zopa_detected_early_rate"] == 0.0      # without it, every no-deal run uses the whole clock
    assert on["no_zopa_detected_early_rate"] > 0.8
    assert on["no_zopa_agreements"] == 0 and off["no_zopa_agreements"] == 0
    assert on["agreement_rate"] < off["agreement_rate"]   # the price: some false deadlocks
    assert on["all_agreements_rational"] and off["all_agreements_rational"]
