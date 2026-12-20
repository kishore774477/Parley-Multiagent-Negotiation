from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agents import STRATEGIES, TimeDependentAgent, make_agent
from .domain import ground_truth, preset, random_scenario
from .precompute import load_or_build, load_tune
from .protocol import negotiate
from .theory import convergence_table, infinite_horizon_share
from .tournament import model_correlation

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
AGENT_KINDS = list(STRATEGIES) + ["stubborn"]


class NegotiateRequest(BaseModel):
    scenario: Literal["overlap", "no_overlap", "random"] = "overlap"
    seed: int = Field(0, ge=0, le=1_000_000)
    buyer: Literal["boulware", "linear", "conceder", "stubborn"] = "linear"
    seller: Literal["boulware", "linear", "conceder", "stubborn"] = "linear"
    use_model: bool = True
    detect_deadlock: bool = True
    max_rounds: int = Field(60, ge=2, le=500)
    stall_turns: int = Field(80, ge=2, le=10_000)


def _scenario(req):
    return random_scenario(req.seed) if req.scenario == "random" else preset(req.scenario)


def _profile(p):
    return {"weights": [round(w, 4) for w in p.weights], "reservation": p.reservation}


def create_app():
    app = FastAPI(title="Parley - Multi-agent Negotiation Protocol")
    cache = {}

    @app.get("/api/meta")
    def meta():
        return {"project": "Parley-Multiagent-Negotiation", "strategies": STRATEGIES, "agents": AGENT_KINDS,
                "scenarios": ["overlap", "no_overlap", "random"],
                "defaults": {"max_rounds": 60, "stall_turns": 80, "min_t": TimeDependentAgent.min_t}}

    @app.post("/api/negotiate")
    def run(req: NegotiateRequest):
        sc = _scenario(req)
        truth = ground_truth(sc)
        b = make_agent(req.buyer, sc.buyer, sc, req.use_model, req.detect_deadlock)
        s = make_agent(req.seller, sc.seller, sc, req.use_model, req.detect_deadlock)
        out = negotiate(sc, b, s, max_rounds=req.max_rounds, stall_turns=req.stall_turns)
        ub, us = sc.utilities()
        zopa_set = set()
        if truth["zopa_exists"]:
            zopa_set = {k for k in range(len(sc.outcomes))
                        if ub[k] >= sc.buyer.reservation - 1e-12 and us[k] >= sc.seller.reservation - 1e-12}
        nash = truth["nash"]
        return {
            "scenario": sc.name,
            "issues": [{"name": i.name, "options": i.options} for i in sc.issues],
            "buyer": _profile(sc.buyer), "seller": _profile(sc.seller),
            "result": out["result"], "transcript": out["transcript"],
            "truth": {
                "n_outcomes": truth["n_outcomes"], "zopa_size": truth["zopa_size"],
                "pareto_size": len(truth["pareto"]),
                "nash": None if nash is None else {"terms": sc.describe(sc.outcomes[nash]),
                                                   "u_buyer": round(float(ub[nash]), 4),
                                                   "u_seller": round(float(us[nash]), 4)},
            },
            "points": [{"u_buyer": round(float(ub[k]), 4), "u_seller": round(float(us[k]), 4),
                        "pareto": k in set(truth["pareto"]), "zopa": k in zopa_set}
                       for k in range(len(sc.outcomes))],
            "model_correlation": {"buyer_models_seller": model_correlation(b, sc.seller, sc),
                                  "seller_models_buyer": model_correlation(s, sc.buyer, sc)},
        }

    @app.get("/api/tournament")
    def tournament():
        if "t" not in cache:
            cache["t"] = load_or_build()
        return cache["t"]

    @app.get("/api/tune")
    def tune():
        return load_tune()

    @app.get("/api/theory")
    def theory(d1: float = Query(0.9, gt=0, lt=1), d2: float = Query(0.9, gt=0, lt=1),
               max_horizon: int = Query(30, ge=1, le=200)):
        return {"d1": d1, "d2": d2, "limit": round(infinite_horizon_share(d1, d2), 6),
                "table": convergence_table(d1, d2, max_horizon)}

    @app.get("/")
    def root():
        return RedirectResponse("/web/index.html")

    app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")
    return app
