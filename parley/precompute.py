"""Ships the reporting tournament so the dashboard opens instantly.

`python -m parley.precompute` (about 50 seconds) writes `parley/data/tournament.json`:
the seed-0 tournament (40 scenarios, 9 strategy pairings, with and without opponent
modelling) twice, once with the agents' deadlock detector on and once with it off, so the
cost and the benefit of detection can be read side by side. A test re-runs both and checks
they equal the shipped file exactly.
"""
import json
from pathlib import Path

from . import tournament as T
from .agents import make_agent

DATA = Path(__file__).resolve().parent / "data"
TOURNAMENT_JSON = DATA / "tournament.json"
TUNE_JSON = DATA / "tune_dev.json"


def run_without_detector(**kw) -> dict:
    original = T.make_agent
    T.make_agent = lambda kind, profile, scenario, use_model, min_t=None: make_agent(
        kind, profile, scenario, use_model, detect_deadlock=False, min_t=min_t)
    try:
        return T.tournament(**kw)
    finally:
        T.make_agent = original


def build() -> dict:
    return {"with_detector": T.tournament(), "without_detector": run_without_detector()}


def load_or_build() -> dict:
    if TOURNAMENT_JSON.exists():
        return json.loads(TOURNAMENT_JSON.read_text(encoding="utf-8"))
    data = build()
    DATA.mkdir(exist_ok=True)
    TOURNAMENT_JSON.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return data


def load_tune() -> dict:
    return json.loads(TUNE_JSON.read_text(encoding="utf-8"))


def main():
    DATA.mkdir(exist_ok=True)
    TOURNAMENT_JSON.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print(f"wrote {TOURNAMENT_JSON}")


if __name__ == "__main__":
    main()
