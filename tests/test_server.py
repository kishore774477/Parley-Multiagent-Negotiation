import pytest
from fastapi.testclient import TestClient

from parley.server import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_root_redirects_to_dashboard(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/web/index.html"
    assert client.get("/web/index.html").status_code == 200
    assert client.get("/web/app.js").status_code == 200


def test_meta(client):
    m = client.get("/api/meta").json()
    assert set(m["strategies"]) == {"boulware", "linear", "conceder"}
    assert "stubborn" in m["agents"]


def test_negotiate_overlap(client):
    r = client.post("/api/negotiate", json={"scenario": "overlap"}).json()
    assert r["result"]["outcome"] == "agreement"
    assert len(r["points"]) == 480 and r["truth"]["zopa_size"] == sum(p["zopa"] for p in r["points"])
    assert r["truth"]["pareto_size"] == sum(p["pareto"] for p in r["points"])
    assert r["transcript"][-1]["action"] == "accept"


def test_negotiate_no_overlap(client):
    r = client.post("/api/negotiate", json={"scenario": "no_overlap"}).json()
    assert r["result"]["outcome"] == "deadlock" and r["truth"]["nash"] is None
    assert r["transcript"][-1]["action"] == "end"


def test_negotiate_random_and_validation(client):
    r = client.post("/api/negotiate", json={"scenario": "random", "seed": 7, "buyer": "conceder",
                                            "seller": "boulware", "use_model": False}).json()
    assert r["scenario"] == "random-7"
    assert client.post("/api/negotiate", json={"buyer": "psychic"}).status_code == 422
    assert client.post("/api/negotiate", json={"max_rounds": 1}).status_code == 422


def test_tournament_tune_theory(client):
    t = client.get("/api/tournament").json()
    assert set(t) == {"with_detector", "without_detector"}
    assert len(t["with_detector"]["configs"]) == 18
    assert len(client.get("/api/tune").json()["rows"]) == 16
    th = client.get("/api/theory", params={"d1": 0.9, "d2": 0.9}).json()
    assert th["limit"] == pytest.approx(1 / 1.9, abs=1e-6) and len(th["table"]) == 30
    assert client.get("/api/theory", params={"d1": 1.5}).status_code == 422
