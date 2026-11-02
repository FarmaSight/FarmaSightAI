from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predictions_and_cache(dataset):
    r1 = client.post("/v1/predictions", json=dataset)
    assert r1.status_code == 200 and r1.json()["summary"]["total_drugs"] == 15
    assert client.post("/v1/predictions", json=dataset).json() == r1.json()


def test_api_key_enforced(monkeypatch, dataset):
    monkeypatch.setenv("FARMASIGHT_API_KEY", "rahasia")
    assert client.post("/v1/predictions", json=dataset).status_code == 401
    ok = client.post("/v1/associations", json={"transactions": [["a", "b"]] * 5},
                     headers={"X-API-Key": "rahasia"})
    assert ok.status_code == 200


def test_validation_errors(dataset):
    bad = dict(dataset, drugs=[dict(dataset["drugs"][0], lead_time_days=25, review_period_days=14)])
    assert client.post("/v1/predictions", json=bad).status_code == 422


def test_associations_endpoint():
    tx = [["a", "b"]] * 6 + [["a"]] * 2 + [["c"]] * 2
    r = client.post("/v1/associations", json={"transactions": tx, "min_support": 0.1}).json()
    rule = [x for x in r["rules"] if x["antecedent"] == ["a"] and x["consequent"] == "b"][0]
    assert r["n_transactions"] == 10 and rule["confidence"] == 0.75 and "terapi" in r["note"]


def test_backtest(backtest_payload):
    r = client.post("/v1/backtest", json=backtest_payload)
    assert r.status_code == 200
    body = r.json()
    assert {i["key"] for i in body["indicators"]} >= {"stockout_days", "wape", "interval_coverage"}
    assert body["skipped"] and "disclaimer" in body


def test_backtest_rejects_short_history(backtest_payload):
    short = dict(backtest_payload, drugs=[d for d in backtest_payload["drugs"] if d["drug_id"] == "new-drug-e"])
    assert client.post("/v1/backtest", json=short).status_code == 422


def test_demo_endpoints():
    ds = client.get("/v1/demo/dataset?drugs=5&weeks=40").json()
    assert len(ds["drugs"]) == 5 and len(ds["weather"]) == 40
    tx = client.get("/v1/demo/transactions?n=200").json()
    assert len(tx["transactions"]) == 200
