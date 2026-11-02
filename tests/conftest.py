from datetime import date
import pytest
from app.synthetic import make_dataset


@pytest.fixture(scope="session")
def dataset():
    return make_dataset(end=date(2026, 10, 30))


@pytest.fixture(scope="session")
def backtest_payload(dataset):
    keep = ("drug_id", "name", "lead_time_days", "review_period_days", "pack_size", "history")
    return {"facility_id": "t", "weather": dataset["weather"],
            "drugs": [{k: v for k, v in d.items() if k in keep} for d in dataset["drugs"]]}
