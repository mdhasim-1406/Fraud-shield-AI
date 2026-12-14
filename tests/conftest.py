"""Shared fixtures: a small model trained once per session into a temp artifacts dir (no network, ~seconds)."""
from pathlib import Path

import pytest

from config import settings
from schema import load_dataset

BASE_EVENT = {
    "transaction_id": "T_BASE", "user_id": "USER_NEW_1", "transaction_amount": 120.0, "transaction_type": "Online",
    "timestamp": "2024-02-01 10:00:00", "account_balance": 9000.0, "device_type": "Mobile", "location": "Tokyo",
    "merchant_category": "Electronics", "ip_address_flag": 0, "previous_fraudulent_activity": 0,
    "daily_transaction_count": 3, "avg_transaction_amount_7d": 110.0, "failed_transaction_count_7d": 0,
    "card_type": "Visa", "card_age": 200, "transaction_distance": 15.0, "authentication_method": "Biometric",
}


def event(**overrides):
    return {**BASE_EVENT, **overrides}


@pytest.fixture(scope="session")
def dataset():
    return load_dataset(settings.DATASET_PATH)


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory) -> Path:
    from models.train import train
    out = tmp_path_factory.mktemp("artifacts")
    report = train(settings.DATASET_PATH, out, sample_frac=0.2)
    (out / "_report").write_text(str(report["test"]))
    return out


@pytest.fixture()
def scorer(artifacts, dataset):
    from models.scorer import Scorer, build_rule_engine
    return Scorer.load(artifacts, build_rule_engine(settings.RULES_PATH), history=dataset.sample(3000, random_state=1)
                       .sort_values("timestamp"))
