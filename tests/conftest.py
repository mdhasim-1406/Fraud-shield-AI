"""Shared fixtures: a small model trained once per session into a temp artifacts dir (no network, ~seconds)."""
import json
import shutil
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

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


def ollama_transport(content=None, up=True):
    from test_copilot import GOOD
    content = content or json.dumps(GOOD)
    def handler(request: httpx.Request) -> httpx.Response:
        if not up:
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": settings.OLLAMA_MODEL}]})
        return httpx.Response(200, json={"message": {"content": content}})
    return httpx.MockTransport(handler)


@pytest.fixture()
def make_client(artifacts, tmp_path, dataset):
    hist = tmp_path / "history.csv"
    dataset.head(3000).to_csv(hist, index=False)
    rules = tmp_path / "rules.yaml"
    shutil.copy(settings.RULES_PATH, rules)
    from rag.case_store import CaseStore
    from test_case_store import FakeEncoder, cases
    store = CaseStore.create(tmp_path / "cases", FakeEncoder(), cases(5))

    def make(up=True, with_store=True, llm_backend="ollama"):
        from main import create_app
        app = create_app(artifacts_dir=artifacts, rules_path=rules, proposals_path=tmp_path / "proposals.json",
                         history_path=hist, ollama_transport=ollama_transport(up=up), simulator_enabled=False, llm_backend=llm_backend,
                         case_store_loader=(lambda: (store, None)) if with_store else (lambda: (None, "not built")))
        return TestClient(app)
    return make
