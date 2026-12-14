import pandas as pd
import pytest

from config import settings
from scripts.audit_and_prepare import audit


@pytest.fixture(scope="module")
def report():
    return audit(pd.read_csv(settings.DATASET_PATH))


def test_dataset_passes_audit(report):
    assert report["failures"] == []
    assert report["rows"] == 50000 and report["schema_invalid_rows"] == 0


def test_split_is_disjoint_and_ordered(report):
    s = report["split"]
    assert s["train"]["to"] < s["val"]["from"] and s["val"]["to"] < s["test"]["from"]
    assert sum(p["rows"] for p in s.values()) == 50000


def test_label_generator_documented_and_risk_score_excluded(report):
    assert report["label_generator_rule"]["agreement"] == 1.0
    assert "risk_score" in report["leakage_excluded"]
    assert all(auc < 0.99 for col, auc in report["single_feature_auc_train"].items() if col != "risk_score")
