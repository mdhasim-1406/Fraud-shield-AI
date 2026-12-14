"""Regression: API snake_case payloads must reach FinBERT context with real values.

Runs without the ML models: torch/transformers are stubbed when not installed.
Run from anywhere: python tests/test_key_mapping.py  (or pytest tests/test_key_mapping.py)
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

for _name in ("torch", "transformers"):
    try:
        __import__(_name)
    except ImportError:
        _stub = types.ModuleType(_name)
        _stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        _stub.AutoTokenizer = _stub.AutoModelForSequenceClassification = _stub.pipeline = object
        sys.modules[_name] = _stub

import finbert_analyzer as fa  # noqa: E402


def _analyzer():
    # Skip __init__ so no model is downloaded; only the pure helpers are exercised.
    return fa.FinBERTAnalyzer.__new__(fa.FinBERTAnalyzer)


def test_api_payload_reaches_context():
    api_payload = {
        "transaction_id": "T1", "user_id": "U9", "transaction_amount": 4200.0,
        "account_balance": 500.0, "merchant_category": "Gambling", "device_type": "Unknown",
        "authentication_method": "Password", "failed_transaction_count_7d": 6,
        "daily_transaction_count": 9, "avg_transaction_amount_7d": 80.0,
        "transaction_distance": 9000.0, "card_age": 2, "ip_address_flag": 1, "is_weekend": 1,
    }
    context = _analyzer().build_financial_context(fa.api_to_dataset_row(api_payload))
    assert "User U9" in context
    assert "$4200.00" in context
    assert "Gambling" in context
    assert "$0.00" not in context


def test_anomalies_see_api_values():
    row = fa.api_to_dataset_row({"transaction_amount": 900.0, "account_balance": 1000.0,
                                 "transaction_distance": 0.0, "device_type": "Mobile",
                                 "failed_transaction_count_7d": 0, "daily_transaction_count": 0,
                                 "ip_address_flag": 0, "is_weekend": 0,
                                 "merchant_category": "Retail", "card_age": 365})
    neutral = fa.SentimentResult(0.0, 0.0, 1.0, 1.0, "neutral")
    result = _analyzer().detect_behavioral_anomalies(row, neutral)
    assert "High amount-to-balance ratio" in result.anomaly_flags  # 900/1000 > 0.8


def test_unknown_keys_pass_through():
    assert fa.api_to_dataset_row({"Transaction_ID": "X", "custom": 1}) == {"Transaction_ID": "X", "custom": 1}


if __name__ == "__main__":
    test_api_payload_reaches_context()
    test_anomalies_see_api_values()
    test_unknown_keys_pass_through()
    print("test_key_mapping: all passed")
