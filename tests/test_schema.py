import pandas as pd
import pytest
from pydantic import ValidationError

from schema import TransactionEvent, canonical_frame, split_labels

SNAKE = {
    "transaction_id": "TXN_1", "user_id": "USER_9", "transaction_amount": 4200.0, "transaction_type": "Online",
    "timestamp": "2023-06-03 14:05:00", "account_balance": 5000.0, "device_type": "Mobile", "location": "Tokyo",
    "merchant_category": "Electronics", "ip_address_flag": 1, "previous_fraudulent_activity": 0,
    "daily_transaction_count": 3, "avg_transaction_amount_7d": 120.5, "failed_transaction_count_7d": 2,
    "card_type": "Visa", "card_age": 40, "transaction_distance": 812.3, "authentication_method": "OTP",
}
CSV_STYLE = {"Transaction_ID" if k == "transaction_id" else "IP_Address_Flag" if k == "ip_address_flag"
             else "_".join(p.capitalize() for p in k.split("_")): v for k, v in SNAKE.items()}
CAMEL = {k.split("_")[0] + "".join(p.capitalize() for p in k.split("_")[1:]): v for k, v in SNAKE.items()}


@pytest.mark.parametrize("payload", [SNAKE, CSV_STYLE, CAMEL], ids=["snake", "csv_pascal_snake", "camel"])
def test_all_key_styles_normalize_identically(payload):
    assert TransactionEvent.model_validate(payload) == TransactionEvent.model_validate(SNAKE)


def test_context_text_carries_real_values_never_unknown_or_zero():
    text = TransactionEvent.model_validate(CAMEL).to_context_text()
    assert "User USER_9" in text and "$4200.00" in text and "Electronics" in text
    assert "Unknown" not in text and "$0.00" not in text


def test_weekend_derived_from_timestamp():
    assert TransactionEvent.model_validate(SNAKE).is_weekend == 1  # 2023-06-03 is a Saturday


@pytest.mark.parametrize("mutate,reason", [
    (lambda p: p.pop("transaction_amount"), "missing amount"),
    (lambda p: p.pop("user_id"), "missing user"),
    (lambda p: p.update(transaction_amount="lots"), "non-numeric amount"),
    (lambda p: p.update(transaction_amount=-5), "negative amount"),
    (lambda p: p.update(location="Atlantis"), "unknown category"),
    (lambda p: p.update(timestamp="not a date"), "bad timestamp"),
    (lambda p: p.update(surprise_field=1), "unknown key"),
    (lambda p: p.update(TransactionAmount=1.0), "duplicate key spellings"),
])
def test_malformed_payloads_fail_loudly(mutate, reason):
    payload = dict(SNAKE)
    mutate(payload)
    with pytest.raises(ValidationError):
        TransactionEvent.model_validate(payload)


def test_canonical_frame_renames_sorts_and_validates():
    later = dict(CSV_STYLE, Transaction_ID="TXN_2", Timestamp="2023-12-01 00:00:00")
    df = canonical_frame(pd.DataFrame([later, CSV_STYLE]))
    assert list(df["transaction_id"]) == ["TXN_1", "TXN_2"]
    assert "transaction_amount" in df and "Transaction_Amount" not in df
    with pytest.raises(ValueError):
        canonical_frame(pd.DataFrame([CSV_STYLE]).drop(columns=["User_Id"]))
    with pytest.raises(ValueError):
        canonical_frame(pd.DataFrame([dict(CSV_STYLE, Mystery=1)]))


def test_split_labels_are_temporal():
    ts = pd.Series(pd.to_datetime(["2023-08-31 23:59", "2023-09-01 00:00", "2023-10-31 23:59", "2023-11-01 00:00"]))
    assert list(split_labels(ts)) == ["train", "val", "val", "test"]
