"""Canonical transaction schema: the single source of truth for API, batch, simulator, training and tests."""
import re
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

TransactionType = Literal["POS", "Online", "ATM Withdrawal", "Bank Transfer"]
DeviceType = Literal["Laptop", "Mobile", "Tablet"]
Location = Literal["London", "Mumbai", "New York", "Sydney", "Tokyo"]
MerchantCategory = Literal["Clothing", "Electronics", "Groceries", "Restaurants", "Travel"]
CardType = Literal["Amex", "Discover", "Mastercard", "Visa"]
AuthMethod = Literal["Biometric", "OTP", "PIN", "Password"]
Token = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,127}$")]
TOKEN_FIELDS = ("device_id", "terminal_id", "ip_id", "merchant_id", "recipient_id", "payment_token")


def _squash(key: str) -> str:
    """'Transaction_Amount', 'transactionAmount', 'transaction_amount' -> 'transactionamount'."""
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


class TransactionEvent(BaseModel):
    """One payment event. Field names are snake_case; any key spelling that squashes to a field name is accepted."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True, allow_inf_nan=False)

    transaction_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    transaction_amount: float = Field(ge=0)
    transaction_type: TransactionType
    timestamp: datetime
    account_balance: float = Field(ge=0)
    device_type: DeviceType
    location: Location
    merchant_category: MerchantCategory
    ip_address_flag: int = Field(ge=0, le=1)
    previous_fraudulent_activity: int = Field(ge=0)
    daily_transaction_count: int = Field(ge=0)
    avg_transaction_amount_7d: float = Field(ge=0)
    failed_transaction_count_7d: int = Field(ge=0)
    card_type: CardType
    card_age: int = Field(ge=0)
    transaction_distance: float = Field(ge=0)
    authentication_method: AuthMethod
    # Opaque, pre-tokenized identifiers only. Never infer identity from 'Mobile' or merchant category.
    device_id: Optional[Token] = None
    terminal_id: Optional[Token] = None
    ip_id: Optional[Token] = None
    merchant_id: Optional[Token] = None
    recipient_id: Optional[Token] = None
    payment_token: Optional[Token] = None
    # Upstream score whose threshold defines the label: accepted for offline audit, never a model feature.
    risk_score: Optional[float] = Field(default=None, ge=0, le=1)
    is_weekend: Optional[int] = Field(default=None, ge=0, le=1)
    fraud_label: Optional[int] = Field(default=None, ge=0, le=1)

    @model_validator(mode="before")
    @classmethod
    def _normalize_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out: Dict[str, Any] = {}
        for key, value in data.items():
            field = _SQUASHED_FIELDS.get(_squash(key), key)  # unknown keys pass through and fail on extra="forbid"
            if field in out:
                raise ValueError(f"duplicate value for field '{field}' (key '{key}')")
            out[field] = value
        return out

    @model_validator(mode="after")
    def _derive_weekend(self) -> "TransactionEvent":
        if self.timestamp.tzinfo:
            object.__setattr__(self, "timestamp", self.timestamp.astimezone(timezone.utc).replace(tzinfo=None))
        object.__setattr__(self, "is_weekend", int(self.timestamp.weekday() >= 5))
        return self

    def to_context_text(self) -> str:
        """Human-readable description used for RAG embeddings and the copilot prompt."""
        return (
            f"User {self.user_id} made a {self.transaction_type} transaction of ${self.transaction_amount:.2f} "
            f"at a {self.merchant_category} merchant in {self.location} on {self.timestamp:%Y-%m-%d %H:%M} "
            f"using a {self.device_type} and {self.card_type} card (age {self.card_age} days), authenticated by "
            f"{self.authentication_method}. Balance ${self.account_balance:.2f}; 7-day average "
            f"${self.avg_transaction_amount_7d:.2f}; {self.daily_transaction_count} transactions today; "
            f"{self.failed_transaction_count_7d} failed in 7 days; distance {self.transaction_distance:.1f}; "
            f"IP flag {self.ip_address_flag}; previous fraud {self.previous_fraudulent_activity}."
        )


_SQUASHED_FIELDS = {_squash(name): name for name in TransactionEvent.model_fields}
CATEGORICAL_FIELDS = ["transaction_type", "device_type", "location", "merchant_category", "card_type", "authentication_method"]


def canonical_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rename any column spelling to canonical snake_case, parse timestamps and sort by time (stable)."""
    rename = {}
    for col in df.columns:
        field = _SQUASHED_FIELDS.get(_squash(col))
        if field is None:
            raise ValueError(f"unknown column '{col}'")
        rename[col] = field
    if len(set(rename.values())) != len(rename):
        raise ValueError("two columns map to the same canonical field")
    out = df.rename(columns=rename)
    missing = [f for f, info in TransactionEvent.model_fields.items() if info.is_required() and f not in out]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out["timestamp"] = pd.to_datetime(out["timestamp"], format="mixed", utc=True, errors="raise").dt.tz_localize(None)
    for key in TOKEN_FIELDS:
        if key in out:
            out[key] = out[key].astype(object).where(out[key].notna(), None)
    return out.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)


def load_dataset(path: str) -> pd.DataFrame:
    return canonical_frame(pd.read_csv(path))


# Never model features: risk_score's threshold (> 0.85) is part of the label generator.
LEAKAGE_EXCLUDED = ("risk_score", "fraud_label")
RAW_NUMERIC_FEATURES = [
    "transaction_amount", "account_balance", "ip_address_flag", "previous_fraudulent_activity",
    "daily_transaction_count", "avg_transaction_amount_7d", "failed_transaction_count_7d", "card_age",
    "transaction_distance", "is_weekend",
]
# Temporal split boundaries (exclusive upper bounds). Train Jan-Aug, val Sep-Oct, test Nov-Dec 2023.
SPLIT_BOUNDARIES = {"train": "2023-09-01", "val": "2023-11-01"}


def split_labels(timestamps: pd.Series) -> pd.Series:
    """Map each timestamp to 'train' | 'val' | 'test'."""
    ts = pd.to_datetime(timestamps)
    out = pd.Series("test", index=ts.index)
    out[ts < pd.Timestamp(SPLIT_BOUNDARIES["val"])] = "val"
    out[ts < pd.Timestamp(SPLIT_BOUNDARIES["train"])] = "train"
    return out
