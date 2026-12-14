"""Validate the dataset, define the temporal split and check for target leakage.

Usage: python scripts/audit_and_prepare.py [--csv PATH] [--out DIR]
Writes <out>/audit_report.json and <out>/splits.json; exits non-zero on any failed check.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import settings  # noqa: E402
from schema import (LEAKAGE_EXCLUDED, RAW_NUMERIC_FEATURES, SPLIT_BOUNDARIES, TransactionEvent,  # noqa: E402
                    canonical_frame, split_labels)

LEAKAGE_AUC_LIMIT = 0.99  # a single allowed feature this predictive is treated as a label proxy


def audit(raw: pd.DataFrame) -> dict:
    failures = []
    report = {"rows": len(raw), "columns": {c: str(t) for c, t in raw.dtypes.items()}}
    report["null_counts"] = {c: int(n) for c, n in raw.isna().sum().items() if n}
    if report["null_counts"]:
        failures.append(f"nulls present: {report['null_counts']}")

    df = canonical_frame(raw)
    dupes = int(df["transaction_id"].duplicated().sum())
    report["duplicate_transaction_ids"] = dupes
    if dupes:
        failures.append(f"{dupes} duplicate transaction_id values")

    bad_rows = []
    for rec in df.to_dict("records"):
        try:
            TransactionEvent.model_validate(rec)
        except ValidationError as e:
            bad_rows.append((rec["transaction_id"], str(e).splitlines()[1]))
    report["schema_invalid_rows"] = len(bad_rows)
    if bad_rows:
        failures.append(f"{len(bad_rows)} rows fail TransactionEvent validation, e.g. {bad_rows[:3]}")

    y = df["fraud_label"]
    report["fraud_rate"] = round(float(y.mean()), 4)
    report["label_counts"] = {int(k): int(v) for k, v in y.value_counts().sort_index().items()}
    report["timestamp_range"] = [str(df["timestamp"].min()), str(df["timestamp"].max())]
    report["source_time_sorted"] = bool(pd.to_datetime(raw["Timestamp"]).is_monotonic_increasing)

    # Temporal split: strictly ordered, disjoint, every split non-empty with both classes.
    split = split_labels(df["timestamp"])
    report["split"] = {}
    for name in ("train", "val", "test"):
        part = df[split == name]
        report["split"][name] = {"rows": len(part), "fraud_rate": round(float(part["fraud_label"].mean()), 4),
                                 "from": str(part["timestamp"].min()), "to": str(part["timestamp"].max())}
        if part.empty or part["fraud_label"].nunique() < 2:
            failures.append(f"split '{name}' is empty or single-class")
    tr, va, te = (df.loc[split == s, "timestamp"] for s in ("train", "val", "test"))
    if not (tr.max() < va.min() and va.max() < te.min()):
        failures.append("temporal split overlaps")

    # Leakage: excluded columns must not be features; no allowed feature may be a near-perfect label proxy.
    overlap = set(LEAKAGE_EXCLUDED) & set(RAW_NUMERIC_FEATURES)
    if overlap:
        failures.append(f"leaky columns in feature list: {overlap}")
    train = df[split == "train"]
    report["single_feature_auc_train"] = {}
    for col in RAW_NUMERIC_FEATURES + ["risk_score"]:
        auc = roc_auc_score(train["fraud_label"], train[col])
        auc = max(auc, 1 - auc)
        report["single_feature_auc_train"][col] = round(float(auc), 4)
        if col in RAW_NUMERIC_FEATURES and auc >= LEAKAGE_AUC_LIMIT:
            failures.append(f"feature '{col}' predicts the label with AUC {auc:.4f}")
    generator = (df["failed_transaction_count_7d"] == 4) | (df["risk_score"] > 0.85)
    report["label_generator_rule"] = {
        "rule": "fraud_label == (failed_transaction_count_7d == 4) OR (risk_score > 0.85)",
        "agreement": round(float((generator.astype(int) == y).mean()), 4),
        "action": "risk_score excluded from model features (LEAKAGE_EXCLUDED)",
    }
    report["leakage_excluded"] = list(LEAKAGE_EXCLUDED)
    report["failures"] = failures
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(settings.DATASET_PATH))
    ap.add_argument("--out", default=str(settings.ARTIFACTS_DIR))
    args = ap.parse_args(argv)
    report = audit(pd.read_csv(args.csv))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_report.json").write_text(json.dumps(report, indent=2))
    (out / "splits.json").write_text(json.dumps({"boundaries": SPLIT_BOUNDARIES,
                                                 "split": report["split"]}, indent=2))
    print(json.dumps({k: report[k] for k in ("rows", "fraud_rate", "split", "label_generator_rule", "failures")},
                     indent=2))
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
