"""Train Layer 3a (IsolationForest) and Layer 2 (LightGBM + isotonic calibration) on a leak-free temporal split.

Usage: python -m models.train [--csv PATH] [--out DIR] [--sample-frac F]
Writes <out>/model/{lgbm.txt, anomaly.joblib, calibrator.joblib, feature_meta.json} and <out>/eval_report.json.
"""
import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from config import settings
from features.pipeline import CATEGORIES, MODEL_FEATURES, RULE_CONTEXT_FIELDS, build_offline
from features.velocity_store import WINDOWS
from models.anomaly import AnomalyModel
from rules.engine import RuleEngine, decide
from schema import LEAKAGE_EXCLUDED, SPLIT_BOUNDARIES, load_dataset, split_labels

logger = logging.getLogger("fraudshield.train")
LGBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_estimators=1000,
                   random_state=42, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1)


def threshold_metrics(y: np.ndarray, flagged: np.ndarray) -> dict:
    tp = int((flagged & (y == 1)).sum()); fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum()); tn = int((~flagged & (y == 0)).sum())
    return {"flag_rate": round(float(flagged.mean()), 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else None, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def train(csv: Path, out: Path, sample_frac: float = 1.0, rules_path: Path = settings.RULES_PATH) -> dict:
    df = load_dataset(csv)
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42).sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)
    split = split_labels(df["timestamp"])
    X, events, _ = build_offline(df, split == "train")
    assert not set(LEAKAGE_EXCLUDED) & set(X.columns), "leaky column in feature frame"
    y = df["fraud_label"].to_numpy()
    tr, va, te = (split == s for s in ("train", "val", "test"))

    anomaly = AnomalyModel().fit(X[tr.values])
    X["anomaly_score"] = anomaly.transform(X)
    X = X[MODEL_FEATURES]

    clf = lgb.LGBMClassifier(**LGBM_PARAMS)
    clf.fit(X[tr.values], y[tr.values], eval_X=(X[va.values],), eval_y=(y[va.values],), eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)])
    booster = clf.booster_
    raw_val = booster.predict(X[va.values], num_iteration=booster.best_iteration)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val, y[va.values])

    p_test = calibrator.predict(booster.predict(X[te.values], num_iteration=booster.best_iteration))
    y_test = y[te.values]
    engine = RuleEngine(rules_path, allowed_fields=RULE_CONTEXT_FIELDS)
    th = engine.thresholds
    test_rows = X[te.values].to_dict("records")
    test_events = [e for e, m in zip(events, te.values) if m]
    decisions = np.array([
        decide(p, th, engine.evaluate({**e.model_dump(), **row, "model_probability": float(p)}))
        for e, row, p in zip(test_events, test_rows, p_test)])

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hashlib.sha256(Path(csv).read_bytes()).hexdigest(),
        "sample_frac": sample_frac, "split_boundaries": SPLIT_BOUNDARIES,
        "rows": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "best_iteration": int(booster.best_iteration),
        "test": {"pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
                 "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4)},
        "thresholds": {name: {"threshold": getattr(th, name), **threshold_metrics(y_test, p_test >= getattr(th, name))}
                       for name in ("step_up", "review", "block")},
        "decision_engine": {"distribution": {d: int((decisions == d).sum()) for d in ("ALLOW", "STEP_UP", "REVIEW", "BLOCK")},
                            "flagged_vs_label": threshold_metrics(y_test, decisions != "ALLOW")},
        "baseline_failed_7d_eq_4": threshold_metrics(y_test, df.loc[te.values, "failed_transaction_count_7d"].to_numpy() == 4),
        "top_features_gain": dict(sorted(zip(MODEL_FEATURES, booster.feature_importance("gain").round(1).tolist()),
                                         key=lambda kv: -kv[1])[:10]),
        "caveat": "Synthetic label = (failed_7d == 4) OR (risk_score > 0.85); risk_score is excluded as leakage, so the "
                  "model can only recover the failed_7d part. These numbers are not real-world estimates.",
    }

    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "lgbm.txt"), num_iteration=booster.best_iteration)
    anomaly.save(model_dir / "anomaly.joblib")
    joblib.dump(calibrator, model_dir / "calibrator.joblib")
    (model_dir / "feature_meta.json").write_text(json.dumps({
        "features": MODEL_FEATURES, "categories": CATEGORIES, "velocity_windows_s": WINDOWS,
        "leakage_excluded": list(LEAKAGE_EXCLUDED), "lightgbm_version": lgb.__version__,
        "dataset_sha256": report["dataset_sha256"]}, indent=2))
    (out / "eval_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(settings.DATASET_PATH))
    ap.add_argument("--out", default=str(settings.ARTIFACTS_DIR))
    ap.add_argument("--sample-frac", type=float, default=1.0)
    args = ap.parse_args(argv)
    report = train(Path(args.csv), Path(args.out), args.sample_frac)
    print(json.dumps({k: report[k] for k in ("rows", "test", "thresholds", "decision_engine", "baseline_failed_7d_eq_4")}, indent=2))


if __name__ == "__main__":
    main()
