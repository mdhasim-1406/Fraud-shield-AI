"""Time-ordered training, calibration, queue sizing and sealed test evaluation."""
import argparse
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from config import settings
from features.pipeline import DYNAMIC_FEATURES, GRAPH_CHALLENGER, MODEL_FEATURES, RULE_CONTEXT_FIELDS, STATIC_FEATURES, build_offline
from models.anomaly import AnomalyModel
from models.policy import ReviewConstraints
from models.stream import simulate
from rules.engine import RuleEngine, decide
from schema import SPLIT_BOUNDARIES, load_dataset

PHASES = ("train", "tune", "calibrate", "policy", "test")
VERSION = 3
CONTROL_SHA256 = "9216674b6c6c0c317dab70e44f5888e0c2e01558455722f19640aff9c09f9657"


def partitions(times, y, lag_days, control=False):
    """Partition entire timestamps. At each freeze, recent events are history but not yet labelled."""
    if lag_days < 0 or times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("need ordered timestamps and nonnegative lag")
    cuts = list(times.quantile([.5, .6, .7, .8], interpolation="higher"))
    if control:  # same Nov-Dec holdout as the bundled v2 audit
        cuts[-1] = pd.Timestamp(SPLIT_BOUNDARIES["val"])
    masks, windows = {}, {}
    for i, name in enumerate(PHASES):
        start = cuts[i - 1] if i else times.iloc[0]
        mask = times >= start
        if name != "test":
            mask &= times + pd.Timedelta(days=lag_days) < cuts[i]
        if len(set(y[mask])) != 2:
            raise ValueError(f"{name} needs both mature classes; increase data span or inspect labels")
        masks[name] = mask.to_numpy()
        windows[name] = dict(start=str(start), last_event=str(times[mask].max()),
                             rows=int(mask.sum()), positives=int(y[mask].sum()))
    return masks, windows


def threshold_metrics(y, flagged):
    tp, fp = (int((flagged & (y == k)).sum()) for k in (1, 0))
    fn, tn = int(y.sum()) - tp, int((1 - y).sum()) - fp
    return dict(flag_rate=round(float(flagged.mean()), 5), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=round(tp / (tp + fp), 5) if tp + fp else None,
                recall=round(tp / (tp + fn), 5) if tp + fn else None, fpr=round(fp / (fp + tn), 5) if fp + tn else None)


def fit(frame, y, masks, rate, seed, *, constraints=None):
    tr, tune, cal, policy, test = [masks[s] for s in PHASES]
    params = dict(objective="binary", metric="average_precision", learning_rate=.06, num_leaves=15,
                  min_data_in_leaf=40, seed=seed, deterministic=True, force_row_wise=True, num_threads=1, verbosity=-1)
    train_data = lgb.Dataset(frame[tr], label=y[tr])
    booster = lgb.train(params, train_data, num_boost_round=300,
                        valid_sets=[lgb.Dataset(frame[tune], label=y[tune], reference=train_data)],
                        callbacks=[lgb.early_stopping(25, verbose=False)])
    margin = booster.predict(frame, raw_score=True, num_threads=1).reshape(-1, 1)
    calibrator = LogisticRegression().fit(margin[cal], y[cal])
    prob = calibrator.predict_proba(margin)[:, 1]
    # Strictly above the first excluded score: ties never push the sizing window over budget.
    cutoff = float(np.sort(prob[policy])[::-1][int(rate * policy.sum())])
    recommendation = constraints.select(prob[policy], y[policy]) if constraints is not None else None
    gold, risk = y[test], prob[test]
    # Diagnostic only. Break ties by chronological position, not the outcome.
    top = np.zeros(len(gold), dtype=bool)
    top[np.argsort(-risk, kind="stable")[:int(rate * len(gold))]] = True
    metrics = dict(retrospective_top_k=threshold_metrics(gold, top), pr_auc=round(float(average_precision_score(gold, risk)), 5),
                   roc_auc=round(float(roc_auc_score(gold, risk)), 5),
                   brier=round(float(brier_score_loss(gold, risk)), 6),
                   shadow_queue=dict(cutoff=cutoff, operator=">", target_rate=rate,
                                     sized_rate=float((prob[policy] > cutoff).mean()),
                                     **threshold_metrics(gold, risk > cutoff)))
    if recommendation is not None:
        selected = recommendation["cutoff"]
        metrics["constrained_review"] = {
            **recommendation,
            "policy": threshold_metrics(y[policy], prob[policy] >= selected) if selected is not None else None,
            "holdout": threshold_metrics(gold, risk >= selected) if selected is not None else None,
        }
    return booster, calibrator, risk, metrics


def train(csv, out, sample_frac=1.0, rules_path=settings.RULES_PATH, *, seed=42, delay_days=7, budget=.02,
          min_precision=None, max_fpr=None):
    if not 0 < budget < 1 or not 0 < sample_frac <= 1:
        raise ValueError("require 0 < budget < 1 and 0 < sample_frac <= 1")
    constraints = None
    if min_precision is not None or max_fpr is not None:
        constraints = ReviewConstraints(budget, min_precision, max_fpr)
    df = load_dataset(csv) if csv else simulate(seed)
    if not df.transaction_id.is_unique or not df.fraud_label.isin([0, 1]).all():
        raise ValueError("need unique transaction IDs and complete binary outcomes")
    # Predeclared fixture only: never inspect held-out outcomes to select the feature set.
    control = csv is not None and hashlib.sha256(Path(csv).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == CONTROL_SHA256
    source = "legacy_control" if control else "local_csv" if csv else "synthetic_sessions"
    if sample_frac < 1:
        users = df.user_id.drop_duplicates().sample(frac=sample_frac, random_state=seed)
        df = df[df.user_id.isin(users)].reset_index(drop=True)
    digest = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    y = df.fraud_label.to_numpy(dtype=int)
    masks, windows = partitions(df.timestamp, y, delay_days, control)
    frame, events, _ = build_offline(df)
    _, _, _, static = fit(frame[STATIC_FEATURES], y, masks, budget, seed)
    anomaly = AnomalyModel().fit(frame[masks["train"]])
    frame["anomaly_score"] = anomaly.transform(frame)
    features = MODEL_FEATURES if control else DYNAMIC_FEATURES
    booster, calibrator, risk, test = fit(frame[features], y, masks, budget, seed, constraints=constraints)
    graph_test = None
    if not control:
        _, _, _, graph_test = fit(frame[GRAPH_CHALLENGER], y, masks, budget, seed)
    engine = RuleEngine(rules_path, allowed_fields=RULE_CONTEXT_FIELDS)
    th = engine.thresholds
    te = masks["test"]
    gold = y[te]
    decisions = []
    for i, p in zip(np.flatnonzero(te), risk):
        context = {**events[i].model_dump(), **frame.iloc[i].to_dict(), "model_probability": float(p)}
        decisions.append(decide(float(p), th, engine.evaluate(context)))
    report = dict(
        source=source, dataset_sha256=digest, sample_frac=sample_frac, seed=seed, lag_days=delay_days,
        rows={k: v["rows"] for k, v in windows.items()}, windows=windows,
        history_only_rows=int(len(df) - sum(m.sum() for m in masks.values())),
        test_fraud_rate=round(float(gold.mean()), 5), test=test, static_model=static, graph_challenger=graph_test,
        baseline_failed_7d_eq_4=threshold_metrics(gold, df.failed_transaction_count_7d.to_numpy()[te] == 4),
        thresholds={name: dict(threshold=value, **threshold_metrics(gold, risk >= value))
                    for name, value in th.model_dump().items()},
        decision_engine=dict(distribution={d: decisions.count(d) for d in ("ALLOW", "STEP_UP", "REVIEW", "BLOCK")},
                             flagged_vs_label=threshold_metrics(gold, np.array(decisions) != "ALLOW")),
        caveat="Legacy synthetic label control only." if control else
               "Replay only. No production effectiveness or causal lift claim. Test labels assumed fully mature.")
    model_dir = Path(out) / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_dir / "lgbm.txt"))
    anomaly.save(model_dir / "anomaly.joblib")
    joblib.dump(calibrator, model_dir / "calibrator.joblib")
    files = {name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
             for name in ("lgbm.txt", "anomaly.joblib", "calibrator.joblib")}
    if source == "synthetic_sessions":
        from rag.case_store import case_from_event
        examples = [case_from_event(events[i], 1, "history", events[i].timestamp + timedelta(days=delay_days))
                    for i in np.flatnonzero(masks["train"] & (y == 1))[:2000]]
        (model_dir / "training_cases.json").write_text(json.dumps(examples))
    meta = dict(version=VERSION, features=features, source=source, dataset_sha256=digest,
                lightgbm_version=lgb.__version__, model_sha256=files,
                serving_from=windows["test"]["start"], review_above=test["shadow_queue"]["cutoff"],
                delay_days=delay_days)
    (model_dir / "feature_meta.json").write_text(json.dumps(meta, indent=2))
    (Path(out) / "eval_report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="canonical labelled CSV (default: seeded synthetic sessions)")
    parser.add_argument("--out", type=Path, default=settings.ARTIFACTS_DIR)
    parser.add_argument("--sample-frac", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay-days", type=int, default=7)
    parser.add_argument("--budget", type=float, default=.02, help="shadow review fraction on the policy window")
    parser.add_argument("--min-precision", type=float, help="minimum precision for an offline review recommendation (0–1)")
    parser.add_argument("--max-fpr", type=float, help="maximum false-positive rate for the offline recommendation (0–1)")
    args = parser.parse_args(argv)
    print(json.dumps(train(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
