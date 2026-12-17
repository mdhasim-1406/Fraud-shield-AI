"""External synthetic drift replay. Run: python -m scripts.benchmark_drift /path/to/seed0

Input: https://huggingface.co/datasets/thanatchon36/fraud-synth-bench/tree/ac1723e0661fbf380d6e7aa2998b9d8ad5654827/data/small_long_drift
Requires a Parquet reader (e.g. pyarrow). Exercises shared components, not the HTTP endpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.graph_features import EntityGraph
from features.velocity_store import InMemoryVelocityStore
from models.train import fit, threshold_metrics


def replay(tx):
    store, graph = InMemoryVelocityStore(), EntityGraph()
    for x in tx.itertuples(index=False):
        account, when = str(x.account_id), x.timestamp.to_pydatetime()
        e = dict(user_id=account, timestamp=when, location=x.country, merchant_category=x.mcc)
        if pd.notna(x.device_id):
            e["device_id"] = str(int(x.device_id))
        features = store.features(account, when, x.amount)
        links = graph.features(e, advisory=False)
        yield {**features, **{k: v for k, v in links.items() if k not in
                              ("graph_attr_fraud_density", "entity_terminal_other_users_1h")}}
        store.record(account, when, x.amount)
        graph.observe(e)


def benchmark(root: Path):
    tx = pd.read_parquet(root / "transactions.parquet")
    labels = pd.read_parquet(root / "labels.parquet")
    tx = tx.sort_values(["timestamp", "tx_id"]).reset_index(drop=True)
    if not tx.tx_id.is_unique or not labels.tx_id.is_unique or len(tx) != len(labels):
        raise ValueError("one label required per transaction")
    labels = labels.set_index("tx_id").loc[tx.tx_id].reset_index()
    day = (tx.timestamp - tx.timestamp.min().normalize()).dt.days.to_numpy()
    freeze = tx.timestamp.min().normalize() + pd.Timedelta(days=54)
    # Freeze before the shift. Leave a 32-day maturation gap; only confirmed positives known
    # at freeze are available. Unreported fraud stays negative. Queue sizing needs no labels.
    masks = dict(train=day < 11, tune=(day >= 11) & (day < 16), calibrate=(day >= 16) & (day < 22),
                 policy=(day >= 45) & (day < 54), test=day >= 54)
    y = (labels.observed_label.eq(1) & (labels.label_available_at < freeze)).to_numpy(dtype=int)
    test = masks["test"]
    if day.max() != 89 or any(len(np.unique(y[masks[p]])) != 2 for p in ("train", "tune", "calibrate")):
        raise ValueError("expected a 90-day benchmark with both observed classes in fitting windows")
    # fit uses test targets only for final metrics, never to fit, calibrate or size the queue.
    y[test] = labels.loc[test, "is_fraud"].to_numpy()
    x = tx[["amount", "channel", "country", "mcc"]].copy()
    for name in ("channel", "country", "mcc"):
        x[name] = pd.Categorical(x[name], categories=x.loc[masks["train"], name].astype(str).unique())
    x["hour"] = tx.timestamp.dt.hour
    x["weekend"] = tx.timestamp.dt.dayofweek >= 5
    history = pd.DataFrame.from_records(replay(tx))
    velocity = history.drop(columns=history.filter(regex=r"^(graph_|entity_)").columns)
    report = dict(rows=len(tx), holdout=int(test.sum()), frauds=int(y[test].sum()),
                  freeze=freeze.isoformat(), fitting_rows=int((day < 22).sum()),
                  visible_fitting_positives=int(y[day < 22].sum()))
    for name, frame in (("static", x), ("velocity", x.join(velocity)), ("velocity_plus_graph", x.join(history))):
        _, _, risk, metrics = fit(frame, y, masks, .02, 42)
        # Diagnostic, not an online cap: allocate floor(2% * daily volume) to every model.
        # Equal scores are broken by event order. The separate deployment cutoff comes from policy.
        flags = np.zeros(len(risk), dtype=bool)
        for d in np.unique(day[test]):
            ids = np.flatnonzero(day[test] == d)
            flags[ids[np.argsort(-risk[ids], kind="stable")[:len(ids) // 50]]] = True
        report[name] = dict(average_precision=metrics["pr_auc"], fixed_daily=threshold_metrics(y[test], flags),
                            frozen_threshold=metrics["shadow_queue"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed_dir", type=Path)
    print(json.dumps(benchmark(parser.parse_args().seed_dir), indent=2))
