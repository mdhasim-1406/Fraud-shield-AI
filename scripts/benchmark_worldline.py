"""Small historical tabular benchmark. Input CSV is supplied privately by the caller."""
import argparse
import json

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

@threadpool_limits.wrap(limits=1, user_api="blas")
def benchmark(csv):
    cols = ["Time", "Amount", "Class", *(f"V{i}" for i in range(1, 29))]
    data = pd.read_csv(csv, usecols=cols).sort_values("Time", kind="stable")
    if set(data.Class) != {0, 1} or data.isna().any().any() or (data.Amount < 0).any():
        raise ValueError("expected complete transactions, nonnegative amounts and binary labels")
    t = data.pop("Time").to_numpy()
    y = data.pop("Class").to_numpy()
    data["Amount"] = np.log1p(data["Amount"])
    x = data.to_numpy(dtype=np.float64)
    q1, q2, q3 = np.quantile(t, [.5, .65, .8])
    tr, cal, val, te = t < q1, (t >= q1) & (t < q2), (t >= q2) & (t < q3), t >= q3
    if any(len(np.unique(y[m])) != 2 for m in (tr, cal, val, te)):
        raise ValueError("every chronological window must contain both outcomes")
    out = {"scope": "historical tabular only; no identity, label-arrival, or live validation",
           "rows": len(t), "frauds": int(y.sum()), "split_rows_frauds": {n: [int(m.sum()), int(y[m].sum())] for n, m in zip(("train", "calibrate", "policy", "test"), (tr, cal, val, te))},
           "test_random_ap": float(y[te].mean()), "policy_review_share": .005}
    for name, model in {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42)),
        "lightgbm": LGBMClassifier(n_estimators=140, learning_rate=.04, num_leaves=15, min_child_samples=100, reg_lambda=1, random_state=42, n_jobs=2, verbosity=-1),
    }.items():
        model.fit(pd.DataFrame(x[tr]), y[tr])
        raw = np.clip(model.predict_proba(pd.DataFrame(x))[:, 1].astype(np.float64), 1e-8, 1 - 1e-8)
        logit = np.log(raw / (1 - raw)).reshape(-1, 1)
        prob = LogisticRegression(alpha=1e-4).fit(logit[cal], y[cal]).predict_proba(logit)[:, 1]
        cutoff = np.quantile(raw[val], .995, method="higher")
        flag_val, flag = raw[val] >= cutoff, raw[te] >= cutoff
        actual = y[te].astype(bool)
        out[name] = {"average_precision": float(average_precision_score(actual, prob[te])),
                     "brier": float(brier_score_loss(actual, prob[te])), "policy_review_share_actual": float(flag_val.mean()),
                     "test_review_share": float(flag.mean()), "flagged": int(flag.sum()),
                     "fraud_found": int((flag & actual).sum()), "fraud_total": int(actual.sum()),
                     "precision": float(actual[flag].mean()) if flag.any() else 0., "recall": float(flag[actual].mean()),
                     "false_positive_rate": float(flag[~actual].mean())}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    print(json.dumps(benchmark(parser.parse_args().csv), indent=2))
