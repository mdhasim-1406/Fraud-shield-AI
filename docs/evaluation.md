# Evaluating FraudShield

[Setup](../README.md) · [What the API scores](architecture.md)

**Question:** if analysts can review only a small fraction of transactions, which model finds more fraud without increasing their queue? Report the number flagged, true positives, false alarms and missed cases alongside average precision (AP). High AP alone does not pick the best cutoff.

## 1. Reproduce the default run

From the activated environment:

```bash
python -m models.train --seed 42 --delay-days 7 --budget 0.02
python -m json.tool artifacts/eval_report.json
```

`python -m models.train` generates seeded **synthetic** sessions with overlapping benign and compromised behavior. It orders events by time, holds equal timestamps together, and uses separate fit, early-stop, calibration, queue-sizing and final test windows. A configurable seven-day outcome lag leaves recent rows as history, not labelled examples. Test outcomes must be mature. Threats and review costs vary by deployment; these are demonstrations, not operating guarantees.

The [training report](../models/train.py) compares a transaction-only model, the default behavioral score, a graph challenger and a simple rule. `pr_auc` means average precision (AP). `shadow_queue` freezes a cutoff using the sizing window; the test queue size can change. `retrospective_top_k` is an equal-count ranking diagnostic, not a live cap. For an approved canonical labelled CSV, use `python -m models.train --csv /private/events.csv --out /private/run --delay-days 14`; imported records are not automatically indexed as cases.

On the default generated sessions, 166 of 8,708 test events were positive. At the same **174** retrospective reviews across the entire holdout:

| Report key | Inputs | AP | Found | False alarms | Missed |
|---|---|---:|---:|---:|---:|
| `static_model` | Transaction only | 0.03256 | 10 | 164 | 156 |
| `test` | Add prior activity and anomaly score | 0.11360 | 33 | 141 | 133 |
| `graph_challenger` | Also add graph features | 0.15334 | 36 | 138 | 130 |

Do not confuse these counts with `decision_engine`, which includes ACTIVE rules. The local graph advantage did not hold on the independent replay below.

### Check for shortcuts

The bundled 50,000-row CSV is a **negative control**. Its target equals `failed_transaction_count_7d == 4 OR risk_score > 0.85` on every row. Only the control model retains the failed-count shortcut; the upstream score is never a model input. To audit or reproduce it separately:

```bash
python scripts/audit_and_prepare.py
python -m models.train --csv synthetic_fraud_dataset.csv --out artifacts/control
```

## 2. Replay external synthetic drift

The [external benchmark](https://huggingface.co/datasets/thanatchon36/fraud-synth-bench/tree/ac1723e0661fbf380d6e7aa2998b9d8ad5654827/data/small_long_drift) exercises the shared history and fitting code with a different schema, not the HTTP service. Its graph comparison uses available device and category links, not the additional confirmed-account alerts. For each of seeds 0–4, place `transactions.parquet` and `labels.parquet` in separate local folders named `seed0` through `seed4`. In a uv environment without pip, use `uv pip install pyarrow==26.0.1` instead of the pip line below:

```bash
mkdir -p artifacts
python -m pip install pyarrow==26.0.1
# Replace this with the directory containing seed0 through seed4.
root=/path/to/small_long_drift
for seed in 0 1 2 3 4; do
  python -m scripts.benchmark_drift "$root/seed$seed" > "artifacts/drift-$seed.json"
done
```

[Replay protocol](../scripts/benchmark_drift.py): days 0–10 fit the model, 11–15 select the stopping point, and 16–21 calibrate. Count a positive only if observed before the day-54 freeze; unreported fraud remains negative in fitting. Days 45–53 size the queue without using labels. Evaluate against full synthetic outcomes on days 54–89. The last 36 days hold 398,918 of 989,249 events, including 2,001 frauds. At a fixed daily review budget of 2% rounded down (7,889 reviews per model), the five runs gave:

| Inputs | Mean AP | Fraud found | False alarms |
|---|---:|---:|---:|
| Transaction only | 0.018400 | 212 | 7,677 |
| + prior velocity | 0.110794 | 564 | 7,325 |
| + velocity and graph | 0.103824 | 507 | 7,382 |

Average `average_precision` across runs; sum `fixed_daily.tp` and `fixed_daily.fp`. Daily ranking uses floor(2% × day volume), breaking ties by event order. Velocity caught more fraud than the static baseline in all five runs. Graph additions lost three, tied once and won once, so they stay advisory. The live-style frozen velocity cutoff, unlike retrospective ranking, flagged 6,916 events and found 543 frauds. These runs informed model selection: a new untouched cohort is needed before promotion.

## 3. Test historical anonymized card data

Run [the historical benchmark](../scripts/benchmark_worldline.py) using `python scripts/benchmark_worldline.py /private/creditcard.csv` with the ULB/Worldline data described by the [TensorFlow imbalanced-data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). Out of 284,807 transactions, the final 56,962 had 75 frauds. A cutoff sized earlier for about 0.5% review yielded 61/75 in 258 flags for LightGBM (AP 0.7672), and 63/75 in 290 flags for logistic regression (AP 0.6121). There are no stable customer IDs or outcome timestamps here. This is a separate tabular comparison, **not** validation of behavioral scoring or live payments.

Split by time at the 50th, 65th and 80th percentiles for fitting, calibration, policy and test. The frozen cutoffs produced **different** workloads. Logistic regression found two extra frauds but required 32 more reviews. Neither the model ranking nor the cutoff transfers directly to the local simulator.

## Before changing the default

Keep raw data outside the checkout. Record the source revision, input checksum, time windows, outcome delay and review budget. Compare identical time periods with complete outcomes, include subgroup errors and latency, and reserve a new untouched period after selecting a model. Do not use traffic from `simulation_manager.py` as performance evidence.

Background: [delayed labels](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html) and [point-in-time joins](https://github.com/feast-dev/feast/blob/master/docs/getting-started/concepts/point-in-time-joins.md).
