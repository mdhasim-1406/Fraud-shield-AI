import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml

from config import settings
from rules.engine import (RuleEngine, RuleSpec, RuleSyntaxError, Thresholds, append_rule, backtest_rule,
                          compile_condition, decide, model_tier)

TODAY = date(2026, 12, 14)
THRESHOLDS = {"step_up": 0.3, "review": 0.6, "block": 0.9}


def rule(**kw):
    base = dict(id="T1", name="t", condition="transaction_amount > 1000", action="BLOCK", mode="ACTIVE",
                owner="qa", expires_at="2030-01-01", priority=10)
    base.update(kw)
    return base


def write_rules(path: Path, rules, thresholds=THRESHOLDS):
    path.write_text(yaml.safe_dump({"version": 1, "decision_thresholds": thresholds, "rules": rules}))


def engine_for(tmp_path, rules):
    p = tmp_path / "rules.yaml"
    write_rules(p, rules)
    return RuleEngine(p, today=lambda: TODAY)


CTX = {"transaction_amount": 5000.0, "account_balance": 5200.0, "card_age": 10, "ip_address_flag": 1,
       "authentication_method": "PIN", "failed_transaction_count_7d": 1, "risk_score": None,
       "model_probability": 0.1, "anomaly_score": 0.9}


@pytest.mark.parametrize("expr", [
    "__import__('os').system('id')", "transaction_amount.__class__", "open('x')",
    "[x for x in card_age]", "lambda: 1", "transaction_amount if card_age else 0", "secret_field > 1",
    "transaction_amount ** 2 > 1",
])
def test_unsafe_or_unknown_expressions_are_rejected(expr):
    with pytest.raises(RuleSyntaxError):
        compile_condition(expr)


def test_expression_semantics():
    assert compile_condition("transaction_amount > 0.9 * account_balance and card_age < 30")(CTX)
    assert compile_condition("authentication_method in ['PIN', 'Password'] and not ip_address_flag == 0")(CTX)
    assert not compile_condition("risk_score > 0.5")(CTX)  # None never matches
    assert not compile_condition("transaction_amount / account_balance > 2")(dict(CTX, account_balance=0))
    with pytest.raises(KeyError):
        compile_condition("card_age > 1")({})


def test_active_block(tmp_path):
    ev = engine_for(tmp_path, [rule()]).evaluate(CTX)
    assert ev.action == "BLOCK" and [h.id for h in ev.active_hits] == ["T1"]
    assert decide(0.01, Thresholds(**THRESHOLDS), ev) == "BLOCK"


def test_step_up_trigger(tmp_path):
    eng = engine_for(tmp_path, [rule(id="S1", action="STEP_UP", condition="card_age < 30")])
    assert decide(0.05, eng.thresholds, eng.evaluate(CTX)) == "STEP_UP"


def test_shadow_mode_does_not_affect_decision(tmp_path):
    eng = engine_for(tmp_path, [rule(id="SH", mode="SHADOW")])
    ev = eng.evaluate(CTX, tx_id="TX1")
    assert ev.action is None and [h.id for h in ev.shadow_hits] == ["SH"]
    assert decide(0.05, eng.thresholds, ev) == "ALLOW"
    assert list(eng.shadow_log) == [{"transaction_id": "TX1", "rule_id": "SH", "action": "BLOCK"}]


def test_expired_rule_ignored(tmp_path):
    ev = engine_for(tmp_path, [rule(expires_at="2026-12-13")]).evaluate(CTX)
    assert ev.action is None and ev.skipped_expired == ["T1"]


def test_rules_cannot_downgrade_model_and_priority_order(tmp_path):
    eng = engine_for(tmp_path, [rule(id="A", action="ALLOW", priority=1), rule(id="B", action="REVIEW", priority=99)])
    ev = eng.evaluate(CTX)
    assert [h.id for h in ev.active_hits] == ["B", "A"]
    assert decide(0.95, eng.thresholds, ev) == "BLOCK"


@pytest.mark.parametrize("p,tier", [(0.0, "ALLOW"), (0.29, "ALLOW"), (0.3, "STEP_UP"), (0.6, "REVIEW"),
                                    (0.89, "REVIEW"), (0.9, "BLOCK"), (1.0, "BLOCK")])
def test_model_tiers(p, tier):
    assert model_tier(p, Thresholds(**THRESHOLDS)) == tier


def test_anomaly_score_alone_cannot_be_active_blocker(tmp_path):
    allowed = {"anomaly_score", "transaction_amount"}
    with pytest.raises(RuleSyntaxError):
        RuleSpec(**rule(condition="anomaly_score > 0.8")).compiled(allowed)
    RuleSpec(**rule(condition="anomaly_score > 0.8", mode="SHADOW")).compiled(allowed)
    RuleSpec(**rule(condition="anomaly_score > 0.8 and transaction_amount > 10")).compiled(allowed)


def test_invalid_files_rejected(tmp_path):
    p = tmp_path / "r.yaml"
    for bad in ([rule(), rule()], [rule(action="NUKE")], [rule(mode="DRAFT")], [rule(owner="")]):
        write_rules(p, bad)
        with pytest.raises(ValueError):
            RuleEngine(p)
    write_rules(p, [rule()], thresholds={"step_up": 0.7, "review": 0.6, "block": 0.9})
    with pytest.raises(ValueError):
        RuleEngine(p)


def test_hot_reload_and_bad_edit_keeps_last_good(tmp_path):
    eng = engine_for(tmp_path, [rule()])
    write_rules(eng.path, [rule(action="REVIEW")])
    os.utime(eng.path, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert eng.evaluate(CTX).action == "REVIEW" and eng.last_reload_error is None
    eng.path.write_text("rules: [this is: not valid")
    os.utime(eng.path, ns=(time.time_ns(), time.time_ns() + 2 * 10**9))
    assert eng.evaluate(CTX).action == "REVIEW"
    assert eng.last_reload_error


def test_backtest_reports_precision_recall_fpr():
    df = pd.DataFrame({"transaction_amount": [10, 2000, 3000, 50, 5000], "fraud_label": [0, 1, 0, 0, 1]})
    res = backtest_rule(RuleSpec(**rule()), df)
    assert (res["tp"], res["fp"], res["fn"], res["tn"]) == (2, 1, 0, 2)
    assert res["precision"] == 0.6667 and res["recall"] == 1.0 and res["fpr"] == 0.3333


def test_append_rule_validates_and_persists(tmp_path):
    eng = engine_for(tmp_path, [rule()])
    append_rule(eng.path, RuleSpec(**rule(id="T2", mode="SHADOW")), eng.allowed)
    assert [r["id"] for r in yaml.safe_load(eng.path.read_text())["rules"]] == ["T1", "T2"]
    with pytest.raises(ValueError):
        append_rule(eng.path, RuleSpec(**rule(id="T2")), eng.allowed)  # duplicate id
    with pytest.raises(RuleSyntaxError):
        append_rule(eng.path, RuleSpec(**rule(id="T3", condition="nope > 1")), eng.allowed)


def test_shipped_rules_file_is_valid_and_backtests_on_dataset():
    from schema import load_dataset
    eng = RuleEngine(settings.RULES_PATH)
    assert {s.id for s in eng.specs} >= {"R001", "R002"}
    df = load_dataset(settings.DATASET_PATH).head(5000)
    res = backtest_rule(next(s for s in eng.specs if s.id == "R001"), df)
    assert res["precision"] == 1.0  # R001 encodes half of the synthetic label generator (see CLAUDE.md)


def test_anomaly_guard_catches_or_bypass_but_allows_real_conjunction():
    allowed = {"anomaly_score", "transaction_amount"}
    with pytest.raises(RuleSyntaxError):
        RuleSpec(**rule(condition="anomaly_score > 0.8 or transaction_amount > 1e12")).compiled(allowed)
    RuleSpec(**rule(condition="anomaly_score > 0.8 and transaction_amount > 1000")).compiled(allowed)


def test_negation_over_missing_data_does_not_match():
    assert not compile_condition("not risk_score > 0.5")(CTX)  # risk_score is None: unknown, not a match
    assert not compile_condition("not (risk_score > 0.5 and card_age < 30)")(CTX)
    assert compile_condition("not risk_score > 0.5 or card_age < 30")(CTX)  # a known True still wins


def test_deleted_rules_file_keeps_last_good_rules(tmp_path):
    eng = engine_for(tmp_path, [rule()])
    eng.path.unlink()
    assert eng.evaluate(CTX).action == "BLOCK" and "FileNotFoundError" in eng.last_reload_error
