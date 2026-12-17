import numpy as np
import pandas as pd
import pytest

from models.policy import ReviewConstraints
from models.train import PHASES, fit, threshold_metrics


def test_cutoff_maximizes_recall_under_all_three_constraints():
    risk, truth = [.98, .95, .88, .82, .7, .61, .4, .2], [1, 0, 1, 1, 0, 1, 0, 0]
    assert ReviewConstraints(.5, .75, .25).select(risk, truth)["cutoff"] == .82
    assert ReviewConstraints(.4, .6, .25).select(risk, truth)["cutoff"] == .88
    assert ReviewConstraints(.5, .8, .25).select(risk, truth)["cutoff"] == .98
    assert ReviewConstraints(.5, .5, .24).select(risk, truth)["cutoff"] == .98


def test_equal_scores_are_atomic_and_equal_recall_uses_fewer_alerts():
    assert ReviewConstraints(.25, .5, 1).select([.9, .9, .4, .1], [1, 0, 1, 0])["cutoff"] is None
    assert ReviewConstraints(.5, .5, 1).select([.9, .9, .4, .1], [1, 0, 1, 0])["cutoff"] == .9
    assert ReviewConstraints(.75).select([.9, .8, .7, .6], [1, 0, 0, 1])["cutoff"] == .9


@pytest.mark.parametrize("scores,labels,reason", [
    ([.9, .8], [0, 1], "no_nonempty_threshold_meets_constraints"),
    ([.9, .7], [0, 0], "no_positives"),
    ([.9, .7], [1, 1], "no_negatives"),
    ([], [], "empty_policy"),
])
def test_unavailable_is_explicit_not_a_zero_alert_win(scores, labels, reason):
    selected = ReviewConstraints(.5, min_precision=1).select(scores, labels)
    assert selected["status"] == "unavailable" and selected["reason"] == reason and selected["cutoff"] is None


@pytest.mark.parametrize("args", [(1,), (0,), (.02, 1.1), (.02, None, -.1), (.02, float("nan"))])
def test_invalid_constraints_are_rejected(args):
    with pytest.raises(ValueError):
        ReviewConstraints(*args)


@pytest.mark.parametrize("scores,labels", [([.9], [0, 1]), ([1.1], [0]), ([.9], [2]), ([float("nan")], [0])])
def test_bad_policy_data_is_rejected(scores, labels):
    with pytest.raises(ValueError):
        ReviewConstraints(.02).select(scores, labels)


def test_default_is_unchanged_and_holdout_labels_cannot_change_cutoff():
    n = 200
    y = np.tile([0, 1], len(PHASES) * n // 2)
    frame = pd.DataFrame({"signal": y + np.sin(np.arange(len(y))) / 10})
    masks = {phase: np.arange(len(y)) // n == i for i, phase in enumerate(PHASES)}
    constraints = ReviewConstraints(.6, min_precision=.8, max_fpr=.1)
    _, _, _, default = fit(frame, y, masks, constraints.budget, 42)
    _, _, prob, first = fit(frame, y, masks, constraints.budget, 42, constraints=constraints)
    changed = y.copy()
    changed[masks["test"]] ^= 1
    _, _, _, second = fit(frame, changed, masks, constraints.budget, 42, constraints=constraints)
    original, counterfactual = first["constrained_review"], second["constrained_review"]
    assert original["cutoff"] is not None and original["cutoff"] == counterfactual["cutoff"]
    assert original["policy"] == counterfactual["policy"] and original["holdout"] != counterfactual["holdout"]
    test = masks["test"]
    assert original["holdout"] == threshold_metrics(y[test], prob >= original["cutoff"])
    assert "constrained_review" not in default and default["shadow_queue"] == first["shadow_queue"]


def test_empty_alert_precision_is_undefined():
    assert threshold_metrics(np.array([0, 1]), np.array([False, False]))["precision"] is None
