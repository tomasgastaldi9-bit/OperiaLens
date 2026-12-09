import json

import numpy as np

from operia.dataset import FIELDS
from operia.ranking_audit import OUT, ranking_metrics
from operia.ranking_experiment import delta, match, policy_table, risk_curve


def fixture():
    values = dict.fromkeys(FIELDS)
    return dict(
        documents=[dict(id="a", profile="clean", values={**values, "total": "2.00"}),
                   dict(id="b", profile="rotation", values={**values, "tax": "1.00"})],
        metadata=[dict(image_id="a", field="total"), dict(image_id="a", field="total")],
        y=[0, 1],
    )


def test_rank_metrics_include_no_candidate_pages():
    table = fixture()
    result = ranking_metrics(table, {("a", "total"): [(.8, 0, "3.00"), (.7, 1, "2.00")]})["overall"]
    assert result["top3_accuracy"] == .5
    assert result["top3_given_positive"] == 1
    assert result["top1_given_positive"] == 0
    assert result["mrr"] == .25
    assert result["mrr_given_positive"] == .5


def test_hybrid_never_replaces_rule_and_curve_uses_exact_prefix():
    table = fixture()
    rule = {("a", "total"): (.5, 1, "2.00")}
    ranking = {("a", "total"): [(.98, 0, "3.00"), (.8, 1, "2.00")]}
    selected, trials = policy_table(ranking, table, rule)
    assert not selected["qualified"]
    assert all(r["predictions"] == 0 for r in trials)
    curve = risk_curve(table, ranking, rule)
    assert len(curve) == 1
    assert curve[0]["coverage"] == 1/14
    both = match(curve, {"predicted": 1, "evidence": {"precision": 1.}})
    assert both["equal_coverage"]["evidence_correct"] == 1
    assert delta(rule, rule, table["y"])["changed"] == 0


def test_published_predictions_use_all_documents_and_preserve_rule_answers():
    reports = json.loads((OUT / "diagnostic_validation.json").read_text())
    methods = reports["methods"]
    assert all(m["document"]["overall"]["documents"] == 100 for m in methods.values())
    assert len({m["document"]["overall"]["evidence_ceiling"] for m in methods.values()}) == 1
    assert methods["hybrid"]["changes"]["changed"] == 0
    assert methods["hybrid"]["changes"]["removed"] == 0
    historical = methods["original_logistic"]["document"]
    np.testing.assert_allclose(historical["macro_value_f1"], .5675100499903517)
    grid = json.loads((OUT / "training_grid.json").read_text())
    for run in grid["runs"]:
        assert len(run["folds"]) == 5
        assert sum(f["held_documents"] for f in run["folds"]) == 400
        assert all(set(f["fit_families"]).isdisjoint(f["held_families"]) for f in run["folds"])
