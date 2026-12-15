"""Calibration for synthetic runs with missing reviews and sparse observations."""

from dataclasses import dataclass

import pytest

from axiom_encode import EncodingRun, ReviewResult, ReviewResults, compute_calibration


@dataclass
class RecentRuns:
    runs: list[EncodingRun]

    def get_recent_runs(self, limit: int) -> list[EncodingRun]:
        return self.runs[:limit]


@pytest.fixture
def mixed_runs():
    passing = ReviewResults(
        reviews=[
            ReviewResult(reviewer="A", passed=True),
            ReviewResult(reviewer="B", passed=True),
        ],
        policyengine_match=0.0,
    )
    failing = ReviewResults(reviews=[ReviewResult(reviewer="A", passed=False)])
    return RecentRuns(
        [
            EncodingRun(review_results=passing),
            EncodingRun(),
            EncodingRun(review_results=failing),
        ]
    )


def test_zero_item_reviews_use_pass_flags_and_skip_unreviewed_runs(mixed_runs):
    snapshot = compute_calibration(mixed_runs, min_samples=2)

    assert snapshot.total_runs == 2
    assert snapshot.pass_rate == 0.5
    assert set(snapshot.metrics) == {"A"}
    metric = snapshot.metrics["A"]
    assert metric.n_samples == 2
    assert metric.predicted_mean == 1.0
    assert metric.actual_mean == 0.5
    assert metric.bias == 0.5
    assert metric.mse == 0.5
    assert metric.mae == 0.5


def test_one_sample_admits_second_reviewer_and_zero_oracle_score(mixed_runs):
    snapshot = compute_calibration(mixed_runs, min_samples=1)

    assert set(snapshot.metrics) == {"A", "B", "policyengine_match"}
    second = snapshot.metrics["B"]
    assert second.n_samples == 1
    assert second.predicted_mean == 1.0
    assert second.actual_mean == 1.0
    oracle = snapshot.metrics["policyengine_match"]
    assert oracle.n_samples == 1
    assert oracle.predicted_mean == 1.0
    assert oracle.actual_mean == 0.0


def test_all_unreviewed_runs_give_an_empty_snapshot():
    runs = RecentRuns([EncodingRun(), EncodingRun()])

    snapshot = compute_calibration(runs, min_samples=1)

    assert snapshot.total_runs == 0
    assert snapshot.pass_rate == 0.0
    assert snapshot.metrics == {}


def test_checklist_fraction_determines_score_even_when_review_fails():
    review = ReviewResult(reviewer="A", passed=False, items_checked=4, items_passed=3)
    run = EncodingRun(review_results=ReviewResults(reviews=[review]))

    snapshot = compute_calibration(RecentRuns([run]), min_samples=1)

    assert snapshot.pass_rate == 0.0
    assert snapshot.metrics["A"].actual_mean == 0.75
