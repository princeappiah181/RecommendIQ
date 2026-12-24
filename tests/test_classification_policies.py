"""Tests for fixed cold-start routing and paired probability-loss uncertainty."""

import numpy as np
import pytest
import sklearn

from src.models.classification_policies import (
    POLICY_NAMES,
    paired_probability_bootstrap,
    policy_predictions,
    verify_source,
)
from src.models.dataset import FEATURE_COLUMNS


def context_fixture():
    return {
        "user_is_cold": np.array([0, 1, 0, 1]),
        "movie_is_cold": np.array([0, 0, 1, 1]),
        "clf_movie_rate_shrunk": np.array([0.4, 0.6, 0.5, 0.5]),
        "clf_user_movie_average": np.array([0.3, 0.55, 0.6, 0.5]),
        "clf_global_rate": np.full(4, 0.5),
    }


def test_routing_for_each_cold_start_cohort():
    direct = np.array([0.1, 0.2, 0.3, 0.4])
    result = policy_predictions(direct, context_fixture())
    assert tuple(result) == POLICY_NAMES
    np.testing.assert_array_equal(result["direct_xgboost"], direct)
    np.testing.assert_array_equal(result["cold_user_movie_rate"], [0.1, 0.6, 0.3, 0.5])
    np.testing.assert_array_equal(
        result["cold_user_movie_average"], [0.1, 0.55, 0.3, 0.5]
    )
    np.testing.assert_array_equal(result["both_cold_global_rate"], [0.1, 0.2, 0.3, 0.5])
    np.testing.assert_array_equal(
        result["cold_user_warm_movie_rate"], [0.1, 0.6, 0.3, 0.4]
    )
    np.testing.assert_array_equal(direct, [0.1, 0.2, 0.3, 0.4])


@pytest.mark.parametrize("flag", ["user_is_cold", "movie_is_cold"])
def test_invalid_flags_rejected(flag):
    context = context_fixture()
    context[flag][0] = 2
    with pytest.raises(ValueError, match="Cold-start"):
        policy_predictions(np.full(4, 0.5), context)


def test_invalid_fallback_probability_rejected():
    context = context_fixture()
    context["clf_global_rate"][0] = 1.1
    with pytest.raises(ValueError, match="probabilities"):
        policy_predictions(np.full(4, 0.5), context)


def test_identical_probability_bootstrap_is_zero():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0.2, 0.8, 0.4, 0.6, 0.9])
    users = np.array([1, 1, 1, 2, 3])
    result = paired_probability_bootstrap(y, p, p, users, repetitions=100)
    for metric in ("log_loss", "brier_score"):
        assert all(value == 0 for value in result[metric].values())


def test_bootstrap_sign_and_reproducibility():
    y = np.array([0, 1, 0, 1, 1])
    base = np.full(5, 0.5)
    p = np.where(y == 1, 0.9, 0.1)
    users = np.array([1, 1, 1, 2, 3])
    result = paired_probability_bootstrap(y, base, p, users, repetitions=100)
    repeated = paired_probability_bootstrap(y, base, p, users, repetitions=100)
    assert result == repeated
    assert result["log_loss"]["delta"] == pytest.approx(-np.log(0.9) + np.log(0.5))
    assert result["log_loss"]["ci95_upper"] < 0
    assert result["brier_score"]["delta"] == pytest.approx(-0.24)


@pytest.mark.parametrize(
    "users",
    [np.array([1, 1]), np.array([1, 2, 3])],
)
def test_invalid_user_population_rejected(users):
    with pytest.raises(ValueError):
        paired_probability_bootstrap(
            np.array([0, 1]),
            np.array([0.5, 0.5]),
            np.array([0.1, 0.9]),
            users,
            repetitions=100,
        )


def test_noninteger_user_ids_rejected():
    with pytest.raises(TypeError, match="integers"):
        paired_probability_bootstrap(
            np.array([0, 1]),
            np.array([0.5, 0.5]),
            np.array([0.1, 0.9]),
            np.array([1.5, 2.5]),
            repetitions=100,
        )


def test_finite_bootstrap_with_extreme_probabilities():
    result = paired_probability_bootstrap(
        np.array([0, 1]),
        np.array([0.5, 0.5]),
        np.array([1.0, 0.0]),
        np.array([1, 2]),
        repetitions=100,
    )
    assert np.isfinite(result["log_loss"]["delta"])
    assert result["log_loss"]["delta"] > 0


def test_source_validation_rejects_different_sample_or_threshold():
    metadata = {
        "sample_percentage": 10,
        "seed": 42,
        "validation_rows": 4,
        "feature_manifest_sha256": "feature_hash",
        "dataset_audit_sha256": "audit_hash",
    }
    source = {
        **metadata,
        "status": "passed",
        "task": "classification",
        "evaluation_partition": "validation",
        "test_evaluated": False,
        "feature_columns": list(FEATURE_COLUMNS),
        "baseline": {"report_sha256": "baseline_hash"},
        "classification_threshold": 0.5,
        "calibration_bins": 10,
        "scikit_learn_version": sklearn.__version__,
    }
    config = {"threshold": 0.5, "calibration_bins": 10}
    verify_source(source, metadata, config, "baseline_hash")
    for key, value in (
        ("seed", 1),
        ("test_evaluated", True),
        ("classification_threshold", 0.6),
        ("dataset_audit_sha256", "different"),
    ):
        with pytest.raises(ValueError, match="does not match"):
            verify_source({**source, key: value}, metadata, config, "baseline_hash")
