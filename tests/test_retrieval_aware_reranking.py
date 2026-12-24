"""Tests for conservative retrieval-aware scoring and validation policy selection."""

import numpy as np
import pytest

from src.evaluation.ranking_diagnostics import per_user_percentile
from src.models.catalog_reranking import (
    COMPONENTS,
    FUSION,
    RETRIEVAL,
    export_scores,
    rank_orders,
)
from src.models.retrieval_aware_reranking import (
    blend_scores,
    choose_conservative_policy,
    evaluate_family,
    load_scored_vectors,
    make_orders,
    policy_definitions,
    stratified_validation_split,
)


def fixture():
    context = {
        "userId": np.array([1, 1, 1, 2, 2, 2]),
        "movieId": np.array([10, 20, 30, 10, 20, 30]),
        "retrieval_rank": np.array([3, 1, 2, 3, 1, 2]),
        "cold_flag": np.array([0, 0, 0, 1, 1, 1]),
    }
    return context, np.array([3, 2, 1, 3, 2, 1]), np.array([1, 2, 3, 1, 2, 3])


def test_policy_family_is_fixed_and_contains_baseline():
    definitions = policy_definitions()
    assert len(definitions) == 13
    assert definitions[RETRIEVAL]["alpha"] == 0.0
    assert {p["alpha"] for name, p in definitions.items() if name != RETRIEVAL} == {
        0.10,
        0.25,
        0.50,
    }
    assert {p["signal"] for p in definitions.values()} == {
        None,
        "xgboost_ranker",
        FUSION,
    }


def test_retrieval_percentile_and_warm_only_policy():
    context, ranker, fusion = fixture()
    scores = blend_scores(
        context["userId"],
        context["cold_flag"],
        context["retrieval_rank"],
        ranker,
        fusion,
    )
    baseline = np.array([0.0, 1.0, 0.5, 0.0, 1.0, 0.5])
    np.testing.assert_allclose(scores[RETRIEVAL], baseline)
    # Ranker percentile [1, .5, 0]. Alpha .25: [0.25, .875, .375].
    np.testing.assert_allclose(
        scores["retrieval_ranker_all_users_a25"], [0.25, 0.875, 0.375] * 2
    )
    np.testing.assert_allclose(
        scores["retrieval_ranker_warm_only_a25"],
        [0.25, 0.875, 0.375, 0.0, 1.0, 0.5],
    )
    orders = make_orders(context, scores)
    for name, order in orders.items():
        np.testing.assert_array_equal(np.sort(order), np.arange(6))
        if "warm_only" in name:
            np.testing.assert_array_equal(order[3:], orders[RETRIEVAL][3:])


def test_ties_break_by_movie_id_not_input_order():
    context = {
        "userId": np.array([1, 1, 2, 2]),
        "movieId": np.array([20, 10, 40, 30]),
    }
    order = make_orders(context, {"tie": np.ones(4)})["tie"]
    np.testing.assert_array_equal(order, [1, 0, 3, 2])


def test_validation_halves_are_disjoint_deterministic_and_stratified():
    users = np.arange(1, 11)
    warm = np.array([True] * 4 + [False] * 6)
    screen, confirm = stratified_validation_split(users, warm, 42)
    again = stratified_validation_split(users, warm, 42)
    np.testing.assert_array_equal(screen, again[0])
    np.testing.assert_array_equal(confirm, again[1])
    assert not np.any(screen & confirm)
    assert np.all(screen | confirm)
    assert screen.sum() == confirm.sum() == 5
    assert (screen & warm).sum() == (confirm & warm).sum() == 2


def decision_fixture():
    users = np.arange(1, 21)
    warm = np.array([True] * 10 + [False] * 10)
    baseline = np.full(20, 0.4)
    recall = np.full(20, 0.1)
    return users, warm, baseline, recall


def test_promote_only_when_confirmation_improves_and_recall_preserved():
    users, warm, baseline, recall = decision_fixture()
    result = choose_conservative_policy(
        users,
        warm,
        {RETRIEVAL: {10: baseline}, "better": {10: baseline + 0.05}},
        {RETRIEVAL: recall, "better": recall + 0.001},
        100,
        42,
    )
    assert result["screen_winner"] == "better"
    assert result["recommended_policy"] == "better"
    assert result["confirmation_bootstrap"]["ci95_lower"] > 0


def test_retain_retrieval_when_screening_winner_fails_confirmation():
    users, warm, baseline, recall = decision_fixture()
    screen, confirm = stratified_validation_split(users, warm, 42)
    challenger = baseline.copy()
    challenger[screen] += 0.10
    challenger[confirm] -= 0.02
    result = choose_conservative_policy(
        users,
        warm,
        {RETRIEVAL: {10: baseline}, "challenger": {10: challenger}},
        {RETRIEVAL: recall, "challenger": recall},
        100,
        42,
    )
    assert result["screen_winner"] == "challenger"
    assert result["recommended_policy"] == RETRIEVAL


def test_recall_guard_rejects_an_ndcg_improvement():
    users, warm, baseline, recall = decision_fixture()
    result = choose_conservative_policy(
        users,
        warm,
        {RETRIEVAL: {10: baseline}, "better_ndcg": {10: baseline + 0.05}},
        {RETRIEVAL: recall, "better_ndcg": recall - 0.001},
        100,
        42,
    )
    assert result["confirmation_bootstrap"]["ci95_lower"] > 0
    assert result["recommended_policy"] == RETRIEVAL


def test_retrieval_wins_screen_ties_or_regressions():
    users, warm, baseline, recall = decision_fixture()
    result = choose_conservative_policy(
        users,
        warm,
        {
            RETRIEVAL: {10: baseline},
            "tie": {10: baseline.copy()},
            "worse": {10: baseline - 0.02},
        },
        {name: recall for name in (RETRIEVAL, "tie", "worse")},
        100,
        42,
    )
    assert result["screen_winner"] == RETRIEVAL
    assert result["recommended_policy"] == RETRIEVAL
    assert result["confirmation_bootstrap"] is None


def test_fixed_pool_metrics_and_cold_gating():
    users = np.repeat(np.arange(1, 5), 3)
    context = {
        "userId": users,
        "movieId": np.tile([10, 20, 30], 4),
        "retrieval_rank": np.tile([1, 2, 3], 4),
        "cold_flag": np.repeat([0, 0, 1, 1], 3),
    }
    scores = blend_scores(
        users,
        context["cold_flag"],
        context["retrieval_rank"],
        np.tile([0.0, 1.0, 2.0], 4),
        np.tile([0.0, 1.0, 2.0], 4),
    )
    orders = make_orders(context, scores)
    unique, starts, sizes = np.unique(users, return_index=True, return_counts=True)
    catalog = np.array([10, 20, 30, 40, 90])
    history = {
        1: (np.array([90]), np.array([1])),
        2: (np.array([90]), np.array([1])),
    }
    truth = {
        1: (np.array([30, 40, 999]), np.array([1, 1, 1])),
        2: (np.array([20]), np.array([1])),
        3: (np.array([10]), np.array([1])),
        4: (np.array([30]), np.array([1])),
    }
    results, eligible, warm, vectors, recall = evaluate_family(
        context, (unique, starts, sizes, {}), orders, catalog, history, truth, 200
    )
    np.testing.assert_array_equal(eligible, [1, 2, 3, 4])
    np.testing.assert_array_equal(warm, [True, True, False, False])
    for name in results:
        assert results[name]["metrics"]["200"] == results[RETRIEVAL]["metrics"]["200"]
        assert len(recall[name]) == 4
        if "warm_only" in name:
            np.testing.assert_array_equal(
                vectors[name][10][~warm], vectors[RETRIEVAL][10][~warm]
            )


def test_invalid_cohort_flags_rejected():
    context, ranker, fusion = fixture()
    context["cold_flag"][0] = 2
    with pytest.raises(ValueError, match="metadata"):
        blend_scores(
            context["userId"],
            context["cold_flag"],
            context["retrieval_rank"],
            ranker,
            fusion,
        )


def test_reconstruct_persisted_scores_and_original_candidate_ranks(tmp_path):
    context, ranker, _ = fixture()
    context["timestamp"] = np.full(6, 1001, dtype=np.int64)
    scores = {
        RETRIEVAL: -context["retrieval_rank"].astype(np.float64),
        COMPONENTS[0]: np.array([3.0, 4.0, 5.0, 5.0, 4.0, 3.0]),
        COMPONENTS[1]: np.array([0.2, 0.3, 0.9, 0.9, 0.2, 0.1]),
        COMPONENTS[2]: ranker.astype(np.float64),
    }
    scores[FUSION] = sum(
        per_user_percentile(context["userId"], scores[name]) for name in COMPONENTS
    ) / len(COMPONENTS)
    grouped = rank_orders(context, scores, 200, 2, 1001)
    path = tmp_path / "ranked.parquet"
    export_scores(path, context, scores, grouped)
    report = {
        "candidate_rows": 6,
        "query_users": 2,
        "candidate_budget": 200,
        "query_timestamp": 1001,
    }
    restored_context, restored_scores, restored_grouped = load_scored_vectors(
        path, report
    )
    np.testing.assert_array_equal(restored_context["movieId"], context["movieId"])
    np.testing.assert_allclose(restored_scores[FUSION], scores[FUSION])
    np.testing.assert_array_equal(restored_grouped[3][FUSION], grouped[3][FUSION])


def test_reject_invalid_saved_candidate_fusion(tmp_path):
    context, ranker, _ = fixture()
    context["timestamp"] = np.full(6, 1001, dtype=np.int64)
    scores = {
        RETRIEVAL: -context["retrieval_rank"].astype(np.float64),
        COMPONENTS[0]: np.full(6, 3.0),
        COMPONENTS[1]: np.full(6, 0.5),
        COMPONENTS[2]: ranker.astype(np.float64),
        FUSION: np.zeros(6),
    }
    path = tmp_path / "ranked.parquet"
    grouped = rank_orders(context, scores, 200, 2, 1001)
    export_scores(path, context, scores, grouped)
    with pytest.raises(ValueError, match="cannot be reconstructed"):
        load_scored_vectors(
            path,
            {
                "candidate_rows": 6,
                "query_users": 2,
                "candidate_budget": 200,
                "query_timestamp": 1001,
            },
        )
