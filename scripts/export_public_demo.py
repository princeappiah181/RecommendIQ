"""Export only three pre-approved top-20 recommendation lists from the local API."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from dashboard.client import DashboardSettings, RecommendIQClient
from public_demo.contract import (
    MAX_RESULTS,
    PublicModel,
    PublicMovie,
    PublicProfile,
    Snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT_ROOT / "public_demo" / "snapshot.json"
DEMO_USERS = (("warm", 3799), ("cold", 290), ("unseen", 200949))


def export_snapshot(client: RecommendIQClient) -> Snapshot:
    model = client.verify_model()
    public_model = PublicModel(
        source_bundle_sha256=model.bundle_manifest_sha256,
        bundle_version=model.bundle_version,
        training_rows=model.training_rows,
        catalog_movies=model.training_catalog_movies,
        predictors=model.predictor_count,
        candidate_budget=model.candidate_budget,
        retrieval_policy=model.retrieval_policy,
        ranking_policy=model.ranking_policy,
        retrieval_weight=model.retrieval_weight,
        ranker_weight=model.ranker_weight,
        query_timestamp=model.query_timestamp,
    )
    profiles = []
    for profile, user_id in DEMO_USERS:
        first = client.recommend(user_id, MAX_RESULTS, model).response
        second = client.recommend(user_id, MAX_RESULTS, model).response
        prefix = client.recommend(user_id, 10, model).response
        expected_cold = profile != "warm"
        for result in (first, second, prefix):
            if (
                result.user_is_cold != expected_cold
                or result.retrieval_personalized == expected_cold
                or result.candidate_count != 200
            ):
                raise ValueError("The serving route or candidate budget differs.")
        if (
            first.recommendations != second.recommendations
            or first.recommendations[:10] != prefix.recommendations
        ):
            raise ValueError("Repeated or top-K prefix parity failed.")
        profiles.append(
            PublicProfile(
                profile=profile,
                personalized=first.retrieval_personalized,
                candidate_count=first.candidate_count,
                recommendations=tuple(
                    PublicMovie(
                        rank=item.rank,
                        title=item.title,
                        genres=item.genres,
                        retrieval_rank=item.retrieval_rank,
                        score=item.score,
                    )
                    for item in first.recommendations
                ),
            )
        )
        print(
            f"{profile}: {MAX_RESULTS} recommendations; repeat and prefix parity passed."
        )
    return Snapshot(
        version=1,
        mode="precomputed",
        source="verified_local_frozen_api",
        model=public_model,
        profiles=tuple(profiles),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:18000")
    args = parser.parse_args()
    if DESTINATION.exists():
        raise FileExistsError("Public snapshot already exists; preserve and review it.")
    settings = DashboardSettings(
        base_url=args.api_url,
        bundle_sha256=os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
        api_key=os.environ.get("RECOMMENDIQ_API_KEY") or None,
    )
    with RecommendIQClient(settings) as client:
        snapshot = export_snapshot(client)
    raw = (snapshot.model_dump_json(indent=2) + "\n").encode("utf-8")
    if len(raw) > 128 * 1024:
        raise ValueError("Snapshot exceeds the public export size limit.")
    # Only explicit allowlisted output fields reach disk; no user identifiers,
    # request IDs, raw features, histories, or serving artifacts are serialized.
    with DESTINATION.open("xb") as handle:
        handle.write(raw)
    print(f"Public snapshot: {DESTINATION}")
    print(f"Size: {len(raw):,} bytes")
    print(f"RECOMMENDIQ_PUBLIC_SNAPSHOT_SHA256={sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
