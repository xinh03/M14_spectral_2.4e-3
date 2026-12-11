#!/usr/bin/env python3
"""Audit real-data coverage behind local-environment and safety drill-down UI."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from bioisostere_pipeline.application.recommendation import RecommendationEngine
from bioisostere_pipeline.application.repository import EvidenceRepository
from bioisostere_pipeline.application.settings import ServiceSettings


SAMPLES = [
    (
        "EGFR",
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "CHEMBL203",
    ),
    (
        "5-HT1A",
        "O=C(NCCN1CCN(C2CCCc3ccccc32)CC1)c1ccc(Cl)cc1",
        "CHEMBL273",
    ),
    ("no-target", "CCOc1ccc(C(=O)N)cc1", None),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        default="results/application/context_safety_interface_audit.json",
    )
    args = parser.parse_args()
    settings = ServiceSettings.load()
    repository = EvidenceRepository(settings)
    engine = RecommendationEngine(repository, settings)
    environment_statuses: Counter[str] = Counter()
    failures: list[dict] = []
    samples: list[dict] = []
    total_candidates = 0
    total_safety_panels = 0
    total_safety_details = 0

    for name, smiles, target_id in SAMPLES:
        recommendation = engine.recommend(
            smiles, target_chembl_id=target_id, limit=24
        )
        sample = {
            "name": name,
            "candidate_count": recommendation["candidate_count"],
            "candidate_groups": len(
                {candidate["site_id"] for candidate in recommendation["candidates"]}
            ),
            "local": Counter(),
            "safety_panels": 0,
            "safety_details": 0,
        }
        for candidate in recommendation["candidates"]:
            total_candidates += 1
            context = candidate["local_environment_match"].get(
                "query_context_smiles"
            )
            if not context:
                failures.append(
                    {
                        "sample": name,
                        "replacement": candidate["replacement"],
                        "error": "candidate_missing_query_context",
                    }
                )
                continue
            local = repository.local_environment_distribution(
                candidate["replacement"], context
            )
            environment_statuses[local["status"]] += 1
            sample["local"][local["status"]] += 1
            distribution = local.get("distribution")
            if distribution and sum(row["count"] for row in distribution["bins"]) != distribution["pair_count"]:
                failures.append(
                    {
                        "sample": name,
                        "replacement": candidate["replacement"],
                        "error": "local_histogram_pair_count_mismatch",
                    }
                )
            for safety in candidate["safety_effects"]:
                total_safety_panels += 1
                sample["safety_panels"] += 1
                detail = repository.target_replacement_stats(
                    safety["target_chembl_id"],
                    candidate["replacement"],
                    direction_sign=candidate["direction_sign"],
                )
                if detail.get("overall"):
                    total_safety_details += 1
                    sample["safety_details"] += 1
                else:
                    failures.append(
                        {
                            "sample": name,
                            "replacement": candidate["replacement"],
                            "target_chembl_id": safety["target_chembl_id"],
                            "error": "clickable_safety_panel_has_no_detail",
                            "reason_zh": detail.get("reason_zh"),
                        }
                    )
        sample["local"] = dict(sample["local"])
        samples.append(sample)

    result = {
        "passed": not failures and total_safety_panels == total_safety_details,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "candidate_count": total_candidates,
        "local_environment_statuses": dict(environment_statuses),
        "safety_panel_count": total_safety_panels,
        "safety_detail_count": total_safety_details,
        "samples": samples,
        "failures": failures,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()
