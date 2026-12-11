#!/usr/bin/env python3
"""End-to-end acceptance checks against a running Bioisostere web service."""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem


EXPECTED_API_CONTRACT = "2026-08-09-m13-five-class-v12"
EXPECTED_MODEL_VERSION = "m13-probabilistic-epoch92"
EXPECTED_CHECKPOINT_SHA256 = "ff0228685e8e30226694c26076bb6fe13974886721366608b9aa3a596e46523a"
FIVE_CLASS_NAMES = (
    "strong_decrease", "moderate_decrease", "conserved",
    "moderate_increase", "strong_increase",
)


def request(base: str, path: str, payload: dict | None = None) -> tuple[bytes, object, float]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body else {}
    started = time.perf_counter()
    response = urllib.request.urlopen(
        urllib.request.Request(base + path, data=body, headers=headers), timeout=60
    )
    return response.read(), response.headers, time.perf_counter() - started


def json_request(base: str, path: str, payload: dict | None = None) -> tuple[dict, float]:
    body, _, elapsed = request(base, path, payload)
    return json.loads(body), elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--report", default="results/application/runtime_validation.json")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    checks: list[dict] = []

    def record(name: str, passed: bool, details: object = None, seconds: float | None = None):
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "details": details,
                "elapsed_seconds": round(seconds, 4) if seconds is not None else None,
            }
        )

    health, elapsed = json_request(base, "/health")
    capabilities = health.get("capabilities", {})
    record(
        "health_and_interface_contract",
        health.get("status") == "ok"
        and health.get("service_index_ready")
        and health.get("local_environment_index_ready")
        and health.get("api_contract_version") == EXPECTED_API_CONTRACT
        and capabilities.get("candidate_group_dropdown") is True
        and capabilities.get("local_environment_distribution") is True
        and capabilities.get("safety_target_drilldown") is True
        and capabilities.get("target_mmp_statistics") is True
        and capabilities.get("paged_site_candidates") is True
        and capabilities.get("workstation_source_site_highlight") is True
        and capabilities.get("m13_probabilistic_prediction") is True,
        health,
        elapsed,
    )
    meta, elapsed = json_request(base, "/v1/meta")
    record("full_data_counts", meta["counts"]["assay_pairs"] == 14_143_210, meta["counts"], elapsed)

    model_status, elapsed = json_request(base, "/v1/models/activity-change/status")
    classification_contract = model_status.get("classification_contract") or {}
    uncertainty_contract = model_status.get("uncertainty_contract") or {}
    record(
        "m13_release_and_uncertainty_contract",
        model_status.get("published") is True
        and model_status.get("state") == "已上线（有限域）"
        and model_status.get("model_version") == EXPECTED_MODEL_VERSION
        and model_status.get("checkpoint_epoch") == 92
        and model_status.get("checkpoint_sha256") == EXPECTED_CHECKPOINT_SHA256
        and classification_contract.get("class_names") == list(FIVE_CLASS_NAMES)
        and classification_contract.get("boundaries") == [-1.0, -0.3, 0.3, 1.0]
        and uncertainty_contract.get("aleatoric_sigma_available") is True
        and uncertainty_contract.get("epistemic_uncertainty_available") is False
        and uncertainty_contract.get("cold_start_coverage_calibrated") is False,
        {
            "model_version": model_status.get("model_version"),
            "checkpoint_epoch": model_status.get("checkpoint_epoch"),
            "checkpoint_sha256": model_status.get("checkpoint_sha256"),
            "classification_contract": classification_contract,
            "uncertainty_contract": uncertainty_contract,
        },
        elapsed,
    )

    home, headers, elapsed = request(base, "/")
    home_text = home.decode("utf-8")
    record(
        "homepage_and_security_headers",
        all(x in home_text for x in ("电子等排体设计工作台", "替换经验库", "证据说明"))
        and headers.get("X-Content-Type-Options") == "nosniff"
        and "default-src 'self'" in headers.get("Content-Security-Policy", ""),
        {"bytes": len(home), "csp": headers.get("Content-Security-Policy")},
        elapsed,
    )
    css, _, _ = request(base, "/static/styles.css")
    record("responsive_css", b"@media(max-width:600px)" in css and b"library-row" in css, len(css))
    ketcher, headers, elapsed = request(base, "/static/ketcher317/index.html")
    record(
        "sandboxed_structure_editor_assets",
        b"Ketcher 3.17.1" in ketcher and headers.get("Access-Control-Allow-Origin") == "*",
        len(ketcher),
        elapsed,
    )

    molecule = Chem.MolFromSmiles("CCOc1ccc(C(=O)N)cc1")
    formats = {
        "smiles": Chem.MolToSmiles(molecule),
        "inchi": Chem.MolToInchi(molecule),
        "mol": Chem.MolToMolBlock(molecule),
        "sdf": Chem.MolToMolBlock(molecule) + "\n$$$$\n",
        "chembl_id": "CHEMBL157101",
    }
    canonical = set()
    site_counts = {}
    total_format_time = 0.0
    for input_format, structure in formats.items():
        result, elapsed = json_request(
            base,
            "/v1/molecules/analyze",
            {"structure": structure, "input_format": input_format},
        )
        if input_format != "chembl_id":
            canonical.add(result["canonical_smiles"])
        site_counts[input_format] = result["site_count"]
        total_format_time += elapsed
    record(
        "all_structure_input_formats",
        len(canonical) == 1 and all(value > 0 for value in site_counts.values()),
        {"canonical": sorted(canonical), "site_counts": site_counts},
        total_format_time,
    )

    target_list, elapsed = json_request(base, "/v1/targets/search?limit=12")
    record(
        "target_browse_list",
        len(target_list["results"]) == 12
        and all(row.get("target_chembl_id") for row in target_list["results"]),
        {"count": len(target_list["results"]), "first": target_list["results"][0]},
        elapsed,
    )
    fuzzy, elapsed = json_request(
        base, "/v1/targets/search?q=epiderml%20growth%20factor&limit=5"
    )
    record(
        "target_fuzzy_search",
        bool(fuzzy["results"])
        and fuzzy["results"][0]["target_chembl_id"] == "CHEMBL203"
        and fuzzy["results"][0]["match_score"] > 0.7,
        fuzzy["results"][0] if fuzzy["results"] else None,
        elapsed,
    )
    target_filters, elapsed = json_request(base, "/v1/targets/filters")
    record(
        "target_filters",
        bool(target_filters["target_types"]) and bool(target_filters["organisms"]),
        {key: len(value) for key, value in target_filters.items()},
        elapsed,
    )
    target_mmp, elapsed = json_request(
        base,
        "/v1/targets/CHEMBL203/mmp-statistics?q=Cl%5B%2A%3A1%5D&min_pairs=1&min_family_targets=1&limit=3",
    )
    direct_mmp = target_mmp["direct"]["results"]
    family_mmp = target_mmp["family"]["results"]
    mmp_rows = [*direct_mmp, *family_mmp]
    record(
        "target_mmp_direct_and_family_search",
        target_mmp["target_chembl_id"] == "CHEMBL203"
        and target_mmp["query"] == "Cl[*:1]"
        and bool(direct_mmp)
        and bool(family_mmp)
        and all("Cl[*:1]" in row["replacement"] for row in mmp_rows)
        and target_mmp.get("five_class_contract", {}).get("class_names") == list(FIVE_CLASS_NAMES)
        and all(len(row["affinity_change_bins"]) == 5 for row in mmp_rows)
        and all(
            sum(bin_["count"] for bin_ in row["affinity_change_bins"])
            == row["pair_count"]
            for row in mmp_rows
        )
        and all(row["target_count"] == 1 for row in direct_mmp),
        {
            "direct_count": len(direct_mmp),
            "family_count": len(family_mmp),
            "family_member_count": target_mmp["family"]["group_member_count"],
            "query": target_mmp["query"],
        },
        elapsed,
    )

    no_target, elapsed = json_request(
        base,
        "/v1/recommend",
        {"structure": formats["smiles"], "input_format": "smiles", "limit": 5},
    )
    record(
        "recommend_without_target_and_priority",
        no_target["mode"] == "无主靶点"
        and no_target["candidate_count"] > 0
        and all(site.get("priority_rank") for site in no_target["analysis"]["sites"])
        and all(candidate.get("priority_rank") for candidate in no_target["candidates"])
        and "不是模型分数" in no_target["ranking_method_zh"],
        {
            "candidate_count": no_target["candidate_count"],
            "site_count": no_target["analysis"]["site_count"],
            "ranking_method_zh": no_target["ranking_method_zh"],
        },
        elapsed,
    )
    with_target, elapsed = json_request(
        base,
        "/v1/recommend",
        {
            "structure": formats["smiles"],
            "input_format": "smiles",
            "target_chembl_id": "CHEMBL240",
            "limit": 5,
        },
    )
    record(
        "recommend_with_target_and_family",
        with_target["mode"] == "有主靶点"
        and bool(with_target["target"].get("protein_classes")),
        with_target["target"],
        elapsed,
    )

    local_candidate = next(
        (
            candidate
            for candidate in with_target["candidates"]
            if candidate.get("local_environment_match", {}).get("statistics_available")
            and candidate.get("local_environment_effect")
            and candidate.get("local_environment_match", {}).get("query_context_smiles")
        ),
        None,
    )
    if local_candidate:
        local_distribution, elapsed = json_request(
            base,
            f'/v1/replacements/{local_candidate["replacement_id"]}/environment-distribution',
            {
                "context_smiles": local_candidate["local_environment_match"][
                    "query_context_smiles"
                ],
                "direction_sign": local_candidate["direction_sign"],
            },
        )
        local_histogram = local_distribution.get("distribution")
        local_passed = (
            local_distribution.get("status") == "available"
            and local_histogram is not None
            and len(local_histogram.get("bins", [])) == 5
            and sum(row["count"] for row in local_histogram["bins"])
            == local_histogram["pair_count"]
        )
        record(
            "candidate_local_environment_click_endpoint",
            local_passed,
            {
                "replacement_id": local_candidate["replacement_id"],
                "match_level": local_distribution.get("match_level"),
                "pair_count": local_histogram.get("pair_count") if local_histogram else 0,
            },
            elapsed,
        )
    else:
        record(
            "candidate_local_environment_click_endpoint",
            False,
            "recommendation returned no candidate with supported local statistics",
        )

    safety_candidate = next(
        (
            candidate
            for candidate in with_target["candidates"]
            if candidate.get("safety_effects")
        ),
        None,
    )
    if safety_candidate:
        safety_target = safety_candidate["safety_effects"][0]["target_chembl_id"]
        target_detail, elapsed = json_request(
            base,
            f'/v1/targets/{urllib.parse.quote(safety_target)}/replacements/'
            f'{urllib.parse.quote(safety_candidate["replacement_id"])}'
            f'?direction_sign={safety_candidate["direction_sign"]}',
        )
        record(
            "safety_target_click_endpoint",
            target_detail.get("target", {}).get("target_chembl_id") == safety_target
            and bool(target_detail.get("overall"))
            and bool(target_detail.get("endpoint_breakdown"))
            and bool(target_detail.get("assay_breakdown")),
            {
                "target_chembl_id": safety_target,
                "replacement_id": safety_candidate["replacement_id"],
                "pair_count": (target_detail.get("overall") or {}).get("pair_count", 0),
                "endpoint_count": len(target_detail.get("endpoint_breakdown", [])),
                "assay_count": len(target_detail.get("assay_breakdown", [])),
            },
            elapsed,
        )
    else:
        record(
            "safety_target_click_endpoint",
            False,
            "recommendation returned no candidate with safety target evidence",
        )
    warm_times = []
    for _ in range(8):
        _, elapsed = json_request(
            base,
            "/v1/recommend",
            {
                "structure": formats["smiles"],
                "input_format": "smiles",
                "target_chembl_id": "CHEMBL240",
                "limit": 5,
            },
        )
        warm_times.append(elapsed)
    ordered_times = sorted(warm_times)
    p95 = ordered_times[math.ceil(0.95 * len(ordered_times)) - 1]
    record(
        "warm_recommendation_p95_under_2s",
        p95 < 2.0,
        {"samples": [round(value, 4) for value in warm_times], "p95_seconds": round(p95, 4)},
    )

    search, elapsed = json_request(
        base,
        "/v1/replacements/search?q=Cl%5B%2A%3A1%5D&min_targets=4&min_pairs=10&limit=3",
    )
    identifier = search["results"][0]["replacement_id"]
    record(
        "replacement_library",
        len(search["results"]) == 3
        and all(
            set(row.get("five_class_counts", {})) == set(FIVE_CLASS_NAMES)
            and sum(row["five_class_counts"].values()) == row["pair_count"]
            for row in search["results"]
        ),
        search["results"][0],
        elapsed,
    )
    detail, elapsed = json_request(base, f"/v1/replacements/{identifier}")
    record(
        "traceable_detail",
        bool(detail["target_landscape"])
        and bool(detail["representative_cases"])
        and any(case.get("source_document") for case in detail["representative_cases"])
        and len(detail["activity_distribution"]["bins"]) == 5
        and sum(bin_["count"] for bin_ in detail["activity_distribution"]["bins"])
        == detail["activity_distribution"]["pair_count"]
        and all("warning_zh" in row and "alert_level" in row for row in detail["safety_effects"]),
        {
            "cases": len(detail["representative_cases"]),
            "safety": len(detail["safety_effects"]),
            "distribution_pairs": detail["activity_distribution"]["pair_count"],
        },
        elapsed,
    )
    reverse, elapsed = json_request(
        base, f"/v1/replacements/{identifier}?direction_sign=-1"
    )
    forward_counts = [row["count"] for row in detail["activity_distribution"]["bins"]]
    reverse_counts = [row["count"] for row in reverse["activity_distribution"]["bins"]]
    expected_reverse_counts = list(reversed(forward_counts))
    record(
        "directional_detail_antisymmetry",
        reverse["direction_sign"] == -1
        and reverse["view_replacement"]
        == f'{detail["view_replacement"].split(">>")[1]}>>{detail["view_replacement"].split(">>")[0]}'
        and math.isclose(
            reverse["global_effect"]["mean_delta_pactivity"],
            -detail["global_effect"]["mean_delta_pactivity"],
            abs_tol=1e-12,
        )
        and reverse_counts == expected_reverse_counts,
        {
            "forward": detail["view_replacement"],
            "reverse": reverse["view_replacement"],
            "bin_counts_reoriented": reverse_counts == expected_reverse_counts,
        },
        elapsed,
    )

    project_root = Path(__file__).resolve().parents[2]
    domain_path = project_root / "results/application/modeling/m13_serving_release/train_domain.parquet"
    sample = pq.read_table(domain_path).slice(0, 1).to_pylist()[0]
    prediction, elapsed = json_request(
        base,
        "/v1/models/activity-change/predict",
        {
            "target_chembl_id": sample["target_chembl_id"],
            "standard_type": sample["standard_type"],
            "source_smiles": sample["molecule_a_smiles"],
            "destination_smiles": sample["molecule_b_smiles"],
            "context_smiles": sample["context_smiles"],
            "source_fragment": sample["fragment_a"],
            "destination_fragment": sample["fragment_b"],
            "undirected_replacement": sample["undirected_replacement"],
        },
    )
    probabilities = prediction.get("class_probabilities") or {}
    intervals = prediction.get("predictive_intervals") or {}
    uncertainty = prediction.get("uncertainty") or {}
    features = prediction.get("distribution_features") or {}
    record(
        "real_m13_prediction_and_risk_gate",
        prediction.get("model_version") == EXPECTED_MODEL_VERSION
        and set(probabilities) == set(FIVE_CLASS_NAMES)
        and math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5)
        and prediction.get("predicted_class") in FIVE_CLASS_NAMES
        and prediction.get("five_class_boundaries") == [-1.0, -0.3, 0.3, 1.0]
        and set(intervals) >= {"80", "95", "coverage_warning"}
        and float(uncertainty.get("standard_deviation", -1)) > 0
        and 0 <= float(uncertainty.get("decision_risk_score", -1)) <= 100
        and uncertainty.get("epistemic_uncertainty_available") is False
        and set(features) >= {
            "probability_decrease", "probability_conserved", "probability_increase",
            "normalized_class_entropy", "top_two_class_margin", "point_estimate_class",
        }
        and prediction.get("ranking_eligible") is False
        and "high_model_uncertainty" in prediction.get("decision_reason_codes", []),
        {
            "predicted_delta_pactivity": prediction.get("predicted_delta_pactivity"),
            "predicted_class": prediction.get("predicted_class"),
            "probability_sum": sum(probabilities.values()),
            "sigma": uncertainty.get("standard_deviation"),
            "decision_risk_score": uncertainty.get("decision_risk_score"),
            "ranking_eligible": prediction.get("ranking_eligible"),
            "reason_codes": prediction.get("decision_reason_codes"),
        },
        elapsed,
    )

    export_results = {}
    for export_format in ("json", "csv", "parquet", "sdf", "svg"):
        body, _, elapsed = request(
            base, f"/v1/replacements/{identifier}/download?format={export_format}"
        )
        if export_format == "json":
            valid = json.loads(body)["replacement_id"] == identifier
        elif export_format == "csv":
            valid = body.startswith(b"\xef\xbb\xbf") and b"target_chembl_id" in body
        elif export_format == "parquet":
            valid = pq.read_table(io.BytesIO(body)).num_rows > 0
        elif export_format == "sdf":
            valid = sum(x is not None for x in Chem.ForwardSDMolSupplier(io.BytesIO(body))) > 0
        else:
            valid = b"<svg" in body
        export_results[export_format] = {"valid": valid, "bytes": len(body), "seconds": round(elapsed, 4)}
    record("all_download_formats", all(x["valid"] for x in export_results.values()), export_results)

    safety, elapsed = json_request(base, "/v1/safety/analyze", {"replacement_id": identifier})
    record("safety_panel", safety["status"] in {"有历史记录", "不可判定"} and "warning_zh" in safety, safety["status"], elapsed)
    selectivity, elapsed = json_request(
        base,
        "/v1/selectivity/analyze",
        {
            "replacement_id": identifier,
            "primary_target_chembl_id": "CHEMBL240",
            "off_target_chembl_ids": ["CHEMBL1862"],
        },
    )
    record("direct_selectivity_boundary", selectivity["status"] in {"直接历史证据", "不可判定"} and "warning_zh" in selectivity, selectivity["status"], elapsed)

    try:
        json_request(base, "/v1/molecules/analyze", {"structure": "not-a-molecule", "input_format": "smiles"})
        invalid_rejected = False
    except urllib.error.HTTPError as exc:
        invalid_rejected = exc.code == 422
    record("invalid_structure_rejected", invalid_rejected, "HTTP 422 expected")

    report = {
        "passed": all(check["passed"] for check in checks),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base,
        "check_count": len(checks),
        "checks": checks,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
