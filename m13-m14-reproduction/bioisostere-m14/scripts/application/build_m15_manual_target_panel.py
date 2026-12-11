#!/usr/bin/env python3
"""Build a label-blind, similarity-stratified M15 cold target review panel."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from bioisostere_pipeline.modeling.data import sha256_file


def normalized(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--pocket-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-rows", type=int, default=300)
    parser.add_argument("--minimum-replacements", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    train_columns = [
        "target_chembl_id",
        "target_name",
        "sequence_sha256",
        "molecule_a_id",
        "molecule_b_id",
        "context_smiles",
        "undirected_replacement",
        "scaffold_a",
        "scaffold_b",
    ]
    validation_columns = [
        "target_chembl_id",
        "target_name",
        "target_type",
        "target_organism",
        "protein_accession",
        "sequence_sha256",
        "sequence_cluster",
        "standard_type",
        "molecule_a_id",
        "molecule_b_id",
        "context_smiles",
        "undirected_replacement",
        "scaffold_a",
        "scaffold_b",
        "assay_chembl_ids",
        "assay_count",
        "quality_tier",
    ]
    train = pq.read_table(args.train, columns=train_columns).to_pydict()
    validation = pq.read_table(args.validation, columns=validation_columns).to_pydict()
    train_molecules = set(map(str, train["molecule_a_id"])) | set(
        map(str, train["molecule_b_id"])
    )
    train_contexts = set(map(str, train["context_smiles"]))
    train_replacements = set(map(str, train["undirected_replacement"]))
    train_scaffolds = set(map(str, train["scaffold_a"])) | set(
        map(str, train["scaffold_b"])
    )
    train_sequence_target = {}
    for sequence, target, name in zip(
        map(str, train["sequence_sha256"]),
        map(str, train["target_chembl_id"]),
        map(str, train["target_name"]),
    ):
        train_sequence_target.setdefault(sequence, (target, name))
    train_sequences = sorted(train_sequence_target)

    esm = torch.load(args.esm_cache, map_location="cpu", weights_only=False)
    feature_lookup = {
        str(sequence): feature[:480].float().numpy()
        for sequence, feature in zip(
            esm["sequence_sha256_by_index"], esm["features"]
        )
    }
    validation_sequences = sorted(set(map(str, validation["sequence_sha256"])))
    train_features = normalized(np.stack([feature_lookup[value] for value in train_sequences]))
    validation_features = normalized(
        np.stack([feature_lookup[value] for value in validation_sequences])
    )
    similarity = validation_features @ train_features.T
    sequence_similarity = {}
    for index, sequence in enumerate(validation_sequences):
        nearest_index = int(np.argmax(similarity[index]))
        sequence_similarity[sequence] = {
            "nearest_train_esm_cosine": float(similarity[index, nearest_index]),
            "nearest_train_sequence_sha256": train_sequences[nearest_index],
            "nearest_train_target_chembl_id": train_sequence_target[
                train_sequences[nearest_index]
            ][0],
            "nearest_train_target_name": train_sequence_target[
                train_sequences[nearest_index]
            ][1],
        }

    pocket_rows = pq.read_table(
        args.pocket_map,
        columns=["target_chembl_id", "sequence_sha256", "pocket_available", "request_error"],
    ).to_pylist()
    pocket_lookup = {
        (str(row["target_chembl_id"]), str(row["sequence_sha256"])): {
            "pocket_available": bool(row["pocket_available"]),
            "pocket_request_error": row["request_error"],
        }
        for row in pocket_rows
    }

    grouped: dict[tuple[str, str], dict[str, object]] = {}
    for index in range(len(validation["target_chembl_id"])):
        target = str(validation["target_chembl_id"][index])
        sequence = str(validation["sequence_sha256"][index])
        key = (target, sequence)
        if key not in grouped:
            grouped[key] = {
                "target_chembl_id": target,
                "target_name": str(validation["target_name"][index]),
                "target_type": str(validation["target_type"][index]),
                "target_organism": str(validation["target_organism"][index]),
                "protein_accession": str(validation["protein_accession"][index]),
                "sequence_sha256": sequence,
                "sequence_cluster": str(validation["sequence_cluster"][index]),
                "rows": 0,
                "ki_rows": 0,
                "kd_rows": 0,
                "tier1_rows": 0,
                "multi_assay_rows": 0,
                "molecules": set(),
                "contexts": set(),
                "replacements": set(),
                "scaffolds": set(),
                "assays": set(),
                "molecule_overlap_rows": 0,
                "context_overlap_rows": 0,
                "replacement_overlap_rows": 0,
                "scaffold_overlap_rows": 0,
            }
        row = grouped[key]
        row["rows"] += 1
        endpoint = str(validation["standard_type"][index]).upper()
        row["ki_rows"] += int(endpoint == "KI")
        row["kd_rows"] += int(endpoint == "KD")
        row["tier1_rows"] += int(
            str(validation["quality_tier"][index]) == "Tier1_internal"
        )
        row["multi_assay_rows"] += int(int(validation["assay_count"][index]) > 1)
        molecule_a = str(validation["molecule_a_id"][index])
        molecule_b = str(validation["molecule_b_id"][index])
        context = str(validation["context_smiles"][index])
        replacement = str(validation["undirected_replacement"][index])
        scaffold_a = str(validation["scaffold_a"][index])
        scaffold_b = str(validation["scaffold_b"][index])
        row["molecules"].update((molecule_a, molecule_b))
        row["contexts"].add(context)
        row["replacements"].add(replacement)
        row["scaffolds"].update((scaffold_a, scaffold_b))
        row["assays"].update(map(str, validation["assay_chembl_ids"][index]))
        row["molecule_overlap_rows"] += int(
            molecule_a in train_molecules or molecule_b in train_molecules
        )
        row["context_overlap_rows"] += int(context in train_contexts)
        row["replacement_overlap_rows"] += int(replacement in train_replacements)
        row["scaffold_overlap_rows"] += int(
            scaffold_a in train_scaffolds or scaffold_b in train_scaffolds
        )

    candidates = []
    for key, raw in grouped.items():
        count = int(raw["rows"])
        row = {
            key: value
            for key, value in raw.items()
            if key not in {"molecules", "contexts", "replacements", "scaffolds", "assays"}
        }
        row.update(
            {
                "unique_molecules": len(raw["molecules"]),
                "unique_contexts": len(raw["contexts"]),
                "unique_replacements": len(raw["replacements"]),
                "unique_scaffolds": len(raw["scaffolds"]),
                "unique_assays": len(raw["assays"]),
                "tier1_fraction": int(raw["tier1_rows"]) / count,
                "multi_assay_fraction": int(raw["multi_assay_rows"]) / count,
                "molecule_overlap_fraction": int(raw["molecule_overlap_rows"]) / count,
                "context_overlap_fraction": int(raw["context_overlap_rows"]) / count,
                "replacement_overlap_fraction": int(raw["replacement_overlap_rows"]) / count,
                "scaffold_overlap_fraction": int(raw["scaffold_overlap_rows"]) / count,
                **sequence_similarity[key[1]],
                **pocket_lookup.get(
                    key,
                    {"pocket_available": False, "pocket_request_error": "missing mapping"},
                ),
            }
        )
        row["support_score"] = float(
            math.log1p(row["rows"])
            + 0.5 * math.log1p(row["unique_replacements"])
            + 0.25 * math.log1p(row["unique_contexts"])
            + 0.25 * math.log1p(row["unique_assays"])
            + 0.5 * row["multi_assay_fraction"]
            + 0.25 * row["tier1_fraction"]
        )
        row["eligible"] = bool(
            row["rows"] >= args.minimum_rows
            and row["unique_replacements"] >= args.minimum_replacements
        )
        candidates.append(row)

    eligible = [row for row in candidates if row["eligible"]]
    similarities = np.asarray(
        [row["nearest_train_esm_cosine"] for row in eligible], dtype=np.float64
    )
    lower, upper = np.quantile(similarities, [1 / 3, 2 / 3])
    for row in candidates:
        value = row["nearest_train_esm_cosine"]
        row["similarity_tier"] = (
            "far" if value <= lower else "medium" if value <= upper else "near"
        )
        row["suggested_development_panel"] = False

    cluster_pools: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in eligible:
        cluster_pools[row["sequence_cluster"]].append(row)
    tier_index = {"near": 0, "medium": 1, "far": 2}
    states: dict[tuple[int, int, int], tuple[float, list[dict[str, object]]]] = {
        (0, 0, 0): (0.0, [])
    }
    for cluster in sorted(cluster_pools):
        updated = {}
        for counts, (score, chosen) in states.items():
            for row in cluster_pools[cluster]:
                position = tier_index[row["similarity_tier"]]
                new_counts = list(counts)
                new_counts[position] += 1
                row_score = (
                    float(row["support_score"])
                    + 0.20 * int(bool(row["pocket_available"]))
                    + 0.20 * int(int(row["kd_rows"]) >= 50)
                )
                key = tuple(new_counts)
                proposal = (score + row_score, [*chosen, row])
                if key not in updated or proposal[0] > updated[key][0]:
                    updated[key] = proposal
        states = updated
    best_counts, (_, selected) = min(
        states.items(),
        key=lambda item: (
            sum(abs(value - 4) for value in item[0]),
            -item[1][0],
        ),
    )
    for row in selected:
        row["suggested_development_panel"] = True

    args.output.mkdir(parents=True)
    ordered = sorted(
        candidates,
        key=lambda row: (
            {"near": 0, "medium": 1, "far": 2}[row["similarity_tier"]],
            -row["support_score"],
        ),
    )
    pq.write_table(pa.Table.from_pylist(ordered), args.output / "candidate_targets.parquet", compression="zstd")
    import csv

    with (args.output / "candidate_targets.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    summary = {
        "schema_version": "m15-manual-target-panel-v1",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "development_only": True,
        "validation_labels_read_for_selection": False,
        "model_predictions_read_for_selection": False,
        "inner_test_read": False,
        "train_sha256": sha256_file(args.train),
        "validation_sha256": sha256_file(args.validation),
        "candidate_targets": len(candidates),
        "eligible_targets": len(eligible),
        "selection_rule": {
            "minimum_rows": args.minimum_rows,
            "minimum_replacements": args.minimum_replacements,
            "one_target_per_sequence_cluster": True,
            "similarity_measure": "maximum cosine of frozen ESM2 mean residue embedding to inner train",
            "similarity_tertile_thresholds": {"far_max": float(lower), "medium_max": float(upper)},
            "target_tier_counts_goal": {"near": 4, "medium": 4, "far": 4},
            "selected_tier_counts": {
                "near": best_counts[0],
                "medium": best_counts[1],
                "far": best_counts[2],
            },
            "optimization": "minimize absolute deviation from 4/4/4, then maximize support score with pocket and Kd bonuses",
        },
        "suggested_targets": [
            {
                key: row[key]
                for key in (
                    "similarity_tier",
                    "target_chembl_id",
                    "target_name",
                    "target_organism",
                    "protein_accession",
                    "sequence_cluster",
                    "rows",
                    "ki_rows",
                    "kd_rows",
                    "unique_replacements",
                    "unique_assays",
                    "nearest_train_esm_cosine",
                    "nearest_train_target_chembl_id",
                    "nearest_train_target_name",
                    "pocket_available",
                    "multi_assay_fraction",
                    "replacement_overlap_fraction",
                )
            }
            for row in selected
        ],
        "warning": "ESM cosine tiers are similarity strata, not sequence-identity thresholds; family diversity requires manual review.",
    }
    (args.output / "panel_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
