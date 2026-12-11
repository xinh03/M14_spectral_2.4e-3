#!/usr/bin/env python3
"""Evaluate train-only protein/edit/context retrieval on M15 cold validation."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from bioisostere_pipeline.modeling.data import sha256_file
from bioisostere_pipeline.modeling.m7_protein_cache import ESMResidueTokenCache


@dataclass(frozen=True)
class Aggregate:
    sequence: str
    endpoint: str
    replacement: str
    canonical_delta: float
    count: int
    context: str


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    residual = prediction - truth
    return {
        "rows": len(truth),
        "r2": float(1.0 - np.square(residual).sum() / np.square(truth - truth.mean()).sum()),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
    }


def orientation(fragment_a: str, fragment_b: str, replacement: str) -> int:
    left, right = replacement.split("<=>", 1)
    if fragment_a == left and fragment_b == right:
        return 1
    if fragment_a == right and fragment_b == left:
        return -1
    raise ValueError(f"replacement orientation mismatch: {fragment_a} / {fragment_b} / {replacement}")


def normalize(values: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(denominator, 1e-12)


def load_global_features(path: Path) -> dict[str, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    features = payload["features"].float().numpy()[:, :480]
    return {
        str(sequence): feature
        for sequence, feature in zip(payload["sequence_sha256_by_index"], features)
    }


def load_pocket_features(
    mapping_path: Path,
    residue_cache_path: Path,
    wanted_sequences: set[str],
) -> dict[str, np.ndarray]:
    rows = pq.read_table(
        mapping_path,
        columns=["sequence_sha256", "pocket_available", "pocket_residue_indices"],
    ).to_pylist()
    indices: dict[str, set[int]] = {}
    for row in rows:
        sequence = str(row["sequence_sha256"])
        if sequence in wanted_sequences and row["pocket_available"]:
            indices.setdefault(sequence, set()).update(map(int, row["pocket_residue_indices"]))
    result = {}
    with ESMResidueTokenCache(residue_cache_path, readonly=True) as cache:
        for sequence, positions in indices.items():
            tokens = cache.get(sequence).float()
            selected = sorted(index - 1 for index in positions if 1 <= index <= len(tokens))
            if len(selected) >= 3:
                result[sequence] = tokens[selected].mean(0).numpy()
    return result


def transformation_parts(replacement: str) -> tuple[str, str]:
    left, right = replacement.split("<=>", 1)
    return left, right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--esm-cache", type=Path, required=True)
    parser.add_argument("--pocket-map", type=Path, required=True)
    parser.add_argument("--residue-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protein-neighbors", type=int, default=16)
    parser.add_argument("--chemical-neighbors", type=int, default=32)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    columns = [
        "evidence_id",
        "fragment_a",
        "fragment_b",
        "context_smiles",
        "undirected_replacement",
        "sequence_sha256",
        "standard_type",
        "delta_pactivity",
    ]
    train = pq.read_table(args.train, columns=columns).to_pydict()
    validation = pq.read_table(args.validation, columns=columns).to_pydict()
    train_sequences = sorted(set(map(str, train["sequence_sha256"])))
    validation_sequences = sorted(set(map(str, validation["sequence_sha256"])))
    wanted_sequences = set(train_sequences) | set(validation_sequences)

    global_features = load_global_features(args.esm_cache)
    missing_global = wanted_sequences - set(global_features)
    if missing_global:
        raise KeyError(f"ESM cache missing {len(missing_global)} sequences")
    pocket_features = load_pocket_features(
        args.pocket_map, args.residue_cache, wanted_sequences
    )
    train_global = normalize(np.stack([global_features[value] for value in train_sequences]))
    validation_global = normalize(
        np.stack([global_features[value] for value in validation_sequences])
    )
    global_similarity = validation_global @ train_global.T
    hybrid_similarity = global_similarity.copy()
    train_pocket_index = [index for index, value in enumerate(train_sequences) if value in pocket_features]
    validation_pocket_index = [
        index for index, value in enumerate(validation_sequences) if value in pocket_features
    ]
    if train_pocket_index and validation_pocket_index:
        train_pocket = normalize(
            np.stack([pocket_features[train_sequences[index]] for index in train_pocket_index])
        )
        validation_pocket = normalize(
            np.stack(
                [pocket_features[validation_sequences[index]] for index in validation_pocket_index]
            )
        )
        pocket_similarity = validation_pocket @ train_pocket.T
        hybrid_similarity[np.ix_(validation_pocket_index, train_pocket_index)] = 0.5 * (
            hybrid_similarity[np.ix_(validation_pocket_index, train_pocket_index)]
            + pocket_similarity
        )

    aggregates_raw: dict[tuple[str, str, str], list[object]] = {}
    endpoint_sum: dict[str, float] = {}
    endpoint_count: dict[str, int] = {}
    for sequence, endpoint, replacement, fragment_a, fragment_b, context, delta in zip(
        map(str, train["sequence_sha256"]),
        map(str, train["standard_type"]),
        map(str, train["undirected_replacement"]),
        map(str, train["fragment_a"]),
        map(str, train["fragment_b"]),
        map(str, train["context_smiles"]),
        map(float, train["delta_pactivity"]),
    ):
        canonical = orientation(fragment_a, fragment_b, replacement) * delta
        key = (sequence, endpoint, replacement)
        if key not in aggregates_raw:
            aggregates_raw[key] = [0.0, 0, context]
        aggregates_raw[key][0] += canonical
        aggregates_raw[key][1] += 1
        endpoint_sum[endpoint] = endpoint_sum.get(endpoint, 0.0) + delta
        endpoint_count[endpoint] = endpoint_count.get(endpoint, 0) + 1
    aggregates = {
        key: Aggregate(
            sequence=key[0],
            endpoint=key[1],
            replacement=key[2],
            canonical_delta=float(value[0]) / int(value[1]),
            count=int(value[1]),
            context=str(value[2]),
        )
        for key, value in aggregates_raw.items()
    }
    by_sequence_endpoint: dict[tuple[str, str], list[Aggregate]] = {}
    for aggregate in aggregates.values():
        by_sequence_endpoint.setdefault(
            (aggregate.sequence, aggregate.endpoint), []
        ).append(aggregate)

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    molecule_fp_cache: dict[str, Any] = {}
    transformation_fp_cache: dict[str, tuple[Any, Any] | None] = {}

    def molecule_fp(smiles: str):
        if smiles not in molecule_fp_cache:
            molecule = Chem.MolFromSmiles(smiles)
            molecule_fp_cache[smiles] = (
                generator.GetFingerprint(molecule) if molecule is not None else None
            )
        return molecule_fp_cache[smiles]

    def transformation_fp(replacement: str):
        if replacement not in transformation_fp_cache:
            left, right = transformation_parts(replacement)
            left_fp, right_fp = molecule_fp(left), molecule_fp(right)
            transformation_fp_cache[replacement] = (
                (left_fp, right_fp) if left_fp is not None and right_fp is not None else None
            )
        return transformation_fp_cache[replacement]

    validation_rows_by_sequence: dict[str, list[int]] = {}
    for index, sequence in enumerate(map(str, validation["sequence_sha256"])):
        validation_rows_by_sequence.setdefault(sequence, []).append(index)

    truth = np.asarray(validation["delta_pactivity"], dtype=np.float64)
    endpoint_mean = {
        endpoint: endpoint_sum[endpoint] / endpoint_count[endpoint]
        for endpoint in endpoint_sum
    }
    predictions = {
        "endpoint_mean": np.asarray(
            [endpoint_mean[str(value)] for value in validation["standard_type"]]
        ),
        "esm_exact": np.zeros(len(truth), dtype=np.float64),
        "esm_approximate": np.zeros(len(truth), dtype=np.float64),
        "hybrid_exact": np.zeros(len(truth), dtype=np.float64),
        "hybrid_approximate": np.zeros(len(truth), dtype=np.float64),
    }
    coverage = {name: np.zeros(len(truth), dtype=bool) for name in predictions if name != "endpoint_mean"}
    sequence_to_train_index = {value: index for index, value in enumerate(train_sequences)}
    sequence_to_validation_index = {
        value: index for index, value in enumerate(validation_sequences)
    }

    def predict_for_similarity(similarity: np.ndarray, prefix: str) -> None:
        for validation_sequence, row_indices in validation_rows_by_sequence.items():
            validation_index = sequence_to_validation_index[validation_sequence]
            protein_scores = similarity[validation_index]
            neighbor_positions = np.argpartition(
                -protein_scores, min(args.protein_neighbors, len(protein_scores)) - 1
            )[: args.protein_neighbors]
            neighbor_sequences = [train_sequences[index] for index in neighbor_positions]
            candidates_by_endpoint: dict[str, list[Aggregate]] = {}
            for neighbor_sequence in neighbor_sequences:
                for endpoint in ("KI", "KD"):
                    candidates_by_endpoint.setdefault(endpoint, []).extend(
                        by_sequence_endpoint.get((neighbor_sequence, endpoint), [])
                    )
            approximate_cache: dict[tuple[str, str], list[tuple[Aggregate, float, int]]] = {}
            for row_index in row_indices:
                endpoint = str(validation["standard_type"][row_index])
                replacement = str(validation["undirected_replacement"][row_index])
                fragment_a = str(validation["fragment_a"][row_index])
                fragment_b = str(validation["fragment_b"][row_index])
                context = str(validation["context_smiles"][row_index])
                query_orientation = orientation(fragment_a, fragment_b, replacement)
                candidates = candidates_by_endpoint.get(endpoint, [])
                exact = [candidate for candidate in candidates if candidate.replacement == replacement]

                def combine(selected: list[tuple[Aggregate, float, int]]) -> tuple[float, bool]:
                    if not selected:
                        return endpoint_mean[endpoint], False
                    context_fp = molecule_fp(context)
                    raw_weights = []
                    values = []
                    for candidate, chemical_similarity, flip in selected:
                        protein_similarity = protein_scores[
                            sequence_to_train_index[candidate.sequence]
                        ]
                        candidate_context_fp = molecule_fp(candidate.context)
                        context_similarity = (
                            DataStructs.TanimotoSimilarity(context_fp, candidate_context_fp)
                            if context_fp is not None and candidate_context_fp is not None
                            else 0.0
                        )
                        raw_weights.append(
                            math.exp((float(protein_similarity) - 1.0) / 0.10)
                            * chemical_similarity**4
                            * (0.5 + 0.5 * context_similarity)
                            * min(math.log1p(candidate.count), 3.0)
                        )
                        values.append(flip * candidate.canonical_delta)
                    weights = np.asarray(raw_weights, dtype=np.float64)
                    if not np.isfinite(weights).all() or weights.sum() <= 1e-20:
                        return endpoint_mean[endpoint], False
                    canonical_prediction = float(np.dot(weights, values) / weights.sum())
                    return query_orientation * canonical_prediction, True

                exact_prediction, exact_covered = combine(
                    [(candidate, 1.0, 1) for candidate in exact]
                )
                predictions[f"{prefix}_exact"][row_index] = exact_prediction
                coverage[f"{prefix}_exact"][row_index] = exact_covered

                cache_key = (endpoint, replacement)
                if cache_key not in approximate_cache:
                    query_fp = transformation_fp(replacement)
                    scored = []
                    if query_fp is not None and candidates:
                        valid_candidates = []
                        left_fps, right_fps = [], []
                        for candidate in candidates:
                            candidate_fp = transformation_fp(candidate.replacement)
                            if candidate_fp is not None:
                                valid_candidates.append(candidate)
                                left_fps.append(candidate_fp[0])
                                right_fps.append(candidate_fp[1])
                        if valid_candidates:
                            same = 0.5 * (
                                np.asarray(DataStructs.BulkTanimotoSimilarity(query_fp[0], left_fps))
                                + np.asarray(DataStructs.BulkTanimotoSimilarity(query_fp[1], right_fps))
                            )
                            crossed = 0.5 * (
                                np.asarray(DataStructs.BulkTanimotoSimilarity(query_fp[0], right_fps))
                                + np.asarray(DataStructs.BulkTanimotoSimilarity(query_fp[1], left_fps))
                            )
                            score = np.maximum(same, crossed)
                            count = min(args.chemical_neighbors, len(score))
                            chosen = np.argpartition(-score, count - 1)[:count]
                            scored = [
                                (
                                    valid_candidates[index],
                                    float(score[index]),
                                    -1 if crossed[index] > same[index] else 1,
                                )
                                for index in chosen
                                if score[index] >= 0.35
                            ]
                    approximate_cache[cache_key] = scored
                approximate_prediction, approximate_covered = combine(
                    approximate_cache[cache_key]
                )
                predictions[f"{prefix}_approximate"][row_index] = approximate_prediction
                coverage[f"{prefix}_approximate"][row_index] = approximate_covered

    predict_for_similarity(global_similarity, "esm")
    predict_for_similarity(hybrid_similarity, "hybrid")

    endpoint = np.asarray(list(map(str, validation["standard_type"])))
    report = {
        "schema_version": "m15-similarity-retrieval-v1",
        "development_only": True,
        "validation_labels_used_for_retrieval": False,
        "train_sha256": sha256_file(args.train),
        "validation_sha256": sha256_file(args.validation),
        "esm_cache_sha256": sha256_file(args.esm_cache),
        "pocket_map_sha256": sha256_file(args.pocket_map),
        "protein_neighbors": args.protein_neighbors,
        "chemical_neighbors": args.chemical_neighbors,
        "train_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "train_pocket_sequences": len(train_pocket_index),
        "validation_pocket_sequences": len(validation_pocket_index),
        "methods": {},
    }
    for name, prediction in predictions.items():
        method = {
            "all": metrics(truth, prediction),
            "Ki": metrics(truth[endpoint == "KI"], prediction[endpoint == "KI"]),
            "Kd": metrics(truth[endpoint == "KD"], prediction[endpoint == "KD"]),
        }
        if name in coverage:
            method["retrieval_coverage"] = float(coverage[name].mean())
            if coverage[name].any():
                method["covered_only"] = metrics(
                    truth[coverage[name]], prediction[coverage[name]]
                )
        report["methods"][name] = method

    args.output.mkdir(parents=True)
    prediction_table = {
        "evidence_id": list(map(str, validation["evidence_id"])),
        "true_delta_pactivity": truth,
        "endpoint": endpoint,
    }
    prediction_table.update(predictions)
    for name, mask in coverage.items():
        prediction_table[f"{name}_covered"] = mask
    pq.write_table(
        pa.table(prediction_table),
        args.output / "validation_predictions.parquet",
        compression="zstd",
    )
    (args.output / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
