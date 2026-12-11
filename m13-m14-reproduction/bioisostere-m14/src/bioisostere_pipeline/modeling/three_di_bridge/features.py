"""SaProt prototype extraction, cosine classification, and expected embeddings.

All functions are NumPy-first so the offline heads/caches do not depend on the
training environment. The model adapter converts to torch at the boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .data import (
    AA_ORDER,
    DI_STATE_COUNT,
    FOLDSEEK_3DI_ALPHABET,
    SAPROT_DI_ORDER,
    SAPROT_SPECIAL_COUNT,
    SAPROT_VOCAB_SIZE,
    state_to_saprot_di_index,
)


def _read_vocab(vocab_path: str | Path) -> list[str]:
    lines = [line.rstrip("\n") for line in Path(vocab_path).read_text(encoding="utf-8").splitlines()]
    if len(lines) != SAPROT_VOCAB_SIZE:
        raise ValueError(f"SaProt vocab must have {SAPROT_VOCAB_SIZE} lines, got {len(lines)}")
    expected_specials = ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"]
    if lines[:SAPROT_SPECIAL_COUNT] != expected_specials:
        raise ValueError(f"unexpected SaProt specials: {lines[:SAPROT_SPECIAL_COUNT]}")
    return lines


def _validate_token_formula(vocab: list[str]) -> None:
    aa_order = AA_ORDER
    di_order = SAPROT_DI_ORDER + "#"
    if len(aa_order) != 21 or len(di_order) != 21:
        raise ValueError("SaProt AA/3Di orders must each contain 21 symbols")
    for aa_index, aa in enumerate(aa_order):
        for di_index, di in enumerate(di_order):
            token_id = SAPROT_SPECIAL_COUNT + aa_index * 21 + di_index
            if vocab[token_id] != aa + di:
                raise ValueError(
                    f"SaProt token formula mismatch at {token_id}: "
                    f"expected {aa + di!r}, got {vocab[token_id]!r}"
                )


def _l2_normalize(array: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.maximum(norm, eps)


def extract_saprot_prototypes(
    embedding_weight: np.ndarray | Any,
    vocab_path: str | Path,
    *,
    center: bool = True,
) -> dict[str, np.ndarray | float | int]:
    """Extract a 20x480 Foldseek-ordered 3Di prototype table from SaProt.

    ``embedding_weight`` may be a NumPy array or a torch tensor of shape
    ``[446, 480]``. Row ``j`` corresponds to Foldseek state ``j`` (alphabet
    ``ACDEFGHIKLMNPQRSTVWY``), obtained by averaging SaProt's combined-token
    embeddings over the 20 standard amino acids.
    """
    weight = np.asarray(embedding_weight, dtype=np.float32)
    if weight.ndim != 2 or weight.shape[0] != SAPROT_VOCAB_SIZE:
        raise ValueError(f"SaProt embedding must be [{SAPROT_VOCAB_SIZE},D], got {weight.shape}")
    vocab = _read_vocab(vocab_path)
    _validate_token_formula(vocab)

    aa_indices = list(range(20))  # standard AAs, excluding '#' at index 20
    prototypes_raw = np.zeros((DI_STATE_COUNT, weight.shape[1]), dtype=np.float32)
    token_ids = np.zeros((DI_STATE_COUNT, len(aa_indices)), dtype=np.int16)
    for state in range(DI_STATE_COUNT):
        saprot_di = state_to_saprot_di_index(state)
        ids = np.asarray(
            [SAPROT_SPECIAL_COUNT + aa * 21 + saprot_di for aa in aa_indices],
            dtype=np.int64,
        )
        token_ids[state] = ids
        prototypes_raw[state] = weight[ids].mean(axis=0)

    # Diagnostic AA prototypes (mean over 3Di states) in Foldseek AA order.
    aa_raw = np.zeros((20, weight.shape[1]), dtype=np.float32)
    for aa in range(20):
        ids = np.asarray(
            [SAPROT_SPECIAL_COUNT + aa * 21 + di for di in range(20)],
            dtype=np.int64,
        )
        aa_raw[aa] = weight[ids].mean(axis=0)

    center_vector = prototypes_raw.mean(axis=0, keepdims=True) if center else np.zeros((1, weight.shape[1]), dtype=np.float32)
    centered = prototypes_raw - center_vector
    prototypes = _l2_normalize(centered)
    prototype_cosine = prototypes @ prototypes.T
    pairwise = prototype_cosine[~np.eye(DI_STATE_COUNT, dtype=bool)]
    return {
        "prototypes": prototypes.astype(np.float32),
        "prototypes_raw": prototypes_raw.astype(np.float32),
        "prototypes_center": center_vector.astype(np.float32),
        "aa_prototypes_raw": aa_raw.astype(np.float32),
        "token_id_matrix": token_ids,
        "prototype_cosine": prototype_cosine.astype(np.float32),
        "aa_order": np.asarray(AA_ORDER),
        "foldseek_di_order": np.asarray(FOLDSEEK_3DI_ALPHABET),
        "saprot_vocab_di_order": np.asarray(SAPROT_DI_ORDER),
        "special_count": SAPROT_SPECIAL_COUNT,
        "vocab_size": SAPROT_VOCAB_SIZE,
        "dimension": weight.shape[1],
        "mean_pairwise_cosine": float(pairwise.mean()),
        "max_pairwise_cosine": float(pairwise.max()),
        "min_pairwise_cosine": float(pairwise.min()),
    }


def make_random_prototypes(
    dimension: int = 480, *, seed: int = 20261109, center: bool = True
) -> dict[str, np.ndarray | float | int]:
    """Seeded random control prototypes (same shape/normalisation)."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(DI_STATE_COUNT, dimension)).astype(np.float32)
    center_vector = raw.mean(axis=0, keepdims=True) if center else np.zeros((1, dimension), dtype=np.float32)
    prototypes = _l2_normalize(raw - center_vector)
    cosine = prototypes @ prototypes.T
    pairwise = cosine[~np.eye(DI_STATE_COUNT, dtype=bool)]
    return {
        "prototypes": prototypes.astype(np.float32),
        "prototypes_raw": raw,
        "prototypes_center": center_vector.astype(np.float32),
        "prototype_cosine": cosine.astype(np.float32),
        "mean_pairwise_cosine": float(pairwise.mean()),
        "max_pairwise_cosine": float(pairwise.max()),
        "min_pairwise_cosine": float(pairwise.min()),
        "dimension": int(dimension),
        "seed": int(seed),
    }


def cosine_logits(
    embeddings: np.ndarray, prototypes: np.ndarray, *, temperature: float = 0.1
) -> np.ndarray:
    """Cosine logits ``<normalize(embeddings), normalize(prototypes)> / tau``."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    embeddings = np.asarray(embeddings, dtype=np.float32)
    prototypes = np.asarray(prototypes, dtype=np.float32)
    if embeddings.shape[-1] != prototypes.shape[-1]:
        raise ValueError("embedding/prototype dimensions differ")
    normalized = _l2_normalize(embeddings)
    return (normalized @ _l2_normalize(prototypes).T) / float(temperature)


def expected_embedding(probabilities: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    """Return ``p @ E`` for ``p[...,20]`` and ``E[20,D]``."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    prototypes = np.asarray(prototypes, dtype=np.float32)
    if probabilities.shape[-1] != prototypes.shape[0]:
        raise ValueError("probability columns must match prototype rows")
    return probabilities @ prototypes


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float32)
    shifted = logits - logits.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def prediction_summary(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """Confidence and entropy summaries for a ``[L,20]`` probability matrix."""
    probabilities = np.asarray(probabilities, dtype=np.float32)
    clipped = np.clip(probabilities, 1e-12, 1.0)
    entropy = -(probabilities * np.log(clipped)).sum(axis=-1)
    return {
        "confidence": probabilities.max(axis=-1).astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


def _bin_boundaries(length: int, maximum: int) -> np.ndarray:
    """Deterministic boundaries matching ``compress_residue_tokens``."""
    if length < 1:
        raise ValueError("length must be positive")
    if maximum < 2:
        raise ValueError("maximum must be at least 2")
    if length <= maximum:
        return np.arange(length + 1, dtype=np.int64)
    boundaries = np.floor(np.linspace(0, length, maximum + 1, dtype=np.float64)).astype(np.int64)
    within = np.minimum(np.maximum(boundaries, 0), length)
    cursor = 0
    for index in range(len(within)):
        cursor = max(cursor, int(within[index]))
        within[index] = cursor
    within[-1] = length
    return within


def compress_pair(
    esm_tokens: np.ndarray, three_di_tokens: np.ndarray, *, maximum: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool two aligned ``[L,D]`` streams with identical bin boundaries."""
    esm_tokens = np.asarray(esm_tokens, dtype=np.float32)
    three_di_tokens = np.asarray(three_di_tokens, dtype=np.float32)
    if esm_tokens.ndim != 2 or three_di_tokens.ndim != 2:
        raise ValueError("both streams must be [L,D]")
    if esm_tokens.shape != three_di_tokens.shape:
        raise ValueError(f"stream shapes differ: {esm_tokens.shape} != {three_di_tokens.shape}")
    if esm_tokens.shape[0] <= maximum:
        return esm_tokens, three_di_tokens
    boundaries = _bin_boundaries(esm_tokens.shape[0], maximum)
    esm_out = np.empty((maximum, esm_tokens.shape[1]), dtype=np.float32)
    di_out = np.empty_like(esm_out)
    for index in range(maximum):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        if end <= start:
            # Degenerate empty bin (possible only for pathological inputs);
            # reuse the previous residue rather than emitting NaN.
            start = max(0, start - 1)
            end = min(esm_tokens.shape[0], start + 1)
        esm_out[index] = esm_tokens[start:end].mean(axis=0)
        di_out[index] = three_di_tokens[start:end].mean(axis=0)
    return esm_out, di_out


def compress_binary_labels(labels: np.ndarray, *, maximum: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Max-pool binary labels and an annotated mask over the same bins."""
    labels = np.asarray(labels, dtype=np.uint8).reshape(-1)
    annotated = labels != 255
    if labels.shape[0] <= maximum:
        return (labels == 1).astype(np.uint8), annotated.astype(np.uint8)
    boundaries = _bin_boundaries(labels.shape[0], maximum)
    pooled = np.zeros(maximum, dtype=np.uint8)
    annotated_out = np.zeros(maximum, dtype=np.uint8)
    for index in range(maximum):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        window = labels[start:end]
        annotated_out[index] = int(np.any(window != 255))
        pooled[index] = int(np.any(window == 1))
    return pooled, annotated_out


def compress_scores(scores: np.ndarray, *, maximum: int = 128) -> np.ndarray:
    """Max-pool per-residue keyness scores over the same bins."""
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.shape[0] <= maximum:
        return scores
    boundaries = _bin_boundaries(scores.shape[0], maximum)
    out = np.zeros(maximum, dtype=np.float32)
    for index in range(maximum):
        start, end = int(boundaries[index]), int(boundaries[index + 1])
        out[index] = scores[start:end].max() if end > start else 0.0
    return out
