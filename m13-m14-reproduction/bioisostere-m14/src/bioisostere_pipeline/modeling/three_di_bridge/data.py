"""Constants, alphabets, LMDB serialisation, and manifest helpers.

Serialisation is deliberately explicit (magic + little-endian header + C-order
payload) so caches can be audited without importing torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# Foldseek's 3Di alphabet, in the order emitted by
# ``foldseek structureto3didescriptor``. Verified from the released binary.
FOLDSEEK_3DI_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
# SaProt's 3Di vocabulary order (the vocab.txt column order). The same 20
# letters, different order; prototypes must be reordered into Foldseek order.
SAPROT_DI_ORDER = "pynwrqhgdlvtmfsaeikc"
# SaProt's amino-acid order in vocab.txt (20 standard AAs plus '#').
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY#"
SAPROT_VOCAB_SIZE = 446
SAPROT_SPECIAL_COUNT = 5
IGNORE_3DI = 255

DI_STATE_COUNT = 20
_ALPHABET_INDEX = {char: index for index, char in enumerate(FOLDSEEK_3DI_ALPHABET)}
_SAPROT_DI_INDEX = {char: index for index, char in enumerate(SAPROT_DI_ORDER)}

# Foldseek state -> SaProt vocab column for the lowercase letter.
FOLDSEEK_STATE_TO_SAPROT_DI_INDEX = tuple(
    _SAPROT_DI_INDEX[char.lower()] for char in FOLDSEEK_3DI_ALPHABET
)

# Keyness label sources.
KEYNESS_SOURCE_NONE = 0
KEYNESS_SOURCE_P2RANK_REAL = 1
KEYNESS_SOURCE_PDBE = 2
KEYNESS_SOURCE_UNION = 3

# 3Di label flag bits.
FLAG_HAS_STRUCTURE = 1 << 0
FLAG_EXACT_MATCH = 1 << 1
FLAG_ALIGNED = 1 << 2
FLAG_PLDDT_MASKED = 1 << 3


def foldseek_char_to_state(char: str, *, strict: bool = False) -> int:
    """Map one Foldseek 3Di character to its 0..19 state.

    Foldseek emits uppercase letters in ``FOLDSEEK_3DI_ALPHABET``. ``#`` and
    common gap characters map to ``IGNORE_3DI``. With ``strict=True`` any other
    character raises instead of being silently masked.
    """
    if not char:
        raise ValueError("3Di character must be non-empty")
    if char in {"#", "-", ".", "X", "x"}:
        return IGNORE_3DI
    state = _ALPHABET_INDEX.get(char.upper())
    if state is None:
        if strict:
            raise ValueError(f"unknown Foldseek 3Di character: {char!r}")
        return IGNORE_3DI
    return state


def state_to_saprot_di_index(state: int) -> int:
    """Return the SaProt vocab column index for a Foldseek 0..19 state."""
    if not 0 <= state < DI_STATE_COUNT:
        raise ValueError(f"3Di state must be in [0,{DI_STATE_COUNT}), got {state}")
    return FOLDSEEK_STATE_TO_SAPROT_DI_INDEX[state]


def decode_3di_string(text: str, *, strict: bool = True) -> np.ndarray:
    """Decode a Foldseek ``struc_seq`` into a uint8 label array."""
    return np.asarray(
        [foldseek_char_to_state(char, strict=strict) for char in text],
        dtype=np.uint8,
    )


def plddt_to_uint8(values: np.ndarray) -> np.ndarray:
    """Clip pLDDT (0..100) into uint8; unknown values become 0."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("pLDDT must be one-dimensional")
    if np.any(~np.isfinite(values)):
        values = np.nan_to_num(values, nan=0.0, posinf=100.0, neginf=0.0)
    return np.clip(np.rint(values), 0, 100).astype(np.uint8)


# ---------------------------------------------------------------------------
# LMDB payloads
# ---------------------------------------------------------------------------


def pack_3di_labels(
    labels: np.ndarray, plddt: np.ndarray, *, flags: int = 0
) -> bytes:
    labels = np.asarray(labels, dtype=np.uint8).reshape(-1)
    plddt = np.asarray(plddt, dtype=np.uint8).reshape(-1)
    if labels.shape != plddt.shape:
        raise ValueError(f"labels/plddt length mismatch: {labels.shape} != {plddt.shape}")
    if np.any((labels != IGNORE_3DI) & (labels >= DI_STATE_COUNT)):
        raise ValueError("3Di labels must be 0..19 or 255")
    if np.any(plddt > 100):
        raise ValueError("pLDDT must be 0..100")
    return b"3DI1" + struct.pack("<IB", len(labels), int(flags) & 0xFF) + labels.tobytes() + plddt.tobytes()


def unpack_3di_labels(payload: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    if len(payload) < 9 or payload[:4] != b"3DI1":
        raise ValueError("not a 3DI1 payload")
    length, flags = struct.unpack("<IB", payload[4:9])
    expected = 9 + 2 * length
    if len(payload) != expected:
        raise ValueError(f"3DI1 payload length {len(payload)} != {expected}")
    labels = np.frombuffer(payload[9 : 9 + length], dtype=np.uint8).copy()
    plddt = np.frombuffer(payload[9 + length :], dtype=np.uint8).copy()
    return labels, plddt, int(flags)


def pack_expected_3di(array: np.ndarray) -> bytes:
    """Pack ``[L, D]`` float array as float16 C-order."""
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError("expected 3Di must be [L, D]")
    if not np.all(np.isfinite(array)):
        raise ValueError("expected 3Di contains non-finite values")
    length, dimension = array.shape
    if length > 0xFFFFFFFF or dimension > 0xFFFF:
        raise ValueError("expected 3Di dimensions overflow header")
    payload = array.astype("<f2", copy=False).tobytes(order="C")
    return b"E3D1" + struct.pack("<IH", length, dimension) + payload


def unpack_expected_3di(payload: bytes) -> np.ndarray:
    if len(payload) < 10 or payload[:4] != b"E3D1":
        raise ValueError("not an E3D1 payload")
    length, dimension = struct.unpack("<IH", payload[4:10])
    expected = 10 + length * dimension * 2
    if len(payload) != expected:
        raise ValueError(f"E3D1 payload length {len(payload)} != {expected}")
    return np.frombuffer(payload[10:], dtype="<f2").reshape(length, dimension).astype(np.float32).copy()


def pack_3di_probs(array: np.ndarray) -> bytes:
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[1] != DI_STATE_COUNT:
        raise ValueError("3Di probabilities must be [L, 20]")
    if not np.all(np.isfinite(array)):
        raise ValueError("3Di probabilities contain non-finite values")
    length = array.shape[0]
    return b"3DP1" + struct.pack("<IB", length, DI_STATE_COUNT) + array.astype("<f2", copy=False).tobytes(order="C")


def unpack_3di_probs(payload: bytes) -> np.ndarray:
    if len(payload) < 9 or payload[:4] != b"3DP1":
        raise ValueError("not a 3DP1 payload")
    length, classes = struct.unpack("<IB", payload[4:9])
    if classes != DI_STATE_COUNT:
        raise ValueError(f"unexpected 3Di class count {classes}")
    expected = 9 + length * classes * 2
    if len(payload) != expected:
        raise ValueError(f"3DP1 payload length {len(payload)} != {expected}")
    return np.frombuffer(payload[9:], dtype="<f2").reshape(length, classes).astype(np.float32).copy()


def pack_keyness_labels(target: np.ndarray, *, source: int = KEYNESS_SOURCE_NONE) -> bytes:
    target = np.asarray(target, dtype=np.uint8).reshape(-1)
    if np.any((target != 0) & (target != 1) & (target != IGNORE_3DI)):
        raise ValueError("keyness targets must be 0, 1, or 255")
    if not 0 <= int(source) <= 255:
        raise ValueError("keyness source must be 0..255")
    return b"KEY1" + struct.pack("<IB", len(target), int(source)) + target.tobytes()


def unpack_keyness_labels(payload: bytes) -> tuple[np.ndarray, int]:
    if len(payload) < 9 or payload[:4] != b"KEY1":
        raise ValueError("not a KEY1 payload")
    length, source = struct.unpack("<IB", payload[4:9])
    expected = 9 + length
    if len(payload) != expected:
        raise ValueError(f"KEY1 payload length {len(payload)} != {expected}")
    target = np.frombuffer(payload[9:], dtype=np.uint8).copy()
    return target, int(source)


def pack_keyness_scores(scores: np.ndarray) -> bytes:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(scores)):
        raise ValueError("keyness scores contain non-finite values")
    return b"KYS1" + struct.pack("<I", len(scores)) + scores.astype("<f2").tobytes()


def unpack_keyness_scores(payload: bytes) -> np.ndarray:
    if len(payload) < 8 or payload[:4] != b"KYS1":
        raise ValueError("not a KYS1 payload")
    (length,) = struct.unpack("<I", payload[4:8])
    expected = 8 + length * 2
    if len(payload) != expected:
        raise ValueError(f"KYS1 payload length {len(payload)} != {expected}")
    return np.frombuffer(payload[8:], dtype="<f2").astype(np.float32).copy()


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def cache_manifest_sha(path: str | Path) -> str:
    """SHA256 of an LMDB's ``data.mdb`` (or of a plain file)."""
    path = Path(path)
    if path.is_dir():
        path = path / "data.mdb"
    if not path.exists():
        raise FileNotFoundError(path)
    return sha256_file(path)
