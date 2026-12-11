"""ESM-2 + predicted Foldseek 3Di bridge (structure-free at inference).

The package is intentionally self-contained and additive: existing protein
modes (pooled/residue/pocket/pocket_contact) do not import it.
"""

from .data import (
    AA_ORDER,
    FOLDSEEK_3DI_ALPHABET,
    IGNORE_3DI,
    SAPROT_DI_ORDER,
    SAPROT_SPECIAL_COUNT,
    SAPROT_VOCAB_SIZE,
    foldseek_char_to_state,
    state_to_saprot_di_index,
)
from .features import (
    cosine_logits,
    expected_embedding,
    extract_saprot_prototypes,
    make_random_prototypes,
)

__all__ = [
    "AA_ORDER",
    "FOLDSEEK_3DI_ALPHABET",
    "IGNORE_3DI",
    "SAPROT_DI_ORDER",
    "SAPROT_SPECIAL_COUNT",
    "SAPROT_VOCAB_SIZE",
    "foldseek_char_to_state",
    "state_to_saprot_di_index",
    "cosine_logits",
    "expected_embedding",
    "extract_saprot_prototypes",
    "make_random_prototypes",
]
