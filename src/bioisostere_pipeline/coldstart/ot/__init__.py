"""Optimal-transport interaction blocks for cold-start TransMMP.

This package is deliberately dependency-light: it imports only ``torch`` and
never imports other ``bioisostere_pipeline`` modules.  That keeps it loadable
from the vendored M14 tree, which ships a separate ``bioisostere_pipeline``
package and therefore cannot import ``bioisostere_pipeline.coldstart`` directly.
"""

from .attention import (
    HybridOTCrossAttentionBlock,
    OTTransportAttentionBlock,
    TransportAttention,
    cosine_cost,
    make_cross_block,
)
from .sinkhorn import sinkhorn_log

__all__ = [
    "HybridOTCrossAttentionBlock",
    "OTTransportAttentionBlock",
    "TransportAttention",
    "cosine_cost",
    "make_cross_block",
    "sinkhorn_log",
]
