from __future__ import annotations

import base64


def encode_replacement_id(replacement: str) -> str:
    return base64.urlsafe_b64encode(replacement.encode("utf-8")).decode("ascii").rstrip("=")


def decode_replacement_id(identifier: str) -> str:
    if not identifier or len(identifier) > 1000:
        raise ValueError("无效的替换标识符")
    padding = "=" * (-len(identifier) % 4)
    try:
        value = base64.urlsafe_b64decode(identifier + padding).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("无效的替换标识符") from exc
    if value.count(">>") != 1:
        raise ValueError("无效的替换标识符")
    return value


def orient_replacement(source_fragment: str, destination_fragment: str) -> tuple[str, int]:
    """Return the stored lexical key and sign for the requested direction."""
    if source_fragment == destination_fragment:
        raise ValueError("源片段和目标片段不能相同")
    if source_fragment < destination_fragment:
        return f"{source_fragment}>>{destination_fragment}", 1
    return f"{destination_fragment}>>{source_fragment}", -1
