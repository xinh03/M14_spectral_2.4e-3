"""Runtime ESM-2 encoding compatible with the frozen M12 pooled cache."""

from __future__ import annotations

from collections import OrderedDict
import importlib.util
from pathlib import Path
from typing import Any


def _windows(sequence: str, size: int, overlap: int) -> list[str]:
    if len(sequence) <= size:
        return [sequence]
    starts = list(range(0, len(sequence) - size + 1, size - overlap))
    final = len(sequence) - size
    if starts[-1] != final:
        starts.append(final)
    return [sequence[start : start + size] for start in starts]


class RuntimeESM2Encoder:
    """Lazily load the exact local ESM-2 model and cache pooled tensors."""

    def __init__(
        self,
        model_directory: Path,
        *,
        window_size: int = 1022,
        window_overlap: int = 128,
        cache_size: int = 64,
    ) -> None:
        self.model_directory = model_directory
        self.window_size = window_size
        self.window_overlap = window_overlap
        self.cache_size = cache_size
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()

    @property
    def ready(self) -> bool:
        return self.model_directory.is_dir() and importlib.util.find_spec("transformers") is not None

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_directory.is_dir():
            raise ValueError(f"缺少在线蛋白编码器：{self.model_directory}")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ValueError(
                "网页模型环境缺少 transformers；无法为新序列生成 ESM-2 表示。"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_directory, local_files_only=True
        )
        model = AutoModel.from_pretrained(
            self.model_directory, local_files_only=True
        ).eval().requires_grad_(False)
        model.to("cpu")
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def encode(self, sequence: str, sequence_hash: str) -> tuple[Any, Any]:
        cached = self._cache.get(sequence_hash)
        if cached is not None:
            self._cache.move_to_end(sequence_hash)
            return cached
        self._load()
        torch = self._torch
        windows = _windows(sequence, self.window_size, self.window_overlap)
        hidden_dim = int(self._model.config.hidden_size)
        total = torch.zeros(hidden_dim, dtype=torch.float64)
        maximum = torch.full((hidden_dim,), -torch.inf, dtype=torch.float32)
        count = 0
        with torch.inference_mode():
            for window in windows:
                encoded = self._tokenizer(
                    window,
                    return_tensors="pt",
                    add_special_tokens=True,
                )
                hidden = self._model(**encoded).last_hidden_state[0, 1 : 1 + len(window)].float()
                total += hidden.double().sum(dim=0)
                maximum = torch.maximum(maximum, hidden.amax(dim=0))
                count += len(window)
        if count <= 0 or not torch.isfinite(maximum).all():
            raise ValueError("ESM-2 在线编码产生空或非有限蛋白表示")
        value = ((total / count).float().contiguous(), maximum.contiguous())
        self._cache[sequence_hash] = value
        self._cache.move_to_end(sequence_hash)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return value
