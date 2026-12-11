from __future__ import annotations

import contextlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from .metrics import classification_metrics, regression_metrics, validation_composite
from .models import MultitaskOutput


@dataclass
class TrainerConfig:
    max_epochs: int = 100
    minimum_epochs: int = 8
    patience: int = 10
    minimum_delta: float = 0.001
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_accumulation_steps: int = 1
    gradient_clip_norm: float = 1.0
    regression_loss_weight: float = 1.0
    classification_loss_weight: float = 1.0
    reverse_loss_weight: float = 0.1
    mixed_precision: str = "bf16"
    fail_on_nonfinite: bool = True
    seed: int = 20260731


@dataclass
class TrainResult:
    best_epoch: int
    best_score: float
    epochs_completed: int
    termination_reason: str
    best_metrics: dict[str, Any]
    checkpoint_path: str


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def distributed_context() -> tuple[int, int, int]:
    return (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("LOCAL_RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )


def initialize_distributed(backend: str | None = None) -> tuple[torch.device, int, int]:
    rank, local_rank, world_size = distributed_context()
    if world_size > 1 and not torch.distributed.is_initialized():
        selected_backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        torch.distributed.init_process_group(selected_backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")
    return device, rank, world_size


def _move(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if hasattr(value, "to"):
        return value.to(device)
    return value


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: _move(value, device) for key, value in batch.items()}


def reverse_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    reversed_batch = dict(batch)
    pairs = (
        ("source_features", "destination_features"),
        ("source_graph", "destination_graph"),
        ("source_fragment_features", "destination_fragment_features"),
    )
    for left, right in pairs:
        if left in batch and right in batch:
            reversed_batch[left], reversed_batch[right] = batch[right], batch[left]
    return reversed_batch


def class_indices(delta: Tensor, threshold: float = 1.0) -> Tensor:
    labels = torch.ones_like(delta, dtype=torch.long)
    labels = torch.where(delta < -threshold, torch.zeros_like(labels), labels)
    labels = torch.where(delta > threshold, torch.full_like(labels, 2), labels)
    return labels


def multitask_loss(
    output: MultitaskOutput,
    reverse_output: MultitaskOutput,
    delta: Tensor,
    *,
    labels: Tensor | None = None,
    class_weights: Tensor | None = None,
    config: TrainerConfig = TrainerConfig(),
) -> tuple[Tensor, dict[str, float]]:
    labels = class_indices(delta) if labels is None else labels.long()
    regression = torch.nn.functional.huber_loss(output.regression, delta)
    classification = torch.nn.functional.cross_entropy(
        output.logits, labels, weight=class_weights
    )
    regression_reverse = (output.regression + reverse_output.regression).abs().mean()
    probability_reverse = (
        output.probabilities - reverse_output.probabilities[:, [2, 1, 0]]
    ).abs().mean()
    reverse_consistency = regression_reverse + probability_reverse
    total = (
        config.regression_loss_weight * regression
        + config.classification_loss_weight * classification
        + config.reverse_loss_weight * reverse_consistency
    )
    return total, {
        "regression_loss": float(regression.detach()),
        "classification_loss": float(classification.detach()),
        "reverse_consistency_loss": float(reverse_consistency.detach()),
        "total_loss": float(total.detach()),
    }


def compute_class_weights(labels: Iterable[int], cap: float = 10.0) -> Tensor:
    counts = np.bincount(np.fromiter(labels, dtype=np.int64), minlength=3)
    if np.any(counts == 0):
        raise ValueError(f"训练集三类都必须有样本，当前计数：{counts.tolist()}")
    weights = counts.sum() / (len(counts) * counts)
    weights = np.minimum(weights, cap)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def evaluate_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    precision: str = "bf16",
) -> dict[str, Any]:
    model.eval()
    # DDP.forward may synchronize buffers. Validation/test shards are allowed
    # to have unequal batch counts, so inference uses the wrapped module and
    # gathers predictions explicitly below instead of risking a collective hang.
    inference_model = model.module if isinstance(model, DistributedDataParallel) else model
    truth: list[float] = []
    predictions: list[float] = []
    classes: list[int] = []
    predicted_classes: list[int] = []
    with torch.no_grad():
        for original_batch in loader:
            batch = move_batch(original_batch, device)
            with _autocast(device, precision):
                output = inference_model(batch)
            delta = batch["delta"].float()
            truth.extend(delta.cpu().tolist())
            predictions.extend(output.regression.float().cpu().tolist())
            labels = batch.get("class_label")
            classes.extend(
                (class_indices(delta) if labels is None else labels.long()).cpu().tolist()
            )
            predicted_classes.extend(output.logits.argmax(dim=-1).cpu().tolist())
    if torch.distributed.is_initialized():
        # Numeric arrays avoid serializing millions of Python scalar objects on
        # full validation sets. They remain exact inputs to the shared evaluator.
        local = (
            np.asarray(truth, dtype=np.float32),
            np.asarray(predictions, dtype=np.float32),
            np.asarray(classes, dtype=np.int8),
            np.asarray(predicted_classes, dtype=np.int8),
        )
        gathered: list[Any] = [None for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather_object(gathered, local)
        truth = np.concatenate([item[0] for item in gathered])
        predictions = np.concatenate([item[1] for item in gathered])
        classes = np.concatenate([item[2] for item in gathered])
        predicted_classes = np.concatenate([item[3] for item in gathered])
    metrics = {
        "regression": regression_metrics(truth, predictions),
        "classification": classification_metrics(classes, predicted_classes),
    }
    metrics["validation_composite"] = validation_composite(metrics)
    return metrics


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # ``torch.load(..., map_location=device)`` also moves serialized RNG byte
    # tensors to CUDA.  PyTorch's RNG restoration APIs deliberately accept
    # CPU ByteTensor state only, so normalize checkpoint state explicitly.
    torch_state = state["torch"].detach().to(device="cpu", dtype=torch.uint8)
    torch.set_rng_state(torch_state)
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            item.detach().to(device="cpu", dtype=torch.uint8) for item in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def append_registry(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, line.encode("utf-8"))
    finally:
        os.close(descriptor)


def _read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"history.jsonl 第 {line_number} 行损坏") from exc
        if "epoch" not in record:
            raise RuntimeError(f"history.jsonl 第 {line_number} 行缺少 epoch")
        records.append(record)
    epochs = [int(record["epoch"]) for record in records]
    if len(epochs) != len(set(epochs)):
        raise RuntimeError("history.jsonl 存在重复 epoch，拒绝继续训练")
    if epochs != sorted(epochs):
        raise RuntimeError("history.jsonl epoch 非严格递增，拒绝继续训练")
    return records


def _append_history(path: Path, record: Mapping[str, Any]) -> None:
    """O_APPEND 单次写入一整行，并 fsync 后才返回。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        os.write(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _prepare_history_for_run(
    history_path: Path,
    *,
    start_epoch: int,
    resume_path: Path | None,
    checkpoint: Mapping[str, Any] | None,
    rank: int,
) -> None:
    records = _read_history(history_path)
    if resume_path is None:
        if records:
            raise RuntimeError("非 resume 训练发现已有 history.jsonl，拒绝覆盖或重复 epoch")
        return
    conflicting = [int(record["epoch"]) for record in records if int(record["epoch"]) >= start_epoch]
    if conflicting:
        raise RuntimeError(
            "resume 会与 history.jsonl 已有 epoch 冲突：" + ", ".join(map(str, conflicting))
        )
    checkpoint_epoch = start_epoch - 1
    matching = [record for record in records if int(record["epoch"]) == checkpoint_epoch]
    checkpoint_history = (checkpoint or {}).get("history_record")
    if checkpoint_history is not None and int(checkpoint_history.get("epoch", -1)) != checkpoint_epoch:
        raise RuntimeError("resume checkpoint 的 history_record epoch 与 checkpoint epoch 不一致")
    if matching and checkpoint and checkpoint.get("validation_metrics") is not None:
        if matching[0].get("validation_metrics") != checkpoint.get("validation_metrics"):
            raise RuntimeError("history.jsonl 与 resume checkpoint 的 validation metrics 冲突")
    if not matching and checkpoint_history is not None and rank == 0:
        recovered = dict(checkpoint_history)
        recovered["resumed_from"] = str(resume_path.resolve())
        recovered["recovered_from_checkpoint"] = True
        _append_history(history_path, recovered)


def _run_rank_zero_action(
    action,
    *,
    rank: int,
    description: str,
) -> None:
    """只有 rank 0 执行文件 I/O，并把成功/失败广播给所有进程。"""
    status: list[dict[str, str] | None] = [None]
    if rank == 0:
        try:
            action()
        except Exception as exc:  # broadcast a portable failure, not an exception object
            status[0] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "description": description,
            }
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(status, src=0)
    if status[0] is not None:
        failure = status[0]
        raise RuntimeError(
            f"rank0 {failure['description']} 失败：{failure['type']}: {failure['message']}"
        )


def train_model(
    model: nn.Module,
    train_loader,
    validation_loader,
    *,
    output_directory: str | Path,
    config: TrainerConfig = TrainerConfig(),
    class_weights: Tensor | None = None,
    resume: str | Path | None = None,
    compatibility_hashes: Mapping[str, str] | None = None,
    registry_path: str | Path | None = None,
    run_id: str | None = None,
    model_metadata: Mapping[str, Any] | None = None,
) -> TrainResult:
    seed_everything(config.seed)
    device, rank, world_size = initialize_distributed()
    model = model.to(device)
    unwrapped = model
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs)
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and config.mixed_precision == "fp16"
    )
    start_epoch = 0
    best_score = -math.inf
    best_epoch = -1
    patience_used = 0
    best_metrics: dict[str, Any] = {}
    compatibility_hashes = dict(compatibility_hashes or {})
    output_directory = Path(output_directory)
    checkpoint_path = output_directory / "best.pt"
    history_path = output_directory / "history.jsonl"
    resume_checkpoint: Mapping[str, Any] | None = None
    resumed_from = str(Path(resume).resolve()) if resume else None
    if resume:
        checkpoint = torch.load(resume, map_location=device)
        resume_checkpoint = checkpoint
        if checkpoint.get("compatibility_hashes", {}) != compatibility_hashes:
            raise RuntimeError("恢复训练失败：split/特征/配置哈希不兼容")
        if int(checkpoint.get("world_size", 1)) != world_size:
            raise RuntimeError("恢复训练失败：world size 与 checkpoint 不一致")
        unwrapped.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        _restore_rng_state(checkpoint["rng_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint.get("best_score", -math.inf))
        best_epoch = int(checkpoint.get("best_epoch", -1))
        best_metrics = dict(checkpoint.get("validation_metrics") or {})
        patience_used = int(checkpoint.get("patience_used", 0))
    _run_rank_zero_action(
        lambda: _prepare_history_for_run(
            history_path,
            start_epoch=start_epoch,
            resume_path=Path(resume) if resume else None,
            checkpoint=resume_checkpoint,
            rank=0,
        ),
        rank=rank,
        description="训练历史预检/恢复",
    )
    termination_reason = "maximum_epochs"
    epochs_completed = start_epoch
    for epoch in range(start_epoch, config.max_epochs):
        epoch_learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        dataset = getattr(train_loader, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        last_step = -1
        for step, original_batch in enumerate(train_loader):
            last_step = step
            batch = move_batch(original_batch, device)
            reverse = reverse_batch(batch)
            synchronize = (step + 1) % config.gradient_accumulation_steps == 0
            no_sync = model.no_sync if world_size > 1 and not synchronize else contextlib.nullcontext
            with no_sync():
                with _autocast(device, config.mixed_precision):
                    output = model(batch)
                    reverse_output = model(reverse)
                    loss, _ = multitask_loss(
                        output,
                        reverse_output,
                        batch["delta"].float(),
                        labels=batch.get("class_label"),
                        class_weights=class_weights.to(device) if class_weights is not None else None,
                        config=config,
                    )
                    loss = loss / config.gradient_accumulation_steps
                if config.fail_on_nonfinite and not torch.isfinite(loss):
                    raise FloatingPointError(f"epoch={epoch}, step={step} 出现 NaN/Inf loss")
                scaler.scale(loss).backward()
            if synchronize:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        if last_step >= 0 and (last_step + 1) % config.gradient_accumulation_steps:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        epochs_completed = epoch + 1
        metrics = evaluate_loader(model, validation_loader, device, config.mixed_precision)
        score = float(metrics["validation_composite"])
        improved = score > best_score + config.minimum_delta
        if improved:
            best_score, best_epoch, best_metrics = score, epoch, metrics
            patience_used = 0
        else:
            patience_used += 1
        history_record = {
            "epoch": epoch,
            "epoch_number": epoch + 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "learning_rate": epoch_learning_rates[0],
            "learning_rates": epoch_learning_rates,
            "validation_metrics": metrics,
            "validation_composite": score,
            "improved": improved,
            "patience": config.patience,
            "patience_used": patience_used,
            "world_size": world_size,
            "resumed_from": resumed_from,
        }
        def persist_epoch() -> None:
            if improved:
                save_checkpoint(
                    checkpoint_path,
                    {
                        "model": unwrapped.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_score": best_score,
                        "validation_metrics": metrics,
                        "history_record": history_record,
                        "patience_used": patience_used,
                        "resumed_from": resumed_from,
                        "rng_state": _rng_state(),
                        "world_size": world_size,
                        "compatibility_hashes": compatibility_hashes,
                        "trainer_config": asdict(config),
                        "model_metadata": dict(model_metadata or {}),
                    },
                )
            existing_epochs = {int(record["epoch"]) for record in _read_history(history_path)}
            if epoch in existing_epochs:
                raise RuntimeError(f"history.jsonl 已存在 epoch={epoch}，拒绝重复追加")
            _append_history(history_path, history_record)

        _run_rank_zero_action(
            persist_epoch,
            rank=rank,
            description=f"epoch={epoch} checkpoint/history 持久化",
        )
        if epoch + 1 >= config.minimum_epochs and patience_used >= config.patience:
            termination_reason = "early_stopping"
            break
    result = TrainResult(
        best_epoch=best_epoch,
        best_score=best_score,
        epochs_completed=epochs_completed,
        termination_reason=termination_reason,
        best_metrics=best_metrics,
        checkpoint_path=str(checkpoint_path),
    )
    if rank == 0 and registry_path:
        append_registry(
            Path(registry_path),
            {
                "run_id": run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "completed",
                "trainer_config": asdict(config),
                "compatibility_hashes": compatibility_hashes,
                "model_metadata": dict(model_metadata or {}),
                "result": asdict(result),
                "world_size": world_size,
            },
        )
    return result
