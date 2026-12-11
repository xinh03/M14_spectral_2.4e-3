from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from ..recommendation import RecommendationEngine
from .catalog import GENERATOR_CATALOG, get_generator_spec
from .decomposition import canonical_molecule, derive_mmp_edit


class MoleculeGenerationService:
    """Registry facade with per-model process isolation and a shared result schema."""

    def __init__(self, engine: RecommendationEngine):
        self.engine = engine

    @property
    def catalog(self) -> list[dict]:
        return [spec.status() for spec in GENERATOR_CATALOG]

    def _worker_environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        source_root = str(Path(__file__).resolve().parents[3])
        environment["PYTHONPATH"] = os.pathsep.join(
            value for value in (source_root, environment.get("PYTHONPATH", "")) if value
        )
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        configured_devices = environment.get("BIOISOSTERE_GENERATOR_CUDA_DEVICES", "").strip()
        if configured_devices:
            environment["CUDA_VISIBLE_DEVICES"] = configured_devices
        return environment

    @staticmethod
    def _effect_group(stats: dict | None) -> str:
        if not stats or stats.get("mean_delta_pactivity") is None:
            return "unavailable"
        mean = float(stats["mean_delta_pactivity"])
        return "improving" if mean >= 0.5 else "reducing" if mean <= -0.5 else "conserving"

    def generate_one(
        self,
        model_id: str,
        smiles: str,
        *,
        target_chembl_id: str | None,
        limit: int,
        site_id: str | None = None,
    ) -> dict:
        spec = get_generator_spec(model_id)
        started = time.perf_counter()
        status = spec.status()
        if not status["available"]:
            return {
                "model_id": model_id, "model_name": spec.name, "status": "unavailable",
                "message_zh": "缺少本地模型资产", "missing_assets": status["missing_assets"],
                "message_en": "Required local model assets are missing",
                "elapsed_seconds": 0.0, "raw_candidate_count": 0,
                "mmp_compatible_count": 0, "candidates": [],
            }
        canonical = canonical_molecule(smiles)
        if canonical is None:
            raise ValueError("只支持可解析的单组分小分子")
        site = None
        if site_id:
            analysis = self.engine.analyze(canonical)
            site = next((item for item in analysis["sites"] if item["site_id"] == site_id), None)
            if site is None:
                raise ValueError("指定的生成位点不存在")
        if spec.requires_site and site is None:
            return {
                "model_id": model_id, "model_name": spec.name, "status": "needs_site",
                "message_zh": "该 3D 方法需要先在位点图中选择一个替换位置",
                "message_en": "Select a replacement site in the site map before running this 3D method",
                "elapsed_seconds": 0.0, "raw_candidate_count": 0,
                "mmp_compatible_count": 0, "candidates": [],
            }
        payload: dict[str, Any] = {
            "model_id": model_id, "smiles": canonical, "limit": limit,
            "site_id": site_id,
        }
        if site:
            payload.update(
                context_smiles=site["context_smiles"],
                source_fragment=site["variable_smiles"],
            )
        try:
            process = subprocess.run(
                [sys.executable, "-m", "bioisostere_pipeline.application.generators.worker"],
                input=json.dumps(payload), text=True, capture_output=True,
                timeout=spec.timeout_seconds, env=self._worker_environment(),
            )
            if process.returncode:
                detail = (process.stderr or process.stdout).strip().splitlines()[-1:]
                raise RuntimeError(detail[0] if detail else "生成器进程异常退出")
            worker_result = json.loads(process.stdout)
        except subprocess.TimeoutExpired:
            return {
                "model_id": model_id, "model_name": spec.name, "status": "timeout",
                "message_zh": f"超过 {spec.timeout_seconds} 秒运行上限；其他模型结果不受影响",
                "message_en": (
                    f"Exceeded the {spec.timeout_seconds}-second limit; results from other models are unaffected"
                ),
                "elapsed_seconds": time.perf_counter() - started,
                "raw_candidate_count": 0, "mmp_compatible_count": 0, "candidates": [],
            }
        except Exception as exc:
            return {
                "model_id": model_id, "model_name": spec.name, "status": "error",
                "message_zh": str(exc),
                "message_en": f"Generator process failed: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
                "raw_candidate_count": 0, "mmp_compatible_count": 0, "candidates": [],
            }

        raw_rows = worker_result.get("candidates", [])
        candidates, seen = [], set()
        incompatible = invalid = 0
        # A generous bound lets early invalid/non-MMP generations be skipped while
        # preventing an enumerator with thousands of rows from monopolizing a request.
        for raw in raw_rows[: max(100, limit * 40)]:
            destination = canonical_molecule(raw.get("smiles", ""))
            if destination is None:
                invalid += 1
                continue
            if destination in seen or destination == canonical:
                continue
            edit = derive_mmp_edit(canonical, destination)
            if edit is None or (site_id and edit.site_id != site_id):
                incompatible += 1
                continue
            try:
                candidate = self.engine.custom_candidate(
                    canonical, site_id=edit.site_id,
                    destination_fragment=edit.destination_fragment,
                    target_chembl_id=target_chembl_id,
                )
            except (ValueError, RuntimeError):
                incompatible += 1
                continue
            seen.add(destination)
            provenance = {
                "id": spec.id, "name": spec.name,
                "rank": int(raw.get("raw_rank") or len(candidates) + 1),
                "score": raw.get("model_score"),
                "metadata": {
                    key: value for key, value in raw.items()
                    if key not in {"smiles", "raw_rank", "model_score"}
                },
            }
            candidate.update(
                target_chembl_id=target_chembl_id,
                candidate_origin_zh=f"{spec.name} 生成",
                generation_kind="model",
                generation_sources=[provenance],
                generator_label_zh=spec.name,
                generator_model_id=spec.id,
                generator_rank=provenance["rank"],
                generator_score=provenance["score"],
                effect_group_by_scope={
                    scope: self._effect_group(candidate.get(f"{scope}_effect"))
                    for scope in ("target", "family", "global")
                },
                priority_rank=len(candidates) + 1,
                priority_basis_zh=(
                    f"{spec.name} 模型内第 {provenance['rank']} 位；已通过 RDKit 有效性、去重、"
                    "共同 context 重建与单次 MMP 编辑门禁"
                ),
                meaning_zh=(
                    f"这是 {spec.name} 提出的结构假设；生成顺序或分数不是活性结论。"
                    "候选已转换为可审计 MMP 输入，可继续运行 M12 和查看独立历史证据。"
                ),
            )
            candidates.append(candidate)
            if len(candidates) >= limit:
                break
        return {
            "model_id": model_id, "model_name": spec.name,
            "status": "complete" if candidates else "no_mmp_compatible_candidates",
            "message_zh": (
                f"生成 {len(raw_rows)} 条原始结果，{len(candidates)} 条通过 M12 工作台门禁"
                if candidates else "模型已运行，但本次结果没有可安全转换为单次 MMP 编辑的候选"
            ),
            "message_en": (
                f"Generated {len(raw_rows)} raw results; {len(candidates)} passed the M12 workstation gate"
                if candidates
                else "The model ran, but no result could be safely converted into a single MMP edit"
            ),
            "elapsed_seconds": time.perf_counter() - started,
            "raw_candidate_count": len(raw_rows),
            "invalid_structure_count": invalid,
            "discarded_non_mmp_count": incompatible,
            "mmp_compatible_count": len(candidates),
            "candidates": candidates,
        }

    @staticmethod
    def merge_model_results(results: list[dict]) -> list[dict]:
        merged: dict[str, dict] = {}
        for result in results:
            for candidate in result.get("candidates", []):
                key = candidate["candidate_smiles"]
                if key not in merged:
                    merged[key] = candidate
                    continue
                existing = merged[key]
                known = {item["id"] for item in existing.get("generation_sources", [])}
                existing.setdefault("generation_sources", []).extend(
                    item for item in candidate.get("generation_sources", []) if item["id"] not in known
                )
                existing["generator_label_zh"] = " + ".join(
                    item["name"] for item in existing["generation_sources"]
                )
                existing["candidate_origin_zh"] = f"{existing['generator_label_zh']} 联合生成"
        return list(merged.values())
