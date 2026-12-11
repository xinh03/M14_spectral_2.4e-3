from __future__ import annotations

import asyncio
import csv
import io
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator
from rdkit import Chem

from .activity_classes import (
    FIVE_CLASS_LABELS_ZH,
    FIVE_CLASS_NAMES,
    reverse_five_class_statistics,
)
from .chemistry import (
    build_candidate,
    molecular_property_comparison,
    molecule_svg,
    parse_structure,
    reconstruct_with_highlight,
)
from ..fragments import fragment_molecule
from .identifiers import decode_replacement_id, encode_replacement_id
from .model_inference import ActivityChangeModelService, ModelServingError
from .recommendation import RecommendationEngine, _oriented_safety, _oriented_stats
from .repository import EvidenceRepository
from .settings import ServiceSettings
from .target_sequences import TargetSequenceResolutionError, TargetSequenceResolver
from .generators import MoleculeGenerationService, generator_catalog
from .generators.catalog import GENERATOR_CATALOG


API_CONTRACT_VERSION = "2026-08-09-m13-five-class-v12"

PREDICTION_ERROR_MESSAGES_EN = {
    "model_feature_disabled": "The model service is disabled; historical evidence remains available.",
    "release_manifest_missing": "No accepted model release manifest is available.",
    "model_unavailable": "The model has not been released.",
    "inference_timeout": "Model inference timed out; please retry shortly.",
    "protein_sequence_required": "A protein sequence is required.",
    "protein_sequence_too_long": "The protein sequence exceeds the supported length.",
    "invalid_protein_sequence": "The protein sequence contains unsupported residues.",
    "invalid_structure": "A molecule is empty, too long, invalid, or not a single component.",
    "identical_structures": "Source and destination molecules are identical, so no replacement direction can be defined.",
    "target_sequence_selection_required": "This target has no released sequence. Resolve and select a protein sequence first.",
    "target_sequence_mismatch": "The supplied sequence does not match the target sequence in the release package.",
    "target_or_sequence_required": "Provide a target ChEMBL ID or a protein sequence.",
    "model_input_invalid": "The model input is invalid.",
    "invalid_model_output": "The model returned an invalid output contract; no prediction value is shown.",
    "sequence_provider_unavailable": "The authoritative sequence service is unavailable; please retry later.",
    "target_or_component_not_found": "No matching target or protein component was found.",
    "sequence_provider_invalid_response": "The authoritative sequence service returned an invalid response.",
    "invalid_target_chembl_id": "Enter a valid ChEMBL target ID.",
    "target_has_no_components": "The target has no resolvable protein components.",
    "target_has_no_sequences": "No usable protein sequence could be resolved for this target.",
    "batch_candidate_failed": "This candidate could not be predicted.",
}


def prediction_error_message_en(error_code: str, fallback: str = "Prediction failed.") -> str:
    """Return stable public English copy without leaking untranslated exceptions."""
    return PREDICTION_ERROR_MESSAGES_EN.get(error_code, fallback)


class AnalyzeRequest(BaseModel):
    smiles: str | None = Field(default=None, max_length=200000)
    structure: str | None = Field(default=None, max_length=200000)
    input_format: Literal["smiles", "cxsmiles", "inchi", "mol", "sdf", "chembl_id"] = "smiles"

    @model_validator(mode="after")
    def structure_is_present(self) -> "AnalyzeRequest":
        if not (self.structure or self.smiles):
            raise ValueError("请输入分子结构")
        limit = 200000 if self.input_format in {"mol", "sdf"} else 2000
        if len(self.value) > limit:
            raise ValueError(f"{self.input_format.upper()} 输入超过 {limit} 字符限制")
        return self

    @property
    def value(self) -> str:
        return self.structure if self.structure is not None else (self.smiles or "")


class StructurePreviewRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=2000)


class WorkstationModelInputRequest(BaseModel):
    source_smiles: str = Field(min_length=1, max_length=2000)
    destination_smiles: str = Field(min_length=1, max_length=2000)
    source_fragment: str = Field(min_length=1, max_length=2000)
    destination_fragment: str = Field(min_length=1, max_length=2000)
    context_smiles: str | None = Field(default=None, max_length=2000)
    site_id: str | None = Field(default=None, max_length=20)


def _canonical_mapped_smiles(value: str, label: str) -> str:
    """Canonicalize MMP contexts/fragments, which may be disconnected by a cut."""
    molecule = Chem.MolFromSmiles(value.strip()) if value and value.strip() else None
    if molecule is None:
        raise ValueError(f"无法解析{label} SMILES")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def resolve_workstation_model_input(request: WorkstationModelInputRequest) -> dict:
    """Validate or recover the exact MMP context for persisted workstation rows."""
    source = parse_structure(request.source_smiles, "smiles")
    destination = parse_structure(request.destination_smiles, "smiles")
    source_fragment = _canonical_mapped_smiles(request.source_fragment, "源 fragment")
    destination_fragment = _canonical_mapped_smiles(
        request.destination_fragment, "候选 fragment"
    )

    def response(context: str, site_id: str | None, *, migration_used: bool) -> dict:
        source_molecule, source_atoms = reconstruct_with_highlight(context, source_fragment)
        destination_molecule, destination_atoms = reconstruct_with_highlight(
            context, destination_fragment
        )
        return {
            "source_smiles": source,
            "destination_smiles": destination,
            "source_fragment": source_fragment,
            "destination_fragment": destination_fragment,
            "context_smiles": context,
            "site_id": site_id,
            "migration_used": migration_used,
            "validation_status": (
                "context_recovered_and_reconstruction_passed"
                if migration_used else "exact_reconstruction_passed"
            ),
            "molecular_property_comparison": molecular_property_comparison(source, destination),
            "source_site_svg": molecule_svg(source_molecule, highlight_atoms=source_atoms),
            "candidate_svg": molecule_svg(
                destination_molecule,
                highlight_atoms=destination_atoms,
                color=(0.10, 0.45, 0.70),
            ),
        }

    def validates(context: str) -> bool:
        try:
            rebuilt_source, _ = reconstruct_with_highlight(context, source_fragment)
            rebuilt_source_smiles = Chem.MolToSmiles(
                rebuilt_source, canonical=True, isomericSmiles=True
            )
            rebuilt_destination, _ = build_candidate(context, destination_fragment)
            return rebuilt_source_smiles == source and rebuilt_destination == destination
        except (ValueError, RuntimeError):
            return False

    supplied_context = (request.context_smiles or "").strip()
    if supplied_context:
        canonical_context = _canonical_mapped_smiles(supplied_context, "共同 context")
        if validates(canonical_context):
            return response(canonical_context, request.site_id, migration_used=False)

    requested_index = None
    if request.site_id and request.site_id.startswith("S"):
        try:
            requested_index = int(request.site_id[1:])
        except ValueError:
            requested_index = None
    matches = []
    for index, record in enumerate(fragment_molecule(source), 1):
        if _canonical_mapped_smiles(record.variable_smiles, "源 fragment") != source_fragment:
            continue
        if validates(record.context_smiles):
            matches.append((index, record.context_smiles))
    if not matches:
        raise ValueError(
            "无法从该工作台候选重建共同 context；源分子、候选分子或两侧 fragment 不一致"
        )
    selected = next(
        (item for item in matches if requested_index and item[0] == requested_index),
        matches[0],
    )
    return response(selected[1], f"S{selected[0]:03d}", migration_used=True)


class RecommendRequest(AnalyzeRequest):
    target_chembl_id: str | None = Field(default=None, max_length=40)
    site_id: str | None = Field(default=None, max_length=20)
    limit: int | None = Field(default=None, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=100000)

    @field_validator("target_chembl_id")
    @classmethod
    def normalize_target(cls, value: str | None) -> str | None:
        return value.strip().upper() if value and value.strip() else None


class MoleculeGenerationRequest(AnalyzeRequest):
    model_ids: list[str] = Field(min_length=1, max_length=6)
    target_chembl_id: str | None = Field(default=None, max_length=40)
    site_id: str | None = Field(default=None, max_length=20)
    limit_per_model: int = Field(default=6, ge=1, le=20)

    @field_validator("model_ids")
    @classmethod
    def normalize_models(cls, values: list[str]) -> list[str]:
        allowed = {spec.id for spec in GENERATOR_CATALOG}
        normalized = list(dict.fromkeys(value.strip().lower() for value in values if value.strip()))
        unknown = sorted(set(normalized) - allowed)
        if unknown:
            raise ValueError(f"未知生成模型：{', '.join(unknown)}")
        if not normalized:
            raise ValueError("请至少选择一个生成模型")
        return normalized

    @field_validator("target_chembl_id")
    @classmethod
    def normalize_generation_target(cls, value: str | None) -> str | None:
        return value.strip().upper() if value and value.strip() else None


class SafetyRequest(BaseModel):
    replacement_id: str = Field(min_length=1, max_length=1000)
    direction_sign: Literal[-1, 1] = 1


class LocalEnvironmentDistributionRequest(BaseModel):
    context_smiles: str = Field(min_length=1, max_length=2000)
    direction_sign: Literal[-1, 1] = 1


class SelectivityRequest(SafetyRequest):
    primary_target_chembl_id: str = Field(min_length=3, max_length=40)
    off_target_chembl_ids: list[str] = Field(min_length=1, max_length=20)

    @field_validator("primary_target_chembl_id")
    @classmethod
    def normalize_primary(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("off_target_chembl_ids")
    @classmethod
    def normalize_off_targets(cls, values: list[str]) -> list[str]:
        return sorted({value.strip().upper() for value in values if value.strip()})


class ActivityChangePredictionRequest(BaseModel):
    source_smiles: str = Field(min_length=1, max_length=2000)
    destination_smiles: str = Field(min_length=1, max_length=2000)
    target_chembl_id: str | None = Field(default=None, max_length=40)
    protein_sequence: str | None = Field(default=None, max_length=20000)
    context_smiles: str | None = Field(default=None, max_length=2000)
    source_fragment: str | None = Field(default=None, max_length=2000)
    destination_fragment: str | None = Field(default=None, max_length=2000)
    undirected_replacement: str | None = Field(default=None, max_length=5000)
    standard_type: Literal["Ki", "Kd", "KI", "KD"] = "Ki"
    direction: Literal["source_to_destination"] = "source_to_destination"
    include_empirical_evidence: bool = True

    @field_validator("target_chembl_id")
    @classmethod
    def normalize_prediction_target(cls, value: str | None) -> str | None:
        return value.strip().upper() if value and value.strip() else None

    @model_validator(mode="after")
    def target_or_sequence_is_present(self) -> "ActivityChangePredictionRequest":
        if not self.target_chembl_id and not (self.protein_sequence and self.protein_sequence.strip()):
            raise ValueError("必须提供目标 ChEMBL ID 或蛋白序列")
        return self


class ActivityChangeBatchItem(ActivityChangePredictionRequest):
    candidate_key: str = Field(min_length=1, max_length=1000)


class ActivityChangeBatchRequest(BaseModel):
    candidates: list[ActivityChangeBatchItem] = Field(min_length=1, max_length=8)


class RegressionIntervalResponse(BaseModel):
    lower: float
    upper: float


class ClassProbabilityResponse(BaseModel):
    decreased: float = Field(ge=0, le=1)
    conserved: float = Field(ge=0, le=1)
    increased: float = Field(ge=0, le=1)


class ActivityChangePredictionResponse(BaseModel):
    predicted_delta_pactivity: float
    regression_interval: RegressionIntervalResponse
    class_probabilities: dict[str, float]
    class_names: list[str] | None = None
    four_class_probabilities: dict[str, float] | None = None
    four_class_labels_zh: dict[str, str] | None = None
    five_class_probabilities: dict[str, float] | None = None
    five_class_labels_zh: dict[str, str] | None = None
    five_class_boundaries: list[float] | None = None
    raw_model_class: str | None = None
    predicted_class: str | None
    decision_status: Literal["direction_available", "abstain", "disabled", "error"]
    decision_reason_codes: list[str]
    decision_reason_zh: str
    ranking_eligible: bool
    applicability_domain: dict[str, Any]
    uncertainty: dict[str, Any]
    predictive_intervals: dict[str, Any] | None = None
    distribution_features: dict[str, Any] | None = None
    target_chembl_id: str | None
    sequence_source: str
    canonical_source_smiles: str
    canonical_destination_smiles: str
    direction_definition: str
    model_version: str
    feature_version: str
    data_version: str
    calibration_status: str
    split_evidence: dict[str, Any]
    data_evidence: dict[str, Any]
    warnings: list[str]
    claim_boundary_zh: str
    standard_type: str | None = None
    context_smiles: str | None = None
    source_fragment: str | None = None
    destination_fragment: str | None = None
    inference_latency_ms: float | None = None
    endpoint_components: dict[str, Any] | None = None


class DesignPredictionRequest(AnalyzeRequest):
    target_chembl_id: str = Field(min_length=3, max_length=40)
    site_id: str = Field(min_length=2, max_length=20)
    destination_fragment: str = Field(min_length=1, max_length=2000)
    protein_sequence: str | None = Field(default=None, max_length=20000)
    standard_type: Literal["Ki", "Kd", "KI", "KD"] = "Ki"

    @field_validator("target_chembl_id")
    @classmethod
    def normalize_design_prediction_target(cls, value: str) -> str:
        return value.strip().upper()


def _case_with_svgs(case: dict) -> dict:
    item = dict(case)
    source, source_atoms = reconstruct_with_highlight(
        item["context_smiles"], item["source_fragment"]
    )
    destination, destination_atoms = reconstruct_with_highlight(
        item["context_smiles"], item["destination_fragment"]
    )
    item["source_svg"] = molecule_svg(source, highlight_atoms=source_atoms)
    item["destination_svg"] = molecule_svg(
        destination, highlight_atoms=destination_atoms, color=(0.10, 0.45, 0.70)
    )
    return item


def _oriented_landscape(items: list[dict], sign: int) -> list[dict]:
    result = []
    for source in items:
        item = dict(source)
        if sign == -1:
            item["mean_delta_pactivity"] = -item["mean_delta_pactivity"]
            item["improving_count"], item["reducing_count"] = (
                item["reducing_count"], item["improving_count"]
            )
            if all(f"{name}_count" in item for name in FIVE_CLASS_NAMES):
                item = reverse_five_class_statistics(item)
        result.append(item)
    return result


def _bin_label(lower: float | None, upper: float | None) -> str:
    if lower is None and upper == -1:
        return "< -1"
    if lower == -1 and upper == -0.3:
        return "-1～-0.3"
    if lower == -0.3 and upper == 0.3:
        return "-0.3～0.3"
    if lower == 0.3 and upper == 1:
        return "0.3～1"
    if lower == 1 and upper is None:
        return "> 1"
    if lower is None:
        return f"< {upper:g}"
    if upper is None:
        return f"> {lower:g}"
    return f"{lower:g}～{upper:g}"


def _oriented_distribution(distribution: dict, sign: int) -> dict:
    result = dict(distribution)
    bins = [dict(item) for item in distribution["bins"]]
    if sign == -1:
        result["mean_delta_pactivity"] = -result["mean_delta_pactivity"]
        old_min = result["min_delta_pactivity"]
        old_max = result["max_delta_pactivity"]
        result["min_delta_pactivity"] = -old_max
        result["max_delta_pactivity"] = -old_min
        bins = [
            {
                "lower": -item["upper"] if item["upper"] is not None else None,
                "upper": -item["lower"] if item["lower"] is not None else None,
                "count": item["count"],
            }
            for item in bins
        ]
        bins.sort(key=lambda item: float("-inf") if item["lower"] is None else item["lower"])
    for index, item in enumerate(bins):
        class_name = FIVE_CLASS_NAMES[index]
        item["class_name"] = class_name
        item["label"] = FIVE_CLASS_LABELS_ZH[class_name]
        item["fraction"] = (
            item["count"] / result["pair_count"] if result["pair_count"] else 0.0
        )
    result["bins"] = bins
    result["five_class_counts"] = {
        item["class_name"]: int(item["count"]) for item in bins
    }
    result["five_class_boundaries"] = [-1.0, -0.3, 0.3, 1.0]
    result["direction_sign"] = sign
    return result


def _reverse_case(case: dict) -> dict:
    item = dict(case)
    for left, right in (
        ("source_molecule_id", "destination_molecule_id"),
        ("source_smiles", "destination_smiles"),
        ("source_fragment", "destination_fragment"),
        ("source_pactivity", "destination_pactivity"),
        ("source_n_measurements", "destination_n_measurements"),
        ("source_svg", "destination_svg"),
    ):
        item[left], item[right] = item.get(right), item.get(left)
    item["delta_pactivity"] = -item["delta_pactivity"]
    item["fold_change"] = 10 ** item["delta_pactivity"]
    return item


def create_app(
    settings: ServiceSettings | None = None,
    repository: EvidenceRepository | None = None,
) -> FastAPI:
    settings = settings or ServiceSettings.load()
    repository = repository or EvidenceRepository(settings)
    engine = RecommendationEngine(repository, settings)
    generation_service = MoleculeGenerationService(engine)
    model_service = ActivityChangeModelService(settings)
    target_sequence_resolver = TargetSequenceResolver(
        model_service.target_sequences,
        release_sequence_hashes=model_service.protein_sequence_hashes,
        maximum_sequence_length=settings.activity_change_max_sequence_length,
    )
    app = FastAPI(
        title="Bioisostere Evidence Explorer",
        summary="面向药物设计用户的电子等排体历史证据与经验替换平台",
        version=settings.schema_version,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )
    app.state.settings = settings
    app.state.repository = repository
    app.state.engine = engine
    app.state.molecule_generators = generation_service
    app.state.activity_change_model = model_service
    app.state.target_sequence_resolver = target_sequence_resolver
    # P1-B02: bounded concurrency for model inference (batch-1 is expensive).
    model_semaphore = asyncio.Semaphore(2)
    generator_semaphore = asyncio.Semaphore(2)
    MODEL_INFERENCE_TIMEOUT_S = 120.0

    async def resolve_missing_prediction_sequence(payload: dict[str, Any]) -> dict[str, Any]:
        target_id = str(payload.get("target_chembl_id") or "").strip().upper()
        if not target_id or payload.get("protein_sequence") or target_id in model_service.target_sequences:
            return payload
        options = await asyncio.to_thread(target_sequence_resolver.resolve, target_id)
        sequences = options["sequences"]
        if len(sequences) != 1:
            raise TargetSequenceResolutionError(
                "target_sequence_selection_required",
                f"{target_id} 找到 {len(sequences)} 条蛋白序列；请在下拉窗选择后再运行预测。",
                http_status=422,
            )
        payload["protein_sequence"] = sequences[0]["sequence"]
        payload["protein_sequence_accession"] = sequences[0].get("accession")
        return payload

    async def execute_activity_prediction(payload: dict[str, Any]) -> dict:
        resolved = await resolve_missing_prediction_sequence(payload)
        async with model_semaphore:
            return await asyncio.wait_for(
                asyncio.to_thread(model_service.predict, resolved),
                timeout=MODEL_INFERENCE_TIMEOUT_S,
            )

    async def load_replacement_detail(replacement_id: str, direction_sign: int = 1) -> dict:
        try:
            replacement = decode_replacement_id(replacement_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        support = (
            await asyncio.to_thread(repository.replacement_support, [replacement])
        ).get(replacement)
        if support is None:
            raise HTTPException(status_code=404, detail="没有找到该替换")
        stats = (await asyncio.to_thread(repository.effect_stats, [replacement])).get(
            replacement
        )
        landscape = _oriented_landscape(
            await asyncio.to_thread(repository.target_landscape, replacement), direction_sign
        )
        distribution = _oriented_distribution(
            await asyncio.to_thread(repository.activity_distribution, replacement),
            direction_sign,
        )
        cases = []
        source_cases = await asyncio.to_thread(repository.representative_cases, replacement)
        sources = await asyncio.to_thread(
            repository.assay_sources,
            sorted({case["assay_chembl_id"] for case in source_cases}),
        )
        for case in source_cases:
            try:
                item = _case_with_svgs(case)
            except (ValueError, RuntimeError):
                item = dict(case)
            item["source_document"] = sources.get(case["assay_chembl_id"])
            if direction_sign == -1:
                item = _reverse_case(item)
            cases.append(item)
        source_fragment, destination_fragment = replacement.split(">>", 1)
        view_replacement = (
            replacement
            if direction_sign == 1
            else f"{destination_fragment}>>{source_fragment}"
        )
        return {
            "replacement_id": replacement_id,
            "replacement": replacement,
            "view_replacement": view_replacement,
            "direction_sign": direction_sign,
            "support": support,
            "global_effect": _oriented_stats(stats, direction_sign),
            "activity_distribution": distribution,
            "target_landscape": landscape,
            "safety_effects": _oriented_safety((
                await asyncio.to_thread(repository.safety_stats, [replacement])
            ).get(replacement, []), direction_sign),
            "representative_cases": cases,
            "claim_boundary_zh": "历史观察不构成因果证明或临床安全结论。",
        }

    MAX_REQUEST_BODY_BYTES = settings.max_structure_length

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        # P1-D01: reject oversized request bodies before business parsing.
        cl = request.headers.get("content-length")
        if cl and int(cl) > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "code": "request_body_too_large",
                    "message": "请求体超过允许上限。",
                    "request_id": request.headers.get("x-request-id", ""),
                    "retryable": False,
                },
            )
        # P1-D01: validate Host header against a trusted allow-list.
        host = request.headers.get("host", "")
        trusted_hosts = {"127.0.0.1", "localhost", "127.0.0.1:8769",
                         "127.0.0.1:8000", "127.0.0.1:8765"}
        if host and host not in trusted_hosts:
            return JSONResponse(
                status_code=400,
                content={
                    "code": "invalid_host",
                    "message": "请求 Host 不在受信任列表内。",
                    "request_id": request.headers.get("x-request-id", ""),
                    "retryable": False,
                },
            )
        # P1-C01: attach a request id for log correlation.
        request_id = request.headers.get("x-request-id") or f"req-{id(request):x}"
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-Request-Id"] = request_id
        ui_shell_paths = {
            "/", "/design", "/target-mmp", "/workstation", "/library", "/model",
            "/generation", "/evidence", "/static/app.js", "/static/visual-enhance.js",
            "/static/protein-viewer.js", "/static/styles.css",
            "/static/visual-enhance.css", "/static/protein-viewer.css",
        }
        if request.url.path in ui_shell_paths:
            response.headers["Cache-Control"] = "no-store"
        if request.url.path.startswith("/static/ketcher317/"):
            response.headers["Access-Control-Allow-Origin"] = "*"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline' "
                "'unsafe-eval' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; worker-src 'self' blob:; connect-src 'self';"
            )
        else:
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; frame-src 'self'; connect-src 'self'; object-src 'none';"
            )
        return response

    async def resolve_structure(request: AnalyzeRequest) -> str:
        if request.input_format == "chembl_id":
            molecule_id = request.value.strip().upper()
            smiles = await asyncio.to_thread(repository.molecule_smiles, molecule_id)
            if smiles is None:
                raise ValueError(f"没有找到 ChEMBL 化合物：{molecule_id}")
            return smiles
        return await asyncio.to_thread(
            parse_structure, request.value, request.input_format
        )

    static_directory = Path(__file__).with_name("static")
    app.mount("/static", StaticFiles(directory=static_directory), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/design", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/generation", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/target-mmp", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/workstation", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/library", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/model", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/evidence", response_class=HTMLResponse, include_in_schema=False)
    async def home() -> HTMLResponse:
        return HTMLResponse((static_directory / "index.html").read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict:
        local_environment_ready = await asyncio.to_thread(
            lambda: repository.local_environment_ready
        )
        return {
            "status": "ok",
            "api_contract_version": API_CONTRACT_VERSION,
            "model_release_mode": settings.activity_change_release_mode,
            "workspace_readable": settings.workspace_database.exists(),
            "service_index_ready": await asyncio.to_thread(lambda: repository.index_ready),
            "local_environment_index_ready": local_environment_ready,
            "activity_change_model_published": model_service.available,
            "capabilities": {
                "candidate_group_dropdown": True,
                "local_environment_distribution": local_environment_ready,
                "safety_target_drilldown": True,
                "target_mmp_statistics": True,
                "layered_candidate_evidence": True,
                "persistent_property_workstation": True,
                "multi_page_navigation": True,
                "paged_site_candidates": True,
                "workstation_source_site_highlight": True,
                "m13_probabilistic_prediction": model_service.available,
                "custom_fragment_prediction": model_service.available,
                "six_model_generation": True,
                "multi_model_generation": True,
                "generator_provenance": True,
            },
        }

    @app.get("/health/live")
    async def health_live() -> dict:
        """P1-A01: liveness — process is up."""
        return {"status": "alive"}

    @app.get("/health/ready")
    async def health_ready() -> dict:
        """P1-A01: readiness — evidence and model reported separately."""
        local_env_ready = await asyncio.to_thread(lambda: repository.local_environment_ready)
        index_ready = await asyncio.to_thread(lambda: repository.index_ready)
        return {
            "evidence_ready": bool(settings.workspace_database.exists() and index_ready),
            "local_environment_ready": local_env_ready,
            "model_ready": model_service.available,
            "model_release_mode": settings.activity_change_release_mode,
        }

    @app.get("/v1/models/activity-change/status")
    async def activity_change_model_status() -> dict:
        """Return release-gate state without ever returning synthetic predictions."""
        return model_service.status

    @app.get("/v1/generators")
    async def list_generators() -> dict:
        catalog = generator_catalog()
        return {
            "schema_version": "1.0.0",
            "generator_count": len(catalog),
            "ready_count": sum(bool(item["available"]) for item in catalog),
            "generators": catalog,
            "selection_mode": "one_or_many",
            "claim_boundary_zh": "生成顺序或模型分数不是活性结论；M13 预测与历史证据均单独展示。",
        }

    @app.get("/v1/models/activity-change/model-card")
    async def activity_change_model_card() -> Response:
        if not model_service.available or model_service.model_card_text is None:
            status = model_service.status
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": status.get("error_code", "model_unavailable"),
                    "message_key": f"errors.{status.get('error_code', 'model_unavailable')}",
                    "message_zh": status.get("reason_zh", "模型尚未发布。"),
                    "message_en": prediction_error_message_en(
                        status.get("error_code", "model_unavailable")
                    ),
                    "prediction_values_available": False,
                },
            )
        return Response(
            model_service.model_card_text,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'inline; filename="activity-change-model-card.md"'},
        )

    @app.get("/v1/models/activity-change/targets/{target_chembl_id}/sequences")
    async def activity_change_target_sequences(
        target_chembl_id: str,
        refresh: bool = False,
    ) -> dict:
        try:
            return await asyncio.to_thread(
                target_sequence_resolver.resolve,
                target_chembl_id,
                refresh=refresh,
            )
        except TargetSequenceResolutionError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "error_code": exc.error_code,
                    "message_key": f"errors.{exc.error_code}",
                    "message_zh": exc.message_zh,
                    "message_en": prediction_error_message_en(exc.error_code),
                },
            ) from exc

    @app.post(
        "/v1/models/activity-change/predict",
        response_model=ActivityChangePredictionResponse,
    )
    async def predict_activity_change(
        request: ActivityChangePredictionRequest,
    ) -> dict:
        if not model_service.available:
            status = model_service.status
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": status.get("error_code", "model_unavailable"),
                    "message_key": f"errors.{status.get('error_code', 'model_unavailable')}",
                    "message_zh": status.get("reason_zh", "模型尚未发布。"),
                    "message_en": prediction_error_message_en(
                        status.get("error_code", "model_unavailable")
                    ),
                    "prediction_values_available": False,
                },
            )
        try:
            return await execute_activity_prediction(request.model_dump())
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": "inference_timeout",
                    "message_key": "errors.inference_timeout",
                    "message_zh": "模型推理超时，请稍后重试。",
                    "message_en": prediction_error_message_en("inference_timeout"),
                    "prediction_values_available": False,
                    "retryable": True,
                },
            )
        except ModelServingError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "error_code": exc.error_code,
                    "message_key": f"errors.{exc.error_code}",
                    "message_zh": exc.message_zh,
                    "message_en": prediction_error_message_en(exc.error_code),
                    "prediction_values_available": False,
                },
            ) from exc
        except TargetSequenceResolutionError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "error_code": exc.error_code,
                    "message_key": f"errors.{exc.error_code}",
                    "message_zh": exc.message_zh,
                    "message_en": prediction_error_message_en(exc.error_code),
                    "prediction_values_available": False,
                },
            ) from exc

    @app.post("/v1/models/activity-change/predict-batch")
    async def predict_activity_change_batch(
        request: ActivityChangeBatchRequest,
    ) -> dict:
        """Predict up to eight workstation candidates with bounded concurrency."""
        if not model_service.available:
            status = model_service.status
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": status.get("error_code", "model_unavailable"),
                    "message_key": f"errors.{status.get('error_code', 'model_unavailable')}",
                    "message_zh": status.get("reason_zh", "模型尚未发布。"),
                    "message_en": prediction_error_message_en(
                        status.get("error_code", "model_unavailable")
                    ),
                    "prediction_values_available": False,
                },
            )

        async def run_one(item: ActivityChangeBatchItem) -> dict:
            candidate_key = item.candidate_key
            payload = item.model_dump(exclude={"candidate_key"})
            try:
                prediction = await execute_activity_prediction(payload)
                return {
                    "candidate_key": candidate_key,
                    "status": "complete",
                    "prediction": prediction,
                    "error": None,
                }
            except asyncio.TimeoutError:
                return {
                    "candidate_key": candidate_key,
                    "status": "timeout",
                    "prediction": None,
                    "error": {
                        "error_code": "inference_timeout",
                        "message_key": "errors.inference_timeout",
                        "message_zh": "模型推理超时，请稍后重试。",
                        "message_en": "Model inference timed out; please retry shortly.",
                        "retryable": True,
                    },
                }
            except (ModelServingError, TargetSequenceResolutionError) as exc:
                return {
                    "candidate_key": candidate_key,
                    "status": "error",
                    "prediction": None,
                    "error": {
                        "error_code": exc.error_code,
                        "message_key": f"errors.{exc.error_code}",
                        "message_zh": exc.message_zh,
                        "message_en": prediction_error_message_en(exc.error_code),
                        "retryable": False,
                    },
                }
            except (ValueError, RuntimeError) as exc:
                return {
                    "candidate_key": candidate_key,
                    "status": "error",
                    "prediction": None,
                    "error": {
                        "error_code": "batch_candidate_failed",
                        "message_key": "errors.batch_candidate_failed",
                        "message_zh": str(exc),
                        "message_en": prediction_error_message_en("batch_candidate_failed"),
                        "retryable": False,
                    },
                }

        results = await asyncio.gather(*(run_one(item) for item in request.candidates))
        success_count = sum(result["status"] == "complete" for result in results)
        return {
            "schema_version": "1.0.0",
            "requested_count": len(results),
            "success_count": success_count,
            "failure_count": len(results) - success_count,
            "concurrency_limit": 2,
            "results": results,
            "claim_boundary_zh": (
                "批量预测只是逐候选独立运行同一 M13 发布模型；不得用批内相对大小替代实验排序。"
            ),
            "claim_boundary_en": (
                "Batch prediction runs the same released M13 model independently for each candidate; "
                "within-batch magnitudes do not replace experimental ranking."
            ),
        }

    @app.get("/v1/meta")
    async def metadata() -> dict:
        return await asyncio.to_thread(repository.metadata)

    @app.get("/v1/targets/search")
    async def target_search(
        q: str = Query(default="", max_length=120),
        target_type: str | None = Query(default=None, max_length=100),
        organism: str | None = Query(default=None, max_length=120),
        safety_only: bool = False,
        limit: int = Query(default=20, ge=1, le=50),
        offset: int = Query(default=0, ge=0, le=10000),
    ) -> dict:
        results = await asyncio.to_thread(
            lambda: repository.target_list(
                q, target_type=target_type, organism=organism,
                safety_only=safety_only, limit=limit, offset=offset,
            )
        )
        return {"query": q, "results": results, "limit": limit, "offset": offset}

    @app.get("/v1/targets/filters")
    async def target_filters() -> dict:
        return await asyncio.to_thread(repository.target_filters)

    @app.get("/v1/targets/{target_chembl_id}/family")
    @app.get("/v1/targets/{target_chembl_id}/relations")
    async def target_relations(
        target_chembl_id: str,
        class_level: int | None = Query(default=None, ge=1, le=10),
        same_organism: bool = True,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=10000),
    ) -> dict:
        """List related targets using explicit ChEMBL family/type definitions."""
        target_id = target_chembl_id.strip().upper()
        result = await asyncio.to_thread(
            lambda: repository.target_relationships(
                target_id,
                class_level=class_level,
                same_organism=same_organism,
                limit=limit,
                offset=offset,
            )
        )
        if result["target"] is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        return result

    @app.get("/v1/targets/{target_chembl_id}/family/replacements")
    @app.get("/v1/targets/{target_chembl_id}/replacement-recommendations")
    async def target_group_replacement_recommendations(
        target_chembl_id: str,
        scope: Literal["family", "type"] = "family",
        effect: Literal[
            "all", "strong_decrease", "moderate_decrease", "conserved",
            "moderate_increase", "strong_increase",
        ] = "all",
        class_level: int | None = Query(default=None, ge=1, le=10),
        same_organism: bool = True,
        min_targets: int = Query(default=1, ge=1, le=10000),
        min_pairs: int = Query(default=1, ge=1, le=10000000),
        candidate_pool_limit: int = Query(default=1000, ge=100, le=5000),
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> dict:
        """Rank historical replacements inside a same-family or same-type scope."""
        target_id = target_chembl_id.strip().upper()
        if await asyncio.to_thread(repository.target, target_id) is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        try:
            result = await asyncio.to_thread(
                lambda: repository.target_group_replacements(
                    target_id,
                    scope=scope,
                    effect=effect,
                    class_level=class_level,
                    same_organism=same_organism,
                    min_targets=min_targets,
                    min_pairs=min_pairs,
                    candidate_pool_limit=candidate_pool_limit,
                    limit=limit,
                    offset=offset,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        for item in result["results"]:
            item["replacement_id"] = encode_replacement_id(item["replacement"])
        result.update(
            {
                "target_chembl_id": target_id,
                "scope": scope,
                "effect": effect,
                "limit": limit,
                "offset": offset,
            }
        )
        return result

    @app.get("/v1/targets/{target_chembl_id}/mmp-statistics")
    async def target_mmp_statistics(
        target_chembl_id: str,
        q: str = Query(default="", max_length=500),
        effect: Literal[
            "all", "strong_decrease", "moderate_decrease", "conserved",
            "moderate_increase", "strong_increase",
        ] = "all",
        class_level: int | None = Query(default=None, ge=1, le=10),
        same_organism: bool = True,
        min_pairs: int = Query(default=1, ge=1, le=10000000),
        min_family_targets: int = Query(default=1, ge=1, le=10000),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> dict:
        """Search direct-target MMP evidence beside its same-family aggregate."""
        target_id = target_chembl_id.strip().upper()
        target = await asyncio.to_thread(repository.target, target_id)
        if target is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")

        def load_scope(scope: str, min_targets: int) -> dict:
            return repository.target_group_replacements(
                target_id,
                scope=scope,
                query=q,
                effect=effect,
                class_level=class_level,
                same_organism=same_organism,
                min_targets=min_targets,
                min_pairs=min_pairs,
                limit=limit,
                offset=offset,
            )

        direct, family = await asyncio.gather(
            asyncio.to_thread(load_scope, "target", 1),
            asyncio.to_thread(load_scope, "family", min_family_targets),
        )
        for scope_result in (direct, family):
            for item in scope_result["results"]:
                item["replacement_id"] = encode_replacement_id(item["replacement"])
        return {
            "target": target,
            "target_chembl_id": target_id,
            "query": q.strip(),
            "effect": effect,
            "min_pairs": min_pairs,
            "min_family_targets": min_family_targets,
            "limit": limit,
            "offset": offset,
            "direct": direct,
            "family": family,
            "delta_definition_zh": "ΔpActivity = 替换后 − 替换前；正值表示历史亲和力/活性提高。",
            "five_class_contract": {
                "boundaries": [-1.0, -0.3, 0.3, 1.0],
                "class_names": list(FIVE_CLASS_NAMES),
                "labels_zh": FIVE_CLASS_LABELS_ZH,
                "version": "m13-five-class-v1",
            },
            "claim_boundary_zh": (
                "靶点内与同家族结果均来自历史同 assay MMP；家族汇总不能替代指定靶点直接证据。"
            ),
        }

    @app.get("/v1/targets/{target_chembl_id}/replacements/{replacement_id}")
    @app.get("/v1/targets/{target_chembl_id}/replacements/{replacement_id}/stats")
    async def target_replacement_statistics(
        target_chembl_id: str,
        replacement_id: str,
        direction_sign: int = Query(default=1, ge=-1, le=1),
        assay_limit: int = Query(default=30, ge=1, le=100),
    ) -> dict:
        """Explain one replacement's direction inside one specified target."""
        if direction_sign not in {-1, 1}:
            raise HTTPException(status_code=422, detail="direction_sign 只能为 -1 或 1")
        target_id = target_chembl_id.strip().upper()
        target = await asyncio.to_thread(repository.target, target_id)
        if target is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        try:
            replacement = decode_replacement_id(replacement_id)
            result = await asyncio.to_thread(
                lambda: repository.target_replacement_stats(
                    target_id,
                    replacement,
                    direction_sign=direction_sign,
                    assay_limit=assay_limit,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        source_fragment, destination_fragment = replacement.split(">>", 1)
        view_replacement = (
            replacement
            if direction_sign == 1
            else f"{destination_fragment}>>{source_fragment}"
        )
        return {
            "replacement_id": replacement_id,
            "view_replacement": view_replacement,
            "target": target,
            **result,
            "claim_boundary_zh": (
                "结果只描述历史同 assay 配对事实，不是模型预测、因果证明或合成成功保证。"
            ),
        }

    @app.post("/v1/molecules/analyze")
    async def analyze(request: AnalyzeRequest) -> dict:
        try:
            smiles = await resolve_structure(request)
            result = await asyncio.to_thread(engine.analyze, smiles)
            result["input_format"] = request.input_format
            return result
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/structures/preview")
    async def preview_structure(request: StructurePreviewRequest) -> dict:
        """Render one molecule, context, or mapped fragment without enumerating MMP sites."""
        try:
            # RDKit depiction is a short bounded operation. Running its native
            # kernels in AnyIO's worker pool can stall in constrained deployments.
            canonical = _canonical_mapped_smiles(request.smiles, "结构")
            svg = molecule_svg(canonical, width=320, height=190)
            return {
                "canonical_smiles": canonical,
                "svg": svg,
                "purpose_zh": "仅用于核对当前输入的连接点和化学结构；不运行模型。",
            }
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/workstation/model-input")
    async def workstation_model_input(request: WorkstationModelInputRequest) -> dict:
        """Repair old persisted rows and prove both molecules rebuild from one context."""
        try:
            return resolve_workstation_model_input(request)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/generators/generate")
    async def generate_candidates(request: MoleculeGenerationRequest) -> dict:
        """Run one or many isolated generators; one failure never hides other results."""
        if request.target_chembl_id:
            target = await asyncio.to_thread(repository.target, request.target_chembl_id)
            if target is None:
                raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        else:
            target = None
        try:
            smiles = await resolve_structure(request)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        async def run_one(model_id: str) -> dict:
            async with generator_semaphore:
                return await asyncio.to_thread(
                    generation_service.generate_one,
                    model_id,
                    smiles,
                    target_chembl_id=request.target_chembl_id,
                    limit=request.limit_per_model,
                    site_id=request.site_id,
                )

        results = await asyncio.gather(*(run_one(model_id) for model_id in request.model_ids))
        candidates = generation_service.merge_model_results(results)
        return {
            "schema_version": "1.0.0",
            "mode": "模型生成",
            "source_molecule_smiles": parse_structure(smiles, "smiles"),
            "target": target,
            "requested_models": request.model_ids,
            "site_id": request.site_id,
            "limit_per_model": request.limit_per_model,
            "model_results": results,
            "candidate_count": len(candidates),
            "candidates": candidates,
            "quality_gate": {
                "required": [
                    "RDKit 结构有效", "单组分", "与源分子不同", "分子内去重",
                    "可还原共同 MMP context", "源/候选均可从同一 context 精确重建",
                ],
                "purpose_zh": "只有通过该门禁的候选才能进入固定工作台并运行 M13。",
            },
            "claim_boundary_zh": "模型生成用于提出设计假设；生成分数不是活性、选择性、安全性或合成成功率。",
        }

    @app.post("/v1/recommend")
    async def recommend(request: RecommendRequest) -> dict:
        target = (
            await asyncio.to_thread(repository.target, request.target_chembl_id)
            if request.target_chembl_id
            else None
        )
        if request.target_chembl_id and target is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        try:
            smiles = await resolve_structure(request)
            return await asyncio.to_thread(
                lambda: engine.recommend(
                    smiles,
                    target_chembl_id=request.target_chembl_id,
                    site_id=request.site_id,
                    limit=request.limit,
                    offset=request.offset,
                )
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/design/predict")
    async def predict_design_candidate(request: DesignPredictionRequest) -> dict:
        """Build one site-specific candidate and return M13 + DB layers + RDKit together."""
        target = repository.target(request.target_chembl_id)
        if target is None:
            raise HTTPException(status_code=404, detail="未找到指定的 ChEMBL 靶点")
        if not model_service.available:
            status = model_service.status
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": status.get("error_code", "model_unavailable"),
                    "message_zh": status.get("reason_zh", "M13 模型不可用"),
                    "prediction_values_available": False,
                },
            )
        try:
            if request.input_format == "chembl_id":
                smiles = repository.molecule_smiles(request.value.strip().upper())
                if smiles is None:
                    raise ValueError(f"没有找到 ChEMBL 化合物：{request.value.strip()}")
            else:
                smiles = parse_structure(request.value, request.input_format)
            candidate = engine.custom_candidate(
                smiles,
                site_id=request.site_id,
                destination_fragment=request.destination_fragment,
                target_chembl_id=request.target_chembl_id,
            )
            # Batch-one PyTorch/OpenMP inference is short but can stall when its
            # first native kernels initialize inside AnyIO's worker pool.
            prediction_payload = await resolve_missing_prediction_sequence(
                {
                    "source_smiles": candidate["source_molecule_smiles"],
                    "destination_smiles": candidate["candidate_smiles"],
                    "target_chembl_id": request.target_chembl_id,
                    "protein_sequence": request.protein_sequence,
                    "context_smiles": candidate["context_smiles"],
                    "source_fragment": candidate["source_fragment"],
                    "destination_fragment": candidate["destination_fragment"],
                    "undirected_replacement": candidate["undirected_replacement"],
                    "standard_type": request.standard_type,
                }
            )
            prediction = model_service.predict(prediction_payload)
            local_distribution_result = repository.local_environment_distribution(
                candidate["undirected_replacement"], candidate["context_smiles"]
            )
            local_distribution = local_distribution_result.get("distribution")
            if local_distribution is not None:
                local_distribution = _oriented_distribution(
                    local_distribution, candidate["direction_sign"]
                )
            local_evidence = (
                dict(candidate["local_environment_effect"])
                if candidate["local_environment_effect"] is not None
                else None
            )
            if local_evidence is not None:
                local_evidence["activity_distribution"] = local_distribution
            return {
                "schema_version": "m12-design-prediction-v1",
                "target": target,
                "candidate": candidate,
                "prediction": prediction,
                "database_evidence": {
                    "target": candidate["target_effect"],
                    "family": candidate["family_effect"],
                    "global": candidate["global_effect"],
                    "local_environment": local_evidence,
                    "support": candidate["support"],
                    "family_definition": candidate["family_definition"],
                    "missing_layers_are_not_backfilled": True,
                },
                "rdkit_property_comparison": candidate["molecular_property_comparison"],
                "claim_boundary_zh": (
                    "模型、历史同 assay 统计和 RDKit 性质是三个独立证据源；"
                    "任何缺失层均未由其他层填充，结果必须实验验证。"
                ),
            }
        except ModelServingError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={"error_code": exc.error_code, "message_zh": exc.message_zh},
            ) from exc
        except TargetSequenceResolutionError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={"error_code": exc.error_code, "message_zh": exc.message_zh},
            ) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/replacements/search")
    async def replacement_search(
        q: str = Query(default="", max_length=500),
        min_targets: int = Query(default=4, ge=1),
        min_pairs: int = Query(default=10, ge=1),
        external_only: bool = False,
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=100000),
    ) -> dict:
        results = await asyncio.to_thread(
            lambda: repository.replacement_search(
                q,
                min_targets=min_targets,
                min_pairs=min_pairs,
                external_only=external_only,
                limit=limit,
                offset=offset,
            )
        )
        for item in results:
            item["replacement_id"] = encode_replacement_id(item["replacement"])
        return {"query": q, "results": results, "limit": limit, "offset": offset}

    @app.get("/v1/replacements/{replacement_id}")
    async def replacement_detail(
        replacement_id: str,
        direction_sign: int = Query(default=1, ge=-1, le=1),
    ) -> dict:
        if direction_sign not in {-1, 1}:
            raise HTTPException(status_code=422, detail="direction_sign 只能为 -1 或 1")
        return await load_replacement_detail(replacement_id, direction_sign)

    @app.post("/v1/replacements/{replacement_id}/environment-distribution")
    async def replacement_environment_distribution(
        replacement_id: str,
        request: LocalEnvironmentDistributionRequest,
    ) -> dict:
        """Resolve and histogram the most specific supported local environment."""
        try:
            replacement = decode_replacement_id(replacement_id)
            result = await asyncio.to_thread(
                repository.local_environment_distribution,
                replacement,
                request.context_smiles,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if result.get("distribution") is not None:
            result["distribution"] = _oriented_distribution(
                result["distribution"], request.direction_sign
            )
        result["direction_sign"] = request.direction_sign
        result["replacement_id"] = replacement_id
        return result

    @app.get("/v1/replacements/{replacement_id}/download")
    async def replacement_download(
        replacement_id: str,
        format: Literal["json", "csv", "parquet", "sdf", "svg"] = "json",
        direction_sign: int = Query(default=1, ge=-1, le=1),
    ) -> Response:
        """Export one replacement without exposing mutable database files."""
        if direction_sign not in {-1, 1}:
            raise HTTPException(status_code=422, detail="direction_sign 只能为 -1 或 1")
        detail = await load_replacement_detail(replacement_id, direction_sign)
        filename = f"bioisostere_{replacement_id[:32]}.{format}"
        headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
        if format == "json":
            payload = json.dumps(detail, ensure_ascii=False, indent=2).encode("utf-8")
            return Response(payload, media_type="application/json; charset=utf-8", headers=headers)
        if format in {"csv", "parquet"}:
            rows = detail["target_landscape"]
            if format == "csv":
                output = io.StringIO()
                fieldnames = list(rows[0]) if rows else ["replacement"]
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                if rows:
                    writer.writerows(rows)
                else:
                    writer.writerow({"replacement": detail["replacement"]})
                return Response(
                    "\ufeff" + output.getvalue(),
                    media_type="text/csv; charset=utf-8",
                    headers=headers,
                )
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pylist(rows or [{"replacement": detail["replacement"]}])
            sink = io.BytesIO()
            pq.write_table(table, sink, compression="zstd")
            return Response(
                sink.getvalue(), media_type="application/vnd.apache.parquet", headers=headers
            )
        if format == "svg":
            cases = detail["representative_cases"]
            if not cases or not cases[0].get("destination_svg"):
                raise HTTPException(status_code=404, detail="该替换暂无可导出的代表结构图")
            return Response(cases[0]["destination_svg"], media_type="image/svg+xml", headers=headers)

        output = io.StringIO()
        writer = Chem.SDWriter(output)
        try:
            for index, case in enumerate(detail["representative_cases"], 1):
                for role in ("source", "destination"):
                    molecule = Chem.MolFromSmiles(case[f"{role}_smiles"])
                    if molecule is None:
                        continue
                    molecule.SetProp("_Name", f"case_{index}_{role}")
                    for key in (
                        "assay_chembl_id", "target_chembl_id", "target_name",
                        "standard_type", "delta_pactivity", "evidence_tier",
                    ):
                        molecule.SetProp(key, str(case.get(key, "")))
                    molecule.SetProp("replacement", detail["replacement"])
                    molecule.SetProp("pair_role", role)
                    writer.write(molecule)
        finally:
            writer.close()
        return Response(output.getvalue(), media_type="chemical/x-mdl-sdfile", headers=headers)

    @app.post("/v1/safety/analyze")
    async def safety(request: SafetyRequest) -> dict:
        try:
            replacement = decode_replacement_id(request.replacement_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        items = _oriented_safety(
            (await asyncio.to_thread(repository.safety_stats, [replacement])).get(
                replacement, []
            ),
            request.direction_sign,
        )
        return {
            "replacement_id": request.replacement_id,
            "replacement": replacement,
            "status": "有历史记录" if items else "不可判定",
            "results": items,
            "warning_zh": "无记录不代表无风险；靶点活性不等同于临床副作用或真实 ADME。",
        }

    @app.post("/v1/selectivity/analyze")
    async def selectivity(request: SelectivityRequest) -> dict:
        try:
            replacement = decode_replacement_id(request.replacement_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result = await asyncio.to_thread(
            repository.direct_selectivity,
            replacement,
            request.primary_target_chembl_id,
            request.off_target_chembl_ids,
        )
        if request.direction_sign == -1:
            for item in result["off_targets"]:
                if item["mean_delta_selectivity"] is not None:
                    item["mean_delta_selectivity"] = -item["mean_delta_selectivity"]
                item["improved_count"], item["reduced_count"] = (
                    item["reduced_count"], item["improved_count"]
                )
        return {
            "replacement_id": request.replacement_id,
            "replacement": replacement,
            **result,
            "warning_zh": "第一版仅统计同一化合物对的直接历史记录，不提供选择性预测。",
        }

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "bioisostere_pipeline.application.service:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
