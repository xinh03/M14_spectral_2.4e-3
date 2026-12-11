"""Resolve every protein sequence associated with a ChEMBL target.

The resolver only calls fixed, authoritative HTTPS hosts.  User input is used
as a ChEMBL identifier, never as a URL, so this endpoint cannot become an SSRF
proxy.  ChEMBL is authoritative for the target/component relationship; UniProt
is used only when a ChEMBL component has an accession but no sequence.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlencode

import httpx

from .model_inference import ALLOWED_RESIDUES


CHEMBL_TARGET_PATTERN = re.compile(r"^CHEMBL[1-9][0-9]*$")
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb"


class TargetSequenceResolutionError(RuntimeError):
    def __init__(self, error_code: str, message_zh: str, *, http_status: int = 502):
        super().__init__(message_zh)
        self.error_code = error_code
        self.message_zh = message_zh
        self.http_status = http_status


def _sequence(value: Any, *, maximum: int) -> str | None:
    sequence = "".join(str(value or "").split()).upper()
    if not sequence or len(sequence) > maximum or set(sequence) - ALLOWED_RESIDUES:
        return None
    return sequence


class TargetSequenceResolver:
    """Resolve and briefly cache target components for an interactive picker."""

    def __init__(
        self,
        release_sequences: Mapping[str, str] | None = None,
        *,
        release_sequence_hashes: set[str] | None = None,
        maximum_sequence_length: int = 20_000,
        timeout_seconds: float = 15.0,
        cache_ttl_seconds: float = 86_400.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.release_sequences = {
            str(key).strip().upper(): str(value).strip().upper()
            for key, value in (release_sequences or {}).items()
        }
        self.release_sequence_hashes = set(release_sequence_hashes or ())
        self.maximum_sequence_length = maximum_sequence_length
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
            transport=transport,
            headers={
                "Accept": "application/json",
                "User-Agent": "bioisostere-sequence-resolver/1.0",
            },
        )
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def _json(self, url: str, label: str) -> dict[str, Any]:
        try:
            response = self._client.get(url)
        except httpx.HTTPError as exc:
            raise TargetSequenceResolutionError(
                "sequence_provider_unavailable", f"无法连接{label}序列服务，请稍后重试。"
            ) from exc
        if response.status_code == 404:
            raise TargetSequenceResolutionError(
                "target_or_component_not_found", f"{label}中没有找到对应记录。", http_status=404
            )
        try:
            response.raise_for_status()
            value = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TargetSequenceResolutionError(
                "sequence_provider_invalid_response", f"{label}序列服务返回异常。"
            ) from exc
        if not isinstance(value, dict):
            raise TargetSequenceResolutionError(
                "sequence_provider_invalid_response", f"{label}序列服务没有返回对象。"
            )
        return value

    def _uniprot_sequence(self, accession: str) -> str | None:
        if not accession or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{4,19}", accession):
            return None
        try:
            payload = self._json(f"{UNIPROT_API}/{accession}.json", "UniProt")
        except TargetSequenceResolutionError:
            return None
        sequence = payload.get("sequence")
        return _sequence(
            sequence.get("value") if isinstance(sequence, dict) else None,
            maximum=self.maximum_sequence_length,
        )

    def _uniprot_chembl_records(self, target_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Resolve a ChEMBL target through UniProt's authoritative xref index.

        This path is used only when the ChEMBL target endpoint is unavailable or
        malformed.  It avoids guessing from a target name and still binds every
        sequence to the requested ChEMBL identifier.
        """
        query = urlencode({
            "query": f"(xref:chembl-{target_id})",
            "format": "json",
            "fields": "accession,id,protein_name,gene_names,organism_name,sequence",
            "size": "25",
        })
        payload = self._json(f"{UNIPROT_API}/search?{query}", "UniProt ChEMBL交叉引用")
        results = payload.get("results")
        if not isinstance(results, list):
            results = []
        records: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for row in results:
            if not isinstance(row, dict):
                continue
            accession = str(row.get("primaryAccession") or "").strip()
            sequence_payload = row.get("sequence")
            sequence = _sequence(
                sequence_payload.get("value") if isinstance(sequence_payload, dict) else None,
                maximum=self.maximum_sequence_length,
            )
            if sequence is None:
                continue
            sequence_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            if sequence_hash in seen_hashes:
                continue
            seen_hashes.add(sequence_hash)
            protein_description = row.get("proteinDescription") or {}
            recommended = protein_description.get("recommendedName") or {}
            full_name = recommended.get("fullName") or {}
            protein_name = full_name.get("value") if isinstance(full_name, dict) else None
            organism = row.get("organism") or {}
            genes = row.get("genes") or []
            gene_symbols = sorted({
                str((gene.get("geneName") or {}).get("value"))
                for gene in genes if isinstance(gene, dict) and (gene.get("geneName") or {}).get("value")
            })
            records.append({
                "component_id": None,
                "accession": accession or None,
                "component_type": "PROTEIN",
                "component_description": protein_name or row.get("uniProtkbId") or target_id,
                "relationship": "UniProt ChEMBL cross-reference",
                "organism": organism.get("scientificName"),
                "tax_id": organism.get("taxonId"),
                "gene_symbols": gene_symbols,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "sequence_sha256": sequence_hash,
                "in_m12_release_cache": sequence_hash in self.release_sequence_hashes,
                "source": "UniProt ChEMBL cross-reference fallback",
                "source_url": f"{UNIPROT_API}/search?{query}",
                "uniprot_url": f"https://www.uniprot.org/uniprotkb/{accession}/entry" if accession else None,
            })
        first = records[0] if records else {}
        target = {
            "pref_name": first.get("component_description") or target_id,
            "target_type": "SINGLE PROTEIN" if len(records) == 1 else "PROTEIN TARGET",
            "organism": first.get("organism"),
            "tax_id": first.get("tax_id"),
        }
        return target, records

    def resolve(self, target_chembl_id: str, *, refresh: bool = False) -> dict[str, Any]:
        target_id = target_chembl_id.strip().upper()
        if not CHEMBL_TARGET_PATTERN.fullmatch(target_id):
            raise TargetSequenceResolutionError(
                "invalid_target_chembl_id", "目标必须是合法的 ChEMBL ID，例如 CHEMBL203。", http_status=422
            )
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(target_id)
            if cached and not refresh and now - cached[0] < self.cache_ttl_seconds:
                return dict(cached[1])

        chembl_error: TargetSequenceResolutionError | None = None
        fallback_records: list[dict[str, Any]] = []
        try:
            target = self._json(f"{CHEMBL_API}/target/{target_id}.json", "ChEMBL")
        except TargetSequenceResolutionError as exc:
            chembl_error = exc
            try:
                target, fallback_records = self._uniprot_chembl_records(target_id)
            except TargetSequenceResolutionError:
                raise chembl_error
        components = target.get("target_components")
        if not isinstance(components, list):
            components = []
        release_sequence = self.release_sequences.get(target_id)
        records: list[dict[str, Any]] = list(fallback_records) if chembl_error else []
        seen_hashes: set[str] = {item["sequence_sha256"] for item in records}
        for summary in components:
            if not isinstance(summary, dict):
                continue
            component_id = summary.get("component_id")
            if not isinstance(component_id, int) and not str(component_id or "").isdigit():
                continue
            try:
                detail = self._json(
                    f"{CHEMBL_API}/target_component/{int(component_id)}.json", "ChEMBL target component"
                )
            except TargetSequenceResolutionError:
                # The target response still gives the component accession.  A
                # single missing component record must not hide the remaining
                # sequence options, so try UniProt and continue component-wise.
                detail = {}
            accession = str(detail.get("accession") or summary.get("accession") or "").strip()
            sequence = _sequence(
                detail.get("sequence"), maximum=self.maximum_sequence_length
            ) or self._uniprot_sequence(accession)
            if sequence is None:
                continue
            sequence_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest()
            if sequence_hash in seen_hashes:
                continue
            seen_hashes.add(sequence_hash)
            synonyms = summary.get("target_component_synonyms") or []
            gene_symbols = sorted({
                str(item.get("component_synonym"))
                for item in synonyms if isinstance(item, dict)
                and str(item.get("syn_type") or "").startswith("GENE_SYMBOL")
            })
            records.append({
                "component_id": int(component_id),
                "accession": accession or None,
                "component_type": detail.get("component_type") or summary.get("component_type"),
                "component_description": summary.get("component_description")
                or detail.get("component_description") or target.get("pref_name"),
                "relationship": summary.get("relationship"),
                "organism": detail.get("organism") or target.get("organism"),
                "tax_id": detail.get("tax_id") or target.get("tax_id"),
                "gene_symbols": gene_symbols,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "sequence_sha256": sequence_hash,
                "in_release_cache": sequence_hash in self.release_sequence_hashes or sequence == release_sequence,
                "in_m12_release_cache": sequence_hash in self.release_sequence_hashes or sequence == release_sequence,
                "source": "ChEMBL target_component",
                "source_url": f"{CHEMBL_API}/target_component/{int(component_id)}",
                "uniprot_url": f"https://www.uniprot.org/uniprotkb/{accession}/entry" if accession else None,
            })

        if release_sequence:
            release_hash = hashlib.sha256(release_sequence.encode("ascii")).hexdigest()
            if release_hash not in seen_hashes:
                records.insert(0, {
                    "component_id": None,
                    "accession": None,
                    "component_type": "PROTEIN",
                    "component_description": target.get("pref_name") or target_id,
                    "relationship": "M13 release mapping",
                    "organism": target.get("organism"),
                    "tax_id": target.get("tax_id"),
                    "gene_symbols": [],
                    "sequence": release_sequence,
                    "sequence_length": len(release_sequence),
                    "sequence_sha256": release_hash,
                    "in_release_cache": True,
                    "in_m12_release_cache": True,
                    "source": "M13 release mapping",
                    "source_url": None,
                    "uniprot_url": None,
                })
        if not records:
            raise TargetSequenceResolutionError(
                "target_has_no_protein_sequence",
                f"{target_id} 没有可用于 M13 的蛋白序列；可改为手动粘贴序列。",
                http_status=422,
            )
        result = {
            "schema_version": "target-sequence-options-v1",
            "target_chembl_id": target_id,
            "target_name": target.get("pref_name"),
            "target_type": target.get("target_type"),
            "organism": target.get("organism"),
            "tax_id": target.get("tax_id"),
            "sequence_count": len(records),
            "selection_required": len(records) > 1,
            "recommended_sequence_sha256": next(
                (item["sequence_sha256"] for item in records if item["in_m12_release_cache"]),
                records[0]["sequence_sha256"],
            ),
            "sequences": records,
            "providers": (
                ["UniProt ChEMBL cross-reference fallback"]
                if chembl_error else ["ChEMBL", "UniProt accession fallback"]
            ),
            "chembl_provider_status": "fallback_used" if chembl_error else "available",
            "cache_ttl_seconds": self.cache_ttl_seconds,
        }
        with self._lock:
            self._cache[target_id] = (now, result)
        return dict(result)
