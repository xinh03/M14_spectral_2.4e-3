from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

from .activity_classes import (
    FIVE_CLASS_BINS,
    FIVE_CLASS_LABELS_ZH,
    FIVE_CLASS_NAMES,
    FIVE_CLASS_SQL_SELECT,
    attach_five_class_statistics,
    five_class_name,
    reverse_five_class_statistics,
)
from .settings import ServiceSettings, load_safety_config


def _placeholders(values: Iterable[object]) -> str:
    items = list(values)
    if not items:
        raise ValueError("查询集合不能为空")
    return ",".join("?" for _ in items)


class EvidenceRepository:
    """Read-only access to the immutable mining workspace and service index."""

    def __init__(self, settings: ServiceSettings):
        self.settings = settings
        if not settings.workspace_database.exists():
            raise FileNotFoundError(f"工作数据库不存在：{settings.workspace_database}")
        self.safety_config = load_safety_config()

    def _workspace(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            f"file:{self.settings.workspace_database}?mode=ro", uri=True, timeout=30
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA temp_store=MEMORY")
        return connection

    def _index(self) -> sqlite3.Connection | None:
        if not self.settings.service_index.exists():
            return None
        connection = sqlite3.connect(
            f"file:{self.settings.service_index}?mode=ro", uri=True, timeout=10
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def _raw(self) -> sqlite3.Connection | None:
        path = self.settings.raw_database
        if path is None or not path.exists():
            return None
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def _environment_index(self) -> sqlite3.Connection | None:
        path = self.settings.local_environment_index
        if path is None or not path.exists():
            return None
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    @property
    def index_ready(self) -> bool:
        connection = self._index()
        if connection is None:
            return False
        try:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key='build_status'"
            ).fetchone()
            return row is not None and row[0] == "complete"
        except sqlite3.Error:
            return False
        finally:
            connection.close()

    @property
    def local_environment_ready(self) -> bool:
        connection = self._environment_index()
        if connection is None:
            return False
        try:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key='build_status'"
            ).fetchone()
            return row is not None and row[0] == "complete"
        except sqlite3.Error:
            return False
        finally:
            connection.close()

    def local_environment_metadata(self) -> dict:
        connection = self._environment_index()
        if connection is None:
            return {
                "build_status": "missing",
                "display_policy_zh": "局部环境索引不可用，仅展示全局历史统计。",
            }
        try:
            result = {
                row["key"]: row["value"]
                for row in connection.execute("SELECT key,value FROM metadata")
            }
            for key in (
                "minimum_pairs_per_exact_context",
                "source_pair_count",
                "context_group_count",
                "subset_pair_count",
                "skipped_invalid_context_count",
            ):
                if key in result:
                    result[key] = int(result[key])
            if "source_pair_coverage" in result:
                result["source_pair_coverage"] = float(result["source_pair_coverage"])
            result["display_policy_zh"] = (
                "局部环境证据达到门槛时作为主参考；全局统计始终并列保留，"
                "避免因环境筛选造成的小样本或选择偏倚。"
            )
            return result
        finally:
            connection.close()

    @staticmethod
    def _environment_effect(row: sqlite3.Row, *, radius: int | None) -> dict:
        item = dict(row)
        pair_count = int(item["pair_count"])
        result = {
            "pair_count": pair_count,
            "context_count": int(item.get("context_count", 1)),
            "mean_delta_pactivity": item["sum_delta_pactivity"] / pair_count,
            "min_delta_pactivity": item["min_delta_pactivity"],
            "max_delta_pactivity": item["max_delta_pactivity"],
            "improving_count": int(item["improving_count"]),
            "reducing_count": int(item["reducing_count"]),
            "conserving_count": int(item["conserving_count"]),
            "tier_a_count": int(item["tier_a_count"]),
            "radius": radius,
        }
        classified = sum(
            result[key]
            for key in ("improving_count", "reducing_count", "conserving_count")
        )
        result["indeterminate_count"] = max(0, pair_count - classified)
        for key in (
            "improving_count",
            "reducing_count",
            "conserving_count",
            "indeterminate_count",
        ):
            result[key.replace("_count", "_fraction")] = result[key] / pair_count
        for name in FIVE_CLASS_NAMES:
            result[f"{name}_count"] = int(item.get(f"{name}_count") or 0)
        return attach_five_class_statistics(result)

    def local_environment_stats(self, requests: list[dict]) -> dict[tuple[str, str], dict]:
        """Resolve exact/radius-2/radius-1 evidence for candidate/site requests."""
        if not requests:
            return {}
        connection = self._environment_index()
        result: dict[tuple[str, str], dict] = {}
        for request in requests:
            key = (request["site_id"], request["replacement"])
            base = {
                "method_version": request["method_version"],
                "query_context_smiles": request["context_smiles"],
                "query_pseudosmiles_r2": request["pseudosmiles_r2"],
                "match_level": "exact" if request.get("exact_candidate") else "global",
                "match_score": 1.0 if request.get("exact_candidate") else 0.0,
                "radius": None,
                "statistics_match_level": None,
                "effect": None,
                "matched_context_examples": [],
                "statistics_available": False,
            }
            if connection is None:
                result[key] = base
                continue
            exact = connection.execute(
                "SELECT *,1 AS context_count FROM context_stats WHERE replacement=? AND context_smiles=?",
                (request["replacement"], request["context_smiles"]),
            ).fetchone()
            if exact is not None:
                base.update(
                    match_level="exact",
                    match_score=1.0,
                    radius=None,
                    statistics_match_level="exact",
                    effect=self._environment_effect(exact, radius=None),
                    matched_context_examples=[request["context_smiles"]],
                    statistics_available=True,
                )
                result[key] = base
                continue
            matched = None
            matched_radius = None
            for radius in (2, 1):
                matched = connection.execute(
                    "SELECT * FROM environment_stats WHERE replacement=? AND radius=? AND signature=?",
                    (request["replacement"], radius, request[f"signature_r{radius}"]),
                ).fetchone()
                if matched is not None:
                    matched_radius = radius
                    break
            if matched is not None and matched_radius is not None:
                examples = [
                    row[0]
                    for row in connection.execute(
                        f"""
                        SELECT context_smiles FROM context_stats
                        WHERE replacement=? AND signature_r{matched_radius}=?
                        ORDER BY pair_count DESC,context_smiles LIMIT 3
                        """,
                        (request["replacement"], request[f"signature_r{matched_radius}"]),
                    )
                ]
                structural_exact = bool(request.get("exact_candidate"))
                base.update(
                    match_level="exact" if structural_exact else f"radius_{matched_radius}",
                    match_score=1.0 if structural_exact else (0.9 if matched_radius == 2 else 0.72),
                    radius=matched_radius,
                    statistics_match_level=f"radius_{matched_radius}",
                    effect=self._environment_effect(matched, radius=matched_radius),
                    matched_context_examples=examples,
                    statistics_available=True,
                )
            result[key] = base
        if connection is not None:
            connection.close()
        return result

    def target_list(
        self,
        query: str = "",
        *,
        target_type: str | None = None,
        organism: str | None = None,
        safety_only: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict]:
        """Browse and fuzzily search the complete target catalogue."""
        query = query.strip()
        connection = self._index()
        if connection is not None:
            try:
                clauses = ["1=1"]
                parameters: list[object] = []
                if target_type:
                    clauses.append("target_type=?")
                    parameters.append(target_type)
                if organism:
                    clauses.append("target_organism=?")
                    parameters.append(organism)
                if safety_only:
                    clauses.append("safety_group IS NOT NULL")
                # Fetch the small 7,792-target catalogue once so typo-tolerant ranking
                # stays deterministic without adding a mutable search service.
                rows = connection.execute(
                    f"""
                    SELECT target_chembl_id,target_name,target_type,target_organism,
                           safety_group,safety_label_zh
                    FROM target_catalog
                    WHERE {' AND '.join(clauses)}
                    """,
                    parameters,
                ).fetchall()
                items = [dict(row) for row in rows]
                if not query:
                    items.sort(
                        key=lambda item: (
                            0 if item["safety_group"] else 1,
                            0 if item["target_organism"] == "Homo sapiens" else 1,
                            item["target_name"].lower(),
                            item["target_chembl_id"],
                        )
                    )
                    return items[offset : offset + limit]
                normalized = query.lower()
                tokens = [token for token in normalized.replace("-", " ").split() if token]
                for item in items:
                    target_id = item["target_chembl_id"].lower()
                    name = item["target_name"].lower()
                    exact_id = target_id == normalized
                    prefix_id = target_id.startswith(normalized)
                    substring = normalized in name or normalized in target_id
                    token_match = bool(tokens) and all(
                        token in name or token in target_id for token in tokens
                    )
                    similarity = max(
                        SequenceMatcher(None, normalized, name).ratio(),
                        SequenceMatcher(None, normalized, target_id).ratio(),
                    )
                    item["match_score"] = round(
                        (1.0 if exact_id else 0.95 if prefix_id else 0.9 if substring else 0.82 if token_match else similarity),
                        4,
                    )
                    item["match_reason_zh"] = (
                        "ID精确匹配" if exact_id else "ID前缀匹配" if prefix_id
                        else "名称包含" if substring else "多词匹配" if token_match
                        else "模糊相似"
                    )
                items = [item for item in items if item["match_score"] >= 0.34]
                items.sort(
                    key=lambda item: (
                        -item["match_score"],
                        0 if item["target_organism"] == "Homo sapiens" else 1,
                        item["target_name"].lower(),
                    )
                )
                return items[offset : offset + limit]
            finally:
                connection.close()
        if not query:
            return []
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT DISTINCT target_chembl_id,target_name,target_type,target_organism
                FROM target_compound
                WHERE target_chembl_id LIKE ? OR lower(target_name) LIKE lower(?)
                ORDER BY target_name,target_chembl_id
                LIMIT ?
                """,
                (f"%{query}%", f"%{query}%", limit),
            ).fetchall()
            return [{**dict(row), "safety_group": None, "safety_label_zh": None} for row in rows]
        finally:
            connection.close()

    def target_search(self, query: str, limit: int = 20) -> list[dict]:
        return self.target_list(query, limit=limit)

    def target_filters(self) -> dict:
        connection = self._index()
        if connection is None:
            return {"target_types": [], "organisms": []}
        try:
            return {
                "target_types": [
                    row[0] for row in connection.execute(
                        "SELECT DISTINCT target_type FROM target_catalog WHERE target_type IS NOT NULL ORDER BY target_type"
                    )
                ],
                "organisms": [
                    row[0] for row in connection.execute(
                        """
                        SELECT target_organism FROM target_catalog
                        WHERE target_organism IS NOT NULL
                        GROUP BY target_organism ORDER BY COUNT(*) DESC,target_organism LIMIT 100
                        """
                    )
                ],
            }
        finally:
            connection.close()

    def target(self, target_chembl_id: str) -> dict | None:
        rows = self.target_search(target_chembl_id, 5)
        target = next(
            (row for row in rows if row["target_chembl_id"] == target_chembl_id), None
        )
        if target is not None:
            target["protein_classes"] = self.target_classes(target_chembl_id)
        return target

    def target_classes(self, target_chembl_id: str) -> list[dict]:
        connection = self._index()
        if connection is None:
            return []
        try:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='target_class'"
            ).fetchone()
            if not exists:
                return []
            return [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT protein_class_id,class_level,class_name,class_short_name
                    FROM target_class WHERE target_chembl_id=?
                    ORDER BY class_level,class_name
                    """,
                    (target_chembl_id,),
                )
            ]
        finally:
            connection.close()

    def _target_group_members(
        self,
        target_chembl_id: str,
        *,
        scope: str,
        class_level: int | None = None,
        same_organism: bool = True,
    ) -> dict:
        """Resolve a transparent target group from catalogue metadata only.

        ``family`` uses the deepest available ChEMBL protein-class link unless a
        level is explicitly requested. ``type`` uses ChEMBL ``target_type``.
        Activity observations are deliberately not used to define membership.
        """
        target_id = target_chembl_id.strip().upper()
        if scope not in {"family", "type"}:
            raise ValueError("scope 只能为 family 或 type")
        connection = self._index()
        if connection is None:
            return {
                "status": "不可用",
                "scope": scope,
                "query_target": None,
                "members": [],
                "selected_classes": [],
                "reason_zh": "服务索引不可用，无法可靠定义靶点类型或蛋白家族。",
            }
        try:
            target_row = connection.execute(
                """
                SELECT target_chembl_id,target_name,target_type,target_organism,
                       safety_group,safety_label_zh
                FROM target_catalog WHERE target_chembl_id=?
                """,
                (target_id,),
            ).fetchone()
            if target_row is None:
                return {
                    "status": "未找到靶点",
                    "scope": scope,
                    "query_target": None,
                    "members": [],
                    "selected_classes": [],
                    "reason_zh": "target_catalog 中没有该 ChEMBL 靶点。",
                }
            query_target = dict(target_row)
            organism_clause = " AND c.target_organism=?" if same_organism else ""
            organism_parameters = (
                [query_target["target_organism"]] if same_organism else []
            )
            selected_classes: list[dict] = []
            if scope == "type":
                target_type = query_target.get("target_type")
                if not target_type:
                    return {
                        "status": "不可用",
                        "scope": scope,
                        "query_target": query_target,
                        "members": [query_target],
                        "selected_classes": [],
                        "reason_zh": "该靶点缺少 ChEMBL target_type。",
                    }
                rows = connection.execute(
                    f"""
                    SELECT c.target_chembl_id,c.target_name,c.target_type,
                           c.target_organism,c.safety_group,c.safety_label_zh
                    FROM target_catalog c
                    WHERE c.target_type=?{organism_clause}
                    ORDER BY c.target_name,c.target_chembl_id
                    """,
                    [target_type, *organism_parameters],
                ).fetchall()
                reason = f"ChEMBL target_type={target_type}"
            else:
                classes = [
                    dict(row)
                    for row in connection.execute(
                        """
                        SELECT protein_class_id,class_level,class_name,class_short_name
                        FROM target_class WHERE target_chembl_id=?
                        ORDER BY class_level DESC,class_name,protein_class_id
                        """,
                        (target_id,),
                    )
                ]
                available_levels = [
                    int(item["class_level"])
                    for item in classes
                    if item.get("class_level") is not None
                ]
                selected_level = class_level
                if selected_level is None and available_levels:
                    selected_level = max(available_levels)
                selected_classes = [
                    item for item in classes if item.get("class_level") == selected_level
                ]
                if not selected_classes:
                    return {
                        "status": "不可用",
                        "scope": scope,
                        "query_target": query_target,
                        "members": [query_target],
                        "selected_classes": [],
                        "available_classes": classes,
                        "reason_zh": (
                            f"该靶点没有 level={class_level} 的 ChEMBL 蛋白分类。"
                            if class_level is not None
                            else "该靶点没有可用的 ChEMBL 蛋白分类。"
                        ),
                    }
                class_ids = [item["protein_class_id"] for item in selected_classes]
                rows = connection.execute(
                    f"""
                    SELECT DISTINCT c.target_chembl_id,c.target_name,c.target_type,
                           c.target_organism,c.safety_group,c.safety_label_zh
                    FROM target_catalog c
                    JOIN target_class tc USING(target_chembl_id)
                    WHERE tc.protein_class_id IN ({_placeholders(class_ids)})
                      {organism_clause}
                    ORDER BY c.target_name,c.target_chembl_id
                    """,
                    [*class_ids, *organism_parameters],
                ).fetchall()
                labels = " / ".join(item["class_name"] for item in selected_classes)
                reason = f"共享 ChEMBL level {selected_level} 蛋白分类：{labels}"
            members = [dict(row) for row in rows]
            return {
                "status": "有分类定义",
                "scope": scope,
                "query_target": query_target,
                "members": members,
                "selected_classes": selected_classes,
                "same_organism": same_organism,
                "reason_zh": reason,
            }
        finally:
            connection.close()

    def target_relationships(
        self,
        target_chembl_id: str,
        *,
        class_level: int | None = None,
        same_organism: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        """Return same-family and same-type catalogues with explicit definitions."""
        relationships = {}
        for scope in ("family", "type"):
            group = self._target_group_members(
                target_chembl_id,
                scope=scope,
                class_level=class_level if scope == "family" else None,
                same_organism=same_organism,
            )
            query_id = target_chembl_id.strip().upper()
            related = [
                item for item in group.pop("members", [])
                if item["target_chembl_id"] != query_id
            ]
            group["related_target_count"] = len(related)
            group["results"] = related[offset : offset + limit]
            group["limit"] = limit
            group["offset"] = offset
            relationships[scope] = group
        query_target = relationships["family"].get("query_target") or relationships[
            "type"
        ].get("query_target")
        return {
            "target": query_target,
            "relationships": relationships,
            "evidence_basis_zh": (
                "同家族由 ChEMBL protein_classification 共享分类定义；"
                "同类型由 ChEMBL target_type 定义。两者都不是序列相似性预测。"
            ),
            "meaning_zh": "用于界定可汇总历史替换证据的靶点范围，并发现可能需要评估的家族成员。",
            "limitations_zh": (
                "分类粒度会改变成员集合；共享分类不代表配体结合模式、口袋环境或药理作用必然相同。"
            ),
        }

    def _numeric_target_ids(self, target_chembl_ids: list[str]) -> dict[str, int]:
        """Map public ChEMBL target IDs to indexed integer IDs in the workspace."""
        if not target_chembl_ids:
            return {}
        raw = self._raw()
        if raw is not None:
            try:
                rows = raw.execute(
                    f"""
                    SELECT chembl_id,tid FROM target_dictionary
                    WHERE chembl_id IN ({_placeholders(target_chembl_ids)})
                    """,
                    target_chembl_ids,
                ).fetchall()
                mapping = {row["chembl_id"]: int(row["tid"]) for row in rows}
                if mapping:
                    return mapping
            finally:
                raw.close()
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT DISTINCT target_chembl_id,target_id FROM target_compound
                WHERE target_chembl_id IN ({_placeholders(target_chembl_ids)})
                """,
                target_chembl_ids,
            ).fetchall()
            return {row["target_chembl_id"]: int(row["target_id"]) for row in rows}
        finally:
            connection.close()

    @staticmethod
    def _finish_direction_counts(item: dict) -> dict:
        pair_count = int(item.get("pair_count") or 0)
        classified = sum(
            int(item.get(key) or 0)
            for key in ("improving_count", "reducing_count", "conserving_count")
        )
        item["indeterminate_count"] = max(0, pair_count - classified)
        for key in (
            "improving_count",
            "reducing_count",
            "conserving_count",
            "indeterminate_count",
        ):
            item[key] = int(item.get(key) or 0)
            item[key.replace("_count", "_fraction")] = (
                item[key] / pair_count if pair_count else 0.0
            )
        return item

    @staticmethod
    def _finish_affinity_bins(item: dict) -> dict:
        """Attach the canonical M13 five-class ΔpActivity distribution."""
        return attach_five_class_statistics(item)

    def target_group_replacements(
        self,
        target_chembl_id: str,
        *,
        scope: str = "family",
        query: str = "",
        effect: str = "all",
        class_level: int | None = None,
        same_organism: bool = True,
        min_targets: int = 1,
        min_pairs: int = 1,
        candidate_pool_limit: int = 1000,
        limit: int = 30,
        offset: int = 0,
    ) -> dict:
        """Aggregate replacement evidence inside a transparent target group."""
        if scope not in {"target", "family", "type"}:
            raise ValueError("scope 只能为 target、family 或 type")
        if effect not in {"all", *FIVE_CLASS_NAMES}:
            raise ValueError("effect 必须为 all 或 M13 五分类之一")
        normalized_target_id = target_chembl_id.strip().upper()
        if scope == "target":
            query_target = self.target(normalized_target_id)
            group = {
                "status": "有分类定义" if query_target else "未找到靶点",
                "scope": "target",
                "query_target": query_target,
                "members": [query_target] if query_target else [],
                "selected_classes": [],
                "same_organism": True,
                "reason_zh": "仅统计指定靶点自身的同 assay MMP。",
            }
        else:
            group = self._target_group_members(
                normalized_target_id,
                scope=scope,
                class_level=class_level,
                same_organism=same_organism,
            )
        members = group.get("members", [])
        chembl_ids = [item["target_chembl_id"] for item in members]
        numeric_mapping = self._numeric_target_ids(chembl_ids)
        numeric_ids = sorted(set(numeric_mapping.values()))
        if group["status"] != "有分类定义" or not numeric_ids:
            return {
                "group": {key: value for key, value in group.items() if key != "members"},
                "group_member_count": len(members),
                "members_with_pair_data": len(numeric_ids),
                "effect_filter": effect,
                "results": [],
                "status": "不可判定",
                "reason_zh": group.get("reason_zh", "该范围没有可聚合的历史配对数据。"),
            }
        candidate_replacements: list[str] | None = None
        # A target type such as SINGLE PROTEIN can contain thousands of targets.
        # Restrict its recommendation universe to replacements actually observed
        # on the query target, then ask whether same-type targets corroborate them.
        # This is both chemically meaningful and avoids a full 14M-row type scan.
        if scope == "type":
            query_numeric_id = numeric_mapping.get(normalized_target_id)
            if query_numeric_id is None:
                return {
                    "group": {key: value for key, value in group.items() if key != "members"},
                    "group_member_count": len(members),
                    "members_with_pair_data": len(numeric_ids),
                    "effect_filter": effect,
                    "results": [],
                    "status": "不可判定",
                    "reason_zh": "指定靶点本身没有同 assay 替换证据，无法建立同类型候选池。",
                }
            pool_connection = self._workspace()
            try:
                candidate_replacements = [
                    row["replacement"]
                    for row in pool_connection.execute(
                        """
                        SELECT replacement FROM assay_pairs WHERE target_id=?
                        GROUP BY replacement
                        ORDER BY COUNT(DISTINCT assay_id) DESC,COUNT(*) DESC,replacement
                        LIMIT ?
                        """,
                        (query_numeric_id, candidate_pool_limit),
                    )
                ]
            finally:
                pool_connection.close()
            if not candidate_replacements:
                return {
                    "group": {key: value for key, value in group.items() if key != "members"},
                    "group_member_count": len(members),
                    "members_with_pair_data": len(numeric_ids),
                    "effect_filter": effect,
                    "candidate_pool_limit": candidate_pool_limit,
                    "candidate_pool_size": 0,
                    "results": [],
                    "status": "无指定靶点历史替换",
                    "reason_zh": "指定靶点没有可供同类型靶点复核的历史替换。",
                }
        direction_expression = {
            "all": "COUNT(*)",
            "strong_decrease": "SUM(delta_pactivity < -1.0)",
            "moderate_decrease": "SUM(delta_pactivity >= -1.0 AND delta_pactivity < -0.3)",
            "conserved": "SUM(delta_pactivity >= -0.3 AND delta_pactivity <= 0.3)",
            "moderate_increase": "SUM(delta_pactivity > 0.3 AND delta_pactivity <= 1.0)",
            "strong_increase": "SUM(delta_pactivity > 1.0)",
        }[effect]
        having = ["COUNT(DISTINCT target_id)>=?", "COUNT(*)>=?"]
        having_parameters: list[object] = [min_targets, min_pairs]
        if effect != "all":
            mean_conditions = {
                "strong_decrease": "AVG(delta_pactivity) < -1.0",
                "moderate_decrease": "AVG(delta_pactivity) >= -1.0 AND AVG(delta_pactivity) < -0.3",
                "conserved": "AVG(delta_pactivity) >= -0.3 AND AVG(delta_pactivity) <= 0.3",
                "moderate_increase": "AVG(delta_pactivity) > 0.3 AND AVG(delta_pactivity) <= 1.0",
                "strong_increase": "AVG(delta_pactivity) > 1.0",
            }
            having.append(mean_conditions[effect])
        where = f"target_id IN ({_placeholders(numeric_ids)})"
        where_parameters: list[object] = [*numeric_ids]
        if candidate_replacements is not None:
            where += f" AND replacement IN ({_placeholders(candidate_replacements)})"
            where_parameters.extend(candidate_replacements)
        normalized_query = query.strip()
        if normalized_query:
            where += " AND replacement LIKE ?"
            where_parameters.append(f"%{normalized_query}%")
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT replacement,COUNT(*) AS pair_count,
                       COUNT(DISTINCT compound_pair_key) AS compound_pair_count,
                       COUNT(DISTINCT assay_id) AS assay_count,
                       COUNT(DISTINCT target_id) AS target_count,
                       COUNT(DISTINCT context_smiles) AS context_count,
                       AVG(delta_pactivity) AS mean_delta_pactivity,
                       MIN(delta_pactivity) AS min_delta_pactivity,
                       MAX(delta_pactivity) AS max_delta_pactivity,
                       SUM(delta_pactivity>=?) AS improving_count,
                       SUM(delta_pactivity<=?) AS reducing_count,
                       SUM(ABS(delta_pactivity)<=?) AS conserving_count,
                       {FIVE_CLASS_SQL_SELECT},
                       SUM(delta_pactivity = 0.0) AS zero_delta_count,
                       SUM(evidence_tier='A') AS tier_a_count,
                       {direction_expression} AS requested_direction_count
                FROM assay_pairs
                WHERE {where}
                GROUP BY replacement
                HAVING {' AND '.join(having)}
                ORDER BY target_count DESC,
                         requested_direction_count*1.0/COUNT(*) DESC,
                         assay_count DESC,pair_count DESC,replacement
                LIMIT ? OFFSET ?
                """,
                [
                    self.settings.improving_delta,
                    -self.settings.improving_delta,
                    self.settings.conserving_delta,
                    *where_parameters,
                    *having_parameters,
                    limit,
                    offset,
                ],
            ).fetchall()
        finally:
            connection.close()
        results = []
        for rank, row in enumerate(rows, offset + 1):
            item = self._finish_affinity_bins(self._finish_direction_counts(dict(row)))
            item["requested_direction_fraction"] = (
                item["requested_direction_count"] / item["pair_count"]
                if item["pair_count"] else 0.0
            )
            item["rank"] = rank
            item["ranking_basis_zh"] = (
                "按覆盖的家族/类型靶点数、所选方向占比、assay 数和 pair 数依次排序；"
                "这是确定性历史统计排序，不是模型评分。"
            )
            results.append(item)
        # Target-level means reveal whether a good pooled mean hides opposing
        # directions across related targets. Only the paged results are expanded.
        target_means: dict[str, list[float]] = defaultdict(list)
        if results:
            selected_replacements = [item["replacement"] for item in results]
            consistency_connection = self._workspace()
            try:
                rows = consistency_connection.execute(
                    f"""
                    SELECT replacement,target_id,AVG(delta_pactivity) AS target_mean
                    FROM assay_pairs
                    WHERE target_id IN ({_placeholders(numeric_ids)})
                      AND replacement IN ({_placeholders(selected_replacements)})
                    GROUP BY replacement,target_id
                    """,
                    [*numeric_ids, *selected_replacements],
                ).fetchall()
            finally:
                consistency_connection.close()
            for row in rows:
                target_means[row["replacement"]].append(float(row["target_mean"]))
        for item in results:
            values = target_means[item["replacement"]]
            target_class_counts = {
                name: sum(five_class_name(value) == name for value in values)
                for name in FIVE_CLASS_NAMES
            }
            dominant = max(target_class_counts.values(), default=0)
            concordance = dominant / len(values) if values else 0.0
            item["family_scope"] = scope
            item["family_consistency"] = {
                "target_mean_count": len(values),
                "five_class_target_counts": target_class_counts,
                **{f"{name}_target_count": count for name, count in target_class_counts.items()},
                "dominant_direction_fraction": concordance,
            }
            item["heterogeneity"] = {
                "level_zh": "低" if concordance >= 0.8 else "中" if concordance >= 0.6 else "高",
                "target_mean_min": min(values) if values else None,
                "target_mean_max": max(values) if values else None,
                "target_mean_range": max(values) - min(values) if values else None,
                "interpretation_zh": (
                    "不同相关靶点的平均方向较一致。"
                    if concordance >= 0.8
                    else "相关靶点之间存在方向差异，应下钻到单靶点证据。"
                ),
            }
        support = self.replacement_support([item["replacement"] for item in results])
        for item in results:
            global_support = support.get(item["replacement"], {})
            item["global_support"] = global_support
            item["external_rule_match"] = bool(
                global_support.get("external_rule_match", False)
            )
        return {
            "group": {key: value for key, value in group.items() if key != "members"},
            "group_member_count": len(members),
            "members_with_pair_data": len(numeric_ids),
            "effect_filter": effect,
            "candidate_pool_limit": candidate_pool_limit if scope == "type" else None,
            "candidate_pool_size": (
                len(candidate_replacements) if candidate_replacements is not None else None
            ),
            "candidate_pool_basis_zh": (
                "同类型推荐先取指定靶点内 assay 覆盖最高的历史替换作为候选池，再到同类型靶点中复核。"
                if scope == "type"
                else "仅统计指定靶点自身的全部历史替换。"
                if scope == "target"
                else "同家族范围规模可控，直接统计家族成员中的全部历史替换。"
            ),
            "query": normalized_query,
            "results": results,
            "status": "有历史统计" if results else "无符合门槛的历史统计",
            "evidence_basis_zh": (
                "仅聚合所选 ChEMBL 分类范围内、同一 assay 与同一 endpoint 构建的分子对。"
            ),
            "meaning_zh": (
                "用于检索指定靶点内有直接同 assay 证据的历史 MMP。"
                if scope == "target"
                else "用于优先查看在同类靶点中覆盖较广、方向较一致的历史替换。"
            ),
            "limitations_zh": (
                "靶点内汇总仍可能混合化学系列与 assay 条件；应下钻查看 endpoint 和 assay。"
                if scope == "target"
                else "跨靶点汇总不能替代指定靶点证据；未校正口袋差异、化学系列偏倚和实验条件差异。"
            ),
        }

    def target_replacement_stats(
        self,
        target_chembl_id: str,
        replacement: str,
        *,
        direction_sign: int = 1,
        assay_limit: int = 30,
    ) -> dict:
        """Detailed same-assay direction statistics for one target and replacement."""
        if direction_sign not in {-1, 1}:
            raise ValueError("direction_sign 只能为 -1 或 1")
        target_id = target_chembl_id.strip().upper()
        numeric_ids = list(self._numeric_target_ids([target_id]).values())
        if not numeric_ids:
            return {
                "status": "不可判定",
                "target_chembl_id": target_id,
                "replacement": replacement,
                "overall": None,
                "endpoint_breakdown": [],
                "assay_breakdown": [],
                "reason_zh": "该靶点没有可用的工作库映射。",
            }
        select = f"""
            COUNT(*) AS pair_count,
            COUNT(DISTINCT compound_pair_key) AS compound_pair_count,
            COUNT(DISTINCT assay_id) AS assay_count,
            COUNT(DISTINCT context_smiles) AS context_count,
            AVG(delta_pactivity) AS mean_delta_pactivity,
            MIN(delta_pactivity) AS min_delta_pactivity,
            MAX(delta_pactivity) AS max_delta_pactivity,
            SUM(delta_pactivity>=?) AS improving_count,
            SUM(delta_pactivity<=?) AS reducing_count,
            SUM(ABS(delta_pactivity)<=?) AS conserving_count,
            {FIVE_CLASS_SQL_SELECT},
            SUM(delta_pactivity = 0.0) AS zero_delta_count,
            SUM(evidence_tier='A') AS tier_a_count
        """
        base_parameters = [
            self.settings.improving_delta,
            -self.settings.improving_delta,
            self.settings.conserving_delta,
        ]
        where_parameters = [replacement, *numeric_ids]
        where = f"replacement=? AND target_id IN ({_placeholders(numeric_ids)})"
        connection = self._workspace()
        try:
            overall_row = connection.execute(
                f"SELECT {select} FROM assay_pairs WHERE {where}",
                [*base_parameters, *where_parameters],
            ).fetchone()
            endpoint_rows = connection.execute(
                f"""
                SELECT standard_type,{select}
                FROM assay_pairs WHERE {where}
                GROUP BY standard_type ORDER BY pair_count DESC,standard_type
                """,
                [*base_parameters, *where_parameters],
            ).fetchall()
            assay_rows = connection.execute(
                f"""
                SELECT assay_chembl_id,standard_type,{select}
                FROM assay_pairs WHERE {where}
                GROUP BY assay_id,assay_chembl_id,standard_type
                ORDER BY pair_count DESC,assay_chembl_id,standard_type LIMIT ?
                """,
                [*base_parameters, *where_parameters, assay_limit],
            ).fetchall()
        finally:
            connection.close()

        def orient(row: sqlite3.Row) -> dict:
            item = self._finish_affinity_bins(self._finish_direction_counts(dict(row)))
            if direction_sign == -1:
                old_min = item["min_delta_pactivity"]
                old_max = item["max_delta_pactivity"]
                item["mean_delta_pactivity"] = -item["mean_delta_pactivity"]
                item["min_delta_pactivity"] = -old_max
                item["max_delta_pactivity"] = -old_min
                item["improving_count"], item["reducing_count"] = (
                    item["reducing_count"], item["improving_count"]
                )
                item["improving_fraction"], item["reducing_fraction"] = (
                    item["reducing_fraction"], item["improving_fraction"]
                )
                item = reverse_five_class_statistics(item)
            return item

        if overall_row is None or not overall_row["pair_count"]:
            return {
                "status": "无直接同assay记录",
                "target_chembl_id": target_id,
                "replacement": replacement,
                "direction_sign": direction_sign,
                "overall": None,
                "endpoint_breakdown": [],
                "assay_breakdown": [],
                "reason_zh": "未检索到该靶点×替换方向的同 assay 分子对。",
            }
        overall = orient(overall_row)
        mean = overall["mean_delta_pactivity"]
        mean_class = five_class_name(mean)
        signal = FIVE_CLASS_LABELS_ZH[mean_class]
        overall["mean_five_class"] = mean_class
        overall["mean_five_class_label_zh"] = signal
        return {
            "status": "有直接同assay记录",
            "target_chembl_id": target_id,
            "replacement": replacement,
            "direction_sign": direction_sign,
            "overall": overall,
            "endpoint_breakdown": [orient(row) for row in endpoint_rows],
            "assay_breakdown": [orient(row) for row in assay_rows],
            "activity_signal_zh": signal,
            "evidence_basis_zh": (
                "每条记录来自同一靶点、同一 assay、同一 endpoint 的配对测量；"
                "ΔpActivity=替换后−替换前。"
            ),
            "meaning_zh": "用于判断该特定替换在指定靶点历史实验中的方向、一致性和证据覆盖。",
            "limitations_zh": (
                "这是历史观察统计，不是模型预测或因果结论；应同时检查 assay 分层、局部环境和代表 case。"
            ),
        }

    def assay_sources(self, assay_ids: list[str]) -> dict[str, dict]:
        if not assay_ids:
            return {}
        connection = self._raw()
        if connection is None:
            return {}
        try:
            rows = connection.execute(
                f"""
                SELECT a.chembl_id AS assay_chembl_id,d.chembl_id AS document_chembl_id,
                       d.title,d.journal,d.year,d.doi,d.pubmed_id,d.doc_type
                FROM assays a LEFT JOIN docs d ON d.doc_id=a.doc_id
                WHERE a.chembl_id IN ({_placeholders(assay_ids)})
                """,
                assay_ids,
            ).fetchall()
            return {row["assay_chembl_id"]: dict(row) for row in rows}
        finally:
            connection.close()

    def molecule_smiles(self, molecule_chembl_id: str) -> str | None:
        connection = self._workspace()
        try:
            row = connection.execute(
                "SELECT canonical_smiles FROM assay_compound WHERE molecule_id=? LIMIT 1",
                (molecule_chembl_id.strip().upper(),),
            ).fetchone()
            return row[0] if row else None
        finally:
            connection.close()

    def context_alternatives(self, context: str, limit: int) -> list[str]:
        connection = self._workspace()
        try:
            rows = connection.execute(
                """
                SELECT variable_smiles,COUNT(*) AS molecule_count
                FROM fragmentations
                WHERE context_smiles=? AND reconstruction_ok=1
                GROUP BY variable_smiles
                ORDER BY molecule_count DESC,variable_smiles
                LIMIT ?
                """,
                (context, limit),
            ).fetchall()
            return [row["variable_smiles"] for row in rows]
        finally:
            connection.close()

    def fragment_alternatives(self, variable_fragment: str, limit: int) -> list[dict]:
        """Return global historical replacements containing the exact input fragment."""
        connection = self._index()
        if connection is None:
            return []
        try:
            rows = connection.execute(
                """
                SELECT replacement,source_fragment,destination_fragment,pair_count,
                       assay_count,target_count,context_count,external_rule_match
                FROM replacement_support
                WHERE source_fragment=? OR destination_fragment=?
                ORDER BY target_count DESC,pair_count DESC,replacement
                LIMIT ?
                """,
                (variable_fragment, variable_fragment, limit),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["alternative_fragment"] = (
                    item["destination_fragment"]
                    if item["source_fragment"] == variable_fragment
                    else item["source_fragment"]
                )
                result.append(item)
            return result
        finally:
            connection.close()

    def replacement_support(self, replacements: list[str]) -> dict[str, dict]:
        if not replacements:
            return {}
        connection = self._index()
        table = "replacement_support"
        if connection is None:
            connection = self._workspace()
            table = "assay_replacement_support"
        try:
            placeholders = _placeholders(replacements)
            if table == "replacement_support":
                sql = f"SELECT * FROM {table} WHERE replacement IN ({placeholders})"
            else:
                sql = f"""
                    SELECT s.*,
                           CAST(e.replacement IS NOT NULL AS INTEGER) AS external_rule_match,
                           COALESCE(e.source_name,'') AS external_rule_source,
                           0 AS tier_a_count
                    FROM {table} s
                    LEFT JOIN external_bioisostere_rule_variants e USING(replacement)
                    WHERE s.replacement IN ({placeholders})
                """
            return {
                row["replacement"]: dict(row)
                for row in connection.execute(sql, replacements)
            }
        finally:
            connection.close()

    def replacement_search(
        self,
        query: str = "",
        *,
        min_targets: int = 1,
        min_pairs: int = 1,
        external_only: bool = False,
        limit: int = 30,
        offset: int = 0,
    ) -> list[dict]:
        connection = self._index()
        if connection is None:
            connection = self._workspace()
            table = "assay_replacement_support"
            external_column = "0 AS external_rule_match"
        else:
            table = "replacement_support"
            external_column = "external_rule_match"
        try:
            clauses = ["target_count>=?", "pair_count>=?"]
            parameters: list[object] = [min_targets, min_pairs]
            if query.strip():
                clauses.append("replacement LIKE ?")
                parameters.append(f"%{query.strip()}%")
            if external_only:
                if table != "replacement_support":
                    return []
                clauses.append("external_rule_match=1")
            parameters.extend([limit, offset])
            rows = connection.execute(
                f"""
                SELECT replacement,pair_count,assay_count,target_count,context_count,
                       activity_conserving_fraction,mean_abs_delta_pactivity,
                       {external_column}
                FROM {table}
                WHERE {' AND '.join(clauses)}
                ORDER BY target_count DESC,pair_count DESC,replacement
                LIMIT ? OFFSET ?
                """,
                parameters,
            ).fetchall()
            results = [dict(row) for row in rows]
        finally:
            connection.close()
        five_class = self.effect_stats([item["replacement"] for item in results])
        for item in results:
            stats = five_class.get(item["replacement"])
            if stats:
                for key in (
                    "five_class_counts", "five_class_fractions", "five_class_labels_zh",
                    "five_class_boundaries", "dominant_five_class", "affinity_change_bins",
                ):
                    item[key] = stats[key]
        return results

    def effect_stats(
        self,
        replacements: list[str],
        target_chembl_id: str | None = None,
        *,
        target_chembl_ids: list[str] | None = None,
    ) -> dict[str, dict]:
        if not replacements:
            return {}
        if target_chembl_id and target_chembl_ids:
            raise ValueError("target_chembl_id 与 target_chembl_ids 不能同时提供")
        parameters: list[object] = [
            self.settings.improving_delta,
            -self.settings.improving_delta,
            self.settings.conserving_delta,
        ]
        where = f"replacement IN ({_placeholders(replacements)})"
        parameters.extend(replacements)
        if target_chembl_id:
            where += " AND target_chembl_id=?"
            parameters.append(target_chembl_id)
        elif target_chembl_ids:
            normalized_ids = sorted({value.strip().upper() for value in target_chembl_ids})
            where += f" AND target_chembl_id IN ({_placeholders(normalized_ids)})"
            parameters.extend(normalized_ids)
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT replacement,
                       COUNT(*) AS pair_count,
                       COUNT(DISTINCT compound_pair_key) AS compound_pair_count,
                       COUNT(DISTINCT assay_id) AS assay_count,
                       COUNT(DISTINCT target_id) AS target_count,
                       COUNT(DISTINCT context_smiles) AS context_count,
                       AVG(delta_pactivity) AS mean_delta_pactivity,
                       MIN(delta_pactivity) AS min_delta_pactivity,
                       MAX(delta_pactivity) AS max_delta_pactivity,
                       SUM(delta_pactivity>=?) AS improving_count,
                       SUM(delta_pactivity<=?) AS reducing_count,
                       SUM(ABS(delta_pactivity)<=?) AS conserving_count,
                       {FIVE_CLASS_SQL_SELECT},
                       SUM(delta_pactivity = 0.0) AS zero_delta_count,
                       SUM(evidence_tier='A') AS tier_a_count
                FROM assay_pairs
                WHERE {where}
                GROUP BY replacement
                """,
                parameters,
            ).fetchall()
            result: dict[str, dict] = {}
            for row in rows:
                item = dict(row)
                classified = (
                    item["improving_count"]
                    + item["reducing_count"]
                    + item["conserving_count"]
                )
                item["indeterminate_count"] = item["pair_count"] - classified
                for key in (
                    "improving_count",
                    "reducing_count",
                    "conserving_count",
                    "indeterminate_count",
                ):
                    item[key.replace("_count", "_fraction")] = (
                        item[key] / item["pair_count"] if item["pair_count"] else 0.0
                    )
                result[item["replacement"]] = attach_five_class_statistics(item)
            return result
        finally:
            connection.close()

    def family_effect_stats(
        self, replacements: list[str], target_chembl_id: str
    ) -> dict:
        """Return batch replacement statistics for the target's explicit family."""
        group = self._target_group_members(
            target_chembl_id,
            scope="family",
            same_organism=True,
        )
        members = group.get("members", [])
        member_ids = [item["target_chembl_id"] for item in members]
        stats = (
            self.effect_stats(replacements, target_chembl_ids=member_ids)
            if group.get("status") == "有分类定义" and member_ids
            else {}
        )
        return {
            "group": {key: value for key, value in group.items() if key != "members"},
            "member_count": len(member_ids),
            "member_ids": member_ids,
            "stats": stats,
        }

    def target_landscape(self, replacement: str, limit: int = 30) -> list[dict]:
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT target_chembl_id,target_name,target_type,target_organism,
                       COUNT(*) AS pair_count,COUNT(DISTINCT assay_id) AS assay_count,
                       COUNT(DISTINCT context_smiles) AS context_count,
                       AVG(delta_pactivity) AS mean_delta_pactivity,
                       SUM(delta_pactivity>=?) AS improving_count,
                       SUM(delta_pactivity<=?) AS reducing_count,
                       SUM(ABS(delta_pactivity)<=?) AS conserving_count,
                       {FIVE_CLASS_SQL_SELECT},
                       SUM(evidence_tier='A') AS tier_a_count
                FROM assay_pairs
                WHERE replacement=?
                GROUP BY target_chembl_id,target_name,target_type,target_organism
                ORDER BY pair_count DESC,target_chembl_id
                LIMIT ?
                """,
                (
                    self.settings.improving_delta,
                    -self.settings.improving_delta,
                    self.settings.conserving_delta,
                    replacement,
                    limit,
                ),
            ).fetchall()
            return [attach_five_class_statistics(dict(row)) for row in rows]
        finally:
            connection.close()

    def activity_distribution(self, replacement: str) -> dict:
        """Return a database-side histogram without materializing pair rows."""
        return self._activity_distribution_for_contexts(replacement, None)

    def _activity_distribution_for_contexts(
        self, replacement: str, contexts: list[str] | None
    ) -> dict:
        """Aggregate the shared M13 five-class distribution inside exact contexts.

        Contexts are queried in bounded chunks so a broad radius-1 environment
        cannot exceed SQLite's host-parameter limit.  Only aggregate rows cross
        the Python boundary; individual assay pairs remain in SQLite.
        """
        select = f"""
            SELECT COUNT(*) AS pair_count,SUM(delta_pactivity) AS total,
                   MIN(delta_pactivity) AS minimum,MAX(delta_pactivity) AS maximum,
                   {FIVE_CLASS_SQL_SELECT},
                   SUM(delta_pactivity = 0.0) AS zero_delta_count
            FROM assay_pairs WHERE replacement=?
        """
        batches: list[list[str] | None]
        if contexts is None:
            batches = [None]
        else:
            unique_contexts = sorted(set(contexts))
            batches = [unique_contexts[index : index + 800] for index in range(0, len(unique_contexts), 800)]
        pair_count = 0
        total = 0.0
        minimum = None
        maximum = None
        counts = {name: 0 for name in FIVE_CLASS_NAMES}
        zero_delta_count = 0
        connection = self._workspace()
        try:
            for batch in batches:
                if batch is None:
                    row = connection.execute(select, (replacement,)).fetchone()
                else:
                    row = connection.execute(
                        select + f" AND context_smiles IN ({_placeholders(batch)})",
                        [replacement, *batch],
                    ).fetchone()
                if row is None or not row["pair_count"]:
                    continue
                pair_count += int(row["pair_count"])
                total += float(row["total"] or 0.0)
                minimum = row["minimum"] if minimum is None else min(minimum, row["minimum"])
                maximum = row["maximum"] if maximum is None else max(maximum, row["maximum"])
                for name in FIVE_CLASS_NAMES:
                    counts[name] += int(row[f"{name}_count"] or 0)
                zero_delta_count += int(row["zero_delta_count"] or 0)
        finally:
            connection.close()
        return {
            "pair_count": pair_count,
            "zero_delta_count": zero_delta_count,
            "mean_delta_pactivity": total / pair_count if pair_count else None,
            "min_delta_pactivity": minimum,
            "max_delta_pactivity": maximum,
            "five_class_boundaries": [-1.0, -0.3, 0.3, 1.0],
            "five_class_counts": counts,
            "bins": [
                {
                    "class_name": name,
                    "label": FIVE_CLASS_LABELS_ZH[name],
                    "lower": lower,
                    "upper": upper,
                    "count": counts[name],
                }
                for name, lower, upper in FIVE_CLASS_BINS
            ],
        }

    def local_environment_distribution(self, replacement: str, context_smiles: str) -> dict:
        """Return the most specific supported rule-environment distribution.

        Matching follows mmpdb's rule-environment idea: exact constant context,
        then canonical attachment-point neighborhoods at radius 2 and radius 1.
        The secondary index contains only exact context groups that passed its
        minimum-pair gate, so sparse environments are never silently presented
        as robust local evidence.
        """
        from .chemistry import LOCAL_ENVIRONMENT_METHOD_VERSION, local_environment

        query = local_environment(context_smiles, max_radius=2)
        connection = self._environment_index()
        unavailable = {
            "status": "unavailable",
            "match_level": "global",
            "method_version": LOCAL_ENVIRONMENT_METHOD_VERSION,
            "query_context_smiles": context_smiles,
            "query_pseudosmiles_r2": query["radii"]["2"]["pseudosmiles"],
            "context_count": 0,
            "matched_context_examples": [],
            "distribution": None,
            "reason_zh": "局部环境索引不可用；请仅查看全局分布，不能把缺失解释为环境无影响。",
        }
        if connection is None:
            return unavailable
        try:
            metadata = {
                row["key"]: row["value"]
                for row in connection.execute("SELECT key,value FROM metadata")
            }
            if metadata.get("build_status") != "complete":
                unavailable["reason_zh"] = "局部环境索引尚未完成构建；当前不返回局部分布。"
                return unavailable
            if metadata.get("method_version") != LOCAL_ENVIRONMENT_METHOD_VERSION:
                unavailable["reason_zh"] = "局部环境索引版本与查询算法不一致；当前不返回局部分布。"
                return unavailable

            exact = connection.execute(
                "SELECT context_smiles FROM context_stats WHERE replacement=? AND context_smiles=?",
                (replacement, context_smiles),
            ).fetchone()
            radius: int | None = None
            if exact is not None:
                contexts = [context_smiles]
                match_level = "exact"
            else:
                contexts = []
                match_level = "global"
                for candidate_radius in (2, 1):
                    contexts = [
                        row[0]
                        for row in connection.execute(
                            f"""
                            SELECT context_smiles FROM context_stats
                            WHERE replacement=? AND signature_r{candidate_radius}=?
                            ORDER BY pair_count DESC,context_smiles
                            """,
                            (
                                replacement,
                                query["radii"][str(candidate_radius)]["signature"],
                            ),
                        )
                    ]
                    if contexts:
                        radius = candidate_radius
                        match_level = f"radius_{candidate_radius}"
                        break
        finally:
            connection.close()

        if not contexts:
            return {
                **unavailable,
                "status": "insufficient",
                "reason_zh": "该替换在完整 context、半径 2 和半径 1 环境下均未达到局部统计门槛。",
            }
        distribution = self._activity_distribution_for_contexts(replacement, contexts)
        if not distribution["pair_count"]:
            return {
                **unavailable,
                "status": "stale",
                "reason_zh": "局部索引与工作数据库不一致；为避免错误统计，已停用局部分布。",
            }
        return {
            "status": "available",
            "match_level": match_level,
            "radius": radius,
            "method_version": LOCAL_ENVIRONMENT_METHOD_VERSION,
            "query_context_smiles": context_smiles,
            "query_pseudosmiles_r2": query["radii"]["2"]["pseudosmiles"],
            "context_count": len(contexts),
            "matched_context_examples": contexts[:3],
            "minimum_pairs_per_exact_context": int(
                metadata.get("minimum_pairs_per_exact_context", 0)
            ),
            "distribution": distribution,
            "reason_zh": (
                "仅统计完整保留 context 相同的历史 pair。"
                if match_level == "exact"
                else f"仅统计连接点半径 {radius} 的规范局部环境签名相同、且精确 context 达门槛的历史 pair。"
            ),
        }

    def safety_stats(self, replacements: list[str]) -> dict[str, list[dict]]:
        if not replacements:
            return {}
        target_to_group: dict[str, dict] = {}
        for group in self.safety_config["groups"]:
            for target_id in group["target_ids"]:
                target_to_group[target_id] = group
        target_ids = sorted(target_to_group)
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT replacement,target_chembl_id,target_name,
                       COUNT(*) AS pair_count,COUNT(DISTINCT assay_id) AS assay_count,
                       AVG(delta_pactivity) AS mean_delta_pactivity,
                       SUM(delta_pactivity>=?) AS improving_count,
                       SUM(delta_pactivity<=?) AS reducing_count,
                       SUM(ABS(delta_pactivity)<=?) AS conserving_count,
                       {FIVE_CLASS_SQL_SELECT}
                FROM assay_pairs
                WHERE replacement IN ({_placeholders(replacements)})
                  AND target_chembl_id IN ({_placeholders(target_ids)})
                GROUP BY replacement,target_chembl_id,target_name
                ORDER BY replacement,pair_count DESC,target_chembl_id
                """,
                [
                    self.settings.improving_delta,
                    -self.settings.improving_delta,
                    self.settings.conserving_delta,
                    *replacements,
                    *target_ids,
                ],
            ).fetchall()
            result: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                item = attach_five_class_statistics(dict(row))
                group = target_to_group[item["target_chembl_id"]]
                item.update(
                    {
                        "safety_group": group["id"],
                        "safety_label_zh": group["label_zh"],
                        "interpretation_zh": group["interpretation_zh"],
                    }
                )
                mean = item["mean_delta_pactivity"]
                signal_class = five_class_name(mean)
                item["mean_five_class"] = signal_class
                item["mean_five_class_label_zh"] = FIVE_CLASS_LABELS_ZH[signal_class]
                if signal_class in {"moderate_increase", "strong_increase"}:
                    item["alert_level"] = "关注"
                    item["activity_signal_zh"] = FIVE_CLASS_LABELS_ZH[signal_class]
                    item["warning_zh"] = "替换后该安全/代谢相关靶点活性平均增强，建议优先复核。"
                elif signal_class in {"moderate_decrease", "strong_decrease"}:
                    item["alert_level"] = "降低信号"
                    item["activity_signal_zh"] = FIVE_CLASS_LABELS_ZH[signal_class]
                    item["warning_zh"] = "历史记录中活性平均降低，但不能据此宣称风险改善。"
                else:
                    item["alert_level"] = "不确定"
                    item["activity_signal_zh"] = FIVE_CLASS_LABELS_ZH[signal_class]
                    item["warning_zh"] = "历史均值位于基本保持区间，仍需查看五分类分布和独立实验。"
                result[item["replacement"]].append(item)
            return dict(result)
        finally:
            connection.close()

    def representative_cases(self, replacement: str, limit: int = 3) -> list[dict]:
        connection = self._workspace()
        try:
            rows = connection.execute(
                """
                SELECT compound_pair_key,pair_id,assay_chembl_id,target_chembl_id,
                       target_name,target_type,target_organism,standard_type,
                       context_smiles,source_molecule_id,destination_molecule_id,
                       source_smiles,destination_smiles,source_fragment,
                       destination_fragment,source_pactivity,destination_pactivity,
                       delta_pactivity,fold_change,activity_class,evidence_tier,
                       source_n_measurements,destination_n_measurements
                FROM assay_pairs
                WHERE replacement=?
                ORDER BY CASE evidence_tier WHEN 'A' THEN 0 ELSE 1 END,
                         ABS(delta_pactivity),compound_pair_key
                LIMIT ?
                """,
                (replacement, limit),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def direct_selectivity(
        self, replacement: str, primary_target: str, off_targets: list[str]
    ) -> dict:
        if not off_targets:
            return {"status": "不可判定", "reason_zh": "未提供脱靶", "off_targets": []}
        targets = [primary_target, *off_targets]
        connection = self._workspace()
        try:
            rows = connection.execute(
                f"""
                SELECT target_chembl_id,target_name,standard_type,
                       source_molecule_id,destination_molecule_id,delta_pactivity
                FROM target_pairs
                WHERE replacement=? AND target_chembl_id IN ({_placeholders(targets)})
                """,
                [replacement, *targets],
            ).fetchall()
        finally:
            connection.close()
        by_key: dict[tuple[str, str, str], dict[str, sqlite3.Row]] = defaultdict(dict)
        for row in rows:
            key = (
                row["source_molecule_id"],
                row["destination_molecule_id"],
                row["standard_type"],
            )
            by_key[key][row["target_chembl_id"]] = row
        results = []
        for off_target in off_targets:
            values = []
            for grouped in by_key.values():
                if primary_target in grouped and off_target in grouped:
                    values.append(
                        grouped[primary_target]["delta_pactivity"]
                        - grouped[off_target]["delta_pactivity"]
                    )
            class_counts = {
                name: sum(five_class_name(value) == name for value in values)
                for name in FIVE_CLASS_NAMES
            }
            results.append(
                {
                    "off_target_chembl_id": off_target,
                    "direct_pair_count": len(values),
                    "mean_delta_selectivity": sum(values) / len(values) if values else None,
                    "five_class_counts": class_counts,
                    "five_class_fractions": {
                        name: count / len(values) if values else 0.0
                        for name, count in class_counts.items()
                    },
                    "five_class_labels_zh": FIVE_CLASS_LABELS_ZH,
                    "status": "直接历史证据" if values else "不可判定",
                }
            )
        return {
            "status": "直接历史证据" if any(x["direct_pair_count"] for x in results) else "不可判定",
            "formula": "Δ选择性 = Δ主靶点活性 − Δ脱靶活性",
            "off_targets": results,
        }

    def metadata(self) -> dict:
        connection = self._workspace()
        try:
            source_metadata = {
                row["key"]: row["value"]
                for row in connection.execute("SELECT key,value FROM metadata")
            }
            counts = {
                table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("assay_pairs", "target_pairs", "fragmentations")
            }
        finally:
            connection.close()
        return {
            "data_version": self.settings.data_version,
            "schema_version": self.settings.schema_version,
            "index_ready": self.index_ready,
            "local_environment_index_ready": self.local_environment_ready,
            "local_environment_subset": self.local_environment_metadata(),
            "source_metadata": source_metadata,
            "counts": counts,
            "activity_thresholds": {
                "classification_version": "m13-five-class-v1",
                "boundaries": [-1.0, -0.3, 0.3, 1.0],
                "class_names": list(FIVE_CLASS_NAMES),
                "labels_zh": FIVE_CLASS_LABELS_ZH,
            },
            "claim_boundary_zh": (
                "全部结果均为历史同 assay 观察与经验统计，不是机器学习预测、"
                "因果证明、临床副作用或真实 ADME 结论。"
            ),
            "safety_scope_zh": self.safety_config["scope_note_zh"],
        }
