"""M7 高质量数据集的隔离、规范定向和证据单元聚合。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .data import sha256_file
from .m7_lifecycle import M7LifecycleError, atomic_write_json, utc_now, validate_test_incident


M7_DATA_SCHEMA_VERSION = "1.0.0"
M7_ENDPOINTS = ("KI", "KD")
M7_CLASS_THRESHOLD = 1.0


def _sql_path(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("'", "''")


def _lineage_digest(rows: Iterable[tuple[Any, ...]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def export_activity_provenance(
    sqlite_path: str | Path,
    output_path: str | Path,
    *,
    batch_size: int = 50_000,
) -> dict[str, Any]:
    """将 Ki/Kd 原始测量按 assay-target-endpoint-molecule 聚合并保存行级哈希。"""
    source = Path(sqlite_path).resolve()
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    cursor = connection.execute(
        """
        SELECT assay_id,target_id,UPPER(standard_type),molecule_id,
               activity_id,pactivity,pactivity_source,doc_id,confidence_score
        FROM curated_activity
        WHERE UPPER(standard_type) IN ('KI','KD')
        ORDER BY assay_id,target_id,UPPER(standard_type),molecule_id,activity_id
        """
    )
    schema = pa.schema([
        ("assay_id", pa.int64()), ("target_id", pa.int64()), ("standard_type", pa.string()),
        ("molecule_id", pa.string()), ("measurement_count", pa.int64()),
        ("confidence_min", pa.int64()), ("confidence_max", pa.int64()),
        ("activity_lineage_sha256", pa.string()),
    ])
    writer = pq.ParquetWriter(output, schema, compression="zstd")
    records: list[dict[str, Any]] = []
    current_key: tuple[Any, ...] | None = None
    current_rows: list[tuple[Any, ...]] = []
    confidences: list[int | None] = []
    groups = measurements = 0

    def flush_group() -> None:
        nonlocal groups, measurements
        if current_key is None:
            return
        valid_conf = [int(value) for value in confidences if value is not None]
        records.append({
            "assay_id": int(current_key[0]), "target_id": int(current_key[1]),
            "standard_type": str(current_key[2]), "molecule_id": str(current_key[3]),
            "measurement_count": len(current_rows),
            "confidence_min": min(valid_conf) if valid_conf else None,
            "confidence_max": max(valid_conf) if valid_conf else None,
            "activity_lineage_sha256": _lineage_digest(current_rows),
        })
        groups += 1
        measurements += len(current_rows)

    def flush_batch() -> None:
        if records:
            writer.write_table(pa.Table.from_pylist(records, schema=schema))
            records.clear()

    try:
        for row in cursor:
            key = row[:4]
            if current_key is not None and key != current_key:
                flush_group()
                if len(records) >= batch_size:
                    flush_batch()
                current_rows = []
                confidences = []
            current_key = key
            current_rows.append((int(row[4]), float(row[5]), str(row[6]), row[7]))
            confidences.append(row[8])
        flush_group()
        flush_batch()
    finally:
        writer.close()
        connection.close()
    return {
        "path": str(output), "sha256": sha256_file(output),
        "groups": groups, "measurements": measurements,
    }


def build_m7_quality_dataset(
    *,
    mother_parquet: str | Path,
    sequence_clusters: str | Path,
    inner_assignments: str | Path,
    provenance_parquet: str | Path,
    incident_json: str | Path,
    output_directory: str | Path,
    threads: int = 16,
    memory_limit: str = "64GB",
) -> dict[str, Any]:
    """只输出旧 train 的 Ki/Kd，并按规范方向聚合为互斥证据层。"""
    incident = validate_test_incident(incident_json)
    inputs = [mother_parquet, sequence_clusters, inner_assignments, provenance_parquet, incident_json]
    for value in inputs:
        if not Path(value).is_file():
            raise FileNotFoundError(value)
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sanitized = output / "old_train_only_assay_pairs.parquet"
    evidence = output / "evidence_units.parquet"
    con = duckdb.connect()
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute("SET preserve_insertion_order=false")
    mother = _sql_path(mother_parquet)
    clusters = _sql_path(sequence_clusters)
    assignments = _sql_path(inner_assignments)
    provenance = _sql_path(provenance_parquet)
    sanitized_sql = _sql_path(sanitized)
    evidence_sql = _sql_path(evidence)
    try:
        # 这是唯一允许扫描未物理分区母表的受信任隔离步骤。inner_assignments 只含旧 train 簇。
        con.execute(f"""
        COPY (
          SELECT p.*, sc.sequence_cluster, a.inner_partition,
                 ps.measurement_count AS source_lineage_measurement_count,
                 pd.measurement_count AS destination_lineage_measurement_count,
                 ps.confidence_min AS source_confidence_min,
                 ps.confidence_max AS source_confidence_max,
                 pd.confidence_min AS destination_confidence_min,
                 pd.confidence_max AS destination_confidence_max,
                 ps.activity_lineage_sha256 AS source_activity_lineage_sha256,
                 pd.activity_lineage_sha256 AS destination_activity_lineage_sha256
          FROM read_parquet('{mother}') p
          JOIN read_parquet('{clusters}') sc USING(sequence_sha256)
          JOIN read_parquet('{assignments}') a USING(sequence_cluster)
          LEFT JOIN read_parquet('{provenance}') ps
            ON p.assay_id=ps.assay_id AND p.target_id=ps.target_id
           AND UPPER(p.standard_type)=ps.standard_type
           AND p.source_molecule_id=ps.molecule_id
          LEFT JOIN read_parquet('{provenance}') pd
            ON p.assay_id=pd.assay_id AND p.target_id=pd.target_id
           AND UPPER(p.standard_type)=pd.standard_type
           AND p.destination_molecule_id=pd.molecule_id
          WHERE UPPER(p.standard_type) IN ('KI','KD')
        ) TO '{sanitized_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """)
        # 用分子 ID 的字典序冻结 A→B 方向；所有 assay 的 Δ 均先对齐，再求中位数。
        con.execute(f"""
        COPY (
          WITH canonical AS (
            SELECT *, source_molecule_id <= destination_molecule_id AS forward,
              CASE WHEN forward THEN source_molecule_id ELSE destination_molecule_id END AS molecule_a_id,
              CASE WHEN forward THEN destination_molecule_id ELSE source_molecule_id END AS molecule_b_id,
              CASE WHEN forward THEN source_smiles ELSE destination_smiles END AS molecule_a_smiles,
              CASE WHEN forward THEN destination_smiles ELSE source_smiles END AS molecule_b_smiles,
              CASE WHEN forward THEN source_fragment ELSE destination_fragment END AS fragment_a,
              CASE WHEN forward THEN destination_fragment ELSE source_fragment END AS fragment_b,
              CASE WHEN forward THEN source_scaffold ELSE destination_scaffold END AS scaffold_a,
              CASE WHEN forward THEN destination_scaffold ELSE source_scaffold END AS scaffold_b,
              CASE WHEN forward THEN delta_pactivity ELSE -delta_pactivity END AS aligned_delta_pactivity,
              CASE WHEN forward THEN source_pactivity ELSE destination_pactivity END AS activity_a,
              CASE WHEN forward THEN destination_pactivity ELSE source_pactivity END AS activity_b,
              CASE WHEN forward THEN source_n_measurements ELSE destination_n_measurements END AS n_a,
              CASE WHEN forward THEN destination_n_measurements ELSE source_n_measurements END AS n_b,
              CASE WHEN forward THEN source_pactivity_mad ELSE destination_pactivity_mad END AS mad_a,
              CASE WHEN forward THEN destination_pactivity_mad ELSE source_pactivity_mad END AS mad_b,
              CASE WHEN forward THEN source_confidence_min ELSE destination_confidence_min END AS conf_a_min,
              CASE WHEN forward THEN source_confidence_max ELSE destination_confidence_max END AS conf_a_max,
              CASE WHEN forward THEN destination_confidence_min ELSE source_confidence_min END AS conf_b_min,
              CASE WHEN forward THEN destination_confidence_max ELSE source_confidence_max END AS conf_b_max,
              CASE WHEN forward THEN source_activity_lineage_sha256 ELSE destination_activity_lineage_sha256 END AS lineage_a,
              CASE WHEN forward THEN destination_activity_lineage_sha256 ELSE source_activity_lineage_sha256 END AS lineage_b,
              (cut_count<=2 AND variable_heavy_total<=16) AS row_local,
              (cut_count<=2 AND variable_heavy_total<=16
               AND source_n_measurements>=2 AND destination_n_measurements>=2
               AND source_pactivity_mad<=0.5 AND destination_pactivity_mad<=0.5
               AND source_confidence_min=9 AND source_confidence_max=9
               AND destination_confidence_min=9 AND destination_confidence_max=9) AS row_tier1
            FROM read_parquet('{sanitized_sql}')
          ), aggregated AS (
            SELECT directionless_pair_key AS evidence_id,
              first(target_id ORDER BY assay_id) AS target_id,
              first(target_chembl_id ORDER BY assay_id) AS target_chembl_id,
              first(target_name ORDER BY assay_id) AS target_name,
              first(target_type ORDER BY assay_id) AS target_type,
              first(target_organism ORDER BY assay_id) AS target_organism,
              first(UPPER(standard_type) ORDER BY assay_id) AS standard_type,
              first(sequence_cluster ORDER BY assay_id) AS sequence_cluster,
              first(inner_partition ORDER BY assay_id) AS inner_partition,
              first(sequence_sha256 ORDER BY assay_id) AS sequence_sha256,
              first(protein_accession ORDER BY assay_id) AS protein_accession,
              first(protein_sequence ORDER BY assay_id) AS protein_sequence,
              first(sequence_length ORDER BY assay_id) AS sequence_length,
              first(context_smiles ORDER BY assay_id) AS context_smiles,
              first(cut_count ORDER BY assay_id) AS cut_count,
              first(variable_heavy_total ORDER BY assay_id) AS variable_heavy_total,
              first(molecule_a_id ORDER BY assay_id) AS molecule_a_id,
              first(molecule_b_id ORDER BY assay_id) AS molecule_b_id,
              first(molecule_a_smiles ORDER BY assay_id) AS molecule_a_smiles,
              first(molecule_b_smiles ORDER BY assay_id) AS molecule_b_smiles,
              first(fragment_a ORDER BY assay_id) AS fragment_a,
              first(fragment_b ORDER BY assay_id) AS fragment_b,
              first(scaffold_a ORDER BY assay_id) AS scaffold_a,
              first(scaffold_b ORDER BY assay_id) AS scaffold_b,
              first(undirected_scaffold_pair ORDER BY assay_id) AS undirected_scaffold_pair,
              first(undirected_replacement ORDER BY assay_id) AS undirected_replacement,
              median(aligned_delta_pactivity) AS delta_pactivity,
              avg(aligned_delta_pactivity) AS delta_mean,
              quantile_cont(aligned_delta_pactivity,0.25) AS delta_q25,
              quantile_cont(aligned_delta_pactivity,0.75) AS delta_q75,
              stddev_samp(aligned_delta_pactivity) AS delta_std,
              count(*) AS assay_row_count,
              count(DISTINCT assay_id) AS assay_count,
              list_sort(list(DISTINCT assay_id)) AS assay_ids,
              list_sort(list(DISTINCT assay_chembl_id)) AS assay_chembl_ids,
              list_sort(list(lineage_a ORDER BY assay_id)) AS lineage_a_sha256,
              list_sort(list(lineage_b ORDER BY assay_id)) AS lineage_b_sha256,
              min(n_a) AS min_n_a, min(n_b) AS min_n_b,
              max(mad_a) AS max_mad_a, max(mad_b) AS max_mad_b,
              min(conf_a_min) AS min_conf_a, min(conf_b_min) AS min_conf_b,
              bool_and(row_tier1) AS all_rows_tier1,
              bool_and(row_local) AS all_rows_local,
              count(DISTINCT sign(aligned_delta_pactivity))>1 AS raw_sign_conflict,
              min(aligned_delta_pactivity)<-1.0 AND max(aligned_delta_pactivity)>1.0 AS strong_direction_conflict,
              count(DISTINCT CASE WHEN aligned_delta_pactivity>1.0 THEN 2
                                  WHEN aligned_delta_pactivity<-1.0 THEN 0 ELSE 1 END)>1 AS class_conflict
              ,count(DISTINCT CASE WHEN aligned_delta_pactivity<-1.0 THEN 0
                                   WHEN aligned_delta_pactivity<0.0 THEN 1
                                   WHEN aligned_delta_pactivity<=1.0 THEN 2 ELSE 3 END)>1 AS four_class_conflict
            FROM canonical GROUP BY directionless_pair_key
          )
          SELECT *,
            CASE WHEN all_rows_tier1 THEN 'Tier1_internal'
                 WHEN all_rows_local THEN 'Tier2_local_not_Tier1'
                 ELSE 'Tier3_broad_not_Tier2' END AS quality_tier,
            CASE WHEN delta_pactivity>1.0 THEN 'potency-improving'
                 WHEN delta_pactivity<-1.0 THEN 'potency-reducing'
                 ELSE 'activity-conserving' END AS activity_class,
            CASE WHEN delta_pactivity<-1.0 THEN 'delta_lt_minus_1'
                 WHEN delta_pactivity<0.0 THEN 'delta_minus_1_to_0'
                 WHEN delta_pactivity<=1.0 THEN 'delta_0_to_1'
                 ELSE 'delta_gt_1' END AS activity_four_class
          FROM aggregated
        ) TO '{evidence_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)
        """)
        sanity = con.execute(f"""
          SELECT count(*) n,
            count(*) FILTER (WHERE evidence_id IS NULL OR delta_pactivity IS NULL) null_count,
            count(DISTINCT inner_partition) partitions,
            count(*)-count(DISTINCT evidence_id) duplicate_ids,
            count(*) FILTER (WHERE molecule_a_id>molecule_b_id) reversed_ids
          FROM read_parquet('{evidence_sql}')
        """).fetchone()
        if sanity[0] == 0 or sanity[1] or sanity[2] != 3 or sanity[3] or sanity[4]:
            raise M7LifecycleError(f"M7 evidence sanity check 失败：{sanity}")
        counts = con.execute(f"""
          SELECT inner_partition,quality_tier,standard_type,activity_class,
                 count(*) evidence_units,count(DISTINCT target_chembl_id) targets,
                 count(DISTINCT molecule_a_id)+count(DISTINCT molecule_b_id) endpoint_molecule_upper_bound,
                 count(DISTINCT context_smiles) contexts,count(DISTINCT undirected_replacement) replacements,
                 sum(assay_count) supporting_assays,
                 sum(class_conflict::INTEGER) class_conflicts,
                 sum(four_class_conflict::INTEGER) four_class_conflicts,
                 sum(strong_direction_conflict::INTEGER) strong_direction_conflicts
          FROM read_parquet('{evidence_sql}')
          GROUP BY ALL ORDER BY inner_partition,quality_tier,standard_type,activity_class
        """).fetchdf().to_dict(orient="records")
        overview = con.execute(f"""
          SELECT count(*) evidence_units,count(DISTINCT target_chembl_id) targets,
                 count(DISTINCT evidence_id) unique_ids,count(DISTINCT sequence_cluster) sequence_clusters,
                 count(DISTINCT context_smiles) contexts,count(DISTINCT undirected_replacement) replacements,
                 sum(assay_count) supporting_assays,
                 sum(class_conflict::INTEGER) class_conflicts,
                 sum(four_class_conflict::INTEGER) four_class_conflicts,
                 sum(strong_direction_conflict::INTEGER) strong_direction_conflicts
          FROM read_parquet('{evidence_sql}')
        """).fetchone()
        assay_rows = con.execute(f"SELECT count(*) FROM read_parquet('{sanitized_sql}')").fetchone()[0]
    finally:
        con.close()
    manifest = {
        "schema_version": M7_DATA_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "status": "old_train_only_quality_dataset",
        "estimand_zh": "同靶点、同端点、同局部上下文的规范 A→B 替换在跨 assay 中位数 ΔpActivity",
        "direction_rule": "molecule_a_id=min(source_molecule_id,destination_molecule_id); delta=B-A",
        "activity_class_threshold_abs_delta": M7_CLASS_THRESHOLD,
        "endpoints": list(M7_ENDPOINTS),
        "old_test_status": incident["old_test_status"],
        "pristine_final_test_available": incident["pristine_final_test_available"],
        "trusted_quarantine_scan": True,
        "formal_consumers_must_only_read": str(evidence),
        "inputs": [{"path": str(Path(p).resolve()), "sha256": sha256_file(p)} for p in inputs],
        "outputs": {
            "sanitized_assay_pairs": {"path": str(sanitized), "sha256": sha256_file(sanitized), "rows": assay_rows},
            "evidence_units": {"path": str(evidence), "sha256": sha256_file(evidence), "rows": int(overview[0])},
        },
        "overview": {
            "evidence_units": int(overview[0]), "targets": int(overview[1]), "unique_ids": int(overview[2]),
            "sequence_clusters": int(overview[3]), "contexts": int(overview[4]), "replacements": int(overview[5]),
            "supporting_assays": int(overview[6]), "class_conflicts": int(overview[7]),
            "four_class_conflicts": int(overview[8]),
            "strong_direction_conflicts": int(overview[9]),
        },
        "stratified_counts": counts,
        "tier_contract_zh": {
            "Tier1_internal": "所有支持 assay 行均满足 n>=2、MAD<=0.5、confidence=9、cut<=2、variable_heavy<=16",
            "Tier2_local_not_Tier1": "并非 Tier1，但所有支持 assay 行均满足 cut<=2、variable_heavy<=16",
            "Tier3_broad_not_Tier2": "其余 Ki/Kd；与前两层互斥",
        },
    }
    manifest_path = output / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = sha256_file(manifest_path)
    return manifest
