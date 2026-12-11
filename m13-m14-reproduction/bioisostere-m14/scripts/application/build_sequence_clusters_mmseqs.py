#!/usr/bin/env python3
"""用冻结的 MMseqs2 参数生成可审计的蛋白序列聚类表。"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bioisostere_pipeline.modeling.data import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 MMseqs2 蛋白序列冷启动聚类")
    parser.add_argument(
        "--sequence-mapping",
        default="data/processed/application/modeling/target_sequences.parquet",
    )
    parser.add_argument("--mmseqs", default="tools/mmseqs/bin/mmseqs")
    parser.add_argument(
        "--work-dir",
        default="data/processed/application/modeling/mmseqs_sequence_clusters_30",
    )
    parser.add_argument(
        "--output",
        default="data/processed/application/modeling/sequence_clusters_mmseqs30.parquet",
    )
    parser.add_argument("--min-seq-id", type=float, default=0.30)
    parser.add_argument("--coverage", type=float, default=0.80)
    parser.add_argument("--cov-mode", type=int, default=0)
    parser.add_argument("--cluster-mode", type=int, default=1)
    parser.add_argument("--threads", type=int, default=32)
    return parser.parse_args()


def _write_fasta(mapping_path: Path, fasta_path: Path) -> int:
    table = pq.read_table(mapping_path, columns=["sequence_sha256", "protein_sequence"])
    sequences: dict[str, str] = {}
    for row in table.to_pylist():
        sequence_hash = str(row["sequence_sha256"])
        sequence = str(row["protein_sequence"])
        if hashlib.sha256(sequence.encode("ascii")).hexdigest() != sequence_hash:
            raise ValueError(f"序列哈希不一致：{sequence_hash}")
        previous = sequences.setdefault(sequence_hash, sequence)
        if previous != sequence:
            raise ValueError(f"同一序列哈希对应不同序列：{sequence_hash}")
    with fasta_path.open("w", encoding="ascii", newline="\n") as handle:
        for sequence_hash, sequence in sorted(sequences.items()):
            handle.write(f">{sequence_hash}\n{sequence}\n")
    return len(sequences)


def main() -> None:
    args = parse_args()
    mapping_path = Path(args.sequence_mapping).resolve()
    mmseqs = Path(args.mmseqs).resolve()
    work_dir = Path(args.work_dir).resolve()
    output_path = Path(args.output).resolve()
    if not mmseqs.is_file():
        raise FileNotFoundError(f"找不到 MMseqs2：{mmseqs}")
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fasta_path = work_dir / "unique_sequences.fasta"
    sequence_count = _write_fasta(mapping_path, fasta_path)
    prefix = work_dir / "clusters"
    temporary = work_dir / "tmp"
    command = [
        str(mmseqs),
        "easy-cluster",
        str(fasta_path),
        str(prefix),
        str(temporary),
        "--min-seq-id",
        str(args.min_seq_id),
        "-c",
        str(args.coverage),
        "--cov-mode",
        str(args.cov_mode),
        "--cluster-mode",
        str(args.cluster_mode),
        # MMseqs2 的连接分量模式不支持 cascaded linclust；显式使用单步聚类，
        # 否则新版本会在 align2clust 阶段失败。
        "--single-step-clustering",
        "1",
        "--threads",
        str(args.threads),
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    (work_dir / "mmseqs.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (work_dir / "mmseqs.stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"MMseqs2 聚类失败（exit={completed.returncode}）；详见 {work_dir / 'mmseqs.stderr.log'}"
        )

    cluster_tsv = prefix.with_name(prefix.name + "_cluster.tsv")
    assignments: dict[str, str] = {}
    for line in cluster_tsv.read_text(encoding="utf-8").splitlines():
        representative, member = line.split("\t")
        previous = assignments.setdefault(member, representative)
        if previous != representative:
            raise ValueError(f"序列被分到多个簇：{member}")
    if len(assignments) != sequence_count:
        raise ValueError(
            f"聚类映射不完整：期望 {sequence_count} 条，实际 {len(assignments)} 条"
        )

    table = pa.Table.from_pylist(
        [
            {"sequence_sha256": key, "sequence_cluster": value}
            for key, value in sorted(assignments.items())
        ],
        schema=pa.schema(
            [("sequence_sha256", pa.string()), ("sequence_cluster", pa.string())]
        ),
    )
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    pq.write_table(table, temporary_output, compression="zstd", use_dictionary=True)
    temporary_output.replace(output_path)

    version = subprocess.run(
        [str(mmseqs), "version"], check=True, text=True, capture_output=True
    ).stdout.strip()
    sizes = Counter(assignments.values())
    manifest = {
        "schema_version": "1.0.0",
        "tool": "MMseqs2",
        "tool_version": version,
        "tool_binary": str(mmseqs),
        "tool_binary_sha256": sha256_file(mmseqs),
        "command": command,
        "identity_definition": "MMseqs2 --min-seq-id；identity 以 alignment length 为分母（--seq-id-mode 默认 0）",
        "min_sequence_identity": args.min_seq_id,
        "coverage_threshold": args.coverage,
        "coverage_definition": "query 与 target 均达到阈值（--cov-mode 0）",
        "cluster_definition": "单步连接分量（--cluster-mode 1 --single-step-clustering 1）",
        "sequence_mapping": str(mapping_path),
        "sequence_mapping_sha256": sha256_file(mapping_path),
        "input_fasta": str(fasta_path),
        "input_fasta_sha256": sha256_file(fasta_path),
        "sequence_count": sequence_count,
        "cluster_count": len(sizes),
        "largest_cluster_sequences": max(sizes.values()),
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "cluster_tsv": str(cluster_tsv),
        "cluster_tsv_sha256": sha256_file(cluster_tsv),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
