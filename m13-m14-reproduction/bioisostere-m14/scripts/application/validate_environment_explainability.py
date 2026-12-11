#!/usr/bin/env python3
"""验证局部环境、逐结果解释与网页调研 100 项合同。"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def require(path: str, *needles: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    missing = [needle for needle in needles if needle not in text]
    if missing:
        raise AssertionError(f"{path} 缺少合同标记：{missing}")


def main() -> None:
    document = (ROOT / "docs/web_research_100_improvements_zh.md").read_text(
        encoding="utf-8"
    )
    identifiers = [int(value) for value in re.findall(r"(?m)^(\d{3})\. \*\*", document)]
    if identifiers != list(range(1, 101)):
        raise AssertionError("网页调研改进编号必须从 001 连续到 100")
    require(
        "src/bioisostere_pipeline/application/chemistry.py",
        "LOCAL_ENVIRONMENT_METHOD_VERSION",
        "def local_environment(",
        "pseudosmiles",
    )
    require(
        "src/bioisostere_pipeline/application/recommendation.py",
        "local_environment_match",
        "global_local_comparison",
        "evidence_basis",
        "meaning_zh",
    )
    require(
        "src/bioisostere_pipeline/application/static/app.js",
        "为什么推荐？查看依据与意义",
        "resultExplanation",
        "局部环境子集",
        "environment-only",
    )
    database = ROOT / "data/processed/application/local_environment_stats.sqlite"
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    metadata = dict(connection.execute("SELECT key,value FROM metadata"))
    context_groups = connection.execute("SELECT COUNT(*) FROM context_stats").fetchone()[0]
    connection.close()
    if metadata.get("build_status") != "complete":
        raise AssertionError("局部环境索引尚未完成")
    if context_groups != int(metadata["context_group_count"]):
        raise AssertionError("环境组元数据与数据表不一致")
    if int(metadata["minimum_pairs_per_exact_context"]) != 5:
        raise AssertionError("当前发布合同要求每个精确环境至少 5 pair")
    print(
        f"通过：100/100 条改进编号完整；局部环境索引 {context_groups:,} 组；"
        "逐结果依据、意义和局部/全局对比合同齐全。"
    )


if __name__ == "__main__":
    main()
