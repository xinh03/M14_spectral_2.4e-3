#!/usr/bin/env python3
"""Validate the 100-item UI improvement contract against source artifacts."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "html": ROOT / "src/bioisostere_pipeline/application/static/index.html",
    "css": ROOT / "src/bioisostere_pipeline/application/static/styles.css",
    "js": ROOT / "src/bioisostere_pipeline/application/static/app.js",
    "doc": ROOT / "docs/website_ui_100_improvements_zh.md",
}

# Each item has a source-level implementation witness. Browser E2E separately proves
# dynamic behavior; this contract prevents a feature from silently disappearing.
CHECKS = [
    (1, "html", "数据服务在线"),
    (2, "html", "DATA RELEASE"),
    (3, "html", "历史观察数据，不含模型预测"),
    (4, "html", "统计结果仅用于设计假设"),
    (5, "html", "项目结构不会被保存"),
    (6, "html", "只读查询"),
    (7, "html", "7,792"),
    (8, "html", "Same-assay matched pairs"),
    (9, "html", "2026-07-31"),
    (10, "js", "审计信息"),
    (11, "html", "skip-link"),
    (12, "js", "PAGE_BY_PATH"),
    (13, "html", "workflow-steps"),
    (14, "html", "Discovery Evidence Workspace"),
    (15, "html", "输入结构、确认靶点"),
    (16, "html", "开始分析分子"),
    (17, "html", "hero-example"),
    (18, "html", "help-dialog"),
    (19, "js", 'event.key === "?"'),
    (20, "html", "governance-bar"),
    (21, "html", "structure-count"),
    (22, "html", "copy-structure"),
    (23, "html", "clear-structure"),
    (24, "js", "已载入 ${file.name}"),
    (25, "js", "updateStructureCounter"),
    (26, "html", "当前浏览器会话中处理"),
    (27, "html", "✎ 手绘结构"),
    (28, "html", "sketcher-load-current"),
    (29, "html", "reset-workflow"),
    (30, "js", "aria-busy"),
    (31, "html", "clear-target"),
    (32, "html", "target-dialog"),
    (33, "js", "match_reason_zh"),
    (34, "html", "target-safety-only"),
    (35, "html", "clear-target-filters"),
    (36, "html", "target-results-summary"),
    (37, "html", "target-quick"),
    (38, "html", "分子+靶点实例"),
    (39, "js", "autocompleteIndex"),
    (40, "js", 'closest(".target-field")'),
    (41, "js", "priority-badge"),
    (42, "js", "priority_basis_zh"),
    (43, "html", "site-cut-filter"),
    (44, "html", "site-sort"),
    (45, "html", "优先级不是成功概率"),
    (46, "js", "aria-pressed"),
    (47, "js", '["Enter"," "]'),
    (48, "js", "已选为候选枚举位点"),
    (49, "html", "clear-site-selection"),
    (50, "js", "site-copy"),
    (51, "js", "个候选可见"),
    (52, "html", "candidate-sort"),
    (53, "html", "min-pairs"),
    (54, "html", "direct-only"),
    (55, "html", "safety-alert-only"),
    (56, "html", "reset-candidate-filters"),
    (57, "js", "candidate-empty"),
    (58, "js", "direct-evidence-chip"),
    (59, "js", "反向查看"),
    (60, "js", "evidence-meter"),
    (61, "js", "历史亲和力变化五分类分布"),
    (62, "html", "五分类效果"),
    (63, "js", "不代表无风险"),
    (64, "js", "copy-replacement"),
    (65, "js", "查看完整证据"),
    (66, "js", "compare-button"),
    (67, "js", "固定工作站最多保留 8 个候选"),
    (68, "html", "compare-tray"),
    (69, "js", "comparedCandidates.size<1"),
    (70, "js", "✓ 已固定到工作站"),
    (71, "js", "比较维度"),
    (72, "js", 'field==="structure"'),
    (73, "js", 'field==="safety"'),
    (74, "js", "bioisostere_candidate_comparison.csv"),
    (75, "html", "clear-compare"),
    (76, "js", "skeleton"),
    (77, "css", ".detail-header{position:sticky"),
    (78, "js", "detail-tabs"),
    (79, "js", "copy-detail-rule"),
    (80, "js", "reverse-detail"),
    (81, "js", "print-detail"),
    (82, "js", "direction_sign=${directionSign}"),
    (83, "js", "五分类 ΔpActivity 分布"),
    (84, "js", "ΔpActivity 分布数据表"),
    (85, "js", "红：降低"),
    (86, "js", "landscape-query"),
    (87, "js", "landscape-sort"),
    (88, "css", ".data-table th{background"),
    (89, "js", "项需关注"),
    (90, "js", "替换前"),
    (91, "js", "https://doi.org/"),
    (92, "js", "retry-detail"),
    (93, "html", "无历史记录不等于无风险"),
    (94, "js", "showToast"),
    (95, "html", "screen-reader-status"),
    (96, "css", ":focus-visible"),
    (97, "css", "prefers-reduced-motion"),
    (98, "css", "@media(max-width:700px)"),
    (99, "css", "@media print"),
    (100, "css", "2026 pharmaceutical decision-workspace visual system"),
]


def main() -> None:
    contents = {name: path.read_text(encoding="utf-8") for name, path in FILES.items()}
    results = []
    for number, source, witness in CHECKS:
        results.append(
            {
                "id": f"UI-{number:03d}",
                "passed": witness in contents[source],
                "source": str(FILES[source].relative_to(ROOT)),
                "witness": witness,
            }
        )

    documented = re.findall(r"\| UI-(\d{3}) \|", contents["doc"])
    document_contract_ok = documented == [f"{number:03d}" for number in range(1, 101)]
    statuses_ok = len(re.findall(r"\| 已实现 \|", contents["doc"])) == 100
    report = {
        "passed": all(item["passed"] for item in results)
        and document_contract_ok
        and statuses_ok,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "check_count": len(results),
        "document_contract_ok": document_contract_ok,
        "document_implemented_status_count": len(
            re.findall(r"\| 已实现 \|", contents["doc"])
        ),
        "results": results,
    }
    output = ROOT / "results/application/ui_100_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        failed = [item["id"] for item in results if not item["passed"]]
        print("failed:", ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
