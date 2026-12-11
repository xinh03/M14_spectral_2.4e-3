#!/usr/bin/env python3
"""运行 100 位合成药化专家、100 个任务、20 轮的可复现合同式 UAT。

重要：本脚本生成的是合成仿真反馈，不是真人研究、实验结果或临床结论。
它不会修改 application 源代码；所谓“修复”仅记录能力缺口、修复建议及验收合同。
产品源码变更后重新运行，才会把真实落地的能力计入通过率。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/application/expert_uat_tasks.json"
DEFAULT_OUTPUT = ROOT / "results/application/expert_uat"
DEFAULT_DOCUMENT = ROOT / "docs/expert_uat_20_rounds_zh.md"
DISCLOSURE = (
    "全部专家、任务、反馈与案例均为可复现的合成仿真，不是真人访谈、真实项目结论、"
    "实验结果或临床证据。"
)


@dataclass(frozen=True)
class Capability:
    title: str
    feedback: str
    repair: str
    acceptance: str
    priority: str = "P1"
    files_all: tuple[tuple[str, str], ...] = ()
    files_any: tuple[tuple[str, str], ...] = ()
    database_table: tuple[str, str] | None = None


CAPABILITIES: dict[str, Capability] = {
    "molecule_input": Capability("分子输入", "需要支持文本/结构输入并安全解析。", "保持多格式结构解析及错误反馈。", "SMILES、InChI、Mol/SDF 与 ChEMBL ID 均有测试。", files_all=(("service.py", "/v1/molecules/analyze"), ("service.py", "parse_structure"))),
    "optional_target_mode": Capability("可选主靶点", "需要同时支持给定和不给定主靶点。", "保留 target_chembl_id 可空合同并在结果中解释模式。", "同一分子在两种模式均返回并标注 mode。", files_all=(("service.py", "target_chembl_id: str | None"), ("recommendation.py", '"有主靶点"'))),
    "no_target_mode": Capability("无主靶点模式", "未指定靶点时仍需产生跨靶点候选。", "增加无靶点推荐路径和边界说明。", "不提供 target 时能返回候选且不伪造靶点直接证据。", files_all=(("recommendation.py", '"无主靶点"'),)),
    "site_detection": Capability("自动位点识别", "需要自动识别可替换片段和位点。", "用可重建断键结果展示位点和片段。", "所有位点可重建，且高亮原片段。", files_all=(("recommendation.py", "analyze_structure"), ("chemistry.py", "highlight"))),
    "global_recommendation": Capability("全局历史推荐", "需要在局部记录不足时仍给出全局历史候选。", "保留 fragment_alternatives 全局规则回退。", "候选标明全局来源与覆盖。", files_all=(("recommendation.py", "fragment_alternatives"), ("recommendation.py", "跨环境同片段经验"))),
    "target_specific_recommendation": Capability("指定靶点推荐", "候选排序需要使用指定靶点直接证据。", "在排序中加入 target_effect 和直接 pair 数。", "指定靶点候选能按直接证据排序并解释。", files_all=(("recommendation.py", "target_stats"), ("recommendation.py", 'candidate["target_effect"]'))),
    "target_specific_effect": Capability("靶点内替换效应", "需要查看某 replacement 在指定靶点内的提高/降低/保持。", "开放靶点过滤的 effect_stats 或专用端点。", "返回靶点内 pair、assay、方向比例及均值。", files_all=(("repository.py", "def effect_stats"), ("recommendation.py", "target_effect"))),
    "ranking_explanation": Capability("排序依据", "药化专家需要知道为什么排在前面。", "逐候选返回 priority_basis_zh 与排序方法。", "每个候选有可审查排序依据且声明不是模型概率。", files_all=(("recommendation.py", "priority_basis_zh"), ("recommendation.py", "不是模型"))),
    "replacement_search": Capability("替换规则检索", "需要直接按片段或 replacement 检索。", "保留 replacement search 端点和筛选。", "片段文本检索返回覆盖统计与稳定 ID。", files_all=(("service.py", "/v1/replacements/search"), ("repository.py", "def replacement_search"))),
    "target_search": Capability("靶点检索", "需要按靶点名称或 ID 检索。", "提供靶点列表、过滤和检索端点。", "ID 与名称均能检索且能带入设计表单。", files_all=(("service.py", "/v1/targets/search"), ("repository.py", "def target_list"))),
    "fuzzy_target_search": Capability("靶点模糊搜索", "拼写不完全正确时应返回接近靶点并说明匹配原因。", "保留 token/相似度模糊匹配与理由。", "常见拼写误差能返回预期靶点并标注模糊相似。", files_all=(("repository.py", "模糊相似"), ("repository.py", "SequenceMatcher"))),
    "target_examples": Capability("靶点实例输入", "输入区应提供可一键填入的靶点实例。", "增加实例靶点快捷选择。", "至少三个实例可填入并触发检索。", files_any=(("index.html", "CHEMBL203"), ("app.js", "CHEMBL203"))),
    "target_class_metadata": Capability("靶点类别元数据", "需要展示靶点的蛋白类别/家族元数据。", "将 target_class 接入靶点详情。", "靶点返回多层 protein class。", files_all=(("repository.py", "def target_classes"),), database_table=("service_index", "target_class")),
    "target_family_stats": Capability("同家族统计", "当前不能直接回答同家族靶点中该替换的总体表现。", "增加按 protein class 聚合的 family stats 端点和最小家族层级选择。", "给定靶点和 replacement 返回家族成员、pair/assay、方向分布与异质性。", "P0", files_all=(("repository.py", "def target_group_replacements"), ("service.py", "/family/replacements"))),
    "family_consistency": Capability("家族方向一致性", "家族聚合还需量化成员间方向是否一致。", "计算成员方向一致率、IQR/分歧靶点清单。", "家族结果返回一致率与反向成员，不用平均值掩盖冲突。", "P0", files_any=(("repository.py", "family_consistency"), ("service.py", "family_consistency"))),
    "family_member_drilldown": Capability("家族成员下钻", "需要从家族汇总下钻到每个靶点和 pair。", "家族表提供成员靶点及证据详情链接。", "每个家族成员可查看 target landscape 和原始 case。", "P1", files_any=(("app.js", "family-member"), ("app.js", "familyMember"))),
    "same_type_stats": Capability("同类型靶点统计", "需要按 SINGLE PROTEIN、PROTEIN COMPLEX 等同类型比较。", "增加 target_type 聚合与过滤端点。", "返回同类型靶点覆盖、方向和异质性。", "P0", files_all=(("repository.py", "def target_group_replacements"), ("repository.py", 'scope == "type"'), ("service.py", 'Literal["family", "type"]'))),
    "type_specific_recommendation": Capability("同类型约束推荐", "无法仅用同类型靶点证据排序候选。", "加入 recommendation_scope=target_type。", "候选可切换全局/同类型并显示统计基数。", "P1", files_all=(("repository.py", "candidate_pool_basis_zh"), ("repository.py", "同类型推荐先取指定靶点内"), ("service.py", 'scope: Literal["family", "type"]'))),
    "family_specific_recommendation": Capability("同家族约束推荐", "无法只用同家族数据生成与排序候选。", "加入 recommendation_scope=family 及家族层级参数。", "家族推荐与全局推荐可并列复核。", "P0", files_all=(("repository.py", "def target_group_replacements"), ("repository.py", 'scope: str = "family"'), ("service.py", "/replacement-recommendations"))),
    "global_family_comparison": Capability("全局与家族比较", "需要同时看到全局、家族、主靶点三层统计。", "增加 global_family_comparison 结构和并排 UI。", "三层方向、覆盖及冲突一屏可见。", "P0", files_any=(("recommendation.py", "global_family_comparison"), ("app.js", "全局与家族"))),
    "heterogeneity_warning": Capability("异质性警示", "平均值可能掩盖跨靶点或跨 assay 的相反方向。", "增加异质性指标、最少样本和冲突提示。", "方向冲突时显著警示并列出来源。", "P0", files_any=(("recommendation.py", "heterogeneity"), ("repository.py", "heterogeneity"), ("app.js", "异质性"))),
    "direct_selectivity": Capability("直接选择性分析", "需要同一化合物对上的主靶点/脱靶差值。", "保留 direct_selectivity，避免跨 pair 拼接。", "结果报告直接 pair 数与 Δ选择性。", files_all=(("repository.py", "def direct_selectivity"), ("service.py", "/v1/selectivity/analyze"))),
    "off_target_input": Capability("脱靶输入", "需要自定义一个或多个脱靶。", "提供多脱靶输入与规范化。", "支持 1–20 个脱靶 ID。", files_all=(("service.py", "off_target_chembl_ids"), ("app.js", "selectivity-off"))),
    "selectivity_boundary": Capability("选择性边界", "选择性历史统计不能被说成预测。", "声明只统计直接历史记录，不提供预测。", "所有选择性结果均显示边界。", files_all=(("service.py", "不提供选择性预测"),)),
    "safety_panel": Capability("安全靶点面板", "需要汇总安全相关靶点历史记录。", "使用版本化安全靶点清单并显示覆盖。", "候选返回安全面板命中与警示。", files_all=(("repository.py", "def safety_stats"), ("service.py", "/v1/safety/analyze"))),
    "metabolism_panel": Capability("代谢靶点面板", "需要明确 CYP/转运体等代谢相关类别。", "在安全配置中保留代谢类别与中文标签。", "CYP 类靶点可筛选且不把活性等同于临床 ADME。", files_any=(("safety_targets.json", "metabolism"), ("safety_targets.json", "代谢"), ("safety_targets.json", "CYP"))),
    "safety_direction": Capability("安全效应方向", "警示必须随 replacement 方向正确翻转。", "统一使用 oriented safety 统计。", "正反向活性增强/降低和均值互换。", files_all=(("recommendation.py", "def _oriented_safety"),)),
    "missing_is_not_safe": Capability("无记录不等于安全", "没有命中不能显示为安全通过。", "无记录时固定显示不可判定。", "空结果明确写无记录不代表无风险。", files_all=(("service.py", "无记录不代表无风险"),)),
    "safety_drilldown": Capability("安全证据下钻", "安全警示需要查看靶点与 pair 依据。", "安全卡链接到靶点/代表 case。", "每条警示可追溯 target、pair、assay。", files_all=(("app.js", "safety-card"), ("service.py", "safety_effects"))),
    "exact_context_match": Capability("完整环境匹配", "需要识别完整 context 完全一致的历史替换。", "保留 context_alternatives 并标记 exact。", "exact 候选优先于跨环境候选。", files_all=(("repository.py", "def context_alternatives"), ("recommendation.py", "完全相同环境"))),
    "radius_environment_match": Capability("半径环境匹配", "完整骨架不同也需比较连接点附近环境。", "建立半径 1/2 的版本化局部环境签名。", "远端变化不改变 r2，相邻变化会改变 r1/r2。", files_all=(("chemistry.py", "def local_environment"), ("recommendation.py", "radius_2")), database_table=("local_environment_index", "context_stats")),
    "local_environment_ranking": Capability("环境感知排序", "局部环境一致的候选应优先。", "把 match_score 放在排序键首位。", "exact > r2 > r1 > global，同层再看靶点证据。", files_all=(("recommendation.py", '-candidate["local_environment_match"]["match_score"]'),)),
    "environment_method_version": Capability("环境方法版本", "环境签名需版本化才能复现。", "返回 method_version 与伪 SMILES。", "API、索引元数据和导出含版本。", files_all=(("chemistry.py", "LOCAL_ENVIRONMENT_METHOD_VERSION"), ("chemistry.py", "pseudosmiles"))),
    "environment_explanation": Capability("环境解释", "需要说明匹配半径及迁移意义。", "逐结果返回局部环境依据与意义。", "详情显示匹配级别、签名、样本与限制。", files_all=(("recommendation.py", '"local_environment"'), ("recommendation.py", "局部环境证据"))),
    "local_global_comparison": Capability("局部与全局比较", "不能用局部子集静默替代全局统计。", "并排返回 local/global 与展示主次理由。", "局部达门槛时主显示局部，始终保留全局基线。", files_all=(("recommendation.py", "global_local_comparison"), ("app.js", "局部环境子集"))),
    "conflict_warning": Capability("局部/全局冲突", "两层方向相反时应突出而非平均。", "生成 agreement_zh 与方向不一致警示。", "冲突结果明确写局部和全局各自方向。", files_all=(("recommendation.py", "方向不一致"),)),
    "display_primary_rule": Capability("主展示选择规则", "需要透明说明为什么局部或全局是主统计。", "返回 display_primary 与 rationale。", "门槛和理由均可见。", files_all=(("recommendation.py", "display_primary"), ("recommendation.py", "rationale_zh"))),
    "effect_distribution": Capability("活性分布", "只有均值不足以支持决策。", "显示提高/保持/降低与直方分布。", "pair 总数等于各分箱和。", files_all=(("repository.py", "def activity_distribution"), ("app.js", "histogram"))),
    "conserving_statistics": Capability("活性保持统计", "需要直接查看 ±0.3 区间的保持比例。", "返回 conserving_count/fraction。", "保持、提高、降低三类可复核。", files_all=(("repository.py", "conserving_count"), ("app.js", "conserving_fraction"))),
    "support_counts": Capability("证据覆盖计数", "每条结果需要 pair/assay/target/context 计数。", "所有聚合保留四类 support。", "卡片与详情计数一致。", files_all=(("recommendation.py", 'evidence["pair_count"]'), ("recommendation.py", 'evidence["target_count"]'))),
    "sparse_warning": Capability("稀疏警示", "小样本不能与高覆盖规则等同显示。", "低于公开门槛时标记长尾/稀疏。", "稀疏候选有显式警示。", files_all=(("recommendation.py", "稀疏历史记录"),)),
    "threshold_disclosure": Capability("门槛披露", "需要知道局部与公开经验门槛。", "在元数据和界面显示门槛。", "用户能看到 pair/assay/target/context 阈值。", files_any=(("recommendation.py", "统计门槛"), ("app.js", "门槛"))),
    "target_landscape": Capability("靶点景观", "需要逐靶点查看规则表现。", "提供 target_landscape 表和筛选。", "详情按靶点列出 pair 与均值。", files_all=(("repository.py", "def target_landscape"), ("app.js", "target_landscape"))),
    "result_explanation": Capability("逐结果依据与意义", "点击每条结果需要看到依据、意义和局限。", "返回 evidence_basis/meaning_zh 并在详情首屏展示。", "检索结果和推荐结果都能解释。", files_all=(("recommendation.py", "evidence_basis"), ("app.js", "为什么推荐？查看依据与意义"))),
    "representative_cases": Capability("代表化合物对", "聚合结论需要原始 pair 例证。", "提供 1–3 个可追溯代表 case。", "case 含前后结构、Δ、target、assay。", files_all=(("repository.py", "def representative_cases"), ("service.py", "representative_cases"))),
    "structure_highlight": Capability("结构高亮", "需要高亮实际被替换片段。", "重建前后结构并高亮变量原子。", "source/destination 均有可见高亮。", files_all=(("service.py", "reconstruct_with_highlight"),)),
    "assay_provenance": Capability("assay/文献溯源", "需要知道结论来自哪个 assay 和文献。", "关联 ChEMBL assay document 与 DOI。", "代表 case 返回 assay、document、DOI/PMID（可用时）。", files_all=(("repository.py", "def assay_sources"), ("app.js", "source_document"))),
    "provenance": Capability("数据版本审计", "导出和页面需要数据版本与查询方向。", "显示 data_version、replacement ID、方向和方法。", "结果可重放且版本可辨认。", files_all=(("app.js", "审计信息"), ("repository.py", '"data_version"'))),
    "multi_format_export": Capability("多格式导出", "需要 JSON/CSV/Parquet/SDF/SVG。", "保留受控导出端点。", "五种格式响应可解析且不暴露数据库。", files_all=(("service.py", 'Literal["json", "csv", "parquet", "sdf", "svg"]'),)),
    "direction_reversal": Capability("方向翻转", "反向查看不能只换标题。", "统一翻转均值、计数、结构和案例。", "正反方向互为负值且提高/降低互换。", files_all=(("service.py", "def _reverse_case"), ("service.py", "direction_sign"))),
    "reverse_distribution": Capability("反向分布", "反向查看时直方图也需镜像。", "使用 oriented_distribution 重算边界。", "反向 bins 为正向倒序且范围取负。", files_all=(("service.py", "def _oriented_distribution"),)),
    "reverse_cases": Capability("反向案例", "案例前后分子和 Δ 需同步翻转。", "使用 _reverse_case。", "反向 case source/destination 对调。", files_all=(("service.py", "def _reverse_case"),)),
    "download_direction": Capability("导出方向", "下载文件必须保留当前查看方向。", "导出端点接收 direction_sign。", "CSV/JSON/SDF 与页面方向一致。", files_all=(("service.py", "replacement_download"), ("service.py", "direction_sign"))),
    "result_filters": Capability("结果筛选", "需要按证据、直接靶点、环境与安全筛选。", "提供候选筛选和重置。", "筛选只改变视图并显示命中数。", files_all=(("app.js", "environmentOnly"), ("app.js", "minimum"))),
    "comparison_workspace": Capability("候选比较", "多参数任务需要并排比较候选。", "提供候选加入比较功能。", "至少两个候选可并排查看关键指标。", files_all=(("app.js", "compare-button"), ("app.js", "加入比较"))),
    "evidence_boundary": Capability("证据边界", "历史统计不能表述成预测、因果或临床结论。", "在结果与详情持续显示证据边界。", "明确历史观察、非模型、非因果、需实验验证。", files_all=(("service.py", "历史观察不构成因果证明"), ("recommendation.py", "不是模型预测"))),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources() -> dict[str, str]:
    base = ROOT / "src/bioisostere_pipeline/application"
    files = {
        "service.py": base / "service.py",
        "repository.py": base / "repository.py",
        "recommendation.py": base / "recommendation.py",
        "chemistry.py": base / "chemistry.py",
        "app.js": base / "static/app.js",
        "index.html": base / "static/index.html",
        "safety_targets.json": ROOT / "configs/application/safety_targets.json",
    }
    return {
        name: path.read_text(encoding="utf-8") if path.exists() else ""
        for name, path in files.items()
    }


def table_exists(database: Path | None, table: str) -> bool:
    if database is None or not database.exists():
        return False
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone() is not None
    finally:
        connection.close()


def service_paths() -> dict[str, Path | None]:
    payload = read_json(ROOT / "configs/application/service.json")
    result: dict[str, Path | None] = {}
    for key in ("service_index", "local_environment_index"):
        value = payload.get(key)
        if not value:
            result[key] = None
            continue
        path = Path(value)
        result[key] = path if path.is_absolute() else ROOT / path
    return result


def inspect_capabilities() -> dict[str, dict[str, Any]]:
    sources = load_sources()
    databases = service_paths()
    status: dict[str, dict[str, Any]] = {}
    for key, capability in CAPABILITIES.items():
        witnesses: list[str] = []
        missing: list[str] = []
        for filename, marker in capability.files_all:
            if marker in sources.get(filename, ""):
                witnesses.append(f"{filename}:{marker}")
            else:
                missing.append(f"{filename}:{marker}")
        if capability.files_any:
            matches = [
                f"{filename}:{marker}"
                for filename, marker in capability.files_any
                if marker in sources.get(filename, "")
            ]
            if matches:
                witnesses.extend(matches)
            else:
                missing.append("任一标记：" + " | ".join(f"{f}:{m}" for f, m in capability.files_any))
        if capability.database_table:
            database_key, table = capability.database_table
            if table_exists(databases.get(database_key), table):
                witnesses.append(f"{database_key}:table:{table}")
            else:
                missing.append(f"{database_key}:table:{table}")
        implemented = not missing
        status[key] = {
            "capability": key,
            "title_zh": capability.title,
            "implemented": implemented,
            "witnesses": witnesses,
            "missing_contracts": missing,
            "feedback_zh": capability.feedback,
            "repair_zh": capability.repair,
            "acceptance_zh": capability.acceptance,
            "priority": capability.priority,
        }
    return status


def expand_tasks(config: dict[str, Any]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    roles = config["expert_population"]["role_cycle"]
    experiences = config["expert_population"]["experience_cycle"]
    stages = config["expert_population"]["program_stage_cycle"]
    risk_styles = config["expert_population"]["risk_style_cycle"]
    index = 0
    for archetype in config["task_archetypes"]:
        for variant in config["variant_sets"]:
            index += 1
            target = None if archetype["code"] == "UNKNOWN_TARGET" else variant["primary_target"]
            expert = {
                "expert_id": f"EXPERT-{index:03d}",
                "synthetic": True,
                "role_zh": roles[(index - 1) % len(roles)],
                "experience_zh": experiences[(index - 1) % len(experiences)],
                "program_stage_zh": stages[(index - 1) % len(stages)],
                "risk_style_zh": risk_styles[(index - 1) % len(risk_styles)],
            }
            task = {
                "task_id": f"TASK-{index:03d}",
                "archetype": archetype["code"],
                "category_zh": archetype["category_zh"],
                "goal_zh": archetype["goal_zh"],
                "variant": variant["variant"],
                "smiles": variant["smiles"],
                "primary_target": target,
                "target_hint": variant["target_hint"],
                "replacement_hint": variant["replacement_hint"],
                "requirements": archetype["requirements"],
                "expert": expert,
                "task_statement_zh": (
                    f"{expert['role_zh']}在{expert['program_stage_zh']}阶段，使用变体{variant['variant']}"
                    f"完成“{archetype['category_zh']}”：{archetype['goal_zh']}"
                ),
            }
            tasks.append(task)
    expected = config["experts_per_round"]
    if len(tasks) != expected:
        raise ValueError(f"任务展开为 {len(tasks)}，期望 {expected}")
    if len({task["task_statement_zh"] for task in tasks}) != expected:
        raise ValueError("任务叙述必须 100 条互不重复")
    if len({task["expert"]["expert_id"] for task in tasks}) != expected:
        raise ValueError("合成专家 ID 必须一人一号")
    return tasks


def task_result(task: dict[str, Any], capabilities: dict[str, dict[str, Any]]) -> dict[str, Any]:
    missing = [name for name in task["requirements"] if not capabilities[name]["implemented"]]
    met = [name for name in task["requirements"] if capabilities[name]["implemented"]]
    ratio = len(met) / len(task["requirements"])
    status = "通过" if not missing else ("部分通过" if ratio >= 0.5 else "未通过")
    feedback = [capabilities[name]["feedback_zh"] for name in missing]
    digest = hashlib.sha256(
        f"{task['task_id']}|{'|'.join(task['requirements'])}".encode("utf-8")
    ).hexdigest()[:12]
    return {
        "task_id": task["task_id"],
        "expert_id": task["expert"]["expert_id"],
        "synthetic": True,
        "category_zh": task["category_zh"],
        "status": status,
        "capability_pass_rate": round(ratio, 4),
        "met_capabilities": met,
        "missing_capabilities": missing,
        "feedback_zh": feedback,
        "reproducibility_key": digest,
    }


def cluster_feedback(results: list[dict[str, Any]], capabilities: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    failed_ids: defaultdict[str, list[str]] = defaultdict(list)
    for result in results:
        for missing in result["missing_capabilities"]:
            counts[missing] += 1
            failed_ids[missing].append(result["task_id"])
    return [
        {
            "capability": name,
            "title_zh": capabilities[name]["title_zh"],
            "affected_task_count": count,
            "priority": capabilities[name]["priority"],
            "representative_feedback_zh": capabilities[name]["feedback_zh"],
            "affected_task_ids": failed_ids[name],
        }
        for name, count in sorted(
            counts.items(),
            key=lambda item: (
                0 if capabilities[item[0]]["priority"] == "P0" else 1,
                -item[1],
                item[0],
            ),
        )
    ]


def repair_mapping(clusters: list[dict[str, Any]], capabilities: dict[str, dict[str, Any]], round_number: int) -> list[dict[str, Any]]:
    if not clusters:
        return []
    # 每轮仍评估全部缺口，但轮换列出最多 8 个焦点，便于真实开发逐轮落地。
    offset = ((round_number - 1) * 3) % len(clusters)
    ordered = clusters[offset:] + clusters[:offset]
    focus = ordered[: min(8, len(ordered))]
    return [
        {
            "capability": item["capability"],
            "title_zh": item["title_zh"],
            "priority": item["priority"],
            "affected_task_count": item["affected_task_count"],
            "proposed_change_zh": capabilities[item["capability"]]["repair_zh"],
            "acceptance_criteria_zh": capabilities[item["capability"]]["acceptance_zh"],
            "actual_status": "待产品源码修复",
            "scope_boundary_zh": "UAT 仿真器只提出和验证合同，不在本轮内修改 application 源码。",
        }
        for item in focus
    ]


def run_smoke_checks() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def capture(name: str, callback) -> None:
        try:
            detail = callback()
            checks.append({"name": name, "status": "通过", "detail": detail})
        except Exception as exc:  # pragma: no cover - diagnostic boundary
            checks.append({"name": name, "status": "失败", "detail": f"{type(exc).__name__}: {exc}"})

    sys.path.insert(0, str(ROOT / "src"))

    def openapi_check() -> str:
        from bioisostere_pipeline.application.service import create_app

        paths = create_app().openapi()["paths"]
        required = {"/v1/molecules/analyze", "/v1/recommend", "/v1/targets/search", "/v1/replacements/search"}
        missing = sorted(required - set(paths))
        if missing:
            raise AssertionError(f"缺少端点 {missing}")
        return f"OpenAPI {len(paths)} 个路径，核心端点齐全"

    def repository_metadata_check() -> str:
        from bioisostere_pipeline.application.repository import EvidenceRepository
        from bioisostere_pipeline.application.settings import ServiceSettings

        repository = EvidenceRepository(ServiceSettings.load())
        metadata = repository.metadata()
        if not repository.index_ready:
            raise AssertionError("service index 未就绪")
        return f"service index 就绪；元数据键 {len(metadata)} 个"

    def repository_search_check() -> str:
        from bioisostere_pipeline.application.repository import EvidenceRepository
        from bioisostere_pipeline.application.settings import ServiceSettings

        repository = EvidenceRepository(ServiceSettings.load())
        targets = repository.target_list("EGFR", limit=3)
        replacements = repository.replacement_search(min_targets=4, min_pairs=10, limit=1)
        if not targets or not replacements:
            raise AssertionError("真实索引检索未返回结果")
        return f"靶点 {targets[0]['target_chembl_id']}；规则样例 {replacements[0]['replacement'][:60]}"

    def local_environment_check() -> str:
        from bioisostere_pipeline.application.chemistry import local_environment
        from bioisostere_pipeline.application.repository import EvidenceRepository
        from bioisostere_pipeline.application.settings import ServiceSettings

        result = local_environment("CCOc1ccc([*:1])cc1")
        repository = EvidenceRepository(ServiceSettings.load())
        if not repository.local_environment_ready:
            raise AssertionError("局部环境索引未就绪")
        return f"方法 {result['method_version']}；r2={result['radii']['2']['signature'][:12]}"

    capture("OpenAPI 合同", openapi_check)
    capture("真实 repository 元数据", repository_metadata_check)
    capture("真实靶点/替换检索", repository_search_check)
    capture("真实局部环境索引", local_environment_check)
    return checks


def build_homepage_cases(tasks: list[dict[str, Any]], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result_by_id = {result["task_id"]: result for result in results}
    preferred = [
        "KNOWN_TARGET", "UNKNOWN_TARGET", "RULE_ON_TARGET", "SELECTIVITY", "SAFETY",
        "METABOLISM", "EXACT_CONTEXT", "RADIUS_CONTEXT", "REVERSE", "CASE_REVIEW",
        "EXPORT_AUDIT", "LOCAL_GLOBAL_CONFLICT", "CONSERVE_ACTIVITY",
    ]
    selected: list[dict[str, Any]] = []
    used_archetypes: set[str] = set()
    for task in tasks:
        result = result_by_id[task["task_id"]]
        if task["archetype"] not in preferred or task["archetype"] in used_archetypes:
            continue
        if result["status"] != "通过":
            continue
        used_archetypes.add(task["archetype"])
        selected.append(
            {
                "case_id": f"SIM-CASE-{len(selected) + 1:02d}",
                "synthetic": True,
                "homepage_eligible": True,
                "title_zh": task["category_zh"],
                "design_question_zh": task["goal_zh"],
                "input_zh": f"结构变体 {task['variant']}；主靶点 {task['primary_target'] or '未提供'}",
                "platform_help_zh": [
                    "自动识别可替换位点并生成可重建候选",
                    "把同 assay 历史统计、局部环境和安全/选择性证据放到同一审查路径",
                    "下钻到原始 pair、assay 与来源，并保留数据和方法边界",
                ],
                "simulated_outcome_zh": "形成带证据层级和警示的下一轮合成/实验优先级，而非宣称化合物已成功。",
                "success_definition_zh": "专家能在一次审查中解释选择、排除和待验证项。",
                "validation_status_zh": "能力合同通过；尚无真人可用性研究、合成或实验验证。",
                "source_task_id": task["task_id"],
            }
        )
        if len(selected) == 10:
            break
    return selected


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def render_document(summary: dict[str, Any]) -> str:
    capabilities = summary["capabilities"]
    implemented = [value for value in capabilities.values() if value["implemented"]]
    missing = [value for value in capabilities.values() if not value["implemented"]]
    last = summary["rounds"][-1]
    smoke_passed = sum(item["status"] == "通过" for item in summary["smoke_checks"])
    lines = [
        "# 100 位药化专家合成仿真：20 轮 UAT 基线与修复路线",
        "",
        f"> **真实性声明：{DISCLOSURE}**",
        "",
        "## 结论先行",
        "",
        f"本框架固定生成 **100 位合成专家、100 个一一对应且互不重复的药物设计任务**，并连续执行 **{summary['round_count']} 轮**合同检查、反馈聚类、修复映射和回归记录。当前代码快照中，{len(implemented)}/{len(capabilities)} 项产品能力合同已落地，末轮任务结果为：通过 {last['passed_tasks']}、部分通过 {last['partial_tasks']}、未通过 {last['failed_tasks']}。",
        "",
        f"真实 repository/API 冒烟为 {smoke_passed}/{len(summary['smoke_checks'])} 通过。20 轮中的通过率不会因脚本自行提出建议而虚增：本脚本不修改应用源码；只有产品代码真实变化并重新运行后，对应能力才会转为通过。",
        "",
        "## 任务覆盖",
        "",
        "任务由 20 类场景 × 5 个分子/靶点变体组成，覆盖：给定或不给定主靶点、同家族与同类型靶点、特定靶点内特定 replacement、选择性、安全/代谢、完整与半径局部环境、稀疏与冲突证据、正反方向、原始 pair、导出和审计。",
        "",
        "每个合成专家都带角色、年资、项目阶段和风险偏好，但这些标签只用于系统性生成不同审查视角，不代表真人身份或真实组织。",
        "",
        "## 20 轮结果",
        "",
        "| 轮次 | 通过 | 部分通过 | 未通过 | 任务通过率 | 能力命中率 | P0 反馈簇 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["rounds"]:
        lines.append(
            f"| {row['round']:02d} | {row['passed_tasks']} | {row['partial_tasks']} | {row['failed_tasks']} | {row['task_pass_rate']:.1%} | {row['mean_capability_pass_rate']:.1%} | {row['p0_feedback_cluster_count']} |"
        )
    lines.extend([
        "",
        "说明：同一次执行的 20 轮针对同一代码快照，因此数值相同是预期的真实回归结果，不是循环失效。每轮轮换一个修复焦点集合，并记录未落地状态；产品修复后再次运行，20 轮将对新快照进行一致性回归。",
        "",
        "## 当前最重要的修复意见",
        "",
        "| 优先级 | 能力缺口 | 影响任务数 | 修改建议 | 验收合同 |",
        "|---|---|---:|---|---|",
    ])
    for cluster in summary["top_feedback_clusters"][:15]:
        cap = capabilities[cluster["capability"]]
        lines.append(
            f"| {cluster['priority']} | {cluster['title_zh']} | {cluster['affected_task_count']} | {cap['repair_zh']} | {cap['acceptance_zh']} |"
        )
    lines.extend([
        "",
        "## 已有能力与证据边界",
        "",
        f"已检测到 {len(implemented)} 项能力，包括逐结果依据与意义、局部环境分层与全局比较、指定靶点直接效应、安全/选择性分析、代表 pair、方向翻转和多格式导出等。能力检测使用源码标记、OpenAPI 和 SQLite 表的可审计证据，不等同于完整真人可用性测试。",
        "",
        f"尚缺 {len(missing)} 项能力；其中与同家族/同类型聚合、家族约束推荐及异质性量化相关的缺口应优先修复。历史统计不能被解释为模型预测、因果关系、安全结论或临床成功。",
        "",
        "## 首页高质量模拟案例候选",
        "",
        "以下案例只能以“模拟工作流案例”展示，标题附近必须持续显示“非真实项目/非实验验证”。其成功定义是帮助专家形成可解释、可追溯的实验优先级，而不是声称药物设计已经成功。",
        "",
    ])
    for case in summary["homepage_case_candidates"]:
        lines.extend([
            f"### {case['case_id']} · {case['title_zh']}",
            "",
            f"- 设计问题：{case['design_question_zh']}",
            f"- 输入：{case['input_zh']}",
            f"- 平台帮助：{'；'.join(case['platform_help_zh'])}。",
            f"- 模拟结果：{case['simulated_outcome_zh']}",
            f"- 验证状态：{case['validation_status_zh']}",
            "",
        ])
    lines.extend([
        "## 产物与复现",
        "",
        "- 配置：`configs/application/expert_uat_tasks.json`",
        "- 运行器：`scripts/application/simulate_expert_uat.py`",
        "- 每轮明细：`results/application/expert_uat/round_01.json` 至 `round_20.json`",
        "- 汇总：`results/application/expert_uat/summary.json`",
        "- 100 个展开任务：`results/application/expert_uat/task_catalog.json`",
        "- 首页案例：`results/application/expert_uat/homepage_case_candidates.json`",
        "",
        "复现命令：",
        "",
        "```bash",
        ".venv/bin/python scripts/application/simulate_expert_uat.py --rounds 20 --smoke",
        "```",
        "",
        "若某轮修复建议尚未落地，`actual_status` 必须保持“待产品源码修复”；禁止仅因建议被生成就把任务改为通过。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--document", type=Path, default=DEFAULT_DOCUMENT)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="运行少量真实 repository/API 冒烟")
    args = parser.parse_args()

    config = read_json(args.config)
    rounds = args.rounds or int(config["round_count"])
    if rounds < 1 or rounds > 100:
        raise ValueError("rounds 必须在 1–100")
    tasks = expand_tasks(config)
    capabilities = inspect_capabilities()
    smoke_checks = run_smoke_checks() if args.smoke else []
    results = [task_result(task, capabilities) for task in tasks]
    clusters = cluster_feedback(results, capabilities)

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "task_catalog.json", {"disclosure_zh": DISCLOSURE, "tasks": tasks})
    round_summaries: list[dict[str, Any]] = []
    for round_number in range(1, rounds + 1):
        passed = sum(result["status"] == "通过" for result in results)
        partial = sum(result["status"] == "部分通过" for result in results)
        failed = sum(result["status"] == "未通过" for result in results)
        payload = {
            "round": round_number,
            "simulation_disclosure_zh": DISCLOSURE,
            "source_snapshot": "当前工作区代码与索引的单次快照",
            "workflow": [
                {"phase": "使用", "status": "完成", "detail_zh": "100 个任务完成能力合同检查；少量真实 repository/API 冒烟只在整次运行开始时执行。"},
                {"phase": "反馈", "status": "完成", "detail_zh": f"聚类得到 {len(clusters)} 个能力缺口。"},
                {"phase": "修复", "status": "建议已生成、源码未由本脚本修改", "detail_zh": "所有未落地项保留待修复状态。"},
                {"phase": "回归", "status": "完成", "detail_zh": "对同一快照重算 100 个任务，防止建议生成导致虚假提分。"},
            ],
            "passed_tasks": passed,
            "partial_tasks": partial,
            "failed_tasks": failed,
            "task_pass_rate": passed / len(results),
            "mean_capability_pass_rate": sum(item["capability_pass_rate"] for item in results) / len(results),
            "p0_feedback_cluster_count": sum(item["priority"] == "P0" for item in clusters),
            "failed_task_ids": [result["task_id"] for result in results if result["status"] != "通过"],
            "feedback_clusters": clusters,
            "repair_focus": repair_mapping(clusters, capabilities, round_number),
            "task_results": results,
        }
        write_json(args.output / f"round_{round_number:02d}.json", payload)
        round_summaries.append({key: payload[key] for key in (
            "round", "passed_tasks", "partial_tasks", "failed_tasks", "task_pass_rate",
            "mean_capability_pass_rate", "p0_feedback_cluster_count", "failed_task_ids",
        )})

    homepage_cases = build_homepage_cases(tasks, results)
    write_json(args.output / "homepage_case_candidates.json", {
        "simulation_disclosure_zh": DISCLOSURE,
        "publication_rule_zh": "仅可标注为模拟工作流案例；不得宣称为真人用户成功、合成成功、实验成功或临床成功。",
        "cases": homepage_cases,
    })
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "simulation_disclosure_zh": DISCLOSURE,
        "seed": config["seed"],
        "round_count": rounds,
        "experts_per_round": len(tasks),
        "unique_task_count": len({task["task_statement_zh"] for task in tasks}),
        "capability_count": len(capabilities),
        "implemented_capability_count": sum(value["implemented"] for value in capabilities.values()),
        "capabilities": capabilities,
        "smoke_checks": smoke_checks,
        "rounds": round_summaries,
        "top_feedback_clusters": clusters,
        "homepage_case_candidates": homepage_cases,
        "honest_boundary_zh": "本脚本不实施 application 源码修复；修复状态必须由源码证据和回归测试确认。",
    }
    write_json(args.output / "summary.json", summary)
    args.document.parent.mkdir(parents=True, exist_ok=True)
    args.document.write_text(render_document(summary), encoding="utf-8")

    last = round_summaries[-1]
    print(
        f"完成：{rounds} 轮 × {len(tasks)} 个合成任务；"
        f"末轮通过 {last['passed_tasks']}、部分 {last['partial_tasks']}、未通过 {last['failed_tasks']}；"
        f"能力 {summary['implemented_capability_count']}/{summary['capability_count']}；"
        f"冒烟 {sum(x['status'] == '通过' for x in smoke_checks)}/{len(smoke_checks)}。"
    )
    print(DISCLOSURE)


if __name__ == "__main__":
    main()
