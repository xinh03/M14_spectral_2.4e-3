from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

from .activity_classes import (
    FIVE_CLASS_LABELS_ZH,
    FIVE_CLASS_NAMES,
    attach_five_class_statistics,
    five_class_name,
    reverse_five_class_statistics,
)
from .chemistry import (
    analyze_structure,
    build_candidate,
    local_environment,
    molecular_property_comparison,
)
from .identifiers import encode_replacement_id, orient_replacement
from .repository import EvidenceRepository
from .settings import ServiceSettings


def _oriented_stats(stats: dict | None, sign: int) -> dict | None:
    if stats is None:
        return None
    result = dict(stats)
    if sign == -1:
        result["mean_delta_pactivity"] = -result["mean_delta_pactivity"]
        old_min = result["min_delta_pactivity"]
        old_max = result["max_delta_pactivity"]
        result["min_delta_pactivity"] = -old_max
        result["max_delta_pactivity"] = -old_min
        result["improving_count"], result["reducing_count"] = (
            result["reducing_count"],
            result["improving_count"],
        )
        result["improving_fraction"], result["reducing_fraction"] = (
            result["reducing_fraction"],
            result["improving_fraction"],
        )
        if all(f"{name}_count" in result for name in FIVE_CLASS_NAMES):
            result = reverse_five_class_statistics(result)
    elif all(f"{name}_count" in result for name in FIVE_CLASS_NAMES):
        result = attach_five_class_statistics(result)
    result["requested_direction_sign"] = sign
    return result


def _oriented_safety(items: list[dict], sign: int) -> list[dict]:
    result = []
    for source in items:
        item = dict(source)
        if sign == -1:
            item["mean_delta_pactivity"] = -item["mean_delta_pactivity"]
            item["improving_count"], item["reducing_count"] = (
                item["reducing_count"],
                item["improving_count"],
            )
            if all(f"{name}_count" in item for name in FIVE_CLASS_NAMES):
                item = reverse_five_class_statistics(item)
            mean = item["mean_delta_pactivity"]
            signal_class = five_class_name(mean)
            item["mean_five_class"] = signal_class
            item["mean_five_class_label_zh"] = FIVE_CLASS_LABELS_ZH[signal_class]
            if signal_class in {"moderate_increase", "strong_increase"}:
                item.update(
                    alert_level="关注",
                    activity_signal_zh=FIVE_CLASS_LABELS_ZH[signal_class],
                    warning_zh="按当前替换方向，该安全/代谢相关靶点活性平均增强，建议优先复核。",
                )
            elif signal_class in {"moderate_decrease", "strong_decrease"}:
                item.update(
                    alert_level="降低信号",
                    activity_signal_zh=FIVE_CLASS_LABELS_ZH[signal_class],
                    warning_zh="按当前替换方向活性平均降低，但不能据此宣称风险改善。",
                )
            else:
                item.update(
                    alert_level="不确定",
                    activity_signal_zh=FIVE_CLASS_LABELS_ZH[signal_class],
                    warning_zh="历史均值位于基本保持区间，仍需查看五分类分布和独立实验。",
                )
        result.append(item)
    return result


def _evidence_label(support: dict, settings: ServiceSettings) -> str:
    public = (
        support["pair_count"] >= settings.public_pair_count
        and support["assay_count"] >= settings.public_assay_count
        and support["target_count"] >= settings.public_target_count
        and support["context_count"] >= settings.public_context_count
    )
    external = bool(support.get("external_rule_match"))
    tier_a = int(support.get("tier_a_count") or 0)
    if public and external:
        return "共识替换"
    if public and tier_a:
        return "高证据经验替换"
    if public:
        return "公开经验替换"
    if external:
        return "外部文献规则"
    if support["pair_count"] >= 10:
        return "长尾经验替换"
    return "稀疏历史记录"


def _direction_bucket(value: float | None) -> str:
    if value is None:
        return "无数据"
    return FIVE_CLASS_LABELS_ZH[five_class_name(value)].split("（", 1)[0]


def _effect_group(stats: dict | None, settings: ServiceSettings) -> str:
    if stats is None or stats.get("mean_delta_pactivity") is None:
        return "unavailable"
    mean = float(stats["mean_delta_pactivity"])
    return five_class_name(mean)


def _environment_comparison(local: dict | None, global_effect: dict | None, level: str) -> dict:
    if local is None:
        return {
            "display_primary": "global",
            "display_primary_zh": "全局统计",
            "agreement_zh": "局部环境子集未达到统计门槛，无法比较",
            "mean_delta_difference": None,
            "rationale_zh": "保留全局统计为主，并明确局部证据不足；不能把缺失解释为不受环境影响。",
        }
    local_direction = _direction_bucket(local["mean_delta_pactivity"])
    global_direction = _direction_bucket(
        global_effect["mean_delta_pactivity"] if global_effect else None
    )
    supported = level == "exact" or (
        local["pair_count"] >= 10 and local["context_count"] >= 2
    )
    difference = (
        local["mean_delta_pactivity"] - global_effect["mean_delta_pactivity"]
        if global_effect
        else None
    )
    return {
        "display_primary": "local_environment" if supported else "global",
        "display_primary_zh": "局部环境统计" if supported else "全局统计",
        "agreement_zh": (
            f"方向一致（均为{local_direction}）"
            if local_direction == global_direction
            else f"方向不一致（局部：{local_direction}；全局：{global_direction}）"
        ),
        "mean_delta_difference": difference,
        "rationale_zh": (
            "局部环境匹配且样本达到门槛，主展示局部统计；全局结果仍作为基线并列展示。"
            if supported
            else "局部子集仍较稀疏，主展示全局统计；局部结果仅作情境化补充。"
        ),
    }


class RecommendationEngine:
    def __init__(self, repository: EvidenceRepository, settings: ServiceSettings):
        self.repository = repository
        self.settings = settings

    def analyze(self, smiles: str) -> dict:
        result = analyze_structure(smiles, max_sites=self.settings.max_sites)
        for site in result["sites"]:
            site["local_environment"] = local_environment(site["context_smiles"])
            alternatives = self.repository.context_alternatives(
                site["context_smiles"], self.settings.max_context_candidates
            )
            site["historical_fragment_count"] = len(
                [value for value in alternatives if value != site["variable_smiles"]]
            )
            global_alternatives = self.repository.fragment_alternatives(
                site["variable_smiles"], self.settings.max_context_candidates
            )
            site["global_rule_count"] = len(global_alternatives)
            site["baseline_best_pair_count"] = max(
                (item["pair_count"] for item in global_alternatives), default=0
            )
            site["baseline_best_target_count"] = max(
                (item["target_count"] for item in global_alternatives), default=0
            )
        ranked_sites = sorted(
            result["sites"],
            key=lambda site: (
                -site["historical_fragment_count"],
                -site["global_rule_count"],
                -site["baseline_best_target_count"],
                -site["baseline_best_pair_count"],
                site["cut_count"],
                site["site_id"],
            ),
        )
        for rank, site in enumerate(ranked_sites, 1):
            site["priority_rank"] = rank
            site["priority_basis_zh"] = (
                f"同环境 {site['historical_fragment_count']} 个、跨环境 "
                f"{site['global_rule_count']} 个历史候选"
            )
            site["priority_metrics"] = {
                "exact_context_candidates": site["historical_fragment_count"],
                "global_candidates": site["global_rule_count"],
                "best_pair_count": site["baseline_best_pair_count"],
                "best_target_count": site["baseline_best_target_count"],
            }
        result["sites"] = ranked_sites
        result["priority_method_zh"] = (
            "依次按同环境候选数、跨环境候选数、最佳靶点覆盖、最佳pair覆盖和切割数排序；不是模型分数。"
        )
        return result

    def custom_candidate(
        self,
        smiles: str,
        *,
        site_id: str,
        destination_fragment: str,
        target_chembl_id: str | None = None,
    ) -> dict:
        """Build one user-supplied fragment at an identified site with all evidence layers."""
        # A single prediction does not need to query historical alternatives for
        # every possible cut.  Re-fragment deterministically, then enrich only the
        # requested site; this keeps the interactive model path independent of a
        # molecule-wide evidence enumeration.
        analysis = analyze_structure(smiles, max_sites=self.settings.max_sites)
        site = next(
            (item for item in analysis["sites"] if item["site_id"] == site_id), None
        )
        if site is None:
            raise ValueError("指定的替换位点不存在")
        site["local_environment"] = local_environment(site["context_smiles"])
        destination_fragment = destination_fragment.strip()
        if not destination_fragment:
            raise ValueError("请输入目标 fragment SMILES")
        if destination_fragment == site["variable_smiles"]:
            raise ValueError("目标 fragment 与当前位点 fragment 相同")
        candidate_smiles, candidate_svg = build_candidate(
            site["context_smiles"], destination_fragment
        )
        replacement, sign = orient_replacement(
            site["variable_smiles"], destination_fragment
        )
        support = self.repository.replacement_support([replacement]).get(
            replacement,
            {
                "replacement": replacement,
                "pair_count": 0,
                "assay_count": 0,
                "target_count": 0,
                "context_count": 0,
                "tier_a_count": 0,
                "external_rule_match": 0,
                "external_rule_source": "",
            },
        )
        global_effect = _oriented_stats(
            self.repository.effect_stats([replacement]).get(replacement), sign
        )
        target_effect = _oriented_stats(
            self.repository.effect_stats([replacement], target_chembl_id).get(replacement),
            sign,
        ) if target_chembl_id else None
        family_result = self.repository.family_effect_stats(
            [replacement], target_chembl_id
        ) if target_chembl_id else {
            "group": None, "member_count": 0, "member_ids": [], "stats": {}
        }
        family_effect = _oriented_stats(
            family_result["stats"].get(replacement), sign
        )
        environment = site["local_environment"]
        local_result = self.repository.local_environment_stats(
            [
                {
                    "site_id": site_id,
                    "replacement": replacement,
                    "context_smiles": site["context_smiles"],
                    "method_version": environment["method_version"],
                    "signature_r1": environment["radii"]["1"]["signature"],
                    "signature_r2": environment["radii"]["2"]["signature"],
                    "pseudosmiles_r2": environment["radii"]["2"]["pseudosmiles"],
                    "exact_candidate": True,
                }
            ]
        ).get((site_id, replacement), {})
        local_effect = _oriented_stats(local_result.pop("effect", None), sign)
        safety = _oriented_safety(
            self.repository.safety_stats([replacement]).get(replacement, []), sign
        )
        warnings = []
        if target_chembl_id and target_effect is None:
            warnings.append("指定主靶点没有该替换的直接同 assay 记录")
        if support["pair_count"] == 0:
            warnings.append("数据库没有该 replacement 的历史 pair；模型值不能替代实验支持")
        if local_effect is None:
            warnings.append("当前 context 没有达到门槛的局部环境统计")
        return {
            "replacement_id": encode_replacement_id(replacement),
            "replacement": replacement,
            "undirected_replacement": replacement,
            "site_id": site_id,
            "source_fragment": site["variable_smiles"],
            "destination_fragment": destination_fragment,
            "context_smiles": site["context_smiles"],
            "source_molecule_smiles": analysis["canonical_smiles"],
            "source_site_svg": site["svg"],
            "candidate_smiles": candidate_smiles,
            "candidate_svg": candidate_svg,
            "candidate_origin_zh": "用户自定义片段",
            "generation_kind": "custom",
            "generator_label_zh": "用户自定义",
            "generation_sources": [
                {"id": "user_custom", "name": "用户自定义", "rank": None, "score": None, "metadata": {}}
            ],
            "direction_sign": sign,
            "evidence_label_zh": _evidence_label(support, self.settings),
            "support": support,
            "target_effect": target_effect,
            "family_effect": family_effect,
            "global_effect": global_effect,
            "family_definition": family_result["group"],
            "family_member_count": family_result["member_count"],
            "local_environment_effect": local_effect,
            "local_environment_match": local_result,
            "global_local_comparison": _environment_comparison(
                local_effect, global_effect, local_result.get("match_level", "global")
            ),
            "molecular_property_comparison": molecular_property_comparison(
                analysis["canonical_smiles"], candidate_smiles
            ),
            "safety_effects": safety,
            "safety_alert_count": sum(
                item.get("alert_level") == "关注" for item in safety
            ),
            "warnings_zh": warnings,
            "database_evidence_available": support["pair_count"] > 0,
        }

    @lru_cache(maxsize=16)
    def recommend(
        self,
        smiles: str,
        *,
        target_chembl_id: str | None = None,
        site_id: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict:
        analysis = self.analyze(smiles)
        requested_limit = min(
            limit or self.settings.default_result_limit, self.settings.max_result_limit
        )
        sites = analysis["sites"]
        if site_id:
            sites = [site for site in sites if site["site_id"] == site_id]
            if not sites:
                raise ValueError("指定的替换位点不存在")

        raw_by_key: dict[tuple[str, str], dict] = {}
        for site in sites:
            exact_alternatives = self.repository.context_alternatives(
                site["context_smiles"], self.settings.max_context_candidates
            )
            alternatives = [(value, "完全相同环境") for value in exact_alternatives]
            global_alternatives = self.repository.fragment_alternatives(
                site["variable_smiles"], self.settings.max_context_candidates
            )
            alternatives.extend(
                (item["alternative_fragment"], "跨环境同片段经验")
                for item in global_alternatives
            )
            for variable, origin in alternatives:
                if variable == site["variable_smiles"]:
                    continue
                try:
                    replacement, sign = orient_replacement(
                        site["variable_smiles"], variable
                    )
                except ValueError:
                    continue
                key = (site["site_id"], replacement)
                if key in raw_by_key and raw_by_key[key]["candidate_origin_zh"] == "完全相同环境":
                    continue
                raw_by_key[key] = {
                    "site": site,
                    "destination_fragment": variable,
                    "replacement": replacement,
                    "sign": sign,
                    "candidate_origin_zh": origin,
                }

        replacements = sorted({item["replacement"] for item in raw_by_key.values()})
        support = self.repository.replacement_support(replacements)
        eligible = [item for item in raw_by_key.values() if item["replacement"] in support]
        eligible.sort(
            key=lambda item: (
                -int(item["candidate_origin_zh"] == "完全相同环境"),
                -int(bool(support[item["replacement"]].get("external_rule_match"))),
                -support[item["replacement"]]["target_count"],
                -support[item["replacement"]]["pair_count"],
                item["replacement"],
            )
        )
        # A molecule-wide request must expose every supported site instead of allowing
        # a few evidence-rich sites to consume the whole first page.  Site-specific
        # requests are ordinary pages over that site's evidence-ranked alternatives.
        if site_id:
            pool_start = min(offset, len(eligible))
            pool_end = min(pool_start + requested_limit, len(eligible))
            stats_pool = eligible[pool_start:pool_end]
        else:
            pool_start = 0
            pool_end = len(eligible)
            pool_limit = max(requested_limit * 4, requested_limit)
            eligible_by_site: dict[str, list[dict]] = defaultdict(list)
            for item in eligible:
                eligible_by_site[item["site"]["site_id"]].append(item)
            stats_pool = []
            row_index = 0
            ordered_site_ids = [
                site["site_id"]
                for site in analysis["sites"]
                if eligible_by_site.get(site["site_id"])
            ]
            while len(stats_pool) < pool_limit:
                added = False
                for candidate_site_id in ordered_site_ids:
                    rows = eligible_by_site[candidate_site_id]
                    if row_index < len(rows):
                        stats_pool.append(rows[row_index])
                        added = True
                        if len(stats_pool) >= pool_limit:
                            break
                if not added:
                    break
                row_index += 1
        pool_replacements = sorted({item["replacement"] for item in stats_pool})
        local_stats = self.repository.local_environment_stats(
            [
                {
                    "site_id": item["site"]["site_id"],
                    "replacement": item["replacement"],
                    "context_smiles": item["site"]["context_smiles"],
                    "method_version": item["site"]["local_environment"]["method_version"],
                    "signature_r1": item["site"]["local_environment"]["radii"]["1"]["signature"],
                    "signature_r2": item["site"]["local_environment"]["radii"]["2"]["signature"],
                    "pseudosmiles_r2": item["site"]["local_environment"]["radii"]["2"]["pseudosmiles"],
                    "exact_candidate": item["candidate_origin_zh"] == "完全相同环境",
                }
                for item in stats_pool
            ]
        )
        global_stats = self.repository.effect_stats(pool_replacements)
        target_stats = (
            self.repository.effect_stats(pool_replacements, target_chembl_id)
            if target_chembl_id
            else {}
        )
        family_result = (
            self.repository.family_effect_stats(pool_replacements, target_chembl_id)
            if target_chembl_id
            else {"group": None, "member_count": 0, "member_ids": [], "stats": {}}
        )
        family_stats = family_result["stats"]
        safety_stats = self.repository.safety_stats(pool_replacements)

        candidates = []
        seen_products: set[tuple[str, str]] = set()
        for item in stats_pool:
            try:
                candidate_smiles, candidate_svg = build_candidate(
                    item["site"]["context_smiles"], item["destination_fragment"]
                )
            except (ValueError, RuntimeError):
                continue
            product_key = (item["site"]["site_id"], candidate_smiles)
            if product_key in seen_products:
                continue
            seen_products.add(product_key)
            replacement = item["replacement"]
            evidence = support[replacement]
            oriented_global = _oriented_stats(global_stats.get(replacement), item["sign"])
            oriented_target = _oriented_stats(target_stats.get(replacement), item["sign"])
            oriented_family = _oriented_stats(family_stats.get(replacement), item["sign"])
            environment_match = dict(
                local_stats.get(
                    (item["site"]["site_id"], replacement),
                    {
                        "match_level": "exact" if item["candidate_origin_zh"] == "完全相同环境" else "global",
                        "match_score": 1.0 if item["candidate_origin_zh"] == "完全相同环境" else 0.0,
                        "effect": None,
                        "statistics_available": False,
                    },
                )
            )
            oriented_local = _oriented_stats(environment_match.pop("effect", None), item["sign"])
            comparison = _environment_comparison(
                oriented_local, oriented_global, environment_match["match_level"]
            )
            safety = _oriented_safety(safety_stats.get(replacement, []), item["sign"])
            warnings = []
            if target_chembl_id and oriented_target is None:
                warnings.append("指定主靶点没有该替换的直接同 assay 记录")
            if evidence["target_count"] < self.settings.public_target_count:
                warnings.append("跨靶点覆盖低于默认公开经验门槛")
            if not safety:
                warnings.append("当前安全靶点面板中没有历史记录，不能解释为无风险")
            if oriented_local is None:
                warnings.append("局部环境一致子集未达到每个精确环境至少 5 pair 的统计门槛")
            structure_level_label = {
                "exact": "完整 context 完全一致",
                "radius_2": "连接点半径 2 局部环境一致",
                "radius_1": "连接点半径 1 局部环境一致",
                "global": "仅有跨环境全局经验",
            }.get(environment_match["match_level"], "局部环境不可判定")
            statistics_level_label = {
                "exact": "完整 context",
                "radius_2": "连接点半径 2",
                "radius_1": "连接点半径 1",
            }.get(environment_match.get("statistics_match_level"), "无可用局部统计")
            evidence_basis = [
                {
                    "type": "structure",
                    "title_zh": "结构可实施性",
                    "basis_zh": f"RDKit 断键与重建成功；结构匹配为{structure_level_label}。",
                    "meaning_zh": "说明该替换能在当前连接点生成有效结构，环境越接近，历史迁移的可比性通常越高。",
                },
                {
                    "type": "same_assay",
                    "title_zh": "活性证据",
                    "basis_zh": f"全局汇总 {evidence['pair_count']} 个同 assay pair、{evidence['target_count']} 个靶点。",
                    "meaning_zh": "同一 assay 内成对比较降低了跨实验量纲差异，但不是随机对照实验，也不是模型预测。",
                },
                {
                    "type": "local_environment",
                    "title_zh": "局部环境证据",
                    "basis_zh": (
                        f"统计按{statistics_level_label}聚合；局部统计 {oriented_local['pair_count']} pair、"
                        f"{oriented_local['context_count']} 个 context。"
                        if oriented_local
                        else f"结构匹配为{structure_level_label}；可靠局部统计子集暂无足量记录。"
                    ),
                    "meaning_zh": comparison["rationale_zh"],
                },
                {
                    "type": "safety",
                    "title_zh": "安全性边界",
                    "basis_zh": f"38 个预设安全/代谢靶点面板中命中 {len(safety)} 个，增强警示 {sum(x.get('alert_level') == '关注' for x in safety)} 个。",
                    "meaning_zh": "有记录时提示需要复核；无记录仅表示数据缺失，不能视为安全。",
                },
            ]
            candidates.append(
                {
                    "replacement_id": encode_replacement_id(replacement),
                    "replacement": replacement,
                    "site_id": item["site"]["site_id"],
                    "source_fragment": item["site"]["variable_smiles"],
                    "destination_fragment": item["destination_fragment"],
                    "context_smiles": item["site"]["context_smiles"],
                    "target_chembl_id": target_chembl_id,
                    "source_molecule_smiles": analysis["canonical_smiles"],
                    "source_site_svg": item["site"]["svg"],
                    "candidate_smiles": candidate_smiles,
                    "candidate_svg": candidate_svg,
                    "candidate_origin_zh": item["candidate_origin_zh"],
                    "generation_kind": "rule",
                    "generator_label_zh": "规则生成",
                    "generation_sources": [
                        {
                            "id": "rule_engine",
                            "name": "规则生成",
                            "rank": None,
                            "score": None,
                            "metadata": {"rule_origin_zh": item["candidate_origin_zh"]},
                        }
                    ],
                    "direction_sign": item["sign"],
                    "evidence_label_zh": _evidence_label(evidence, self.settings),
                    "support": evidence,
                    "global_effect": oriented_global,
                    "local_environment_effect": oriented_local,
                    "local_environment_match": environment_match,
                    "global_local_comparison": comparison,
                    "target_effect": oriented_target,
                    "family_effect": oriented_family,
                    "effect_group_by_scope": {
                        "target": _effect_group(oriented_target, self.settings),
                        "family": _effect_group(oriented_family, self.settings),
                        "global": _effect_group(oriented_global, self.settings),
                    },
                    "molecular_property_comparison": molecular_property_comparison(
                        analysis["canonical_smiles"], candidate_smiles
                    ),
                    "safety_effects": safety,
                    "warnings_zh": warnings,
                    "evidence_basis": evidence_basis,
                    "meaning_zh": (
                        f"该候选的结构匹配属于“{structure_level_label}”。"
                        + (
                            f"局部统计使用“{statistics_level_label}”范围。"
                            if oriented_local
                            else "当前没有达到门槛的局部统计。"
                        )
                        + f"{comparison['agreement_zh']}；推荐用于确定下一轮合成与实验优先级，"
                        "不能直接证明疗效、安全性或因果关系。"
                    ),
                }
            )

        def rank(candidate: dict) -> tuple:
            target = candidate["target_effect"]
            evidence = candidate["support"]
            return (
                -candidate["local_environment_match"]["match_score"],
                0 if target else 1,
                -(target["pair_count"] if target else 0),
                -int(candidate["evidence_label_zh"] == "共识替换"),
                -evidence["target_count"],
                -evidence["pair_count"],
                candidate["replacement"],
            )

        candidates.sort(key=rank)
        for priority_rank, candidate in enumerate(candidates, 1):
            candidate["priority_rank"] = priority_rank
            target_effect = candidate["target_effect"]
            if target_effect:
                candidate["priority_basis_zh"] = (
                    f"主靶点直接同assay证据 {target_effect['pair_count']} pair；"
                    f"结构匹配 {candidate['local_environment_match']['match_level']}；"
                    f"局部统计 {candidate['local_environment_match'].get('statistics_match_level') or '不足'}"
                )
            elif candidate["local_environment_match"]["match_level"] == "exact":
                candidate["priority_basis_zh"] = "完全相同结构环境的历史替换"
            elif candidate["local_environment_match"]["match_level"] in {"radius_2", "radius_1"}:
                candidate["priority_basis_zh"] = (
                    f"局部环境 {candidate['local_environment_match']['match_level'].replace('_', ' ')} 一致，"
                    "优先于仅跨环境的全局经验"
                )
            elif candidate["evidence_label_zh"] == "共识替换":
                candidate["priority_basis_zh"] = "数据经验与外部规则一致"
            else:
                candidate["priority_basis_zh"] = (
                    f"跨 {candidate['support']['target_count']} 个靶点、"
                    f"{candidate['support']['pair_count']} 个pair的历史覆盖"
                )
            candidate["safety_alert_count"] = sum(
                item.get("alert_level") == "关注"
                for item in candidate["safety_effects"]
            )

        effect_group_order = {
            "strong_increase": 0,
            "moderate_increase": 1,
            "conserved": 2,
            "moderate_decrease": 3,
            "strong_decrease": 4,
            "unavailable": 5,
        }
        for scope, field in (
            ("target", "target_effect"),
            ("family", "family_effect"),
            ("global", "global_effect"),
        ):
            grouped: dict[str, list[dict]] = defaultdict(list)
            for candidate in candidates:
                grouped[candidate["effect_group_by_scope"][scope]].append(candidate)
            for group, rows in grouped.items():
                def group_rank_key(candidate: dict) -> tuple:
                    stats = candidate[field]
                    if stats is None:
                        return (1, 0, candidate["priority_rank"])
                    mean = float(stats["mean_delta_pactivity"])
                    primary = (
                        -mean if group.endswith("increase")
                        else mean if group.endswith("decrease")
                        else abs(mean)
                    )
                    return (0, primary, -int(stats.get("pair_count") or 0), candidate["priority_rank"])

                rows.sort(key=group_rank_key)
                for group_rank, candidate in enumerate(rows, 1):
                    candidate.setdefault("effect_rank_by_scope", {})[scope] = group_rank
            for candidate in candidates:
                candidate["effect_sort_key_by_scope"] = {
                    name: effect_group_order[candidate["effect_group_by_scope"][name]]
                    for name in ("target", "family", "global")
                }

        site_metrics: dict[str, dict] = {}
        for site in sites:
            site_items = [
                item for item in eligible if item["site"]["site_id"] == site["site_id"]
            ]
            site_candidates = [
                candidate
                for candidate in candidates
                if candidate["site_id"] == site["site_id"]
            ]
            direct = [candidate for candidate in site_candidates if candidate["target_effect"]]
            site_metrics[site["site_id"]] = {
                "direct_target_candidates": len(direct),
                "best_target_pair_count": max(
                    (candidate["target_effect"]["pair_count"] for candidate in direct),
                    default=0,
                ),
                "exact_context_candidates": sum(
                    item["candidate_origin_zh"] == "完全相同环境" for item in site_items
                ),
                "supported_candidates": len(site_items),
                "public_candidates": sum(
                    support[item["replacement"]]["pair_count"]
                    >= self.settings.public_pair_count
                    and support[item["replacement"]]["target_count"]
                    >= self.settings.public_target_count
                    for item in site_items
                ),
                "best_global_target_count": max(
                    (support[item["replacement"]]["target_count"] for item in site_items),
                    default=0,
                ),
                "best_global_pair_count": max(
                    (support[item["replacement"]]["pair_count"] for item in site_items),
                    default=0,
                ),
            }
        ranked_analysis_sites = sorted(
            analysis["sites"],
            key=lambda site: (
                -site_metrics.get(site["site_id"], {}).get("direct_target_candidates", 0),
                -site_metrics.get(site["site_id"], {}).get("best_target_pair_count", 0),
                -site_metrics.get(site["site_id"], {}).get("exact_context_candidates", 0),
                -site_metrics.get(site["site_id"], {}).get("public_candidates", 0),
                -site_metrics.get(site["site_id"], {}).get("best_global_target_count", 0),
                -site_metrics.get(site["site_id"], {}).get("best_global_pair_count", 0),
                site["cut_count"],
                site["site_id"],
            ),
        )
        for site_rank, site in enumerate(ranked_analysis_sites, 1):
            metric = site_metrics.get(site["site_id"])
            if metric:
                site["priority_rank"] = site_rank
                site["priority_metrics"] = metric
                site["priority_basis_zh"] = (
                    f"主靶点直接候选 {metric['direct_target_candidates']} 个；"
                    f"同环境 {metric['exact_context_candidates']} 个；"
                    f"有支持候选 {metric['supported_candidates']} 个"
                )
        analysis["sites"] = ranked_analysis_sites
        analysis["priority_method_zh"] = (
            "位点依次按主靶点直接候选、主靶点pair、同环境候选、公开候选及跨靶点覆盖排序；不是模型预测。"
        )

        if site_id:
            candidates = candidates[:requested_limit]
        else:
            # Preserve one best successfully built molecule per site, then fill the
            # remaining response slots with the normal evidence ranking.
            represented_sites: set[str] = set()
            balanced_candidates: list[dict] = []
            for candidate in candidates:
                if candidate["site_id"] not in represented_sites:
                    represented_sites.add(candidate["site_id"])
                    balanced_candidates.append(candidate)
            selected_keys = {
                (candidate["site_id"], candidate["candidate_smiles"])
                for candidate in balanced_candidates
            }
            for candidate in candidates:
                key = (candidate["site_id"], candidate["candidate_smiles"])
                if key not in selected_keys:
                    balanced_candidates.append(candidate)
                    selected_keys.add(key)
                if len(balanced_candidates) >= requested_limit:
                    break
            candidates = balanced_candidates[:requested_limit]
        by_site: dict[str, int] = defaultdict(int)
        for candidate in candidates:
            by_site[candidate["site_id"]] += 1
        target = self.repository.target(target_chembl_id) if target_chembl_id else None
        return {
            "mode": "有主靶点" if target_chembl_id else "无主靶点",
            "target": target,
            "evidence_hierarchy": {
                "default_scope": "target" if target else "global",
                "available_scopes": ["target", "family", "global"] if target else ["global"],
                "family": family_result["group"],
                "family_member_count": family_result["member_count"],
                "interpretation_zh": (
                    "按指定靶点直接证据、同家族汇总、所有靶点全局统计依次降级；每层独立分类和排序。"
                    if target
                    else "未提供靶点，仅使用所有靶点的全局历史统计分类和排序。"
                ),
            },
            "analysis": analysis,
            "candidate_count": len(candidates),
            "candidate_total_supported": len(eligible),
            "candidate_page": {
                "site_id": site_id,
                "offset": pool_start,
                "next_offset": pool_end,
                "limit": requested_limit,
                "has_more": bool(site_id and pool_end < len(eligible)),
            },
            "candidate_count_by_site": dict(by_site),
            "candidate_count_by_site_available": {
                key: value["supported_candidates"] for key, value in site_metrics.items()
            },
            "ranking_method_zh": (
                "候选依次按局部环境一致性（完整context、半径2、半径1、全局）、"
                "主靶点直接同assay证据、共识规则、靶点覆盖和pair覆盖排序；不是模型分数。"
            ),
            "local_environment_subset": self.repository.local_environment_metadata(),
            "candidates": candidates,
            "claim_boundary_zh": (
                "结果来自历史同 assay 数据和经验规则，不是模型预测；"
                "无记录表示不可判定，不表示无风险。"
            ),
        }
