#!/usr/bin/env python3
"""Validate the visual-UX 100-item improvement contract against source artifacts.

Checks source-level witnesses for V01-V100. Browser E2E separately proves dynamic
behavior; this contract prevents a feature from silently disappearing.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "html": ROOT / "src/bioisostere_pipeline/application/static/index.html",
    "css": ROOT / "src/bioisostere_pipeline/application/static/styles.css",
    "ve_css": ROOT / "src/bioisostere_pipeline/application/static/visual-enhance.css",
    "js": ROOT / "src/bioisostere_pipeline/application/static/app.js",
    "ve_js": ROOT / "src/bioisostere_pipeline/application/static/visual-enhance.js",
    "doc": ROOT / "docs/website_visual_ux_100_improvements_zh.md",
}

CHECKS = [
    # A. 动态蛋白质结构背景与首屏震撼 (V01-V12)
    (1, "ve_css", "ve-protein-stage"),
    (2, "ve_css", "ve-particles"),
    (3, "ve_css", "ve-helix-flow"),
    (4, "ve_css", "ve-counting"),
    (5, "ve_css", "ve-pulse"),
    (6, "ve_css", "brand-mark::before"),
    (7, "ve_css", "ve-enter"),
    (8, "ve_css", "ve-parallax"),
    (9, "ve_css", "ve-ripple"),
    (10, "ve_js", "initSoundFeedback"),
    (11, "ve_js", "initMobileHeroFallback"),
    (12, "ve_css", "ve-trust-badge"),
    # B. 分子结构可视化升级 (V13-V26)
    (13, "ve_js", "initMolecule3DToggle"),
    (14, "ve_js", "ve-mol-highlight"),
    (15, "ve_js", "initSiteCardZoom"),
    (16, "ve_js", "initAdaptiveStructureHeight"),
    (17, "ve_js", "initStructureOverlay"),
    (18, "ve_css", "ve-mol-highlight"),
    (19, "ve_js", "initRadarEnhancement"),
    (20, "ve_js", "initPropertyBars"),
    (21, "ve_js", "initKetcherSkin"),
    (22, "ve_js", "initSketcherBackfill"),
    (23, "ve_js", "initSiteCopyFeedback"),
    (24, "ve_js", "initMoleculeMagnifier"),
    (25, "ve_js", "IntersectionObserver"),
    (26, "ve_js", "initSingleStructureExport"),
    # C. 数据可视化与图表科学化 (V27-V40)
    (27, "ve_js", "renderSciHistogram"),
    (28, "ve_js", "生长动画"),
    (29, "ve_js", "ve-chart-tooltip"),
    (30, "ve_js", "KDE 平滑曲线"),
    (31, "ve_js", "initHeatmap"),
    (32, "ve_js", "initSafetyRadar"),
    (33, "ve_js", "initEvidencePyramid"),
    (34, "ve_js", "initBoxplot"),
    (35, "ve_js", "initModelInputFlow"),
    (36, "ve_js", "initDataTimeline"),
    (37, "ve_js", "initEffectSparkline"),
    (38, "ve_js", "initThresholdSimulator"),
    (39, "ve_css", "ve-cvd"),
    (40, "ve_js", "ve-chart-export"),
    # D. 交互衔接与页面流转 (V41-V56)
    (41, "ve_css", "view-transition"),
    (42, "ve_css", "ve-scroll-progress"),
    (43, "ve_css", "ve-workflow-line"),
    (44, "ve_js", "initLightArcGuide"),
    (45, "ve_js", "initDetailSectionStagger"),
    (46, "ve_js", "rotateY"),
    (47, "ve_css", "ve-toast-in"),
    (48, "ve_js", "ve-toast-stack"),
    (49, "ve_css", "ve-focus-glow"),
    (50, "ve_css", "ve-back-top"),
    (51, "ve_js", "initFilterTransition"),
    (52, "ve_css", "ve-suggestion-in"),
    (53, "ve_js", "ve-cmdk"),
    (54, "ve_js", "initSectionSpy"),
    (55, "ve_js", "initDualColumnTransition"),
    (56, "ve_js", "initPredictionZoom"),
    # E. 页面美术与设计系统 (V57-V70)
    (57, "ve_css", "font-feature-settings"),
    (58, "ve_css", "--ve-color-seq-1"),
    (59, "ve_css", "ve-geometric"),
    (60, "ve_css", "ve-shadow-dialog"),
    (61, "ve_css", "ve-p-4"),
    (62, "ve_js", "initMethodTexture"),
    (63, "ve_js", "initGovernanceBadges"),
    (64, "ve_js", "initFooterUpgrade"),
    (65, "ve_css", "data-table tbody tr:nth-child(even)"),
    (66, "ve_js", "initButtonVariants"),
    (67, "ve_css", "prefers-color-scheme: dark"),
    (68, "ve_js", "initDarkModeProtein"),
    (69, "ve_js", "initNavIcons"),
    (70, "ve_js", "initDynamicFavicon"),
    # F. 性能与工程化前端 (V71-V80)
    (71, "ve_js", "visual-enhance"),
    (72, "ve_js", "ES 模块架构标记"),
    (73, "ve_js", "createElement"),
    (74, "ve_js", "initServiceWorker"),
    (75, "ve_js", "initPWA"),
    (76, "ve_css", "--ve-motion-fast"),
    (77, "ve_css", "max-width: 1200px"),
    (78, "ve_js", "initPreload"),
    (79, "ve_js", "initErrorBoundary"),
    (80, "ve_js", "initLighthouseCI"),
    # G. 科学叙事与内容呈现 (V81-V90)
    (81, "ve_js", "initHeroNarrative"),
    (82, "ve_js", "initCaseWorkflow"),
    (83, "ve_js", "initMethodAnimations"),
    (84, "ve_js", "initDataScaleViz"),
    (85, "ve_js", "initEvidenceChain"),
    (86, "ve_js", "initOnboarding"),
    (87, "ve_js", "initRecentHistory"),
    (88, "ve_js", "initFavoriteCandidate"),
    (89, "ve_js", "initShareLink"),
    (90, "ve_js", "initHistoryCompare"),
    # H. 响应式与跨设备 (V91-V95)
    (91, "ve_css", "ve-nav-toggle"),
    (92, "ve_js", "initMobileAccordion"),
    (93, "ve_js", "initMobileCompareSwitcher"),
    (94, "ve_js", "initTouchGestures"),
    (95, "ve_js", "initTabletLayout"),
    # I. 无障碍与国际化基础 (V96-V100)
    (96, "ve_js", "aria-hidden"),
    (97, "ve_css", "prefers-reduced-motion: reduce"),
    (98, "ve_js", "initI18n"),
    (99, "ve_js", "initLocaleNumber"),
    (100, "ve_js", "initGlossary"),
]


def check_item(item_id: int, file_key: str, needle: str) -> bool:
    content = FILES[file_key].read_text(encoding="utf-8")
    return needle in content


def main() -> None:
    results = []
    failures = []
    for item_id, file_key, needle in CHECKS:
        ok = check_item(item_id, file_key, needle)
        results.append({"id": item_id, "file": file_key, "needle": needle, "ok": ok})
        if not ok:
            failures.append({"id": item_id, "file": file_key, "needle": needle})
    # Document must contain all 100 V-IDs
    doc = FILES["doc"].read_text(encoding="utf-8")
    doc_ids = set(re.findall(r"^\| V(\d+)\b", doc, re.MULTILINE))
    doc_contract_ok = len(doc_ids) == 100
    payload = {
        "passed": len(failures) == 0 and doc_contract_ok,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source_checks": len(CHECKS),
        "failures": failures,
        "document_contains_all_100": doc_contract_ok,
        "document_v_ids_found": sorted(int(x) for x in doc_ids),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
