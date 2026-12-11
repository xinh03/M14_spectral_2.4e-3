#!/usr/bin/env python3
"""Build the AdamW-vs-new-optimizer comparison tables from cold eval JSONs.

Outputs markdown with regression, classification and ranking metrics
(new NDCG@3 with min_size=10) averaged over seeds 42/1234.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "repro-m14/train"

GROUPS = {
    "hybrid": {
        "AdamW": ["m14-b5-hybrid-hopmorgan-ligunity-contactmdn-seed{seed}-e80"],
        "Muon 9e-3 (early)": ["m14-b5-hybrid-seed{seed}-e80-muon-hopmorgan-ligunity-contactmdn"],
        "Muon 3e-3 (80ep)": ["m14-b5-hybrid-seed{seed}-e80-muon-lr10-hopmorgan-ligunity-contactmdn"],
        "Spectral 2.4e-3": ["m14-b5-hybrid-seed{seed}-e80-block_adam_spectral-hopmorgan-ligunity-contactmdn"],
        "RMS 3e-4 (发散)": ["m14-b5-hybrid-seed{seed}-e80-block_adam_rms-hopmorgan-ligunity-contactmdn"],
        "RMS 3e-5 (80ep)": ["m14-b5-hybrid-seed{seed}-e80-block_adam_rms-lr01-hopmorgan-ligunity-contactmdn"],
    },
    "baseline": {
        "AdamW": ["m14-b5-baseline-seed{seed}-e80-b8192-20261202"],
        "Muon 9e-3 (early)": ["m14-b5-baseline-seed{seed}-e80-muon-b"],
        "Muon 3e-3 (80ep)": ["m14-b5-baseline-seed{seed}-e80-muon-lr10"],
        "Spectral 2.4e-3": ["m14-b5-baseline-seed{seed}-e80-block_adam_spectral"],
        "RMS 3e-4 (发散)": ["m14-b5-baseline-seed{seed}-e80-block_adam_rms-b"],
        "RMS 3e-5 (80ep)": ["m14-b5-baseline-seed{seed}-e80-block_adam_rms-lr01"],
    },
}

METRICS = [
    ("回归", "R²", "r2", "{:+.4f}"),
    ("回归", "MAE", "mae", "{:.4f}"),
    ("回归", "Spearman", "spearman", "{:+.4f}"),
    ("回归", "Pearson", "pearson", "{:+.4f}"),
    ("回归", "target-macro R²", "target_macro_r2", "{:+.4f}"),
    ("回归", "cluster-macro R²", "cluster_macro_r2", "{:+.4f}"),
    ("分类", "5-class Acc", "five_class_accuracy", "{:.4f}"),
    ("分类", "macro-F1", "five_class_macro_f1", "{:.4f}"),
    ("分类", "ordinal MAE", "five_class_ordinal_mae", "{:.4f}"),
    ("分类", "macro-AUROC", "five_class_macro_auroc", "{:.4f}"),
    ("分类", "NLL", "five_class_nll", "{:.4f}"),
    ("分类", "Brier", "five_class_brier", "{:.4f}"),
    ("排序", "new NDCG@3 (ms10)", "new_ndcg@3", "{:.4f}"),
    ("排序", "new NDCG@3 lift", "new_ndcg@3_lift", "{:+.4f}"),
    ("排序", "lift capture ratio", "new_ndcg@3_capture_ratio", "{:+.4f}"),
    ("排序", "old NDCG@3 (ms20)", "old_ndcg@3", "{:.4f}"),
]


def find(pattern: str, seed: int):
    for candidate in RUNS.glob(pattern.format(seed=seed) + "*"):
        path = candidate / "eval_test/full116/cold_test_full_metrics.json"
        if path.exists():
            return json.loads(path.read_text()), candidate.name
    return None, None


def stat(values):
    values = [v for v in values if isinstance(v, (int, float)) and v == v]
    if not values:
        return None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, var ** 0.5


def main() -> int:
    lines = ["# AdamW vs 新优化器：全面 cold 指标（cold-116，seeds 42/1234）", ""]
    for task, groups in GROUPS.items():
        lines.append(f"## {'M14-hop+LigUnity+Contact-MDN' if task == 'hybrid' else '纯 M14-B5'}")
        lines.append("")
        header = "| 指标 | " + " | ".join(groups) + " |"
        sep = "|---|" + "---:|" * len(groups)
        lines += [header, sep]
        rows = {}
        seeds = {}
        for name, patterns in groups.items():
            payloads = []
            for seed in (42, 1234):
                payload, run_name = find(patterns[0], seed)
                if payload is not None:
                    payloads.append(payload)
                    seeds.setdefault(name, []).append((seed, run_name))
            rows[name] = payloads
        for group, label, key, fmt in METRICS:
            cells = []
            for name in groups:
                values = [m.get(key) for m in rows[name]]
                values = [v for v in values if isinstance(v, (int, float)) and v == v]
                if not values:
                    cells.append("—")
                    continue
                mean, sd = stat(values)
                cells.append(f"{fmt.format(mean)} ± {sd:.4f}" if len(values) > 1 else fmt.format(mean))
            lines.append(f"| {group} · {label} | " + " | ".join(cells) + " |")
        lines.append("")
        for name in groups:
            for seed, run_name in seeds.get(name, []):
                payload, _ = find(groups[name][0], seed)
                ci = ""
                if payload and payload.get("new_ndcg@3_ci_low") is not None:
                    ci = f", lift CI [{payload['new_ndcg@3_ci_low']:+.4f}, {payload['new_ndcg@3_ci_high']:+.4f}]"
                lines.append(f"- {name} seed{seed}: `{run_name}`{ci}")
        lines.append("")
    out = REPO / "experiments/contact_mdn/OPTIMIZER_STUDY_FULL_METRICS_ZH.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
