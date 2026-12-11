from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chembl import (
    aggregate_assay_compounds,
    aggregate_target_compounds,
    curate_chembl_activities,
)
from .config import PipelineConfig
from .exporting import export_all
from .manifest import build_raw_manifest, write_manifest
from .mining import build_assay_pairs, build_fragment_index, build_target_pairs
from .reporting import build_replacement_summary, write_results
from .rule_filtering import build_and_export_rule_subsets
from .validation import validate_workspace, write_validation
from .workspace import connect_workspace


def _print(value) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine assay- and target-level bioisostere candidate pairs from ChEMBL"
    )
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--workspace", default="data/interim/bioisostere_workspace.sqlite")
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest")
    manifest.add_argument("--raw-dir", default="data/raw/chembl_37")
    manifest.add_argument("--output", default="data/raw/chembl_37/manifest.json")
    curate = sub.add_parser("curate")
    curate.add_argument("--chembl-db", default="data/raw/chembl_37/chembl_37.db")
    sub.add_parser("aggregate-assay")
    fragment = sub.add_parser("fragment")
    fragment.add_argument(
        "--resume", action="store_true", help="continue from the last committed molecule"
    )
    sub.add_parser("pair-assay")
    sub.add_parser("aggregate-target")
    sub.add_parser("pair-target")
    summarize = sub.add_parser("summarize")
    summarize.add_argument("--results", default="results/dataset_profile.json")
    export = sub.add_parser("export")
    export.add_argument("--output-dir", default="data/processed")
    validate = sub.add_parser("validate")
    validate.add_argument("--output", default="results/validation_report.json")
    rule_subsets = sub.add_parser("rule-subsets")
    rule_subsets.add_argument(
        "--rules",
        default="literature/resources/nebula/Reaction_Fsp3-rich.csv",
    )
    rule_subsets.add_argument("--output-dir", default="data/processed")
    run = sub.add_parser("run-all")
    run.add_argument("--chembl-db", default="data/raw/chembl_37/chembl_37.db")
    run.add_argument("--output-dir", default="data/processed")
    run.add_argument("--results", default="results/dataset_profile.json")
    run.add_argument("--validation", default="results/validation_report.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig.from_json(args.config)
    if args.command == "manifest":
        manifest = build_raw_manifest(args.raw_dir)
        write_manifest(manifest, args.output)
        _print(manifest)
        return 0
    workspace = connect_workspace(args.workspace)
    if args.command == "curate":
        _print(curate_chembl_activities(args.chembl_db, workspace, config))
    elif args.command == "aggregate-assay":
        _print({"rows": aggregate_assay_compounds(workspace, config)})
    elif args.command == "fragment":
        _print(build_fragment_index(workspace, config, resume=args.resume))
    elif args.command == "pair-assay":
        _print(build_assay_pairs(workspace, config))
    elif args.command == "aggregate-target":
        _print({"rows": aggregate_target_compounds(workspace, config)})
    elif args.command == "pair-target":
        _print(build_target_pairs(workspace, config))
    elif args.command == "summarize":
        build_replacement_summary(workspace)
        _print(write_results(workspace, args.results))
    elif args.command == "export":
        _print(export_all(workspace, args.output_dir, batch_size=config.batch_size))
    elif args.command == "validate":
        report = validate_workspace(workspace, config)
        write_validation(report, args.output)
        _print(report)
        return 0 if report["passed"] else 2
    elif args.command == "rule-subsets":
        _print(
            build_and_export_rule_subsets(
                workspace,
                args.rules,
                args.output_dir,
                batch_size=config.batch_size,
            )
        )
    elif args.command == "run-all":
        progress = {}
        progress["curate"] = curate_chembl_activities(args.chembl_db, workspace, config)
        progress["aggregate_assay"] = aggregate_assay_compounds(workspace, config)
        progress["fragment"] = build_fragment_index(workspace, config)
        progress["pair_assay"] = build_assay_pairs(workspace, config)
        progress["aggregate_target"] = aggregate_target_compounds(workspace, config)
        progress["pair_target"] = build_target_pairs(workspace, config)
        progress["replacement_summary"] = build_replacement_summary(workspace)
        progress["results"] = write_results(workspace, args.results)
        progress["exports"] = export_all(
            workspace, args.output_dir, batch_size=config.batch_size
        )
        report = validate_workspace(workspace, config)
        write_validation(report, args.validation)
        progress["validation"] = report
        _print(progress)
        return 0 if report["passed"] else 2
    workspace.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
