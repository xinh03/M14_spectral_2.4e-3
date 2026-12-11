"""One-process adapters for third-party generators.

The web service starts this module as a subprocess.  This keeps optional vendor
imports, GPU memory, global RDKit settings, and upstream stdout out of FastAPI.
Input and output are one JSON document on stdin/stdout.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from ..chemistry import reconstruct_with_highlight
from .catalog import CODE_ROOT, DATA_ROOT
from .decomposition import canonical_molecule


RDLogger.DisableLog("rdApp.*")


def _vendor(name: str) -> Path:
    return CODE_ROOT / "vendor" / name


def _add_path(path: Path) -> None:
    value = str(path.resolve())
    if value not in sys.path:
        sys.path.insert(0, value)


def run_mmpdb(payload: dict) -> list[dict]:
    _add_path(_vendor("mmpdb"))
    generation_site = CODE_ROOT / "envs/generation-cpu/lib/python3.13/site-packages"
    _add_path(generation_site)
    from click.testing import CliRunner
    from mmpdblib.cli import main as mmpdb_main

    result = CliRunner().invoke(
        mmpdb_main,
        [
            "transform", str(DATA_ROOT / "train_molecules.mmpdb"),
            "--smiles", payload["smiles"], "--no-properties", "--jobs", "1",
            "--max-variable-size", "12",
        ],
    )
    if result.exit_code:
        raise RuntimeError(f"mmpdb transform failed: {result.exception or result.output[-500:]}")
    rows = []
    for line in result.output.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) >= 2:
            rows.append({"smiles": fields[1], "raw_rank": int(fields[0])})
    return rows[: max(100, int(payload["limit"]) * 40)]


def run_crem(payload: dict) -> list[dict]:
    _add_path(_vendor("crem"))
    from crem.crem import mutate_mol

    molecule = Chem.MolFromSmiles(payload["smiles"])
    limit = max(80, int(payload["limit"]) * 20)
    generated = itertools.islice(
        mutate_mol(
            molecule,
            db_name=str(DATA_ROOT / "train_molecules.crem.db"),
            radius=3, min_size=0, max_size=12, min_inc=-3, max_inc=3,
            return_mol=False,
        ),
        limit,
    )
    rows = []
    for rank, item in enumerate(generated, 1):
        smiles = item if isinstance(item, str) else str(item[0])
        rows.append({"smiles": smiles, "raw_rank": rank})
    return rows


def run_nebula(payload: dict) -> list[dict]:
    import pandas as pd

    _add_path(_vendor("nebula"))
    from reaction import count_heavy_atoms, get_heavy_atom_difference

    molecule = Chem.MolFromSmiles(payload["smiles"])
    input_heavy = count_heavy_atoms(molecule)
    reactions = pd.read_csv(_vendor("nebula") / "Reaction_Fsp3-rich.csv", encoding="latin-1")
    rows, seen = [], set()
    maximum = max(80, int(payload["limit"]) * 20)
    for smarts in reactions["smarts_reaction"].astype(str):
        try:
            reaction = AllChem.ReactionFromSmarts(smarts)
            reaction.Initialize()
            products = reaction.RunReactants((molecule,))
            expected_difference = abs(get_heavy_atom_difference(smarts))
        except Exception:
            continue
        for product_set in products:
            for product in product_set:
                try:
                    Chem.SanitizeMol(product)
                    if abs(count_heavy_atoms(product) - input_heavy) > expected_difference:
                        continue
                    smiles = Chem.MolToSmiles(product, canonical=True, isomericSmiles=True)
                except Exception:
                    continue
                if smiles in seen:
                    continue
                seen.add(smiles)
                rows.append({"smiles": smiles, "raw_rank": len(rows) + 1, "reaction_smarts": smarts})
                if len(rows) >= maximum:
                    return rows
    return rows


def run_mmpt(payload: dict) -> list[dict]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_path = CODE_ROOT / "vendor_models/mmpt/MMP_M2M"
    beams = min(20, max(2, int(payload["limit"]) * 2))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True, dtype=dtype).to(device)
    encoded = tokenizer(payload["smiles"], return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=256, num_beams=beams,
            num_return_sequences=beams, early_stopping=True,
            return_dict_in_generate=True, output_scores=True,
        )
    decoded = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
    scores = output.sequences_scores.detach().float().cpu().tolist()
    return [
        {"smiles": smiles, "raw_rank": rank, "model_score": float(score), "device": device.type}
        for rank, (smiles, score) in enumerate(zip(decoded, scores, strict=True), 1)
    ]


def run_deepbioisostere(payload: dict) -> list[dict]:
    import pandas as pd
    import torch

    root = _vendor("deepbioisostere")
    _add_path(root)
    _add_path(root / "scripts")
    from conditioning import Conditioner
    from dataset import FragmentLibrary
    from generate import Generator
    from model import DeepBioisostere

    def compatible_library(data_dir, new_frag_type="all", with_maskings=False, num_cores=None):
        data_dir = Path(data_dir)
        frame = pd.read_csv(data_dir / FragmentLibrary.FRAGMENT_LIBRARY_CSV, sep="\t", dtype={"DATA-TYPE": str, "BRICS-TYPE": str})
        frame = frame[frame["NEW-OLD"] == "new"].copy()
        if new_frag_type != "all":
            frame = frame[frame["DATA-TYPE"] == new_frag_type].copy()
        with (data_dir / FragmentLibrary.FRAG_FEATURES).open("rb") as handle:
            features = pickle.load(handle)
        unresolved = ~frame["FRAG-SMI"].isin(features)
        for index in frame.index[unresolved]:
            molecule = Chem.MolFromSmiles(str(frame.at[index, "FRAG-SMI"]))
            if molecule is not None:
                frame.at[index, "FRAG-SMI"] = Chem.MolToSmiles(molecule, canonical=True)
        frame = frame[frame["FRAG-SMI"].isin(features)].copy()
        maskings = None
        if with_maskings:
            with (data_dir / FragmentLibrary.FRAG_BRICS_MASKINGS).open("rb") as handle:
                maskings = pickle.load(handle)
        return FragmentLibrary(frame, features, maskings)

    FragmentLibrary.get_insertion_frag_library = staticmethod(compatible_library)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    properties = ["logp", "mw"]
    model = DeepBioisostere.from_trained_model(root / "model_save/DeepBioisostere_logp_mw.pt", properties=properties)
    generator = Generator(
        model=model, processed_frag_dir=root / "fragment_library",
        conditioner=Conditioner(phase="generation", properties=properties), device=device,
        num_cores=2, batch_size=64 if device.type == "cpu" else 256,
        new_frag_type="all", num_sample_each_mol=max(2, int(payload["limit"]) * 2),
        properties=properties,
    )
    generated = generator.generate([(payload["smiles"], {"mw": 0, "logp": -1})])
    rows = []
    for rank, row in generated.iterrows():
        rows.append({
            "smiles": str(row["GEN-MOL-SMI"]), "raw_rank": len(rows) + 1,
            "model_score": float(row.get("PREDICTED-PROB", 0.0)),
            "leaving_fragment": str(row.get("LEAVING-FRAG-SMI", "")),
            "inserting_fragment": str(row.get("INSERTING-FRAG-SMI", "")),
            "device": device.type,
        })
    return rows


def _write_3d_reference(context_smiles: str, source_fragment: str, path: Path) -> list[int]:
    molecule, highlighted = reconstruct_with_highlight(context_smiles, source_fragment)
    molecule = Chem.AddHs(molecule)
    if AllChem.EmbedMolecule(molecule, randomSeed=20260806) != 0:
        raise RuntimeError("SENSAAS 无法为输入分子生成 3D 构象")
    AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
    writer = Chem.SDWriter(str(path))
    writer.write(molecule)
    writer.close()
    return [index + 1 for index in highlighted]


def run_sensaas(payload: dict) -> list[dict]:
    context_smiles = payload.get("context_smiles")
    source_fragment = payload.get("source_fragment")
    if not context_smiles or not source_fragment:
        raise ValueError("SENSAAS-Bioisostere 必须先选择一个替换位点")
    root = _vendor("sensaas_bioisostere")
    with tempfile.TemporaryDirectory(prefix="bioisostere-sensaas-") as tmp:
        work = Path(tmp)
        reference = work / "reference.sdf"
        atoms = _write_3d_reference(context_smiles, source_fragment, reference)
        atom_file = work / "selected-atoms.txt"
        atom_file.write_text(" ".join(map(str, atoms)) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
        open3d_path = CODE_ROOT / "envs/sensaas_open3d"
        env["PYTHONPATH"] = f"{open3d_path}:{env.get('PYTHONPATH', '')}"
        split = subprocess.run(
            ["perl", str(root / "lea3d-MAKE_FGTS_LIB.pl"), str(reference), str(atom_file)],
            cwd=work, env=env, capture_output=True, text=True, timeout=90,
        )
        if split.returncode:
            raise RuntimeError(f"SENSAAS 片段拆分失败：{split.stderr[-500:]}")
        fragment_file, fragment_number = None, None
        lines = split.stdout.splitlines()
        for index, line in enumerate(lines):
            if line.strip() == "Results:" and index + 1 < len(lines):
                fields = lines[index + 1].split()
                if len(fields) >= 3 and fields[-2] == "fgt":
                    fragment_file, fragment_number = fields[0], fields[-1]
                    break
        if not fragment_file or not fragment_number:
            raise RuntimeError("SENSAAS 无法把所选位点映射到 3D 片段")
        # SENSAAS documents roughly one hour per 500 fragments.  The design UI
        # therefore uses a deterministic prefix of the official test library,
        # bounded by the requested result count, while retaining the full
        # upstream 3D screening/rebuild/alignment pipeline for every entry.
        interactive_library = work / "official-test-interactive-subset.sdf"
        writer = Chem.SDWriter(str(interactive_library))
        written = 0
        for molecule in Chem.SDMolSupplier(str(root / "db/test.sdf"), removeHs=False):
            if molecule is None:
                continue
            writer.write(molecule)
            written += 1
            if written >= min(4, max(1, int(payload["limit"]))):
                break
        writer.close()
        if not written:
            raise RuntimeError("SENSAAS 官方 test 库没有可读取片段")
        run = subprocess.run(
            ["perl", str(root / "sensaas-bioisostere.pl"), str(reference), fragment_file, fragment_number, str(interactive_library)],
            cwd=work, env=env, capture_output=True, text=True, timeout=260,
        )
        output = work / "ordered-bioisosteres-lib.sdf"
        if run.returncode or not output.exists():
            raise RuntimeError(f"SENSAAS 3D 筛选失败：{(run.stderr or run.stdout)[-800:]}")
        supplier = Chem.SDMolSupplier(str(output), removeHs=True)
        rows = []
        for molecule in supplier:
            if molecule is None:
                continue
            score = molecule.GetProp("SENSAAS-SCORE") if molecule.HasProp("SENSAAS-SCORE") else None
            rows.append({"smiles": Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True), "raw_rank": len(rows) + 1, "model_score": float(score) if score else None})
        return rows


ADAPTERS = {
    "mmpdb": run_mmpdb,
    "crem": run_crem,
    "deepbioisostere": run_deepbioisostere,
    "mmpt_m2m": run_mmpt,
    "nebula": run_nebula,
    "sensaas": run_sensaas,
}


def main() -> None:
    payload = json.loads(sys.stdin.read())
    model_id = payload["model_id"]
    if model_id not in ADAPTERS:
        raise ValueError(f"unknown generator: {model_id}")
    source = canonical_molecule(payload["smiles"])
    if source is None:
        raise ValueError("invalid single-component source molecule")
    payload["smiles"] = source
    with contextlib.redirect_stdout(sys.stderr):
        rows = ADAPTERS[model_id](payload)
    print(json.dumps({"model_id": model_id, "candidates": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
