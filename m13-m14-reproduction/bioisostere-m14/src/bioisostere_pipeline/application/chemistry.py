from __future__ import annotations

import io
import hashlib
from dataclasses import asdict

from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from bioisostere_pipeline.fragments import canonical_smiles, fragment_molecule, join_fragments


SOURCE_COLOR = (0.82, 0.23, 0.17)
DESTINATION_COLOR = (0.10, 0.45, 0.70)


LOCAL_ENVIRONMENT_METHOD_VERSION = "rdkit-canonical-radius-v1"


MOLECULAR_PROPERTY_DEFINITIONS = (
    ("molecular_weight", "分子量", "Da", 100.0, 800.0),
    ("clogp", "cLogP", "", -2.0, 8.0),
    ("tpsa", "TPSA", "Å²", 0.0, 200.0),
    ("hbd", "氢键供体", "", 0.0, 8.0),
    ("hba", "氢键受体", "", 0.0, 15.0),
    ("rotatable_bonds", "可旋转键", "", 0.0, 15.0),
    ("ring_count", "环数", "", 0.0, 8.0),
    ("fraction_csp3", "Csp³比例", "", 0.0, 1.0),
    ("heavy_atom_count", "重原子", "", 0.0, 80.0),
    ("formal_charge", "形式电荷", "", -3.0, 3.0),
)


def molecular_properties(molecule_or_smiles: Chem.Mol | str) -> dict:
    """Return interpretable RDKit 2D properties and fixed-scale radar values."""
    molecule = (
        Chem.MolFromSmiles(molecule_or_smiles)
        if isinstance(molecule_or_smiles, str)
        else Chem.Mol(molecule_or_smiles)
    )
    if molecule is None:
        raise ValueError("无法计算无效分子的性质")
    values = {
        "molecular_weight": float(Descriptors.MolWt(molecule)),
        "clogp": float(Crippen.MolLogP(molecule)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(molecule)),
        "hbd": int(Lipinski.NumHDonors(molecule)),
        "hba": int(Lipinski.NumHAcceptors(molecule)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(molecule)),
        "ring_count": int(rdMolDescriptors.CalcNumRings(molecule)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(molecule)),
        "heavy_atom_count": int(molecule.GetNumHeavyAtoms()),
        "formal_charge": int(Chem.GetFormalCharge(molecule)),
    }
    properties = []
    for key, label_zh, unit, lower, upper in MOLECULAR_PROPERTY_DEFINITIONS:
        value = values[key]
        properties.append(
            {
                "key": key,
                "label_zh": label_zh,
                "unit": unit,
                "value": value,
                "radar_value": max(0.0, min(1.0, (float(value) - lower) / (upper - lower))),
                "radar_range": [lower, upper],
            }
        )
    return {
        "method": "RDKit 2D descriptors",
        "rdkit_version": rdBase.rdkitVersion,
        "values": values,
        "properties": properties,
    }


def molecular_property_comparison(source_smiles: str, candidate_smiles: str) -> dict:
    source = molecular_properties(source_smiles)
    candidate = molecular_properties(candidate_smiles)
    source_by_key = {item["key"]: item for item in source["properties"]}
    deltas = []
    for item in candidate["properties"]:
        source_item = source_by_key[item["key"]]
        deltas.append(
            {
                "key": item["key"],
                "label_zh": item["label_zh"],
                "unit": item["unit"],
                "source": source_item["value"],
                "candidate": item["value"],
                "delta": float(item["value"]) - float(source_item["value"]),
                "source_radar": source_item["radar_value"],
                "candidate_radar": item["radar_value"],
            }
        )
    return {
        "method": source["method"],
        "source": source,
        "candidate": candidate,
        "deltas": deltas,
        "interpretation_zh": "性质由 RDKit 二维描述符确定性计算；变化值不代表药效、暴露或成药性结论。",
    }


def _attachment_neighborhood(molecule: Chem.Mol, dummy_index: int, radius: int) -> str:
    """Return a readable, canonical local fragment around one attachment point.

    Radius 0 contains the dummy and its directly attached scaffold atom.  Each
    additional radius adds one bond shell on the constant/context side.  The
    representation deliberately retains attachment atom-map labels so multi-cut
    rules cannot silently exchange connection points.
    """
    if radius < 0:
        raise ValueError("局部环境半径不能为负数")
    dummy = molecule.GetAtomWithIdx(dummy_index)
    if dummy.GetAtomicNum() != 0 or dummy.GetDegree() != 1:
        raise ValueError("context 中的连接点必须是度为一的虚原子")
    root = dummy.GetNeighbors()[0].GetIdx()
    included = {dummy_index, root}
    frontier = {root}
    for _ in range(radius):
        frontier = {
            neighbor.GetIdx()
            for atom_index in frontier
            for neighbor in molecule.GetAtomWithIdx(atom_index).GetNeighbors()
            if neighbor.GetAtomicNum() != 0 and neighbor.GetIdx() not in included
        }
        included.update(frontier)
    return Chem.MolFragmentToSmiles(
        molecule,
        atomsToUse=sorted(included),
        canonical=True,
        isomericSmiles=True,
    )


def local_environment(context_smiles: str, *, max_radius: int = 2) -> dict:
    """Describe attachment-point environments for explainable MMP matching.

    This is a deterministic local-context key inspired by mmpdb rule
    environments.  It is intentionally versioned because changing RDKit or the
    canonicalization recipe would otherwise make stored subsets incomparable.
    """
    molecule = Chem.MolFromSmiles(context_smiles)
    if molecule is None:
        raise ValueError("无法解析保留环境 context SMILES")
    dummies = sorted(
        (atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0),
        key=lambda atom: (atom.GetAtomMapNum(), atom.GetIdx()),
    )
    if not dummies:
        raise ValueError("保留环境中缺少连接点")
    if any(atom.GetAtomMapNum() <= 0 for atom in dummies):
        raise ValueError("保留环境连接点缺少正整数 atom-map 标签")
    radii: dict[str, dict] = {}
    for radius in range(max_radius + 1):
        parts = [
            f"{atom.GetAtomMapNum()}:{_attachment_neighborhood(molecule, atom.GetIdx(), radius)}"
            for atom in dummies
        ]
        readable = ".".join(parts)
        digest = hashlib.sha256(
            f"{LOCAL_ENVIRONMENT_METHOD_VERSION}|r{radius}|{readable}".encode("utf-8")
        ).hexdigest()[:24]
        radii[str(radius)] = {
            "radius": radius,
            "signature": digest,
            "pseudosmiles": readable,
        }
    return {
        "method_version": LOCAL_ENVIRONMENT_METHOD_VERSION,
        "attachment_count": len(dummies),
        "context_smiles": context_smiles,
        "radii": radii,
    }


def parse_structure(value: str, input_format: str = "smiles") -> str:
    """Parse supported text formats and return canonical isomeric SMILES."""
    if not value or not value.strip():
        raise ValueError("请输入分子结构")
    normalized_format = input_format.strip().lower()
    molecule = None
    if normalized_format in {"smiles", "cxsmiles"}:
        molecule = Chem.MolFromSmiles(value.strip())
    elif normalized_format == "inchi":
        molecule = Chem.MolFromInchi(value.strip())
    elif normalized_format == "mol":
        molecule = Chem.MolFromMolBlock(value, sanitize=True, removeHs=True)
    elif normalized_format == "sdf":
        supplier = Chem.ForwardSDMolSupplier(
            io.BytesIO(value.encode("utf-8")), sanitize=True, removeHs=True
        )
        molecule = next((item for item in supplier if item is not None), None)
    else:
        raise ValueError(f"不支持的结构格式：{input_format}")
    if molecule is None:
        raise ValueError(f"无法解析 {input_format.upper()} 结构")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("只支持单组分分子；请先选择母体结构")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def reconstruct_with_highlight(context: str, variable: str) -> tuple[Chem.Mol, list[int]]:
    context_molecule = Chem.MolFromSmiles(context)
    variable_molecule = Chem.MolFromSmiles(variable)
    if context_molecule is None or variable_molecule is None:
        raise ValueError("无效的保留环境或变量片段")
    for atom in context_molecule.GetAtoms():
        atom.SetIntProp("_variable_origin", 0)
    for atom in variable_molecule.GetAtoms():
        atom.SetIntProp("_variable_origin", 1)
    editable = Chem.RWMol(Chem.CombineMols(context_molecule, variable_molecule))
    by_label: dict[int, list[int]] = {}
    for atom in editable.GetAtoms():
        if atom.GetAtomicNum() == 0:
            by_label.setdefault(atom.GetAtomMapNum(), []).append(atom.GetIdx())
    if not by_label or any(label <= 0 or len(indices) != 2 for label, indices in by_label.items()):
        raise ValueError("每个连接点标签必须恰好出现两次")
    bonds: list[tuple[int, int, Chem.BondType]] = []
    dummies: list[int] = []
    for label in sorted(by_label):
        left, right = by_label[label]
        left_atom = editable.GetAtomWithIdx(left)
        right_atom = editable.GetAtomWithIdx(right)
        if left_atom.GetDegree() != 1 or right_atom.GetDegree() != 1:
            raise ValueError("连接点虚原子的度必须为一")
        left_neighbor = left_atom.GetNeighbors()[0].GetIdx()
        right_neighbor = right_atom.GetNeighbors()[0].GetIdx()
        left_bond = editable.GetBondBetweenAtoms(left, left_neighbor)
        right_bond = editable.GetBondBetweenAtoms(right, right_neighbor)
        bond_type = left_bond.GetBondType()
        if right_bond.GetBondType() != bond_type:
            bond_type = Chem.BondType.SINGLE
        bonds.append((left_neighbor, right_neighbor, bond_type))
        dummies.extend((left, right))
    for left, right, bond_type in bonds:
        if editable.GetBondBetweenAtoms(left, right) is None:
            editable.AddBond(left, right, bond_type)
    for index in sorted(dummies, reverse=True):
        editable.RemoveAtom(index)
    molecule = editable.GetMol()
    Chem.SanitizeMol(molecule)
    highlighted = [
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.HasProp("_variable_origin")
        and atom.GetIntProp("_variable_origin") == 1
        and atom.GetAtomicNum() > 0
    ]
    return molecule, highlighted


def molecule_svg(
    molecule_or_smiles: Chem.Mol | str,
    *,
    highlight_atoms: list[int] | None = None,
    color: tuple[float, float, float] = SOURCE_COLOR,
    width: int = 460,
    height: int = 280,
) -> str:
    molecule = (
        Chem.MolFromSmiles(molecule_or_smiles)
        if isinstance(molecule_or_smiles, str)
        else Chem.Mol(molecule_or_smiles)
    )
    if molecule is None:
        raise ValueError("无法绘制无效结构")
    Chem.rdDepictor.Compute2DCoords(molecule)
    highlighted = highlight_atoms or []
    highlighted_set = set(highlighted)
    highlighted_bonds = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if bond.GetBeginAtomIdx() in highlighted_set and bond.GetEndAtomIdx() in highlighted_set
    ]
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.fillHighlights = True
    options.highlightRadius = 0.22
    atom_colors = {index: color for index in highlighted}
    bond_colors = {index: color for index in highlighted_bonds}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        molecule,
        highlightAtoms=highlighted,
        highlightBonds=highlighted_bonds,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def analyze_structure(smiles: str, *, max_sites: int | None = 60) -> dict:
    if not smiles or not smiles.strip():
        raise ValueError("请输入分子 SMILES")
    canonical = canonical_smiles(smiles.strip())
    molecule = Chem.MolFromSmiles(canonical)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("只支持能够解析的单组分分子")
    records = fragment_molecule(canonical)
    sites = []
    selected_records = records if max_sites is None or max_sites <= 0 else records[:max_sites]
    for index, record in enumerate(selected_records, 1):
        rebuilt, highlighted = reconstruct_with_highlight(
            record.context_smiles, record.variable_smiles
        )
        item = asdict(record)
        item.update(
            {
                "site_id": f"S{index:03d}",
                "highlight_atom_count": len(highlighted),
                "svg": molecule_svg(rebuilt, highlight_atoms=highlighted),
            }
        )
        sites.append(item)
    return {
        "canonical_smiles": canonical,
        "heavy_atom_count": molecule.GetNumHeavyAtoms(),
        "molecular_properties": molecular_properties(molecule),
        "site_count": len(sites),
        "site_count_total": len(records),
        "site_count_truncated": len(sites) < len(records),
        "molecule_svg": molecule_svg(molecule),
        "sites": sites,
    }


def build_candidate(context: str, variable: str) -> tuple[str, str]:
    molecule, highlighted = reconstruct_with_highlight(context, variable)
    smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    rebuilt = join_fragments(context, variable)
    if Chem.MolToSmiles(Chem.MolFromSmiles(rebuilt), canonical=True, isomericSmiles=True) != smiles:
        raise ValueError("候选重建结果不一致")
    return smiles, molecule_svg(
        molecule, highlight_atoms=highlighted, color=DESTINATION_COLOR
    )
