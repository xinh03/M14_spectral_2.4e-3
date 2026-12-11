from __future__ import annotations

import itertools
from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import rdMMPA


MMPA_PATTERN = "[#6+0;!$(*=,#[!#6])]!@!=!#[*]"


@dataclass(frozen=True, order=True)
class Fragmentation:
    context_smiles: str
    variable_smiles: str
    cut_count: int
    context_heavy_atoms: int
    variable_heavy_atoms: int
    reconstruction_ok: bool


def canonical_smiles(smiles: str, *, isomeric: bool = True) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def _heavy_atoms(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -1
    return sum(atom.GetAtomicNum() > 1 for atom in mol.GetAtoms())


def _dummy_labels(smiles: str) -> list[int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return sorted(
        atom.GetAtomMapNum()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0
    )


def _renumber(smiles: str, mapping: dict[int, int]) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid fragment SMILES: {smiles}")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            old = atom.GetAtomMapNum()
            if old in mapping:
                atom.SetAtomMapNum(mapping[old])
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonicalize_attachment_labels(context: str, variable: str) -> tuple[str, str, int]:
    context_labels = _dummy_labels(context)
    variable_labels = _dummy_labels(variable)
    if not context_labels or context_labels != variable_labels:
        raise ValueError("context and variable attachment labels must match")
    if len(context_labels) > 3:
        raise ValueError("at most three attachments are supported")
    candidates: list[tuple[str, str]] = []
    for new_order in itertools.permutations(range(1, len(context_labels) + 1)):
        mapping = dict(zip(context_labels, new_order, strict=True))
        candidates.append((_renumber(context, mapping), _renumber(variable, mapping)))
    canonical_context, canonical_variable = min(candidates)
    return canonical_context, canonical_variable, len(context_labels)


def join_fragments(context: str, variable: str) -> str:
    """Reconnect paired mapped dummies and return a canonical product SMILES."""
    context_mol = Chem.MolFromSmiles(context)
    variable_mol = Chem.MolFromSmiles(variable)
    if context_mol is None or variable_mol is None:
        raise ValueError("invalid context or variable fragment")
    combined = Chem.CombineMols(context_mol, variable_mol)
    editable = Chem.RWMol(combined)
    by_label: dict[int, list[int]] = {}
    for atom in editable.GetAtoms():
        if atom.GetAtomicNum() == 0:
            by_label.setdefault(atom.GetAtomMapNum(), []).append(atom.GetIdx())
    if not by_label or any(label <= 0 or len(indices) != 2 for label, indices in by_label.items()):
        raise ValueError("each positive attachment label must occur exactly twice")

    new_bonds: list[tuple[int, int, Chem.BondType]] = []
    dummy_indices: list[int] = []
    for label in sorted(by_label):
        first, second = by_label[label]
        first_atom = editable.GetAtomWithIdx(first)
        second_atom = editable.GetAtomWithIdx(second)
        if first_atom.GetDegree() != 1 or second_atom.GetDegree() != 1:
            raise ValueError("dummy attachment atoms must have degree one")
        first_neighbor = first_atom.GetNeighbors()[0].GetIdx()
        second_neighbor = second_atom.GetNeighbors()[0].GetIdx()
        first_bond = editable.GetBondBetweenAtoms(first, first_neighbor)
        second_bond = editable.GetBondBetweenAtoms(second, second_neighbor)
        bond_type = first_bond.GetBondType()
        if second_bond.GetBondType() != bond_type:
            bond_type = Chem.BondType.SINGLE
        new_bonds.append((first_neighbor, second_neighbor, bond_type))
        dummy_indices.extend((first, second))

    for left, right, bond_type in new_bonds:
        if editable.GetBondBetweenAtoms(left, right) is None:
            editable.AddBond(left, right, bond_type)
    for idx in sorted(dummy_indices, reverse=True):
        editable.RemoveAtom(idx)
    product = editable.GetMol()
    Chem.SanitizeMol(product)
    return Chem.MolToSmiles(product, canonical=True, isomericSmiles=True)


def _same_structure(left: str, right: str) -> bool:
    left_mol = Chem.MolFromSmiles(left)
    right_mol = Chem.MolFromSmiles(right)
    if left_mol is None or right_mol is None:
        return False
    left_iso = Chem.MolToSmiles(left_mol, canonical=True, isomericSmiles=True)
    right_iso = Chem.MolToSmiles(right_mol, canonical=True, isomericSmiles=True)
    if left_iso == right_iso:
        return True
    Chem.RemoveStereochemistry(left_mol)
    Chem.RemoveStereochemistry(right_mol)
    return Chem.MolToSmiles(left_mol, canonical=True) == Chem.MolToSmiles(
        right_mol, canonical=True
    )


def fragment_molecule(
    smiles: str,
    *,
    max_cuts: int = 3,
    max_cut_bonds: int = 20,
    max_variable_heavy_atoms: int = 12,
    max_variable_fraction: float = 0.5,
    pattern: str = MMPA_PATTERN,
) -> list[Fragmentation]:
    """Enumerate validated 1–3 cut MMP fragmentations without silent truncation."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    if len(Chem.GetMolFrags(mol)) != 1:
        return []
    original = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    total_heavy = mol.GetNumHeavyAtoms()
    if total_heavy < 2:
        return []
    raw = rdMMPA.FragmentMol(
        mol, 1, max_cuts, max_cut_bonds, pattern, False
    )
    candidates: set[Fragmentation] = set()
    for core, chains in raw:
        orientations: list[tuple[str, str]] = []
        if not core:
            components = chains.split(".")
            if len(components) != 2:
                continue
            orientations.extend(((components[0], components[1]), (components[1], components[0])))
        else:
            orientations.append((core, chains))
        for variable, context in orientations:
            variable_heavy = _heavy_atoms(variable)
            context_heavy = _heavy_atoms(context)
            if variable_heavy < 1 or context_heavy < 1:
                continue
            if variable_heavy > max_variable_heavy_atoms:
                continue
            if variable_heavy >= context_heavy:
                continue
            if variable_heavy / total_heavy >= max_variable_fraction:
                continue
            try:
                normalized_context, normalized_variable, cuts = canonicalize_attachment_labels(
                    context, variable
                )
                rebuilt = join_fragments(normalized_context, normalized_variable)
            except (ValueError, RuntimeError):
                continue
            ok = _same_structure(original, rebuilt)
            if not ok:
                continue
            candidates.add(
                Fragmentation(
                    normalized_context,
                    normalized_variable,
                    cuts,
                    context_heavy,
                    variable_heavy,
                    True,
                )
            )
    return sorted(candidates)

