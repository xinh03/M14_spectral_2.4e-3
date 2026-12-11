from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem

from ...fragments import Fragmentation, fragment_molecule


@dataclass(frozen=True)
class MmpEdit:
    context_smiles: str
    source_fragment: str
    destination_fragment: str
    site_id: str
    cut_count: int


def canonical_molecule(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(str(smiles).strip())
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def derive_mmp_edit(source_smiles: str, destination_smiles: str) -> MmpEdit | None:
    """Find an exact shared MMP context so a generated molecule can enter M12."""
    source = canonical_molecule(source_smiles)
    destination = canonical_molecule(destination_smiles)
    if source is None or destination is None or source == destination:
        return None
    source_rows = fragment_molecule(source)
    destination_by_context: dict[str, list[Fragmentation]] = {}
    for row in fragment_molecule(destination):
        destination_by_context.setdefault(row.context_smiles, []).append(row)
    matches: list[tuple[int, int, int, Fragmentation, Fragmentation]] = []
    for source_index, source_row in enumerate(source_rows, 1):
        for destination_row in destination_by_context.get(source_row.context_smiles, []):
            if source_row.variable_smiles == destination_row.variable_smiles:
                continue
            matches.append((-source_row.context_heavy_atoms, max(source_row.variable_heavy_atoms, destination_row.variable_heavy_atoms), source_index, source_row, destination_row))
    if not matches:
        return None
    _, _, source_index, source_row, destination_row = min(matches)
    return MmpEdit(source_row.context_smiles, source_row.variable_smiles, destination_row.variable_smiles, f"S{source_index:03d}", source_row.cut_count)
