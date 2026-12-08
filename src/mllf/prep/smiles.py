"""Aligned ligand structures and CGenFF parameters from SMILES.

``mllf prep`` needs every ligand as a mol2 file posed in one frame, with its CGenFF
topology and parameters. This module makes them from a table of names and SMILES and
one posed reference ligand (for a protein leg, the ligand in its binding site):

1. The ligands' common substructure (RDKit ``FindMCS``, complete rings only) is matched
   to the reference. Where the core is symmetric, each ligand's match is the one that
   puts its substituents where the series' substituents already are, so the series
   shares its sites.
2. Each ligand is embedded in 3D with its common-core atoms on the reference's
   coordinates, aligned on them, and minimized with MMFF94 while the core is held in
   place. With a protein, several conformers are embedded and the one with the fewest
   contacts with the protein is kept.
3. Atoms get unique names (``C1``, ``N2``, ``H14``) and are written as Tripos mol2.
4. The ``cgenff`` program, when installed, writes each ligand's stream file.

Protonation and stereochemistry come from the SMILES as given.
"""
from __future__ import annotations

import csv
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


__all__ = ['DEFAULT_CONFORMERS', 'PoseResult', 'cgenff_version', 'ligands_from_smiles',
           'pose_ligands', 'read_pose', 'read_smiles_table', 'run_cgenff', 'write_mol2']

log = logging.getLogger(__name__)

# Conformers embedded per ligand when a protein is given; the one with the fewest
# protein contacts is kept.
DEFAULT_CONFORMERS = 10
# Heavy atoms of ligand and protein closer than this (Angstrom) count as a contact:
# below the 3.0-3.5 A of hydrogen-bonded and van der Waals contacts.
CONTACT_A = 2.5
# RDKit's common-substructure search stops after this many seconds and returns the
# largest substructure found so far.
MCS_TIMEOUT_S = 60
# CGenFF's own guidance, printed in every stream file: penalties above 50 "indicate
# poor analogy and mandate extensive validation/optimization".
PENALTY_WARN = 50.0
_NAME_OK = re.compile(r'[^A-Za-z0-9_.+-]')


@dataclass
class PoseResult:
    """A posed ligand.

    Attributes
    ----------
    name : str
        Ligand name.
    mol : rdkit.Chem.Mol
        The ligand with hydrogens and one conformer, atoms named (``_Name``).
    core_rmsd_a : float
        RMSD of its common-core heavy atoms to the reference (Angstrom).
    contacts : int or None
        Heavy atoms within :data:`CONTACT_A` of a protein heavy atom, with a protein.
    notes : list of str
        Warnings for this ligand (unassigned stereocenters, fallbacks).
    """

    name: str
    mol: object
    core_rmsd_a: float
    contacts: int | None = None
    notes: list = field(default_factory=list)


def read_smiles_table(path) -> list[tuple[str, str]]:
    """Ligand names and SMILES from a CSV/TSV table or a ``.smi`` file.

    A CSV or TSV file has a header row. The SMILES column is the first whose header
    contains ``smiles`` (any case), the name column the first other one. A ``.smi``
    or ``.txt`` file has one ``SMILES name`` pair per line; ``#`` starts a comment.
    Names become file names, so characters other than letters, digits and ``_.+-``
    are replaced with ``_``.

    Raises
    ------
    ValueError
        If no SMILES column is found or two ligands share a name.
    """
    path = Path(path)
    rows: list[tuple[str, str]] = []
    if path.suffix.lower() in ('.csv', '.tsv'):
        with open(path, newline='') as f:
            dialect = 'excel-tab' if path.suffix.lower() == '.tsv' else 'excel'
            reader = csv.reader(f, dialect)
            header = [h.strip() for h in next(reader)]
            smi_col = next((i for i, h in enumerate(header) if 'smiles' in h.lower()), None)
            if smi_col is None:
                raise ValueError(f'{path}: no column named SMILES in {header}')
            name_col = next(i for i in range(len(header)) if i != smi_col)
            rows = [(r[name_col].strip(), r[smi_col].strip()) for r in reader
                    if len(r) > max(name_col, smi_col) and r[smi_col].strip()]
    else:
        for line in path.read_text().splitlines():
            line = line.split('#', 1)[0].strip()
            if line:
                parts = line.split(None, 1)
                rows.append((parts[1].strip() if len(parts) > 1 else f'lig{len(rows) + 1}',
                             parts[0]))
    out, seen = [], set()
    for name, smi in rows:
        clean = _NAME_OK.sub('_', name)
        if clean != name:
            log.warning(f'ligand name {name!r} written as {clean!r}')
        if clean in seen:
            raise ValueError(f'{path}: two ligands are named {clean!r}')
        seen.add(clean)
        out.append((clean, smi))
    return out


def _mismatched(out_dir, existing):
    """Ligands whose written mol2 is not the molecule the table now asks for.

    Returns ``[(name, written SMILES, table SMILES)]``. A file RDKit cannot read is left
    to the caller, which would have failed on it anyway.
    """
    from rdkit import Chem
    out = []
    for name, smiles in existing:
        written = Chem.MolFromMol2File(str(Path(out_dir) / f'{name}.mol2'), removeHs=True,
                                       sanitize=True)
        wanted = Chem.MolFromSmiles(smiles)
        if written is None or wanted is None:
            continue
        have = Chem.MolToSmiles(Chem.RemoveHs(written), isomericSmiles=False)
        want = Chem.MolToSmiles(Chem.RemoveHs(wanted), isomericSmiles=False)
        if have != want:
            out.append((name, have, want))
    return out


def read_pose(path):
    """The posed reference ligand from an SDF/MOL or mol2 file, hydrogens kept."""
    from rdkit import Chem
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in ('.sdf', '.mol'):
        mol = Chem.MolFromMolFile(str(path), removeHs=False)
    elif suffix == '.mol2':
        mol = Chem.MolFromMol2File(str(path), removeHs=False)
    else:
        raise ValueError(f'{path}: give the reference pose as .sdf, .mol or .mol2 (bond '
                         'orders are needed, which a PDB file lacks)')
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f'{path}: RDKit could not read a 3D molecule from it')
    return mol


def _parse(name: str, smiles: str):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'{name}: RDKit cannot read SMILES {smiles!r}')
    return mol


def _common_core(mols):
    """The ligands' maximum common substructure as a query molecule."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    result = rdFMCS.FindMCS(mols, ringMatchesRingOnly=True, completeRingsOnly=True,
                            timeout=MCS_TIMEOUT_S)
    if result.canceled:
        log.warning(f'the common-substructure search stopped after {MCS_TIMEOUT_S} s; the '
                    f'largest core found ({result.numAtoms} atoms) is used')
    if result.numAtoms == 0:
        raise ValueError('the ligands share no common substructure')
    return Chem.MolFromSmarts(result.smartsString), result.numAtoms


def _unassigned_stereo(mol) -> list[int]:
    from rdkit import Chem
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                        useLegacyImplementation=False)
    return [i for i, tag in centers if tag == '?']


def _name_atoms(mol) -> None:
    """Unique atom names: element and a running number per element (C1, C2, H1 ...)."""
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        name = f'{sym.upper() if len(sym) == 1 else sym}{counts[sym]}'
        if len(name) > 4:
            raise ValueError(f'more than {10 ** (4 - len(sym)) - 1} {sym} atoms; atom names '
                             'must fit four characters')
        atom.SetProp('_Name', name)


def _contacts(mol, conf_id, protein_xyz) -> tuple[int, float]:
    """Ligand heavy atoms within CONTACT_A of the protein, and the closest distance."""
    if protein_xyz is None or len(protein_xyz) == 0:
        return 0, float('inf')
    pos = mol.GetConformer(conf_id).GetPositions()
    heavy = np.array([pos[a.GetIdx()] for a in mol.GetAtoms() if a.GetAtomicNum() > 1])
    near = protein_xyz[np.all((protein_xyz > heavy.min(0) - CONTACT_A)
                              & (protein_xyz < heavy.max(0) + CONTACT_A), axis=1)]
    if len(near) == 0:
        return 0, float('inf')
    d = np.sqrt(((heavy[:, None, :] - near[None, :, :]) ** 2).sum(axis=2))
    return int((d.min(axis=1) < CONTACT_A).sum()), float(d.min())


def _attachments(mol, match) -> set[int]:
    """Core positions (indices into ``match``) that carry a heavy atom outside the core."""
    inside = set(match)
    return {k for k, a in enumerate(match)
            if any(n.GetAtomicNum() > 1 and n.GetIdx() not in inside
                   for n in mol.GetAtomWithIdx(a).GetNeighbors())}


def _consistent_match(mol, core, occupied: dict) -> tuple:
    """The core match that puts the ligand's substituents where the series' already are.

    A symmetric core (a bare benzene ring) matches a ligand several ways, and an
    arbitrary choice scatters the series' substituents around it, so no core atom keeps
    the same neighbors in every ligand and the series shares no sites. Of all matches,
    this keeps the one whose substituted core positions were most often substituted in
    the ligands posed before it (and the reference), the first such on ties.
    """
    matches = mol.GetSubstructMatches(core, uniquify=False, maxMatches=10000)
    if not matches:
        return ()
    return max(matches, key=lambda m: sum(occupied.get(k, 0) - 1000 * (k not in occupied)
                                          for k in _attachments(mol, m)))


def _pose_one(name, mol, ref, ref_match, match, n_confs, protein_xyz, seed) -> PoseResult:
    """Embed, align and minimize one ligand on the reference's core coordinates."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    notes = []
    if not match:
        raise ValueError(f'{name}: the common core does not match it')
    stereo = _unassigned_stereo(mol)
    if stereo:
        notes.append(f'unassigned stereocenters at atoms {stereo}; RDKit picked one isomer')
    mh = Chem.AddHs(mol)
    ref_conf = ref.GetConformer()
    coord_map = {i: ref_conf.GetAtomPosition(j) for i, j in zip(match, ref_match)}
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.SetCoordMap(coord_map)
    cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mh, numConfs=n_confs, params=params))
        notes.append('embedded from random coordinates')
    if not cids:
        raise ValueError(f'{name}: RDKit could not embed it on the reference core')
    atom_map = list(zip(match, ref_match))
    props = AllChem.MMFFGetMoleculeProperties(mh)
    if props is None:
        notes.append('no MMFF94 parameters; UFF used for the minimization')
    best = None
    for cid in cids:
        AllChem.AlignMol(mh, ref, prbCid=cid, atomMap=atom_map)
        conf = mh.GetConformer(cid)
        for i, j in atom_map:                     # the core exactly on the reference
            conf.SetAtomPosition(i, ref_conf.GetAtomPosition(j))
        ff = (AllChem.MMFFGetMoleculeForceField(mh, props, confId=cid) if props is not None
              else AllChem.UFFGetMoleculeForceField(mh, confId=cid))
        for i, _ in atom_map:
            if props is not None:
                ff.MMFFAddPositionConstraint(i, 0.0, 1.0e4)
            else:
                ff.UFFAddPositionConstraint(i, 0.0, 1.0e4)
        ff.Minimize(maxIts=2000)
        energy = ff.CalcEnergy()
        rmsd = AllChem.AlignMol(mh, ref, prbCid=cid, atomMap=atom_map)
        n_contacts, closest = _contacts(mh, cid, protein_xyz)
        key = (n_contacts, -closest, energy) if protein_xyz is not None else (energy,)
        if best is None or key < best[0]:
            best = (key, cid, rmsd, n_contacts)
    _, cid, rmsd, n_contacts = best
    out = Chem.Mol(mh, confId=cid)
    _name_atoms(out)
    return PoseResult(name, out, float(rmsd),
                      n_contacts if protein_xyz is not None else None, notes)


def pose_ligands(table, pose=None, protein_xyz=None, n_confs: int | None = None,
                 seed: int = 0):
    """Pose a ligand series on a reference ligand by their common substructure.

    Parameters
    ----------
    table : list of tuple
        ``(name, SMILES)`` per ligand, from :func:`read_smiles_table`.
    pose : rdkit.Chem.Mol, optional
        The posed reference (from :func:`read_pose`), which sets the frame: for a
        protein leg, the ligand in the binding site. Without it the first ligand is
        embedded on its own and the others are posed on it.
    protein_xyz : numpy.ndarray, optional
        Protein heavy-atom coordinates (Angstrom), in the reference's frame. With them,
        ``n_confs`` conformers are embedded per ligand and the one with the fewest
        protein contacts is kept.
    n_confs : int, optional
        Conformers per ligand (default :data:`DEFAULT_CONFORMERS` with a protein,
        otherwise 1, the lowest-energy of which is kept).
    seed : int, optional
        Random seed of the embedding.

    Returns
    -------
    list of PoseResult
        In table order.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mols = [_parse(name, smi) for name, smi in table]
    if pose is None:
        ref = Chem.AddHs(mols[0])
        AllChem.EmbedMolecule(ref, randomSeed=seed)
        AllChem.MMFFOptimizeMolecule(ref)
        ref = Chem.RemoveHs(ref)
        log.info(f'no reference pose given; {table[0][0]} embedded as the reference')
    else:
        ref = Chem.RemoveHs(pose)
    core, n_core = _common_core([ref] + mols)
    ref_match = ref.GetSubstructMatch(core)
    if not ref_match:
        raise ValueError('the common core does not match the reference pose; check that the '
                         'reference is a member of the series')
    log.info(f'common core of {len(mols)} ligands and the reference: {n_core} heavy atoms')
    if n_confs is None:
        n_confs = DEFAULT_CONFORMERS if protein_xyz is not None else 1
    results = []
    occupied: dict[int, int] = {}                 # core position -> ligands substituted there
    for k in _attachments(ref, ref_match):
        occupied[k] = occupied.get(k, 0) + 1
    for (name, _), mol in zip(table, mols):
        match = _consistent_match(mol, core, occupied)
        for k in _attachments(mol, match):
            occupied[k] = occupied.get(k, 0) + 1
        res = _pose_one(name, mol, ref, ref_match, match, n_confs, protein_xyz, seed)
        for note in res.notes:
            log.warning(f'{name}: {note}')
        results.append(res)
    return results


_SYBYL_SINGLE = {'H', 'F', 'Cl', 'Br', 'I', 'Na', 'K', 'Li', 'Mg', 'Ca', 'Zn', 'Fe'}


def _sybyl_type(atom) -> str:
    """Tripos SYBYL atom type from element, aromaticity, hybridization and bonding."""
    from rdkit import Chem
    sym = atom.GetSymbol()
    if sym in _SYBYL_SINGLE:
        return sym
    hyb = atom.GetHybridization()
    nbrs = atom.GetNeighbors()

    def double_o(a):
        return sum(1 for b in a.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
                   and b.GetOtherAtom(a).GetSymbol() == 'O')

    if sym == 'C':
        if atom.GetIsAromatic():
            return 'C.ar'
        if hyb == Chem.HybridizationType.SP:
            return 'C.1'
        if hyb == Chem.HybridizationType.SP2:
            return 'C.2'
        return 'C.3'
    if sym == 'N':
        if atom.GetIsAromatic():
            return 'N.ar'
        if atom.GetFormalCharge() == 1 and atom.GetDegree() == 4:
            return 'N.4'
        if hyb == Chem.HybridizationType.SP:
            return 'N.1'
        if any(n.GetSymbol() == 'C' and double_o(n) for n in nbrs) and atom.GetDegree() == 3:
            return 'N.am'
        if hyb == Chem.HybridizationType.SP2:
            return 'N.pl3' if atom.GetDegree() == 3 else 'N.2'
        return 'N.3'
    if sym == 'O':
        if len(nbrs) == 1 and nbrs[0].GetSymbol() in ('C', 'P', 'S') and (
                sum(1 for n in nbrs[0].GetNeighbors() if n.GetSymbol() == 'O'
                    and n.GetDegree() == 1) >= 2 and nbrs[0].GetSymbol() == 'C'):
            return 'O.co2'
        # O.2 is a double-bonded oxygen; a conjugated hydroxyl or ether (phenol, anisole)
        # is sp2 to RDKit but still O.3
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()):
            return 'O.2'
        return 'O.3'
    if sym == 'S':
        n_o = double_o(atom)
        if n_o >= 2:
            return 'S.O2'
        if n_o == 1:
            return 'S.O'
        if any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds()):
            return 'S.2'
        return 'S.3'
    if sym == 'P':
        return 'P.3'
    return sym


def write_mol2(mol, path, name: str) -> None:
    """Write a posed ligand as a Tripos mol2 file.

    Atom names come from each atom's ``_Name`` property. Bonds are written in Kekule
    form (orders 1, 2 and 3), which the ``cgenff`` program reads without perceiving
    aromaticity from bond types.
    """
    from rdkit import Chem
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=False)
    pos = kek.GetConformer().GetPositions()
    lines = ['@<TRIPOS>MOLECULE', name,
             f' {kek.GetNumAtoms()} {kek.GetNumBonds()} 1 0 0', 'SMALL', 'NO_CHARGES', '',
             '@<TRIPOS>ATOM']
    for atom in kek.GetAtoms():
        i = atom.GetIdx()
        x, y, z = pos[i]
        lines.append(f'{i + 1:7d} {atom.GetProp("_Name"):<8s}{x:10.4f}{y:10.4f}{z:10.4f} '
                     f'{_sybyl_type(mol.GetAtomWithIdx(i)):<6s} 1 LIG       0.0000')
    lines.append('@<TRIPOS>BOND')
    order = {Chem.BondType.SINGLE: '1', Chem.BondType.DOUBLE: '2', Chem.BondType.TRIPLE: '3'}
    for k, bond in enumerate(kek.GetBonds(), start=1):
        lines.append(f'{k:6d} {bond.GetBeginAtomIdx() + 1:5d} {bond.GetEndAtomIdx() + 1:5d} '
                     f'{order.get(bond.GetBondType(), "1")}')
    Path(path).write_text('\n'.join(lines) + '\n')


def ligands_from_smiles(table_path, out_dir, pose_path=None, protein_pdb=None,
                        cgenff: str | None = None, n_confs: int | None = None, seed: int = 0,
                        toppar=None) -> bool:
    """Write a ligand directory for ``mllf prep`` from a SMILES table.

    Writes ``NAME.mol2`` for every ligand (posed on the reference), ``NAME.str`` with
    ``cgenff`` when it is installed, ``mol_list.txt`` in table order and ``poses.txt``
    (core RMSD, protein contacts, CGenFF penalty and notes per ligand). Files already
    in ``out_dir`` are kept, so a pose or stream file fixed by hand survives a rerun;
    a kept file whose molecule no longer matches the table (an edited SMILES, a changed
    protonation state) is an error rather than silently used.

    Parameters
    ----------
    table_path : str or Path
        Names and SMILES (:func:`read_smiles_table`).
    out_dir : str or Path
        Directory to write.
    pose_path : str or Path, optional
        Posed reference ligand (:func:`read_pose`).
    protein_pdb : str or Path, optional
        Protein in the reference's frame, to keep the conformer with fewest contacts.
    cgenff : str, optional
        Path to the ``cgenff`` program (default: the one on ``PATH``).
    n_confs : int, optional
        Conformers per ligand (see :func:`pose_ligands`).
    seed : int, optional
        Random seed of the embedding.
    toppar : str or Path, optional
        CHARMM36 directory; its ``par_all36_cgenff.prm`` version is compared with the
        stream files'.

    Returns
    -------
    bool
        Whether every ligand has its stream file, so ``out_dir`` is ready for prep.
    """
    from rdkit import Chem
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = read_smiles_table(table_path)
    if len(table) < 2:
        raise ValueError(f'{table_path}: need at least two ligands, found {len(table)}')
    todo = [(n, s) for n, s in table if not (out / f'{n}.mol2').is_file()]
    stale = _mismatched(out, [(n, smi) for n, smi in table if (out / f'{n}.mol2').is_file()])
    if stale:
        raise ValueError(
            f'{len(stale)} ligand(s) in {out} no longer match the table: '
            + ', '.join(f'{n} (file {have}, table {want})' for n, have, want in stale[:4])
            + ('; ...' if len(stale) > 4 else '')
            + f'. Files already in {out} are kept so a pose or stream file fixed by hand '
            'survives a rerun, which means an edited SMILES is otherwise ignored. Delete '
            'those files (or the directory) and run again')
    report = {}
    if todo:
        pose = read_pose(pose_path) if pose_path else None
        protein_xyz = None
        if protein_pdb is not None:
            from mllf.file_handling.read_pdb import parse_pdb_records
            protein_xyz = np.array([r['xyz'] for r in parse_pdb_records(protein_pdb)
                                    if not r['name'].startswith('H')])
        for res in pose_ligands(table, pose, protein_xyz, n_confs, seed):
            if res.name in dict(todo):
                write_mol2(res.mol, out / f'{res.name}.mol2', res.name)
                report[res.name] = res
        log.info(f'{len(todo)} ligands posed and written to {out}')
    (out / 'mol_list.txt').write_text('\n'.join(n for n, _ in table) + '\n')

    exe = cgenff or shutil.which('cgenff')
    penalties = {}
    missing = [n for n, _ in table if not (out / f'{n}.str').is_file()
               and not (out / f'{n}.rtf').is_file()]
    if missing and not exe:
        log.warning(f'cgenff is not installed: {len(missing)} ligands have no stream file. Run '
                    f'cgenff on the mol2 files in {out} (or the CGenFF web server), save each '
                    f'as NAME.str there, and run mllf prep again on the same table')
    elif missing:
        for n in missing:
            penalties[n] = run_cgenff(out / f'{n}.mol2', out / f'{n}.str', exe)
        log.info(f'cgenff wrote {len(missing)} stream files')
    high = {n: p for n, p in penalties.items() if p > PENALTY_WARN}
    if high:
        log.warning(f'CGenFF penalties above {PENALTY_WARN:g} (poor analogy; validate those '
                    f"parameters): {', '.join(f'{n} {p:g}' for n, p in sorted(high.items()))}")

    versions = {}
    for n, _ in table:
        if (out / f'{n}.str').is_file():
            versions[n] = cgenff_version((out / f'{n}.str').read_text())
    found = {v for v in versions.values() if v}
    if len(found) > 1:
        log.warning(f'the stream files are for different CGenFF versions {sorted(found)}; '
                    'make them all with one cgenff version')
    prm = Path(toppar) / 'par_all36_cgenff.prm' if toppar else None
    if found and prm is not None and prm.is_file():
        ff = cgenff_version(prm.read_text(errors='replace'))
        if ff and ff not in found:
            log.warning(f'the stream files are for CGenFF {sorted(found)} but {prm} is CGenFF '
                        f'{ff}; use the parameter file of the version that wrote them')

    lines = [f"{'ligand':>14s} {'core RMSD':>9s} {'contacts':>8s} {'penalty':>8s}  "
             'SMILES; notes']
    for n, smi in table:
        res = report.get(n)
        rmsd = f'{res.core_rmsd_a:9.3f}' if res else f"{'kept':>9s}"
        contacts = f'{res.contacts:8d}' if res and res.contacts is not None else f"{'-':>8s}"
        pen = f'{penalties[n]:8.1f}' if n in penalties else f"{'-':>8s}"
        notes = '; '.join(res.notes) if res and res.notes else ''
        lines.append(f'{n:>14s} {rmsd} {contacts} {pen}  {Chem.CanonSmiles(smi)}'
                     + (f'; {notes}' if notes else ''))
    (out / 'poses.txt').write_text('\n'.join(lines) + '\n')
    return not [n for n, _ in table if not (out / f'{n}.str').is_file()
                and not (out / f'{n}.rtf').is_file()]


def cgenff_version(text: str) -> str | None:
    """The CGenFF force-field version a stream or parameter file is written for."""
    # 'For use with CGenFF version 5.0' or, from newer cgenff programs, 'For use with
    # CGenFF topology and parameter files version 5.0'
    m = re.search(r'For use with CGenFF\b[^\n]*?version\s+([0-9.]+)', text)
    if m:
        return m.group(1)
    m = re.search(r'Charmm General Force Field v\.\s*([0-9.]+)', text, re.IGNORECASE)
    return m.group(1) if m else None


def run_cgenff(mol2, out_str, executable: str | None = None) -> float:
    """Write a ligand's CGenFF stream file with the ``cgenff`` program.

    Parameters
    ----------
    mol2 : str or Path
        The ligand.
    out_str : str or Path
        Stream file to write.
    executable : str, optional
        Path to ``cgenff`` (default: the one on ``PATH``).

    Returns
    -------
    float
        The highest parameter or charge penalty in the stream file.

    Raises
    ------
    FileNotFoundError
        If ``cgenff`` is not installed.
    RuntimeError
        If it fails.
    """
    exe = executable or shutil.which('cgenff')
    if not exe:
        raise FileNotFoundError('cgenff')
    proc = subprocess.run([exe, str(mol2)], capture_output=True, text=True)
    if proc.returncode != 0 or 'read rtf' not in proc.stdout:
        raise RuntimeError(f'cgenff failed on {mol2}: {proc.stderr.strip()[-500:]}')
    Path(out_str).write_text(proc.stdout)
    penalties = [float(p) for p in re.findall(r'penalty=\s*([0-9.]+)', proc.stdout)]
    return max(penalties, default=0.0)
