"""Ligand structures and CGenFF topologies for ``mllf prep``.

Each ligand is a Tripos mol2 file (coordinates, elements) with a CHARMM topology
and parameters: a CGenFF stream file (``NAME.str``, as written by the ``cgenff``
program) or ``NAME.rtf`` with ``NAME.prm``, which are used when both exist. The
topology's atom
names must match the mol2 file's, and atom names must be unique within a ligand.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


__all__ = ['Ligand', 'Parameters', 'ligand_names', 'read_ligand', 'read_ligands']

# Parameter sections of a CHARMM parameter file, by their first four letters,
# and the number of atom types that key each entry.
_PRM_SECTIONS = {'BOND': 2, 'ANGL': 3, 'DIHE': 4, 'IMPR': 4, 'IMPH': 4}
# Topology keywords that bond atoms; CGenFF writes BOND, other tools DOUBLE etc.
_BOND_WORDS = ('BOND', 'DOUB', 'TRIP', 'AROM')


@dataclass
class Parameters:
    """Bonded parameters of one ligand's parameter file.

    Each section maps a tuple of atom types to the text of the parameter values
    (kept as written, so they are copied without reformatting). Dihedral keys
    end with the multiplicity, since one type quadruplet can have several terms.
    """

    bonds: dict = field(default_factory=dict)
    angles: dict = field(default_factory=dict)
    dihedrals: dict = field(default_factory=dict)
    impropers: dict = field(default_factory=dict)


@dataclass
class Ligand:
    """One ligand: atoms in topology order, with coordinates, types and charges.

    Attributes
    ----------
    name : str
        Ligand name (the file stem).
    atoms : list of str
        Atom names in topology order, including lone pairs.
    file_order : list of str
        Atom names in mol2 order, then the lone pairs; the common-core search
        walks atoms in this order, as msld-py-prep does.
    element : dict
        Atom name to element symbol (``'LP'`` for lone pairs).
    xyz : dict
        Atom name to coordinates (Angstrom); lone pairs have none.
    atom_type : dict
        Atom name to CGenFF atom type.
    charge : dict
        Atom name to partial charge (e).
    bonds : list of tuple
        Bonded atom-name pairs, in topology order.
    impropers : list of tuple
        Improper dihedral atom-name quadruplets.
    lone_pairs : list of dict
        Lone-pair definitions: ``lp``, ``host``, ``other``, ``dist`` and ``scal``.
    masses : list of str
        ``MASS`` lines of the topology, if any.
    net_charge : float
        Charge on the topology's ``RESI`` line (e).
    rtf_version : str
        Version line of the topology (e.g. ``'36 1'``).
    parameters : Parameters
        The ligand's own bonded parameters.
    """

    name: str
    atoms: list = field(default_factory=list)
    file_order: list = field(default_factory=list)
    element: dict = field(default_factory=dict)
    xyz: dict = field(default_factory=dict)
    atom_type: dict = field(default_factory=dict)
    charge: dict = field(default_factory=dict)
    bonds: list = field(default_factory=list)
    impropers: list = field(default_factory=list)
    lone_pairs: list = field(default_factory=list)
    masses: list = field(default_factory=list)
    net_charge: float = 0.0
    rtf_version: str = '36 1'
    parameters: Parameters = field(default_factory=Parameters)

    def is_hydrogen(self, atom: str) -> bool:
        """Whether ``atom`` is a hydrogen."""
        return self.element[atom] == 'H'

    def is_lone_pair(self, atom: str) -> bool:
        """Whether ``atom`` is a lone pair (a massless virtual site)."""
        return self.element[atom] == 'LP'

    def heavy_atoms(self) -> list[str]:
        """Atoms that are neither hydrogens nor lone pairs, in topology order."""
        return [a for a in self.atoms if self.element[a] not in ('H', 'LP')]

    def neighbors(self) -> dict[str, list[str]]:
        """Atom name to its bonded atoms, in topology order."""
        out: dict[str, list[str]] = {a: [] for a in self.atoms}
        for a, b in self.bonds:
            out[a].append(b)
            out[b].append(a)
        return out


def _code(line: str) -> str:
    """A topology or parameter line without its ``!`` comment."""
    return line.split('!', 1)[0].strip()


def _read_mol2(path: Path) -> tuple[list[str], dict, dict]:
    """Atom names, elements and coordinates of a Tripos mol2 file."""
    names, element, xyz = [], {}, {}
    section = None
    for line in path.read_text().splitlines():
        if line.startswith('@<TRIPOS>'):
            section = line.strip()
            continue
        if section != '@<TRIPOS>ATOM' or not line.strip():
            continue
        fields = line.split()
        name = fields[1]
        if name in element:
            raise ValueError(f'{path}: atom name {name} is used twice; atom names must be '
                             'unique within a ligand (in the mol2 and topology files)')
        names.append(name)
        sybyl = fields[5].split('.')[0]
        element[name] = sybyl.capitalize() if len(sybyl) > 1 else sybyl.upper()
        xyz[name] = np.array([float(fields[2]), float(fields[3]), float(fields[4])])
    if not names:
        raise ValueError(f'{path}: no @<TRIPOS>ATOM records')
    return names, element, xyz


def _split_stream(text: str) -> tuple[list[str], list[str]]:
    """The topology and parameter blocks of a CHARMM stream file."""
    rtf, prm, block = [], [], None
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith('read rtf'):
            block = rtf
            continue
        if low.startswith('read para'):
            block = prm
            continue
        if block is not None:
            if low.startswith('end'):
                block = None
                continue
            block.append(line)
    if not rtf:
        raise ValueError('no "read rtf" block')
    return rtf, prm


def _parse_rtf(lines, lig: Ligand) -> None:
    """Fill ``lig``'s atoms, types, charges, bonds and impropers from topology lines."""
    version_seen = False
    for raw in lines:
        if raw.startswith('*'):
            continue
        line = _code(raw)
        if not line:
            continue
        words = line.split()
        key = words[0].upper()
        if not version_seen and re.fullmatch(r'\d+', words[0]):
            lig.rtf_version = ' '.join(words[:2])
            version_seen = True
        elif key == 'MASS':
            lig.masses.append(raw.rstrip())
        elif key == 'RESI':
            lig.net_charge = float(words[2])
        elif key == 'ATOM':
            name = words[1]
            lig.atom_type[name] = words[2]
            lig.charge[name] = float(words[3])
            lig.atoms.append(name)
        elif key[:4] in _BOND_WORDS:
            pairs = words[1:]
            lig.bonds += [(pairs[i], pairs[i + 1]) for i in range(0, len(pairs) - 1, 2)]
        elif key[:4] == 'IMPR':
            quads = words[1:]
            lig.impropers += [tuple(quads[i:i + 4]) for i in range(0, len(quads) - 3, 4)]
        elif key.startswith('LONE'):
            # LONEPAIR <kind> LP HOST OTHER DIST d SCAL s (CGenFF writes COLINEAR)
            upper = [w.upper() for w in words]
            lig.lone_pairs.append({
                'lp': words[2], 'host': words[3], 'other': words[4],
                'dist': words[upper.index('DIST') + 1] if 'DIST' in upper else '0.0',
                'scal': words[upper.index('SCAL') + 1] if 'SCAL' in upper else '0.0',
            })


def _parse_prm(lines) -> Parameters:
    """Bonded parameters from parameter-file lines."""
    params = Parameters()
    targets = {'BOND': params.bonds, 'ANGL': params.angles, 'DIHE': params.dihedrals,
               'IMPR': params.impropers, 'IMPH': params.impropers}
    section = None
    for raw in lines:
        if raw.startswith('*'):
            continue
        line = _code(raw)
        if not line:
            continue
        words = line.split()
        head = words[0].upper()[:4]
        if len(words) == 1 or head in ('NONB', 'NBFI', 'CMAP', 'HBON', 'ATOM', 'END'):
            section = head if head in _PRM_SECTIONS else None
            continue
        if section is None:
            continue
        n = _PRM_SECTIONS[section]
        types, values = tuple(words[:n]), ' '.join(words[n:])
        if section == 'DIHE':
            types = types + (words[n + 1],)       # the multiplicity
        targets[section].setdefault(types, values)
    return params


def read_ligand(directory, name: str) -> Ligand:
    """Read one ligand's mol2 file and CGenFF topology and parameters.

    Parameters
    ----------
    directory : str or Path
        Directory holding ``NAME.mol2`` and either ``NAME.str`` or
        ``NAME.rtf`` with ``NAME.prm``.
    name : str
        Ligand name (file stem).

    Raises
    ------
    FileNotFoundError
        If the structure or topology is missing.
    ValueError
        If the mol2 and topology atoms differ.
    """
    directory = Path(directory)
    mol2 = directory / f'{name}.mol2'
    if not mol2.is_file():
        raise FileNotFoundError(mol2)
    stream, rtf, prm = (directory / f'{name}{ext}' for ext in ('.str', '.rtf', '.prm'))
    # NAME.rtf wins over NAME.str, as in msld-py-prep (msld_chk splits the stream
    # file only when no topology exists), so a hand-edited topology is used.
    stream_rtf, stream_prm = [], []
    if stream.is_file():
        try:
            stream_rtf, stream_prm = _split_stream(stream.read_text())
        except ValueError as err:
            raise ValueError(f'{stream}: {err}') from err
    if rtf.is_file():
        rtf_lines = rtf.read_text().splitlines()
    elif stream_rtf:
        rtf_lines = stream_rtf
    else:
        raise FileNotFoundError(f'{stream} (or {rtf} with {prm.name}): every ligand needs a '
                                'CGenFF topology')
    # Parameters are keyed by atom type, so the stream file's apply to an edited
    # topology too when there is no NAME.prm.
    prm_lines = prm.read_text().splitlines() if prm.is_file() else stream_prm
    lig = Ligand(name=name)
    names, element, xyz = _read_mol2(mol2)
    _parse_rtf(rtf_lines, lig)
    lig.parameters = _parse_prm(prm_lines)
    real = [a for a in lig.atoms if not a.upper().startswith('LP')]
    if sorted(real) != sorted(names):
        only_mol2 = sorted(set(names) - set(real))
        only_rtf = sorted(set(real) - set(names))
        raise ValueError(f'{name}: the mol2 and topology atoms differ (only in mol2: '
                         f'{only_mol2[:5]}; only in topology: {only_rtf[:5]})')
    for a in lig.atoms:
        lig.element[a] = element.get(a, 'LP')
        if a in xyz:
            lig.xyz[a] = xyz[a]
    lig.file_order = names + [a for a in lig.atoms if a not in xyz]
    return lig


def ligand_names(directory, mol_list=None) -> list[str]:
    """The ligands to prepare, in order.

    Parameters
    ----------
    directory : str or Path
        Directory of ``NAME.mol2`` files.
    mol_list : str or Path, optional
        File of ligand names, one per line, without ``.mol2``. Defaults to
        ``mol_list.txt`` in ``directory`` if present, otherwise every ``.mol2``
        file in natural order (``2`` before ``10``).

    Notes
    -----
    The order numbers the substituents: after the reference ligand's, each
    site's substituents follow the order of the ligands they come from.
    """
    directory = Path(directory)
    listed = Path(mol_list) if mol_list else directory / 'mol_list.txt'
    if mol_list or listed.is_file():
        return [line.split()[0] for line in listed.read_text().splitlines() if line.strip()]

    def natural(p):
        return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', p.stem)]
    return [p.stem for p in sorted(directory.glob('*.mol2'), key=natural)]


def read_ligands(directory, names) -> list[Ligand]:
    """Read the ligands ``names`` from ``directory`` (see :func:`read_ligand`)."""
    return [read_ligand(directory, n) for n in names]
