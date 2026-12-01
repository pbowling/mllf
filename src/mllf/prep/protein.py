"""Protein segments for the protein leg: terminal patches, chain breaks and net charge.

The protein file is a CHARMM-style PDB file read with
:func:`mllf.file_handling.read_pdb.parse_pdb_records`: CHARMM residue names
(HSD, HSE or HSP for histidine) and a segment ID per chain.
"""
from __future__ import annotations

import numpy as np


__all__ = [
    'CAPPED_PATCHES',
    'CHARGED_PATCHES',
    'chain_breaks',
    'net_charge',
    'segment_patches',
    'split_segments',
]

# Longest C-N distance (Angstrom) read as a peptide bond. The bond is 1.33 A long;
# past 2.0 A, residues are missing between the two.
MAX_PEPTIDE_BOND_A = 2.0

# Terminal patches of the CHARMM36 protein topology (top_all36_prot.rtf):
# N-terminal patch by default and for GLY and PRO, then the C-terminal patch.
CHARGED_PATCHES = {'first': 'NTER', 'GLY': 'GLYP', 'PRO': 'PROP', 'last': 'CTER'}
CAPPED_PATCHES = {'first': 'ACE', 'GLY': 'ACE', 'PRO': 'ACP', 'last': 'CT3'}

# CHARMM36 amino acids, with protonation variants (CYM: deprotonated cysteine, as at
# zinc sites). chain_breaks checks the peptide bonds between these residues only. A
# segment that starts with one gets terminal patches; any other segment (waters, ions,
# cofactors) gets none.
AMINO_ACIDS = frozenset(
    'ALA ARG ASN ASP ASPP CYM CYS GLN GLU GLUP GLY HSD HSE HSP ILE LEU LSN LYS MET PHE '
    'PRO SER THR TRP TYR VAL'.split())


def split_segments(records) -> dict[str, list[dict]]:
    """Group PDB records by segment ID, keeping the order of first appearance.

    Raises
    ------
    ValueError
        If a record has no segment ID.
    """
    segments: dict[str, list[dict]] = {}
    for r in records:
        if not r['segid']:
            raise ValueError(
                f"atom {r['name']} of residue {r['resname']} {r['resid']} has no segment ID "
                '(PDB columns 73-76). Give every chain one, for example PROA and PROB.')
        segments.setdefault(r['segid'], []).append(r)
    return segments


def _residues(records) -> list[list[dict]]:
    """Consecutive runs of records with the same residue number."""
    residues: list[list[dict]] = []
    for r in records:
        if residues and residues[-1][0]['resid'] == r['resid']:
            residues[-1].append(r)
        else:
            residues.append([r])
    return residues


def chain_breaks(records, max_bond_a: float = MAX_PEPTIDE_BOND_A) -> list[tuple]:
    """Consecutive amino acids of one segment too far apart to be bonded.

    CHARMM bonds each residue of a segment to the next, so a stretch of missing
    residues becomes a bond several Angstrom long across the gap.

    Parameters
    ----------
    records : list of dict
        The records of one segment.
    max_bond_a : float, optional
        Longest C-N distance read as a peptide bond (Angstrom, default 2.0).

    Returns
    -------
    list of tuple
        ``(resid_before, resid_after, distance_a)`` for each break.
    """
    residues = [r for r in _residues(records) if r[0]['resname'] in AMINO_ACIDS]
    breaks = []
    for before, after in zip(residues, residues[1:]):
        c = next((a['xyz'] for a in before if a['name'] == 'C'), None)
        n = next((a['xyz'] for a in after if a['name'] == 'N'), None)
        if c is None or n is None:
            continue
        d = float(np.linalg.norm(c - n))
        if d > max_bond_a:
            breaks.append((before[0]['resid'], after[0]['resid'], d))
    return breaks


def segment_patches(records, termini: str = 'charged') -> tuple[str, str]:
    """First and last patches for one segment.

    Parameters
    ----------
    records : list of dict
        The records of one segment.
    termini : {'charged', 'capped'}
        Charged termini (NTER and CTER; GLYP or PROP for an N-terminal GLY or PRO)
        or neutral caps (ACE and CT3; ACP for an N-terminal PRO).

    Returns
    -------
    tuple of str
        ``(first, last)``; ``('NONE', 'NONE')`` for a segment that does not start
        with an amino acid.
    """
    patches = {'charged': CHARGED_PATCHES, 'capped': CAPPED_PATCHES}[termini]
    first = records[0]['resname']
    if first not in AMINO_ACIDS:
        return 'NONE', 'NONE'
    return patches.get(first, patches['first']), patches['last']


def net_charge(segments: dict[str, list[dict]], charges: dict[str, float],
               termini: str = 'charged') -> float:
    """Net charge (e) of the segments with their terminal patches.

    Parameters
    ----------
    segments : dict
        Segment ID to its records (from :func:`split_segments`).
    charges : dict
        Residue and patch charges, from
        :func:`mllf.file_handling.read_rtf.read_residue_charges`.
    termini : {'charged', 'capped'}
        Terminal patches, as in :func:`segment_patches`.

    Raises
    ------
    ValueError
        If a residue or patch is not in ``charges``.
    """
    total = 0.0
    missing = set()
    for records in segments.values():
        names = [res[0]['resname'].upper() for res in _residues(records)]
        names += [p for p in segment_patches(records, termini) if p != 'NONE']
        for name in names:
            if name in charges:
                total += charges[name]
            else:
                missing.add(name)
    if missing:
        raise ValueError(
            f"no topology charge for {', '.join(sorted(missing))}. Use CHARMM residue names "
            '(HSD, HSE or HSP for histidine), or give the charge with --protein-charge.')
    return total
