"""PDB writer for CHARMM-style coordinate files

Writes the layout CHARMM reads with ``read.pdb(..., resid=True)``: a residue name
of up to four characters in columns 18-21 and a segment ID in columns 73-76.

Functions:
- format_atom_line(serial, name, resname, resid, xyz, segid) -> str: one ATOM record
- write_pdb(path, records, remark) -> None: write ATOM records
- translate_pdb(src, dst, shift) -> None: copy a PDB file with every atom moved

"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# Largest residue number that fits columns 23-26; CHARMM reads residues by number,
# so longer segments must be split.
MAX_PDB_RESID = 9999


def format_atom_line(serial: int, name: str, resname: str, resid, xyz, segid: str) -> str:
    """Format one ATOM record in CHARMM's PDB layout.

    Args:
        serial: Atom serial number; it wraps at 100000, which CHARMM ignores.
        name: Atom name (up to four characters).
        resname: Residue name (up to four characters).
        resid: Residue number, at most MAX_PDB_RESID.
        xyz: Coordinates (Angstrom).
        segid: Segment ID (up to four characters).

    Returns:
        The record, without a newline.

    Raises:
        ValueError: If the residue number does not fit four columns.
    """
    if len(str(resid)) > 4:
        raise ValueError(f'residue number {resid} does not fit PDB columns 23-26; '
                         f'split the segment at {MAX_PDB_RESID} residues')
    atom = name if len(name) == 4 else f' {name:<3s}'
    x, y, z = xyz
    return (f'ATOM  {serial % 100000:5d} {atom} {resname:<4s} {str(resid):>4s}    '
            f'{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00      {segid:<4s}')


def write_pdb(path, records, remark: str | None = None) -> None:
    """Write ATOM records to a CHARMM-style PDB file.

    Args:
        path: File to write.
        records: Iterable of (name, resname, resid, segid, xyz) per atom.
        remark: Optional text for a REMARK line at the top.
    """
    lines = [f'REMARK {remark}'] if remark else []
    for serial, (name, resname, resid, segid, xyz) in enumerate(records, start=1):
        lines.append(format_atom_line(serial, name, resname, resid, xyz, segid))
    lines += ['TER', 'END']
    Path(path).write_text('\n'.join(lines) + '\n')


def translate_pdb(src, dst, shift) -> None:
    """Copy a PDB file, moving every ATOM and HETATM record by ``shift``.

    Only the coordinate columns (31-54) change, so names, numbering and segment
    IDs stay exactly as written.

    Args:
        src: PDB file to read.
        dst: PDB file to write (may be ``src``).
        shift: Translation (Angstrom), length 3.
    """
    shift = np.asarray(shift, dtype=float)
    out = []
    for line in Path(src).read_text().splitlines():
        if line.startswith(('ATOM', 'HETATM')):
            x, y, z = np.array([float(line[30:38]), float(line[38:46]),
                                float(line[46:54])]) + shift
            line = f'{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}'
        out.append(line)
    Path(dst).write_text('\n'.join(out) + '\n')
