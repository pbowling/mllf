"""RTF file parser

Provides helpers to parse RTF files (example in examples/training_files)
and extract ATOM lines. Each ATOM line is expected to have the format:

    ATOM <name> <type> <charge>

We collect the atom types (third column) and sum the charges (last column).

Functions:
- parse_rtf_file(path) -> dict with keys: site, sub, atom_types (list), total_charge (float)
- parse_rtf_dir(directory) -> dict mapping "site{n}_sub{m}" -> parsed dict
- read_residue_charges(paths) -> dict mapping residue/patch name -> net charge

"""

from __future__ import annotations

import os
import re


ATOM_RE = re.compile(r'^\s*ATOM\s+(\S+)\s+(\S+)\s+(-?\d+\.?\d*)')
BOND_RE = re.compile(r'^\s*BOND\s+(.*)')
FNAME_RE = re.compile(r'site(\d+)_sub(\d+)', re.IGNORECASE)


def parse_rtf_file(path: str) -> dict[str, object]:
    """Parse a single RTF/PRES fragment file and return extracted info.

    Returns a dict:
      - "site": int, "sub": int
      - "atom_names": [str]; ordered ATOM names (matches PDB atom ordering)
      - "atom_types": [str]; CHARMM atom types (same order)
      - "charges": [float], "total_charge": float
      - "bonds": List[Tuple[str,str]]; atom-name pairs from BOND lines

    If the filename doesn't contain site/sub, site/sub will be None.

    Note: Lone pairs (atom types starting with 'LP') are filtered out as they are
    virtual sites that don't correspond to real atoms in PDB files.
    """
    atom_names: list[str] = []
    atom_types: list[str] = []
    charges: list[float] = []
    total_charge = 0.0
    bonds: list[tuple] = []

    # try to extract site/sub from filename
    basename = os.path.basename(path)
    m = FNAME_RE.search(basename)
    site = int(m.group(1)) if m else None
    sub = int(m.group(2)) if m else None

    with open(path) as fh:
        lines = fh.readlines()

    # --- ATOM pass ---
    for line in lines:
        mo = ATOM_RE.match(line)
        if not mo:
            continue
        atom_name, atom_type, charge_str = mo.groups()

        # Skip lone pairs (virtual sites) - they don't appear in PDB files
        if atom_type.startswith('LP'):
            continue

        atom_names.append(atom_name)
        atom_types.append(atom_type)
        try:
            charge = float(charge_str)
            charges.append(charge)
            total_charge += charge
        except ValueError:
            charges.append(0.0)

    # eliminate tiny floating-point residues from summation
    if abs(total_charge) < 1e-8:
        total_charge = 0.0

    # --- BOND pass ---
    # BOND lines list atom-name pairs: "BOND A1 A2  A3 A4 ..."
    # Continuation lines (without BOND keyword) also list pairs.
    in_bond_section = False
    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith('BOND'):
            in_bond_section = True
            # strip the BOND keyword and parse pairs from the rest
            rest = re.sub(r'^\s*BOND\s*', '', line, flags=re.IGNORECASE)
        elif in_bond_section:
            # Stop at any new section keyword
            if re.match(r'^\s*(IMPR|ANGL|DIHE|IC\s|END|DELE|PATC|ATOM|RESI|PRES|MASS)',
                        stripped, re.IGNORECASE):
                in_bond_section = False
                continue
            rest = line
        else:
            continue

        tokens = rest.split()
        # Pairs: (tokens[0],tokens[1]), (tokens[2],tokens[3]), ...
        for k in range(0, len(tokens) - 1, 2):
            a1, a2 = tokens[k], tokens[k + 1]
            # Only include bonds involving real (non-lone-pair) atoms
            if not a1.startswith('LP') and not a2.startswith('LP'):
                bonds.append((a1, a2))

    return {
        "site": site,
        "sub": sub,
        "atom_names": atom_names,
        "atom_types": atom_types,
        "charges": charges,
        "total_charge": total_charge,
        "bonds": bonds,
        "filename": basename,
        "filepath": path,
    }


def parse_rtf_dir(directory: str) -> dict[str, dict[str, object]]:
    """Parse all .rtf/.rft files in a directory and return a mapping keyed by site_sub.

    The key used is `site{site}_sub{sub}` when site/sub are found in the filename.
    Files without matching names are keyed by the filename.
    """
    results: dict[str, dict[str, object]] = {}
    for entry in sorted(os.listdir(directory)):
        if not entry.lower().endswith('.rtf') and not entry.lower().endswith('.rft'):
            continue
        path = os.path.join(directory, entry)
        parsed = parse_rtf_file(path)
        if parsed['site'] is not None and parsed['sub'] is not None:
            key = f"site{parsed['site']}_sub{parsed['sub']}"
        else:
            key = os.path.splitext(entry)[0]
        results[key] = parsed
    return results


RESI_RE = re.compile(r'^\s*(RESI|PRES)\s+(\S+)\s+(-?\d+\.?\d*)', re.IGNORECASE)


def read_residue_charges(paths) -> dict[str, float]:
    """Net charge of every residue and patch in CHARMM topology files.

    Args:
        paths: RTF or stream files (e.g. top_all36_prot.rtf, toppar_water_ions.str).
               Files that do not exist are skipped.

    Returns:
        dict mapping residue or patch name (upper case) to the charge (e) on its
        RESI or PRES line. The first definition of a name wins, as in CHARMM.
    """
    charges: dict[str, float] = {}
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, errors='replace') as f:
            for line in f:
                m = RESI_RE.match(line)
                if m:
                    charges.setdefault(m.group(2).upper(), float(m.group(3)))
    return charges


def infer_element_from_cgenff_type(atom_type: str) -> str:
    """Infer element from CGenFF atom type name.

    CGenFF atom types typically start with element symbol:
    - CG2R61, CG321, etc. -> C (carbon)
    - HGR61, HGA2, etc. -> H (hydrogen)
    - BRGR1 -> Br (bromine)
    - CLGR1 -> Cl (chlorine)
    - FGR1, FGA3 -> F (fluorine)
    - etc.

    Args:
        atom_type: CGenFF atom type string (e.g., 'BRGR1', 'CG2R61')

    Returns:
        Element symbol (e.g., 'Br', 'C')
    """
    atom_type_upper = atom_type.upper()

    # Check two-letter elements first (must come before single-letter)
    two_letter_elements = ['BR', 'CL', 'AL', 'SE']
    for elem in two_letter_elements:
        if atom_type_upper.startswith(elem):
            # Return proper capitalization
            return elem.capitalize()

    # Check single-letter elements
    first_char = atom_type[0].upper()
    if first_char in ['H', 'C', 'N', 'O', 'F', 'S', 'P', 'B', 'I', 'K']:
        return first_char

    # Unknown - return 'X'
    return 'X'
