"""Generate all combinations of site/sub files into separate directories.

This utility scans an input directory for files matching the pattern
`site{site}_sub{sub}_{label}.{ext}` (e.g., `site1_sub2_pres.rtf`, `site1_sub2_frag.pdb`)
and creates output subdirectories, one per combination. For each combination, it copies
the relevant files, renaming them so sub-indices start at 1 within the new directory.

Each generated combination directory contains:
- `prep/`: Copy of input prep directory with renamed RTF/PDB files
- `msld_flat.py`: Simulation script (if included via --include pattern)
- `mapping.json`: Records original file paths and new names
- `info.py`: Configuration dict with nsubs, nblocks, temp, etc.
- `core.json`: For a single-site combo of a multi-site system, the substituent
  each left-out site holds fixed in the core (its first, or the one
  ``combo_info['core_subs']`` names)
- `run.sh`: Executable SLURM submission script for running simulations

Example::

  input_dir/
    site1_sub1_pres.rtf
    site1_sub1_frag.pdb
    site1_sub2_pres.rtf
    site1_sub2_frag.pdb
    site1_sub3_pres.rtf
    site1_sub3_frag.pdb

Running ``mllf combos input_dir --out combos_out`` produces directories like::

  combos_out/comb_0001_site1_subs_1_2/
    |-- prep/
    |   |-- site1_sub1_pres.rtf    (renamed if necessary, see mapping.json)
    |   |-- site1_sub1_frag.pdb
    |   |-- site1_sub2_pres.rtf    (renamed if necessary, see mapping.json)
    |   |-- site1_sub2_frag.pdb
    |   |-- top_all36_msld.rtf     (unchanged from input prep/)
    |   |-- par_all36_msld.prm     (unchanged from input prep/)
    |   `-- ... (other prep files)
    |-- msld_flat.py               (if included via --include)
    |-- mapping.json
    |-- info.py
    `-- run.sh

Combination Generation Logic:

- Generates both within-site and cross-site combinations
- Within-site: Each substituent can be the "anchor" with others as tail

  - Anchor is always first, tail is sorted
  - Example: anchor=1 generates [1,2], [1,3], [1,2,3], etc.
  - Example: anchor=2 generates [2,1], [2,3], [2,1,3], etc.
  - Minimum 2 substituents per combination

- Cross-site: Cartesian product of within-site selections across sites

  - Each site contributes >= 2 substituents
  - Example: site1 has 75 selections, site2 has 186 selections
  - Generates 75 x 186 = 13,950 cross-site combinations

- Total combinations grow significantly with multiple sites

Additional Features:
- RTF PRES tokens are automatically renumbered to match new indices
- Include patterns allow copying extra files (e.g., prep/, msld_flat.py)
- Archive mode creates .tar.gz files for storage
"""
from __future__ import annotations

import itertools
import json
import logging
import re
import shutil
import warnings
from glob import glob
from pathlib import Path
from shutil import copy2, make_archive

from mllf.slurm import job_script


log = logging.getLogger(__name__)


SITE_SUB_RE = re.compile(r"site(\d+)_sub(\d+)_([A-Za-z0-9_-]+)\.([A-Za-z0-9]+)$", re.IGNORECASE)


def find_site_sub_files(input_dir: Path) -> dict[int, dict[int, dict[tuple[str, str], Path]]]:
    """Scan input_dir and prep subdirectory for site/sub files.

    Only files matching the pattern `site{site}_sub{sub}_{label}.{ext}` are considered.
    For example: site1_sub2_pres.rtf, site1_sub2_frag.pdb
    Searches both input_dir and input_dir/prep if it exists.

    Args:
        input_dir: Directory containing site/sub files or prep subdirectory.

    Returns:
        Nested dict mapping site ID -> sub ID -> (label, ext) -> file path.
    """
    found: dict[int, dict[int, dict[str, Path]]] = {}

    # Search in both the input_dir and input_dir/prep
    search_dirs = [input_dir]
    prep_dir = input_dir / 'prep'
    if prep_dir.exists() and prep_dir.is_dir():
        search_dirs.append(prep_dir)

    for search_path in search_dirs:
        for p in search_path.iterdir():
            if not p.is_file():
                continue
            m = SITE_SUB_RE.match(p.name)
            if not m:
                continue
            site = int(m.group(1))
            sub = int(m.group(2))
            label = m.group(3)
            ext = m.group(4)
            # store keyed by (label, ext) so we preserve per-file suffixes like
            # `_pres.rtf` and `_frag.pdb` and allow arbitrary additional files.
            # Don't overwrite if already found (input_dir takes precedence over prep/)
            key = (label, ext)
            if key not in found.setdefault(site, {}).setdefault(sub, {}):
                found[site][sub][key] = p.resolve()
    return found


def all_site_sub_combinations(found: dict[int, dict[int, dict[str, Path]]],
                              max_subs_per_site: int = 10) -> list[tuple[list[int], list[int]]]:
    """Generate all within-site and cross-site ordered combinations.

    For each site independently, enumerate all subsets of substituents of size >= 2
    using rotating anchor strategy. Then, generate cross-site combinations by
    selecting at least 2 substituents from each involved site.

    Within-site strategy:
    - For each sub as "anchor", generate combinations from remaining subs
    - Example with subs [1,2,3,4,5]:
      - Anchor 1: [1,2], [1,3], [1,4], [1,5], [1,2,3], [1,2,4], ...
      - Anchor 2: [2,1], [2,3], [2,4], [2,5], [2,1,3], [2,1,4], ...
    - Combination size is limited to max_subs_per_site (no combinations larger than this)

    Cross-site strategy:
    - For each combination of sites (pairs, triplets, etc.), generate all valid
      combinations where each site contributes >= 2 subs
    - Uses rotating anchor within each site component
    - Example: site1[1,2] x site2[3,4] generates multiple ordered combinations
    - Each site's contribution is limited to max_subs_per_site

    Args:
        found: Nested dict mapping site -> sub -> {(label, ext): Path}.
        max_subs_per_site: Maximum number of substituents per site in any combination
            (default: 10).
                          Combinations will include at most this many subs per site, but all
                          available subs can participate in different combinations.

    Returns:
        List of (sites_list, subs_list, subs_per_site_counts) tuples where:
        - sites_list: List of site IDs (e.g., [1] for within-site or [1, 2] for cross-site)
        - subs_list: List of selected sub indices (e.g., [1, 2, 3, 4])
          For cross-site, subs are concatenated from each site in order
        - subs_per_site_counts: Tuple of counts for cross-site (e.g., (2, 2) means
          first 2 subs from site1, next 2 from site2), or None for within-site
    """

    combos = []
    sites_with_enough_subs = {}

    for site, subs in found.items():
        if len(subs) < 2:
            continue

        sorted_subs = sorted(subs.keys())
        sites_with_enough_subs[site] = sorted_subs

        # Warn if site has more subs than the limit
        if len(sorted_subs) > max_subs_per_site:
            warnings.warn(f"Site {site} has {len(sorted_subs)} substituents. Individual "
                          f"combinations will be limited to at most {max_subs_per_site} "
                          "substituents per site. To include larger combinations, "
                          "increase max_subs_per_site parameter.", UserWarning, stacklevel=2)

    if not sites_with_enough_subs:
        return combos

    # Part 1: Within-site combinations
    for site, subs in sites_with_enough_subs.items():
        # Try each sub as anchor
        for anchor in subs:
            remaining = [s for s in subs if s != anchor]

            # Generate all combinations of size >= 1 from remaining subs
            # Combined with anchor, this gives combinations of size >= 2
            # Limit to max_subs_per_site - 1 (since anchor takes 1 slot)
            max_tail_size = min(len(remaining), max_subs_per_site - 1)
            for r in range(1, max_tail_size + 1):
                for tail_combo in itertools.combinations(remaining, r):
                    # Anchor always first, followed by sorted tail
                    combo_list = [anchor] + list(tail_combo)
                    # For within-site, return 3-tuple with None as third element
                    combos.append(([site], combo_list, None))

    # Part 2: Cross-site combinations
    # Generate combinations of sites (pairs, triplets, etc.)
    all_sites = sorted(sites_with_enough_subs.keys())
    if len(all_sites) >= 2:
        # For each combination of 2 or more sites
        for num_sites in range(2, len(all_sites) + 1):
            for site_combo in itertools.combinations(all_sites, num_sites):
                # For each site in this combination, generate within-site sub selections
                # Each site must contribute at least 2 subs, but no more than max_subs_per_site
                site_sub_options = []
                for site in site_combo:
                    subs = sites_with_enough_subs[site]
                    # Generate all possible within-site selections (size >= 2, <=
                    # max_subs_per_site) with rotating anchor
                    site_selections = []
                    for anchor in subs:
                        remaining = [s for s in subs if s != anchor]
                        # Limit tail size to ensure total doesn't exceed max_subs_per_site
                        max_tail_size = min(len(remaining), max_subs_per_site - 1)
                        for r in range(1, max_tail_size + 1):
                            for tail_combo in itertools.combinations(remaining, r):
                                combo_list = [anchor] + list(tail_combo)
                                site_selections.append(combo_list)
                    site_sub_options.append(site_selections)

                # Generate cartesian product of all site selections
                for cross_site_selection in itertools.product(*site_sub_options):
                    # Build sites list and concatenated subs list
                    # Also track the distribution of subs per site for later processing
                    sites_list = list(site_combo)
                    subs_list = []
                    subs_per_site_counts = []

                    for sub_selection in cross_site_selection:
                        subs_list.extend(sub_selection)
                        subs_per_site_counts.append(len(sub_selection))

                    # Store as tuple: (sites, subs, subs_per_site_counts)
                    # The counts tell us how to split the subs list back into per-site selections
                    combos.append((sites_list, subs_list, tuple(subs_per_site_counts)))

    return combos


def make_combo_dir_name(counter: int, sites: list[int], subs: list[int],
                        subs_per_site_counts: tuple[int, ...] | None = None) -> str:
    """Generate a directory name for a combination.

    Args:
        counter: Sequential combination number (for comb_NNNN prefix).
        sites: List of site IDs in this combination.
        subs: List of substituent IDs in this combination.
          For cross-site combos, subs are ordered by site.
        subs_per_site_counts: Tuple of sub counts per site for cross-site combos.
          E.g. (6, 4) means first 6 subs belong to sites[0], next 4 to sites[1].

    Returns:
        Directory name like:
        - Within-site: 'comb_0001_site1_subs_2_3_4'
        - Cross-site: 'comb_0001_site1_subs_1_2__site2_subs_3_4'

        Sites are separated by ``__``; substituent IDs for each site are listed
        after ``subs_`` separated by ``_``.  This is shorter than the old
        per-sub ``site{N}_{sub}`` format while remaining unambiguous.
    """
    parts = []

    if len(sites) == 1:
        # Within-site combination: all subs belong to same site
        s = sites[0]
        sub_str = "_".join(str(sub) for sub in subs)
        parts.append(f"site{s}_subs_{sub_str}")
    else:
        # Cross-site combination: one part per site
        idx = 0
        for i, site in enumerate(sites):
            if subs_per_site_counts is not None:
                count = subs_per_site_counts[i]
            else:
                # Fallback: even split (legacy behavior)
                n_per = len(subs) // len(sites)
                remainder = len(subs) % len(sites)
                count = n_per + (1 if i < remainder else 0)
            site_subs = subs[idx: idx + count]
            idx += count
            sub_str = "_".join(str(sub) for sub in site_subs)
            parts.append(f"site{site}_subs_{sub_str}")

    joined = "__".join(parts)
    return f"comb_{counter:04d}_{joined}"


# Combo directory names: generated (comb_0001_...) and staged ALF-style sets
# from combo_sets.group_combo_info (pair01_..., group01_...).
COMBO_DIR_RE = re.compile(r"^(comb_|(pair|group)\d+_site\d+_)")


def is_combo_dir_name(name: str) -> bool:
    """True if ``name`` is a combo directory (comb_*, pair*, group*)."""
    return bool(COMBO_DIR_RE.match(name))


# In a combo directory: the substituent each left-out site holds fixed in the
# core, {"fixed": {"<site>": <sub>}} (single-site combos of multi-site systems).
COMBO_CORE_FILE = 'core.json'


def read_combo_core(combo_dir) -> dict[int, int]:
    """{site: sub} a combo directory holds fixed in its core ({} if none, or a
    directory built before ``core.json`` was written)."""
    path = Path(combo_dir) / COMBO_CORE_FILE
    if not path.exists():
        return {}
    return {int(s): int(x) for s, x in json.loads(path.read_text()).get('fixed', {}).items()}


def check_combo_core(combo_dir, core_subs: dict[int, int]) -> None:
    """Raise ValueError unless ``combo_dir`` holds ``core_subs`` ({site: sub})
    fixed in its core. A directory without ``core.json`` was built with each
    left-out site at its first substituent."""
    recorded = read_combo_core(combo_dir)
    wrong = {int(s): (recorded.get(int(s), 1), int(x)) for s, x in core_subs.items()
             if recorded.get(int(s), 1) != int(x)}
    if wrong:
        raise ValueError(
            f"{combo_dir}: its core does not match the group it replicates: "
            + ', '.join(f'site {s} holds sub {have}, expected sub {want}'
                        for s, (have, want) in sorted(wrong.items()))
            + '; remove the directory to rebuild it')


def renumber_pres_tokens(content: str, old_site: int, old_sub: int,
                         new_site: int, new_sub: int) -> str:
    """Renumber PRES tokens in RTF file content.

    The PRES name assigned by py_prep (e.g. ``p1_20`` for mol020) does not
    necessarily match the substituent index used in the file name
    (e.g. ``site1_sub12_pres.rtf``).  We therefore extract the actual patch
    name from the first PRES line in the content and replace it with the
    canonical new name, rather than constructing an assumed old name from
    ``old_site``/``old_sub``.

    Args:
        content: RTF file content as string.
        old_site: Original site number (kept for API compatibility; not used).
        old_sub: Original substituent number (kept for API compatibility; not used).
        new_site: New site number.
        new_sub: New substituent number.

    Returns:
        Updated content with renumbered PRES tokens.
    """
    new_token = f"p{new_site}_{new_sub}"

    def _replace_pres_line(m: re.Match) -> str:
        line = m.group(0)
        parts = line.split()
        # PRES <name> <charge>; replace whatever the current name is
        if len(parts) >= 2:
            return line.replace(parts[1], new_token, 1)
        return line

    new_content, nsub = re.subn(r"(?m)^PRES.*$", _replace_pres_line, content, count=1)
    return new_content if nsub else content


def list_possible_combinations(input_dir: Path, out_dir: Path,
                               max_subs_per_site: int = 10) -> list[dict]:
    """List all possible combinations without creating directories.

    Args:
        input_dir: Directory containing site{n}_sub{m}_{label}.{ext} files.
        out_dir: Output directory where combination subdirs would be created.
        max_subs_per_site: Maximum number of substituents to consider per site (default: 10).

    Returns:
        List of dicts with keys: 'name', 'path', 'sites', 'subs', 'subs_per_site_counts'
    """
    found = find_site_sub_files(input_dir)
    if not found:
        raise RuntimeError(f"No site_sub files found in {input_dir}")

    # Check for sites with only 1 substituent and raise error
    single_sub_sites = [site for site, subs in found.items() if len(subs) == 1]
    if single_sub_sites:
        site_list = ", ".join(f"site{s}" for s in sorted(single_sub_sites))
        raise RuntimeError(
            f"Sites with only 1 substituent detected: {site_list}. "
            "MSLD simulations require at least 2 substituents per site. "
            "Please add more substituents or add these sites from the core structure files "
            "(e.g., core.pdb and core.rtf if using msld-py-prep)."
        )

    eligible = {s: subs for s, subs in found.items() if len(subs) >= 2}
    if not eligible:
        raise RuntimeError(f"No eligible sites with >=2 substituents found in {input_dir}")

    combos = all_site_sub_combinations(eligible, max_subs_per_site=max_subs_per_site)
    combo_list = []

    for cnt, combo_data in enumerate(combos, start=1):
        if len(combo_data) == 3 and combo_data[2] is not None:
            sites, subs, subs_per_site_counts = combo_data
        else:
            sites, subs = combo_data[0], combo_data[1]
            subs_per_site_counts = None

        name = make_combo_dir_name(cnt, sites, subs, subs_per_site_counts)
        combo_path = out_dir / name

        combo_list.append({
            'name': name,
            'path': str(combo_path),
            'sites': sites,
            'subs': subs,
            'subs_per_site_counts': subs_per_site_counts,
            'counter': cnt
        })

    return combo_list


def augment_core_with_excluded_sub1(
    core_rtf_path: Path,
    core_pdb_path: Path,
    sub1_rtf_path: Path,
    sub1_pdb_path: Path
) -> None:
    """Augment core.rtf and core.pdb with atoms from an excluded site's sub1.

    When generating single-site pair combinations (e.g., testing only site1 pairs),
    the core structure needs to include the first substituent from any excluded sites
    to maintain the complete molecular structure.

    Args:
        core_rtf_path: Path to the core.rtf file to be augmented (modified in place)
        core_pdb_path: Path to the core.pdb file to be augmented (modified in place)
        sub1_rtf_path: Path to the excluded site's sub1 _pres.rtf file
        sub1_pdb_path: Path to the excluded site's sub1 _frag.pdb file
    """
    # Parse sub1 RTF file to extract charge, atoms, and bonds
    sub1_rtf_content = sub1_rtf_path.read_text()

    # Extract charge from PRES line (format: PRES siteName charge)
    sub1_charge = 0.0
    pres_match = re.search(r'PRES\s+\S+\s+([-+]?\d+\.?\d*)', sub1_rtf_content)
    if pres_match:
        sub1_charge = float(pres_match.group(1))

    # Extract ATOM lines from sub1 RTF (between GROUP and BOND/IMPR/IC/END)
    sub1_atoms = []
    in_atom_section = False
    for line in sub1_rtf_content.split('\n'):
        stripped = line.strip()
        if stripped.startswith('GROUP'):
            in_atom_section = True
            continue
        if stripped.startswith(('BOND', 'IMPR', 'IC', 'END', 'DELE', 'PATC')):
            in_atom_section = False
        if in_atom_section and stripped.startswith('ATOM'):
            sub1_atoms.append(line)

    # Extract BOND lines from sub1 RTF
    sub1_bonds = []
    in_bond_section = False
    for line in sub1_rtf_content.split('\n'):
        stripped = line.strip()
        if stripped.startswith('BOND'):
            in_bond_section = True
        if in_bond_section:
            if stripped.startswith(('IMPR', 'IC', 'END', 'DELE', 'PATC')):
                break
            if stripped:  # Non-empty line in bond section
                sub1_bonds.append(line)

    # Parse sub1 PDB file to extract ATOM lines
    sub1_pdb_content = sub1_pdb_path.read_text()
    sub1_pdb_atoms = []
    for line in sub1_pdb_content.split('\n'):
        if line.startswith('ATOM'):
            sub1_pdb_atoms.append(line)

    # Idempotent: a combo directory reused by a later epoch keeps its already
    # augmented core files (they are only copied when missing), so skip a file
    # that already holds this substituent's atoms. Augmenting twice duplicates
    # atom names and CHARMM stops while reading core.rtf.
    def _rtf_atom_names(lines):
        return {line.split()[1].upper() for line in lines
                if line.strip().startswith('ATOM') and len(line.split()) > 1}

    def _pdb_atom_names(lines):
        return {line[12:16].strip().upper() for line in lines
                if line.startswith(('ATOM', 'HETATM'))}

    core_rtf_content = core_rtf_path.read_text()
    core_rtf_lines = core_rtf_content.split('\n')
    sub1_names = _rtf_atom_names(sub1_atoms)
    rtf_done = bool(sub1_names) and sub1_names <= _rtf_atom_names(core_rtf_lines)
    pdb_done = bool(sub1_pdb_atoms) and (
        _pdb_atom_names(sub1_pdb_atoms) <= _pdb_atom_names(core_pdb_path.read_text().split('\n')))
    if rtf_done and pdb_done:
        return

    # Augment core.rtf

    # Process the RTF file line by line
    final_rtf_lines = []
    header_done = False
    last_atom_idx = -1
    last_bond_idx = -1

    # First pass: find where to insert atoms and bonds
    for i, line in enumerate(core_rtf_lines):
        stripped = line.strip()
        if stripped.startswith('ATOM'):
            last_atom_idx = i
        elif stripped.startswith('BOND'):
            if last_bond_idx == -1:
                last_bond_idx = i
            # Keep updating to find the last BOND line
            elif i == last_bond_idx + 1 or (i > last_bond_idx and not any(
                    core_rtf_lines[j].strip().startswith(
                        ('BOND', 'IMPR', 'IC', 'END', 'DELE', 'PATC'))
                    for j in range(last_bond_idx + 1, i))):
                last_bond_idx = i

    # Second pass: build the output
    for i, line in enumerate(core_rtf_lines):
        stripped = line.strip()

        # Replace the first blank comment line (* followed by nothing/whitespace)
        # with augmentation comment
        if not header_done and line.strip() == '*':
            final_rtf_lines.append(
                '* Core augmented with atoms from excluded site\'s first substituent for '
                'single-site combination')
            final_rtf_lines.append('* ')  # Add blank comment line after augmentation comment
            header_done = True
            continue  # Skip the original blank comment line

        # Update RESI charge
        if stripped.startswith('RESI'):
            resi_match = re.search(r'(RESI\s+\S+\s+)([-+]?\d+\.?\d*)', line)
            if resi_match:
                prefix = resi_match.group(1)
                current_charge = float(resi_match.group(2))
                new_charge = current_charge + sub1_charge
                line = f"{prefix}{new_charge:.6f}"

        final_rtf_lines.append(line)

        # Insert sub1 atoms after the last original ATOM line
        if i == last_atom_idx and sub1_atoms:
            for atom_line in sub1_atoms:
                final_rtf_lines.append(atom_line)

        # Insert sub1 bonds after the last original BOND line
        if i == last_bond_idx and sub1_bonds:
            for bond_line in sub1_bonds:
                final_rtf_lines.append(bond_line)

    if not rtf_done:
        core_rtf_path.write_text('\n'.join(final_rtf_lines))
    if pdb_done:
        return

    # Augment core.pdb
    core_pdb_content = core_pdb_path.read_text()
    core_pdb_lines = core_pdb_content.split('\n')

    # Add REMARK at the top, then insert atoms before TER/END
    final_pdb_lines = []
    remark_added = False
    inserted = False

    for line in core_pdb_lines:
        # Add REMARK at the very beginning (before any ATOM lines)
        if not remark_added and (line.startswith('ATOM') or line.startswith('HETATM')):
            final_pdb_lines.append(
                'REMARK Core augmented with atoms from excluded site\'s first substituent')
            remark_added = True

        if not inserted and (line.startswith('TER') or line.startswith('END')):
            # Insert sub1 atoms before TER/END
            if sub1_pdb_atoms:
                final_pdb_lines.extend(sub1_pdb_atoms)
            inserted = True

        final_pdb_lines.append(line)

    core_pdb_path.write_text('\n'.join(final_pdb_lines))


# Prep files not copied into a combination. Minimized structures are only
# valid for the full substituent set and would give incorrect starting
# coordinates for a partial-substituent combination. Their absence sets
# minimizeflag=True in msld_flat.py so the combo minimises its own fresh
# coordinates.
_SKIP_PREP_FILES = {'minimized.crd', 'minimized.pdb', 'minimized.psf'}


def create_single_combination_dir(input_dir: Path, out_dir: Path, combo_info: dict,
                                  include_patterns: list[str] | None = None,
                                  verbose: bool = True, slurm: dict | None = None) -> Path:
    """Create a single combination directory with renamed files and support files.

    Args:
        input_dir: Directory containing site{n}_sub{m}_{label}.{ext} files.
        out_dir: Output directory where combination subdir will be created.
        combo_info: Dict with 'name', 'sites', 'subs', 'subs_per_site_counts', 'counter'.
        include_patterns: Glob patterns for extra files to copy (e.g., ['prep/*', '*.py']).
        slurm: The config's ``slurm:`` block, for the directory's run.sh
            (``mllf.slurm``); None writes only the generic defaults.

    Returns:
        Path to created directory.
    """
    found = find_site_sub_files(input_dir)

    sites = combo_info['sites']
    subs = combo_info['subs']
    subs_per_site_counts = combo_info.get('subs_per_site_counts')
    name = combo_info['name']

    combo_path = out_dir / name
    combo_path.mkdir(parents=True, exist_ok=True)

    mapping = []

    # Determine which subs belong to which site
    per_site_selected = {}
    if subs_per_site_counts is not None:
        idx = 0
        for i, site in enumerate(sites):
            count = subs_per_site_counts[i]
            per_site_selected[site] = subs[idx:idx + count]
            idx += count
    elif len(sites) == 1:
        per_site_selected[sites[0]] = list(subs)
    else:
        raise ValueError(f"Cross-site combo without counts: {sites}, {subs}")

    # Create prep directory and process files
    prep_in = input_dir / 'prep'
    prep_out = combo_path / 'prep'
    prep_out.mkdir(exist_ok=True)

    # Build old->new index mapping for renumbering
    # Map (original_site, original_sub) -> (new_site, new_sub_idx)
    old_to_new = {}

    # Create site renumber map to handle site renumbering
    site_renumber_map = {site: idx + 1 for idx, site in enumerate(sorted(sites))}

    # For each site, renumber substituents sequentially within that site
    for site in sites:
        selected_subs = per_site_selected[site]
        new_site = site_renumber_map[site]
        for new_sub_idx, sub in enumerate(selected_subs, start=1):
            old_to_new[(site, sub)] = (new_site, new_sub_idx)

    # Copy and rename site/sub files
    for site, selected_subs in per_site_selected.items():
        for sub in selected_subs:
            if site not in found or sub not in found[site]:
                continue

            new_site, new_sub_idx = old_to_new[(site, sub)]

            for (label, ext), src_path in found[site][sub].items():
                new_name = f"site{new_site}_sub{new_sub_idx}_{label}.{ext}"
                dst_path = prep_out / new_name

                if ext.lower() == 'rtf':
                    content = src_path.read_text()
                    content = renumber_pres_tokens(content, site, sub, new_site, new_sub_idx)
                    dst_path.write_text(content)
                else:
                    copy2(src_path, dst_path)

                mapping.append({
                    'original': str(src_path),
                    'new_name': new_name,
                    'original_site': site,
                    'original_sub': sub,
                    'new_site': new_site,
                    'new_sub': new_sub_idx,
                })

    # Copy support files from prep directory (all but _SKIP_PREP_FILES).
    if prep_in.exists():
        for item in prep_in.iterdir():
            if item.is_dir():
                # Symlink subdirectories (e.g. prep/pdb/) rather than copying
                dst = prep_out / item.name
                if not dst.exists():
                    dst.symlink_to(item.resolve())
            elif (item.is_file() and not SITE_SUB_RE.match(item.name)
                  and item.name not in _SKIP_PREP_FILES):
                dst = prep_out / item.name
                if not dst.exists():
                    copy2(item, dst)

    # Augment core files for single-site combinations: a site the combo leaves
    # out is held fixed in the core, at its first substituent unless
    # combo_info['core_subs'] names another (a replicated ALF group's core).
    core_subs = {int(s): int(x) for s, x in (combo_info.get('core_subs') or {}).items()}
    if set(core_subs) & set(sites):
        raise ValueError(f"{name}: core_subs {core_subs} names a site the combo perturbs")
    fixed = {}
    if len(sites) == 1 and len(found) > 1:
        excluded_sites = [s for s in found.keys() if s not in sites]
        for excluded_site in excluded_sites:
            sub = core_subs.get(excluded_site, 1)
            if sub not in found[excluded_site]:
                if excluded_site in core_subs:
                    raise FileNotFoundError(f"{name}: no files for core substituent "
                                            f"site{excluded_site}_sub{sub} in {input_dir}")
                continue
            sub_rtf = sub_pdb = None
            for (label, ext), path in found[excluded_site][sub].items():
                if ext.lower() == 'rtf' and 'pres' in label.lower():
                    sub_rtf = path
                elif ext.lower() == 'pdb' and 'frag' in label.lower():
                    sub_pdb = path
            core_rtf = prep_out / 'core.rtf'
            core_pdb = prep_out / 'core.pdb'
            if sub_rtf and sub_pdb and core_rtf.exists() and core_pdb.exists():
                if verbose:
                    log.debug(f"  Augmenting core with site{excluded_site}_sub{sub} for "
                              "single-site combo")
                augment_core_with_excluded_sub1(core_rtf, core_pdb, sub_rtf, sub_pdb)
                fixed[excluded_site] = sub
            elif excluded_site in core_subs:
                raise FileNotFoundError(f"{name}: core substituent site{excluded_site}_sub{sub} "
                                        "or the combo's core.rtf / core.pdb is missing")
    if set(core_subs) - set(fixed):
        raise ValueError(f"{name}: core_subs {core_subs} names a site that is not left out "
                         f"of a single-site combo (sites {sites})")
    if fixed:
        (combo_path / COMBO_CORE_FILE).write_text(
            json.dumps({'fixed': {str(s): x for s, x in sorted(fixed.items())}}, indent=2))

    # Write mapping.json
    (combo_path / 'mapping.json').write_text(json.dumps(mapping, indent=2))

    # Write info.py
    # Calculate nsubs as list of counts per site
    if subs_per_site_counts is not None:
        nsubs_list = subs_per_site_counts
    else:
        # Single site case
        nsubs_list = [len(subs)]

    info_content = f"""import numpy as np
import os

info = {{}}
info['name'] = '{name}'
info['nsubs'] = {nsubs_list}
info['nblocks'] = np.sum(info['nsubs'])
info['ncentral'] = 0
info['nreps'] = 1
info['nnodes'] = 1
info['enginepath'] = os.environ.get('CHARMMEXEC', '')
info['temp'] = 298.15
"""
    (combo_path / 'info.py').write_text(info_content)

    # run.sh: submit this combo by hand (options from the slurm block)
    run_script = combo_path / 'run.sh'
    run_script.write_text(job_script(slurm, name, f"{name}.%j.out",
                                     ['python3 msld_flat.py > output.out 2>&1']))
    run_script.chmod(0o755)

    # Copy additional files matching include patterns
    # Skip 'prep/*' patterns since prep files are already handled above
    if include_patterns:
        for pattern in include_patterns:
            # Skip prep/* patterns to avoid duplication
            if pattern.startswith('prep/') or pattern == 'prep/*':
                continue
            if '/' in pattern:
                continue
            for src in input_dir.glob(pattern):
                if src.is_file():
                    copy2(src, combo_path / src.name)

    return combo_path


def create_combination_dirs(input_dir: Path, out_dir: Path, dry_run: bool = False,
                            include_patterns: list[str] | None = None,
                            max_subs_per_site: int = 10,
                            slurm: dict | None = None) -> list[Path]:
    """Create combination directories with renamed files and support files.

    For each valid combination:
    1. Create directory with name like 'comb_0001_site1_2__site1_3'
    2. Copy and rename RTF/PDB files (sub indices start at 1)
    3. Update PRES tokens in RTF files to match new indices
    4. Copy prep/ directory with renamed files and unchanged support files
    5. Generate mapping.json with file tracking info
    6. Generate info.py with configuration dictionary
    7. Generate run.sh executable script for job submission
    8. Copy any additional files matching include_patterns (e.g., msld_flat.py)

    Args:
        input_dir: Directory containing site{n}_sub{m}_{label}.{ext} files.
        out_dir: Output directory where combination subdirs will be created.
        dry_run: If True, print actions without creating files.
        include_patterns: Glob patterns for extra files to copy (e.g., ['prep/*', '*.py']).
        max_subs_per_site: Maximum number of substituents per site in any single
            combination (default: 10).
            All substituents can still participate, but each combination is limited to
            this size per site.
        slurm: The config's ``slurm:`` block, for each directory's run.sh
            (``mllf.slurm``); None writes only the generic defaults.

    Returns:
        List of created directory paths.
    """
    found = find_site_sub_files(input_dir)
    if not found:
        raise RuntimeError(f"No site_sub files found in {input_dir}")

    # Check for sites with only 1 substituent and raise error
    single_sub_sites = [site for site, subs in found.items() if len(subs) == 1]
    if single_sub_sites:
        site_list = ", ".join(f"site{s}" for s in sorted(single_sub_sites))
        raise RuntimeError(
            f"Sites with only 1 substituent detected: {site_list}. "
            "MSLD simulations require at least 2 substituents per site. "
            "Please add more substituents or remove these sites from the core structure files "
            "(e.g., core.pdb and core.rtf if using msld-py-prep)."
        )

    # Only consider sites that have at least two substituents. Sites with a
    # single available substituent are not informative for generating
    # combinations and are therefore excluded.
    eligible = {s: subs for s, subs in found.items() if len(subs) >= 2}
    if not eligible:
        raise RuntimeError(f"No eligible sites with >=2 substituents found in {input_dir}")
    found = eligible

    combos = all_site_sub_combinations(found, max_subs_per_site=max_subs_per_site)
    created_dirs: list[Path] = []
    cnt = 1
    out_dir.mkdir(parents=True, exist_ok=True)
    for combo_data in combos:
        # Handle both 2-tuple (backward compat) and 3-tuple (with counts)
        if len(combo_data) == 3 and combo_data[2] is not None:
            sites, subs, subs_per_site_counts = combo_data
        else:
            sites, subs = combo_data[0], combo_data[1]
            subs_per_site_counts = None

        name = make_combo_dir_name(cnt, sites, subs, subs_per_site_counts)
        combo_path = out_dir / name
        cnt += 1
        mapping = []
        if dry_run:
            log.info(f"DRY: would create {combo_path}")
        else:
            combo_path.mkdir(exist_ok=True)

        # For each site in this combo, determine which subs belong to it.
        per_site_selected = {}

        if subs_per_site_counts is not None:
            # Cross-site combination: use counts to split subs
            idx = 0
            for i, site in enumerate(sites):
                count = subs_per_site_counts[i]
                per_site_selected[site] = subs[idx:idx + count]
                idx += count
        elif len(sites) == 1:
            # Within-site combination: all subs belong to the single site
            per_site_selected[sites[0]] = list(subs)
        else:
            # Shouldn't reach here with new logic, but fallback
            raise ValueError(f"Cross-site combo without counts: {sites}, {subs}")

        # Store the file info for later copying to prep directory
        # Don't copy to combo root - only to prep subdirectory

        # Renumber sites to start from 1 if needed
        # If we only have site2, rename it to site1 in the output
        all_sites = sorted(per_site_selected.keys())
        site_renumber_map = {
            old_site: new_site for new_site,
            old_site in enumerate(
                all_sites,
                start=1)}

        # Copy prep directory if it exists in input_dir
        prep_src = input_dir / 'prep'
        if prep_src.exists() and prep_src.is_dir():
            prep_dest = combo_path / 'prep'
            if dry_run:
                log.info(f"DRY: would create prep directory {prep_dest}")
            else:
                prep_dest.mkdir(exist_ok=True)

            # Build mapping from (site, original_sub) -> new_sub_index
            sub_renaming = {}
            for site, selected_subs in per_site_selected.items():
                for new_index, chosen_sub in enumerate(selected_subs, start=1):
                    sub_renaming[(site, chosen_sub)] = new_index

            # Copy all non-site-specific files from prep directory
            # Site-specific files will be handled separately with renaming
            for prep_file in prep_src.iterdir():
                if prep_file.is_dir():
                    # Symlink subdirectories (e.g. prep/pdb/) rather than copying
                    dest_file = prep_dest / prep_file.name
                    if dry_run:
                        log.info(f"DRY: would symlink prep subdir {prep_file} -> {dest_file}")
                    elif not dest_file.exists():
                        dest_file.symlink_to(prep_file.resolve())
                    continue

                if not prep_file.is_file():
                    continue

                # Check if this is a site/sub specific file (RTF or PDB)
                # Pattern: site{N}_sub{M}_{label}.{ext}
                match = re.match(r'site(\d+)_sub(\d+)_(.+)', prep_file.name)
                if match:
                    # Skip all site-specific files - they'll be handled with renaming below
                    continue

                # Copy non-site-specific files (full_ligand.*, par_all36_msld.prm, etc.)
                dest_file = prep_dest / prep_file.name
                if dry_run:
                    log.info(f"DRY: would copy prep file {prep_file} -> {dest_file}")
                else:
                    copy2(prep_file, dest_file)
                    mapping.append({
                        'site': None,
                        'original_sub': None,
                        'original_path': str(prep_file.resolve()),
                        'new_name': f"prep/{prep_file.name}",
                        'dest_path': str(dest_file),
                        'note': 'prep_directory',
                    })

            # Now rename and copy the selected RTF/PDB files into prep directory
            for site, selected_subs in per_site_selected.items():
                # Use renumbered site ID
                renumbered_site = site_renumber_map[site]
                for new_index, chosen_sub in enumerate(selected_subs, start=1):
                    files_for_sub = found[site].get(chosen_sub, {})
                    for (label, ext), src_path in files_for_sub.items():
                        new_name = f"site{renumbered_site}_sub{new_index}_{label}.{ext}"
                        dest_in_prep = prep_dest / new_name

                        if dry_run:
                            log.info(f"DRY: would copy and rename {src_path} -> {dest_in_prep}")
                        else:
                            # Copy directly from source to prep with new name
                            copy2(src_path, dest_in_prep)

                            # If this is an RTF file, update PRES token inside
                            if ext.lower() == "rtf":
                                try:
                                    txt = dest_in_prep.read_text()
                                    old_token = f"p{site}_{chosen_sub}"
                                    new_token = f"p{renumbered_site}_{new_index}"

                                    def _replace_pres_line(m: re.Match,
                                                           old_token=old_token,
                                                           new_token=new_token) -> str:
                                        line = m.group(0)
                                        if old_token in line:
                                            return line.replace(old_token, new_token)
                                        return line

                                    new_txt, nsub = re.subn(
                                        r"(?m)^PRES.*$", _replace_pres_line, txt, count=1)
                                    if nsub:
                                        dest_in_prep.write_text(new_txt)
                                except OSError as err:
                                    log.warning(f"PRES token not renamed in {dest_in_prep}: {err}")

                            mapping.append({
                                'site': site,
                                'original_sub': chosen_sub,
                                'original_path': str(src_path),
                                'new_name': f"prep/{new_name}",
                                'dest_path': str(dest_in_prep),
                                'note': 'prep_renamed',
                            })

        # optionally copy additional files matching include_patterns into each combo dir
        # Skip 'prep/*' patterns since prep files are already handled above
        if include_patterns:
            for pat in include_patterns:
                # Skip prep/* patterns to avoid duplication
                if pat.startswith('prep/') or pat == 'prep/*':
                    continue
                for extra in input_dir.glob(pat):
                    if not extra.is_file():
                        continue
                    dest = combo_path / extra.name
                    mapping.append({
                        'site': None,
                        'original_sub': None,
                        'original_path': str(extra.resolve()),
                        'new_name': extra.name,
                        'dest_path': str(dest),
                        'note': 'included_extra',
                    })
                    if dry_run:
                        log.info(f"DRY: would copy extra {extra} -> {dest}")
                    else:
                        copy2(extra, dest)

        # Augment core files for single-site combinations
        # When testing only one site's pairs, we need to include sub1 from excluded sites
        if not dry_run and len(sites) == 1 and len(found) > 1:
            # Find all sites that are NOT in the current combination
            excluded_sites = [s for s in found.keys() if s not in sites]

            for excluded_site in excluded_sites:
                # Get the sub1 files for this excluded site
                if excluded_site in found and 1 in found[excluded_site]:
                    sub1_files = found[excluded_site][1]

                    # Find the RTF and PDB files for sub1
                    sub1_rtf = None
                    sub1_pdb = None
                    for (label, ext), path in sub1_files.items():
                        if ext.lower() == 'rtf' and 'pres' in label.lower():
                            sub1_rtf = path
                        elif ext.lower() == 'pdb' and 'frag' in label.lower():
                            sub1_pdb = path

                    # If we found both files, augment the core
                    if sub1_rtf and sub1_pdb:
                        core_rtf = prep_dest / 'core.rtf'
                        core_pdb = prep_dest / 'core.pdb'

                        if core_rtf.exists() and core_pdb.exists():
                            log.debug(
                                f"  Augmenting {name} core with site{excluded_site}_sub1 for "
                                "single-site combo")
                            augment_core_with_excluded_sub1(core_rtf, core_pdb, sub1_rtf, sub1_pdb)

        # write mapping file
        if dry_run:
            log.info(f"DRY: would write mapping.json in {combo_path}")
        else:
            mapping_path = combo_path / 'mapping.json'
            with mapping_path.open('w') as fh:
                json.dump({'combo': name, 'entries': mapping}, fh, indent=2)

            # write info.py file
            info_path = combo_path / 'info.py'
            # Count number of substituents per site for this combination
            # Use renumbered site order (sorted by renumbered site ID)
            nsubs_per_site = []
            sorted_sites = sorted(per_site_selected.keys(), key=lambda s: site_renumber_map[s])
            for site in sorted_sites:
                nsubs_per_site.append(len(per_site_selected[site]))

            # Generate info.py configuration file
            info_content = f"""import numpy as np
import os

info = {{}}
info['name'] = '{name}'
info['nsubs'] = {nsubs_per_site}
info['nblocks'] = np.sum(info['nsubs'])
info['ncentral'] = 0
info['nreps'] = 1
info['nnodes'] = 1
info['enginepath'] = os.environ.get('CHARMMEXEC', '')
info['temp'] = 298.15
"""
            info_path.write_text(info_content)

            # run.sh: submit this combo by hand (options from the slurm block)
            run_sh_path = combo_path / 'run.sh'
            run_sh_path.write_text(job_script(slurm, name, f"{name}.%j.out", [
                '# Run msld_flat.py with variables.py from this directory',
                'python3 msld_flat.py --vars-file variables.py --out-dir . > output.out',
            ]))
            run_sh_path.chmod(0o755)

            created_dirs.append(combo_path)

    return created_dirs


def archive_combo_dirs(out_dir: Path, pattern: str = 'comb_*', remove: bool = False):
    """Archive combination directories as .tar.gz files.

    For each matching directory, create a gzipped tar archive `{dir}.tar.gz`
    in the same parent directory. Optionally removes original directories
    after successful archiving to save disk space.

    Args:
        out_dir: Directory containing combination subdirectories.
        pattern: Glob pattern for matching directories (default: 'comb_*').
        remove: If True, remove original directories after archiving.

    Returns:
        List of created archive file paths.
    """
    matches = sorted(glob(str(out_dir / pattern)))
    archived = []
    for path in matches:
        p = Path(path)
        if not p.is_dir():
            continue
        base_name = str(p)
        # make_archive will append .tar.gz when format='gztar'
        archive_name = base_name + '.tar.gz'
        # Use make_archive (creates base_name.tar.gz)
        try:
            # make_archive takes base_name without extension
            make_archive(base_name, 'gztar', root_dir=base_name)
            archived.append(Path(archive_name))
            if remove:
                # remove the directory tree

                shutil.rmtree(base_name)
        except Exception as e:
            log.warning(f"Failed to archive {base_name}: {e}")
    return archived


def main(argv=None):
    """Same as ``mllf combos``."""
    from mllf.cli.combos import main as cli_main
    return cli_main(argv)


if __name__ == '__main__':
    main()
