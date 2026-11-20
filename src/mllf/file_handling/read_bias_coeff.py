"""Read ALF bias coefficients from variables files.

Old-style ``variables<n>.inp`` files hold flat CHARMM values; new-style
``variables<n>.py`` files hold the matrix form in a YAML ``bias_string``.
``read_bias_coeff`` picks the parser from the file name.
"""
import re
from pathlib import Path

import yaml


# Sign convention between the two ways bias coefficients are written down.
#
# * Matrix form (``b``, ``c``, ``x``, ``s`` in variables*.py / variablesflat.py
#   and in every pretraining variables.py) -- what the policy predicts.
# * Flat CHARMM form (``set lams*/cs*/xs*/ss* = ...`` in variables*.inp, and the
#   scalar keys ALF also stores in variablesflat.py) -- the values CHARMM
#   receives via ``ldbv ... @coeff``.
#
# For the nonlinear terms the flat value is the NEGATIVE of the matrix entry
# (ALF files store both, e.g. c[0][1] = +19.53 next to cs1s1s1s2 = -19.53, and
# the matrix-reading driver msld_flat.py writes ``ldbv ... -bias['c'][i,j]``).
# The linear bias has the same sign in both (lams1s2 == b[1]).
FLAT_TO_MATRIX_NONLINEAR = -1.0   # matrix c/x/s = FLAT_TO_MATRIX_NONLINEAR * flat cs/xs/ss
FLAT_TO_MATRIX_LINEAR = 1.0       # matrix b     = FLAT_TO_MATRIX_LINEAR * flat lams
# Written into variables.py files whose c/x/s were converted from flat values,
# so later tools can tell they are already in the matrix convention.
NONLINEAR_SIGN_KEY = "_nonlinear_sign_convention"


def _extract_nsubs(content: str, prep_dir: Path | None = None) -> list[int] | None:
    """Return nsubs_per_site as a list of ints from the first source that works.

    Tries in order:
      1. ``alf_info_string`` YAML block embedded in *content*.
      2. ``prep_dir/alf_info.py``; ``alf_info['nsubs'] = [...]`` assignment.
      3. Module-level ``nsubs = [...]`` assignment in *content*.
    """
    # 1. alf_info_string YAML block
    m = re.search(r'alf_info_string\s*=\s*"""(.*?)"""', content, re.DOTALL)
    if not m:
        m = re.search(r"alf_info_string\s*=\s*'''(.*?)'''", content, re.DOTALL)
    if m:
        try:
            alf = yaml.safe_load(m.group(1))
            if isinstance(alf, dict) and 'nsubs' in alf:
                nsubs = list(alf['nsubs'])
                if all(isinstance(n, int) for n in nsubs):
                    return nsubs
        except (yaml.YAMLError, TypeError):
            pass

    # 2. prep_dir/alf_info.py
    if prep_dir is not None:
        alf_py = Path(prep_dir) / 'alf_info.py'
        if alf_py.exists():
            alf_content = alf_py.read_text()
            m2 = re.search(r"alf_info\['nsubs'\]\s*=\s*(\[[^\]]+\])", alf_content)
            if m2:
                # Only digit runs are matched, so int() cannot fail.
                return [int(x) for x in re.findall(r'\d+', m2.group(1))]

    # 3. Module-level nsubs assignment
    m3 = re.search(r'^nsubs\s*=\s*(\[[^\]]+\])', content, re.MULTILINE)
    if m3:
        # Only digit runs are matched, so int() cannot fail.
        return [int(x) for x in re.findall(r'\d+', m3.group(1))]

    return None


def parse_old(filename):
    """Parses a variables#.inp file and returns a dictionary of parameter types and values.

    Values are returned as written, i.e. in the flat CHARMM convention: cs/xs/ss
    are the negatives of the c/x/s matrix entries (see FLAT_TO_MATRIX_NONLINEAR).
    """
    data = {"lams": {}, "cs": {}, "xs": {}, "ss": {}}
    with open(filename) as file:
        for line in file:
            match = re.match(r'set\s+(\w+)\s*=\s*(-?\d+\.\d+)', line)
            if match:
                param, value = match.groups()
                value = float(value)
                if param.startswith("lams"):
                    data["lams"][param] = value
                elif param.startswith("cs"):
                    data["cs"][param] = value
                elif param.startswith("xs"):
                    data["xs"][param] = value
                elif param.startswith("ss"):
                    data["ss"][param] = value
    return data


def parse_new(filename, prep_dir=None):
    """Parse the newer variables#.py style file.

    The file contains a bias_string with YAML-formatted data including:
    - b: nested list (single row vector, or 2-D ``[[b1, b2, ...]]``; normalised to 1-D)
    - c, x, s: NxN matrices
    - scalar entries: lams*, cs*, xs*, ss* as YAML scalars

    Also extracts ``_nsubs_per_site`` from the ``alf_info_string`` YAML block
    embedded in the same file, or from ``prep_dir/alf_info.py`` when provided.

    Args:
        filename: Path to variables*.py file.
        prep_dir: Optional directory containing ``alf_info.py`` (fallback for
                  systems where ``alf_info_string`` is absent).

    Returns:
        Dict with ``'lams'``, ``'cs'``, ``'xs'``, ``'ss'`` subdicts,
        ``'b'``, ``'c'``, ``'x'``, ``'s'`` matrix keys (where present),
        and ``'_nsubs_per_site'`` when it can be determined. The matrix keys
        are in the matrix convention; the ``cs``/``xs``/``ss`` scalar subdicts
        are in the flat CHARMM convention (negated), see
        FLAT_TO_MATRIX_NONLINEAR.
    """
    data = {"lams": {}, "cs": {}, "xs": {}, "ss": {}}

    with open(filename) as fh:
        content = fh.read()

    # Method 1: Try to extract and parse bias_string directly
    # Look for bias_string = """ ... """ or bias_string = ''' ... '''
    bias_string_match = re.search(r'bias_string\s*=\s*"""(.*?)"""', content, re.DOTALL)
    if not bias_string_match:
        bias_string_match = re.search(r"bias_string\s*=\s*'''(.*?)'''", content, re.DOTALL)

    if bias_string_match:
        bias_string = bias_string_match.group(1)
        try:
            bias_data = yaml.safe_load(bias_string)

            # Extract matrices if present
            if isinstance(bias_data, dict):
                for key in ['b', 'c', 'x', 's']:
                    if key in bias_data:
                        data[key] = bias_data[key]

                # Extract scalar entries
                for param, value in bias_data.items():
                    if isinstance(param, str):
                        if param.startswith("lams"):
                            data["lams"][param] = float(value)
                        elif param.startswith("cs"):
                            data["cs"][param] = float(value)
                        elif param.startswith("xs"):
                            data["xs"][param] = float(value)
                        elif param.startswith("ss"):
                            data["ss"][param] = float(value)

        except yaml.YAMLError:
            # Fall through to line-by-line parsing
            pass
        else:
            # Normalise b: "variablesflat" format stores b as [[b1, b2, ...]] (2-D).
            b = data.get('b', [])
            if b and isinstance(b[0], list):
                data['b'] = b[0]

            # Inject _nsubs_per_site when determinable
            nsubs = _extract_nsubs(content, prep_dir)
            if nsubs is not None:
                data['_nsubs_per_site'] = nsubs

            return data

    # Method 2: Fallback to line-by-line parsing (for files without proper bias_string)
    lines = content.split('\n')
    for line in lines:
        # match scalar entries like 'cs1s1s1s2: 2.3' or 'lams1s2: -11.4'
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*:\s*(-?\d+\.?\d*(?:[eE][+-]?\d+)?)\s*$", line)
        if m:
            param, value = m.groups()
            try:
                value = float(value)
                if param.startswith("lams"):
                    data["lams"][param] = value
                elif param.startswith("cs"):
                    data["cs"][param] = value
                elif param.startswith("xs"):
                    data["xs"][param] = value
                elif param.startswith("ss"):
                    data["ss"][param] = value
            except ValueError:
                continue

    nsubs = _extract_nsubs(content, prep_dir)
    if nsubs is not None:
        data['_nsubs_per_site'] = nsubs

    return data


def read_bias_coeff(filename, prep_dir=None):
    """Reads a bias coefficient file and returns a dictionary of parameter types and values."""
    if ".inp" in filename:
        return parse_old(filename)
    else:
        return parse_new(filename, prep_dir=prep_dir)
