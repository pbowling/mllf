"""Structures of a system's substituents, drawn from its prep (``mllf analyze structures``).

A system's prep holds its hybrid ligand: the shared core (``core.rtf``, ``core.pdb``) and
one fragment per substituent (``site<k>_sub<j>_pres.rtf``, ``..._frag.pdb``). From these
files, the ones the simulations read, this module draws

* the core with each site's attachment points marked R\\ :sub:`k`, above every site's
  substituents as fragments with a wavy bond where they meet the core
  (:func:`rgroup_figure`), as in the series figures of MSλD papers;
* every substituent as the whole ligand it makes, the other sites at their reference
  substituent and the core shaded (:func:`ligand_figure`);
* the substituents' Uni-Mol ligand embeddings, projected on their first two principal
  components, each point numbered as in the structure figures (:func:`embedding_figure`).

The topologies give atoms, atom types and bonds, and the PDB files 3D coordinates, but no
bond orders. Bond orders and formal charges are assigned from the geometry and the ligand's
net charge (RDKit ``rdDetermineBonds.DetermineBondOrders``). That assignment returns one
valid structure, which depends on the atom order and can be a needless zwitterion, so it is
repeated over shuffled atom orders and the structure with the fewest charged atoms is kept.
A ligand where every attempt fails is drawn with single bonds, and a warning names it.

Elements come from the atom types' ``MASS`` lines: those in the prep's own topologies, then
those in a CHARMM toppar directory (``toppar``, e.g. ``$CHARMM_TOPPAR``). An atom whose type
is defined nowhere falls back to its name (``C012``, ``CL03``), with a warning. Stereochemistry
is not drawn: the topologies do not encode it.
"""
from __future__ import annotations

import logging
import random
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


__all__ = ['Series', 'embedding_figure', 'ligand_figure', 'read_series', 'rgroup_figure',
           'svg_to_pdf']

log = logging.getLogger(__name__)

# Lavender of the house palette (mllf.analysis.style), as RGB fractions for RDKit.
CORE_FILL = (0xE2 / 255, 0xCC / 255, 0xEC / 255)
# Element colours (CPK convention, darkened where RDKit's defaults are too pale to read
# on white: S, F, Cl); carbon, hydrogen and R labels stay black.
ATOM_COLOURS = {0: (0.0, 0.0, 0.0), 1: (0.0, 0.0, 0.0), 6: (0.0, 0.0, 0.0),
                7: (0.0, 0.2, 0.8), 8: (0.8, 0.0, 0.0), 9: (0.0, 0.5, 0.5),
                15: (0.85, 0.45, 0.0), 16: (0.7, 0.55, 0.0), 17: (0.0, 0.5, 0.0),
                35: (0.55, 0.15, 0.05), 53: (0.45, 0.0, 0.55)}
PANEL = (280, 235)          # pixels per structure
PER_ROW = 3                 # structures per row: fits an SI page or a docs column
FIXED_BOND_PX = 30          # bond length in every panel (pixels)
CORE_PANEL_PX = 330         # height of the core's band across the figure
BOND_ORDER_TRIALS = 30      # atom orders tried per ligand
MCS_TIMEOUT_S = 30          # common-core search per series
MIN_CORE_ATOMS = 3          # a smaller common core falls back to the MSλD partition
MAX_MATCHES = 1000          # core alignments compared per ligand
MAX_CORE_REFINEMENTS = 5    # rounds of moving core pieces into R groups
# Atomic masses for MASS lines without an element column (CGenFF puts a comment there).
MASSES = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'F': 18.998, 'P': 30.974,
          'S': 32.06, 'Cl': 35.45, 'Br': 79.904, 'I': 126.904, 'LP': 0.0}
TWO_LETTER = {'CL': 'Cl', 'BR': 'Br'}


# ---------------------------------------------------------------- reading the prep
def _read_topology(path) -> tuple[dict, list]:
    """(atom name -> (type, charge), bonded name pairs) of a RESI or PRES block."""
    atoms, bonds = {}, []
    for line in Path(path).read_text(errors='replace').splitlines():
        w = line.split('!')[0].split()
        if not w:
            continue
        key = w[0].upper()
        if key == 'ATOM' and len(w) >= 4:
            atoms[w[1].upper()] = (w[2].upper(), float(w[3]))
        elif key[:4] in ('BOND', 'DOUB', 'TRIP', 'AROM'):
            bonds += [(w[i].upper(), w[i + 1].upper()) for i in range(1, len(w) - 1, 2)]
    return atoms, bonds


def _read_coordinates(path) -> dict:
    out = {}
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith(('ATOM', 'HETATM')):
            out[line[12:16].strip().upper()] = (float(line[30:38]), float(line[38:46]),
                                                float(line[46:54]))
    return out


def _source_tag(path) -> str:
    m = re.search(r'\(fragment from (\S+)\)', Path(path).read_text(errors='replace'))
    return m.group(1) if m else ''


def element_table(paths) -> dict[str, str]:
    """CHARMM atom type -> element, from the MASS lines of topology files (the element
    column, or the element of nearest atomic mass when a comment stands there)."""
    table = {}
    for p in paths:
        for line in Path(p).read_text(errors='replace').splitlines():
            w = line.split('!')[0].split()
            if len(w) < 4 or w[0].upper() != 'MASS':
                continue
            if len(w) >= 5:
                table[w[2].upper()] = w[4].capitalize()
            else:
                mass = float(w[3])
                table[w[2].upper()] = min(MASSES, key=lambda e: abs(MASSES[e] - mass))
    return table


def _element_from_name(name: str) -> str:
    letters = re.match(r'[A-Z]+', name.upper()).group(0)
    return TWO_LETTER.get(letters[:2], letters[0])


@dataclass
class Series:
    """A system's hybrid ligand, read from its prep.

    Attributes
    ----------
    name : str
        The system's name (its directory).
    prep : Path
        The prep directory.
    core : dict
        Core atom name -> (CHARMM type, charge).
    core_bonds : list of tuple
        Bonds among the core atoms (and to the fragments' atoms).
    subs : dict
        Site -> substituent -> (atoms, bonds) of its patch, as ``core``.
    xyz : dict
        Atom name -> 3D coordinates (Angstrom), core and every fragment.
    tags : dict
        (site, sub) -> source ligand of the fragment (its ``(fragment from ...)`` tag).
    elements : dict
        CHARMM atom type -> element.
    """

    name: str
    prep: Path
    core: dict
    core_bonds: list
    subs: dict
    xyz: dict
    tags: dict
    elements: dict
    _fallback: set = field(default_factory=set)

    @property
    def sites(self) -> list[int]:
        return sorted(self.subs)

    @property
    def reference(self) -> dict[int, int]:
        """Each site's reference substituent (its lowest number)."""
        return {s: min(self.subs[s]) for s in self.sites}

    def element(self, name: str, atom_type: str) -> str | None:
        """The element of an atom, None for a lone pair."""
        if atom_type.startswith('LP'):
            return None
        el = self.elements.get(atom_type)
        if el is None:
            el = _element_from_name(name)
            self._fallback.add(atom_type)
        return None if el.upper() == 'LP' else el

    def ligand(self, choice: dict[int, int]):
        """The ligand with substituent ``choice[site]`` at each site: an RDKit molecule
        with explicit hydrogens, bond orders, formal charges and 3D coordinates, each atom
        named (``name`` property); and whether bond orders were assigned."""
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
        atoms = dict(self.core)
        bonds = list(self.core_bonds)
        for site, sub in choice.items():
            a, b = self.subs[site][sub]
            atoms.update(a)
            bonds += b
        names = [n for n, (t, _) in atoms.items()
                 if n in self.xyz and self.element(n, t) is not None]
        net = round(sum(atoms[n][1] for n in names))
        rng = random.Random(0)
        best = None
        for trial in range(BOND_ORDER_TRIALS):
            order = names if trial == 0 else rng.sample(names, len(names))
            mol = self._skeleton(order, atoms, bonds)
            try:
                rdDetermineBonds.DetermineBondOrders(mol, charge=net, embedChiral=False)
                Chem.SanitizeMol(mol)
            except Exception:  # noqa: BLE001  (no valid assignment from this order)
                continue
            n_charged = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge())
            if best is None or n_charged < best[0]:
                best = (n_charged, mol)
            if n_charged <= abs(net):
                break
        if best is None:
            mol = self._skeleton(names, atoms, bonds)
            mol.UpdatePropertyCache(strict=False)
            return mol, False
        return best[1], True

    def _skeleton(self, order, atoms, bonds):
        from rdkit import Chem
        from rdkit.Geometry import Point3D
        mol = Chem.RWMol()
        index = {}
        for name in order:
            a = Chem.Atom(self.element(name, atoms[name][0]))
            a.SetProp('name', name)
            index[name] = mol.AddAtom(a)
        for a, b in bonds:
            if a in index and b in index and mol.GetBondBetweenAtoms(index[a], index[b]) is None:
                mol.AddBond(index[a], index[b], Chem.BondType.SINGLE)
        conf = Chem.Conformer(mol.GetNumAtoms())
        for name, i in index.items():
            conf.SetAtomPosition(i, Point3D(*self.xyz[name]))
        mol.AddConformer(conf, assignId=True)
        return mol.GetMol()


def read_series(system, toppar=None, name: str | None = None) -> Series:
    """Read a system's hybrid ligand.

    Parameters
    ----------
    system : str or Path
        The system directory (holding ``prep/``) or its prep directory.
    toppar : str or Path, optional
        CHARMM toppar directory whose ``.rtf`` and ``.str`` files define atom types the
        prep's own topologies do not (e.g. CGenFF's ``top_all36_cgenff.rtf``).
    name : str, optional
        Name for figures and tables (default: the system directory's name).

    Raises
    ------
    FileNotFoundError
        If there is no ``core.rtf`` or no substituent.
    """
    system = Path(system)
    prep = system / 'prep' if (system / 'prep' / 'core.rtf').is_file() else system
    if not (prep / 'core.rtf').is_file():
        raise FileNotFoundError(f'{prep}: no core.rtf (give a system or prep directory)')
    core, core_bonds = _read_topology(prep / 'core.rtf')
    xyz = _read_coordinates(prep / 'core.pdb')
    subs, tags = {}, {}
    for f in sorted(prep.glob('site*_sub*_pres.rtf')):
        site, sub = map(int, re.search(r'site(\d+)_sub(\d+)', f.name).groups())
        subs.setdefault(site, {})[sub] = _read_topology(f)
        tags[(site, sub)] = _source_tag(f)
        xyz.update(_read_coordinates(prep / f'site{site}_sub{sub}_frag.pdb'))
    if not subs:
        raise FileNotFoundError(f'{prep}: no site*_sub*_pres.rtf')
    sources = sorted(prep.glob('*.rtf')) + sorted(prep.glob('*.str'))
    if toppar is not None:
        sources += sorted(Path(toppar).glob('*.rtf')) + sorted(Path(toppar).glob('*.str'))
    elements = element_table(sources)
    label = name or (prep.parent.name if prep.name == 'prep' else prep.name)
    return Series(label, prep, core, core_bonds, subs, xyz, tags, elements)


# ---------------------------------------------------------------- pieces of a ligand
def _piece(mol, keep: set[str], label_of=None):
    """The atoms of ``mol`` named in ``keep``, with a dummy atom for every bond that
    leaves them; ``label_of(name)`` gives the dummy's label from the atom it replaces."""
    from rdkit import Chem
    src = Chem.Mol(mol)
    Chem.Kekulize(src, clearAromaticFlags=True)
    out = Chem.RWMol()
    index = {}
    for a in src.GetAtoms():
        if a.GetProp('name') in keep:
            b = Chem.Atom(a.GetAtomicNum())
            b.SetFormalCharge(a.GetFormalCharge())
            b.SetNumExplicitHs(a.GetTotalNumHs())   # Hs not drawn as atoms
            b.SetNoImplicit(True)
            b.SetProp('name', a.GetProp('name'))
            index[a.GetIdx()] = out.AddAtom(b)
    for bond in src.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in index and j in index:
            out.AddBond(index[i], index[j], bond.GetBondType())
        elif i in index or j in index:
            inside, outside = (i, j) if i in index else (j, i)
            dummy = Chem.Atom(0)
            dummy.SetNoImplicit(True)
            if label_of is not None:
                dummy.SetProp('atomLabel', label_of(src.GetAtomWithIdx(outside).GetProp('name')))
            d = out.AddAtom(dummy)
            out.AddBond(index[inside], d, bond.GetBondType())
    piece = out.GetMol()
    try:
        Chem.SanitizeMol(piece)
    except Exception:  # noqa: BLE001  (a ring cut open: draw without aromaticity)
        piece.UpdatePropertyCache(strict=False)
    params = Chem.RemoveHsParameters()
    params.removeDummyNeighbors = False   # keep an H that is the whole substituent
    return Chem.RemoveHs(piece, params, sanitize=False)


def _depict(mol, template=None):
    """2D coordinates, the named atoms of ``template`` (a depicted molecule) in place."""
    from rdkit.Chem import rdDepictor
    from rdkit.Geometry import Point2D
    # CoordGen gives a lone atom no usable coordinates; RDKit's own layout does
    rdDepictor.SetPreferCoordGen(mol.GetNumAtoms() > 2)
    if template is None:
        rdDepictor.Compute2DCoords(mol)
        return mol
    conf = template.GetConformer()
    pos = {a.GetProp('name'): conf.GetAtomPosition(a.GetIdx()) for a in template.GetAtoms()
           if a.HasProp('name')}
    cmap = {a.GetIdx(): Point2D(pos[a.GetProp('name')].x, pos[a.GetProp('name')].y)
            for a in mol.GetAtoms() if a.HasProp('name') and a.GetProp('name') in pos}
    rdDepictor.Compute2DCoords(mol, coordMap=cmap)
    return mol


def _attachment_direction(mol, dummy: int) -> np.ndarray | None:
    """Unit vector from a dummy atom's neighbour to the dummy (2D), None if bare."""
    atom = mol.GetAtomWithIdx(dummy)
    if not atom.GetDegree():
        return None
    conf = mol.GetConformer()
    d = conf.GetAtomPosition(dummy)
    n = conf.GetAtomPosition(atom.GetNeighbors()[0].GetIdx())
    v = np.array([d.x - n.x, d.y - n.y])
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else None


def _orient(mol, direction) -> None:
    """Rotate a depicted R group about its first dummy atom so that the bond from the
    dummy to the group points along ``direction``: the way the R bond leaves the core,
    so every group of a position attaches the way the core shows it."""
    from rdkit.Geometry import Point3D
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if direction is None or not dummies:
        return
    out = _attachment_direction(mol, dummies[0])
    if out is None:
        return
    # the group's bond runs dummy -> neighbour, the opposite of the dummy's own direction
    have = -out
    angle = np.arctan2(direction[1], direction[0]) - np.arctan2(have[1], have[0])
    c, s_ = np.cos(angle), np.sin(angle)
    conf = mol.GetConformer()
    origin = conf.GetAtomPosition(dummies[0])
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        x, y = p.x - origin.x, p.y - origin.y
        conf.SetAtomPosition(i, Point3D(origin.x + c * x - s_ * y, origin.y + s_ * x + c * y, 0))


def _site_label(site: int, sub: int, tag: str, ref: bool, multisite: bool) -> str:
    head = f'R{site}: {sub}' if multisite else f'{sub}'
    return head + (f' ({tag})' if tag else '') + (', reference' if ref else '')


# ---------------------------------------------------------------- drawing
def _render(lines, panel, ext: str, color: bool = True):
    """Draw lines of panels [(mol, legend, highlight atoms, highlight bonds,
    attachments)] on one canvas, ``panel`` (width, height) pixels each, a single
    panel in a line centred; SVG text or PNG bytes. ``color`` draws heteroatoms in
    ATOM_COLOURS, else everything in black."""
    from rdkit.Chem.Draw import rdMolDraw2D
    per_row = max(len(line) for line in lines)
    width = max(per_row * panel[0], PER_ROW * PANEL[0])
    d = (rdMolDraw2D.MolDraw2DSVG if ext == 'svg' else rdMolDraw2D.MolDraw2DCairo)(
        width, len(lines) * panel[1], *panel)
    o = d.drawOptions()
    font = _font()
    if font:
        o.fontFile = font
    o.legendFontSize = 16
    o.legendFraction = 0.12
    o.minFontSize = 12
    o.bondLineWidth = 1.6
    o.fillHighlights = True
    o.highlightRadius = 0.32
    o.highlightBondWidthMultiplier = 14
    if color:
        o.useDefaultAtomPalette()
        o.updateAtomPalette(ATOM_COLOURS)
    else:
        o.useBWAtomPalette()
    o.addStereoAnnotation = False
    o.padding = 0.08
    # one scale for every panel (a small group is not blown up to fill its panel; a
    # large one still shrinks to fit)
    o.fixedBondLength = FIXED_BOND_PX
    # one white background for the whole canvas, not one per panel (whose edges show
    # as faint lines between columns)
    o.setBackgroundColour((1, 1, 1, 1))
    d.ClearDrawing()
    o.clearBackground = False
    for r, line in enumerate(lines):
        x0 = (width - panel[0]) // 2 if len(line) == 1 else 0
        for c, (mol, legend, hl_atoms, hl_bonds, attachments) in enumerate(line):
            o.dummiesAreAttachments = attachments
            d.SetOffset(x0 + c * panel[0], r * panel[1])
            kw = {}
            if hl_atoms:
                kw = dict(highlightAtoms=hl_atoms, highlightBonds=hl_bonds,
                          highlightAtomColors={i: CORE_FILL for i in hl_atoms},
                          highlightBondColors={i: CORE_FILL for i in hl_bonds})
            d.DrawMolecule(mol, legend=legend, **kw)
    d.FinishDrawing()
    return d.GetDrawingText(), width, len(lines) * panel[1]


def _stack_svg(parts) -> str:
    """SVG documents (text, width, height) stacked top to bottom into one."""
    width = max(w for _, w, _ in parts)
    height = sum(h for _, _, h in parts)
    body, y = [], 0
    for text, w, h in parts:
        inner = re.sub(r'^<\?xml[^>]*>\s*', '', text)
        body.append(f'<g transform="translate({(width - w) // 2},{y})">{inner}</g>')
        y += h
    return (f"<?xml version='1.0' encoding='utf-8'?>\n<svg version='1.1' "
            f"xmlns='http://www.w3.org/2000/svg' xmlns:xlink='http://www.w3.org/1999/xlink' "
            f"width='{width}px' height='{height}px' viewBox='0 0 {width} {height}'>\n"
            + '\n'.join(body) + '\n</svg>\n')


def _stack_png(parts) -> bytes:
    """PNG images (bytes, width, height) stacked top to bottom into one (Pillow)."""
    import io

    from PIL import Image
    images = [Image.open(io.BytesIO(b)).convert('RGB') for b, _, _ in parts]
    width = max(im.width for im in images)
    out = Image.new('RGB', (width, sum(im.height for im in images)), 'white')
    y = 0
    for im in images:
        out.paste(im, ((width - im.width) // 2, y))
        y += im.height
    buf = io.BytesIO()
    out.save(buf, format='PNG')
    return buf.getvalue()


def _draw(rows, stem: Path, formats, per_row: int, header=None,
          color: bool = True) -> list[Path]:
    """Draw rows of panels [(mol, legend, highlight atoms, highlight bonds, attachments)]
    into one image, each row starting on a new line (a row longer than ``per_row``
    wraps), below ``header`` (one panel, drawn across the full width at the same scale);
    write ``stem.svg`` / ``.png`` / ``.pdf``."""
    lines = []
    for row in rows:
        for i in range(0, len(row), per_row):
            lines.append(row[i:i + per_row])
    written = []
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        if ext == 'png' and 'png' not in formats:
            continue
        parts = []
        if header is not None:
            parts.append(_render([[header]], (per_row * PANEL[0], CORE_PANEL_PX), ext, color))
        if lines:
            parts.append(_render(lines, PANEL, ext, color))
        if ext == 'svg':
            text = parts[0][0] if len(parts) == 1 else _stack_svg(parts)
            stem.with_suffix('.svg').write_text(text)
        else:
            data = parts[0][0] if len(parts) == 1 else _stack_png(parts)
            stem.with_suffix('.png').write_bytes(data)
        if ext in formats:
            written.append(stem.with_suffix(f'.{ext}'))
    if 'pdf' in formats:
        pdf = svg_to_pdf(stem.with_suffix('.svg'), stem.with_suffix('.pdf'))
        if pdf:
            written.append(pdf)
    if 'svg' not in formats:
        stem.with_suffix('.svg').unlink(missing_ok=True)
    return written


def _font() -> str | None:
    """A TrueType sans-serif for RDKit's labels: Arial, else Liberation Sans (same
    metrics), else RDKit's own font."""
    for p in ('/usr/share/fonts/msttcore/arial.ttf',
              '/usr/share/fonts/truetype/msttcorefonts/Arial.ttf',
              '/Library/Fonts/Arial.ttf',
              '/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'):
        if Path(p).is_file():
            return p
    return None


def svg_to_pdf(svg, pdf) -> Path | None:
    """Convert an SVG to a vector PDF with cairosvg, else ``rsvg-convert``; None (and a
    warning) when neither is available."""
    svg, pdf = Path(svg), Path(pdf)
    try:
        import cairosvg
    except ImportError:
        cairosvg = None
    if cairosvg is not None:
        cairosvg.svg2pdf(url=str(svg), write_to=str(pdf))
        return pdf
    exe = shutil.which('rsvg-convert')
    if exe:
        subprocess.run([exe, '-f', 'pdf', '-o', str(pdf), str(svg)], check=True)
        return pdf
    log.warning(f'{pdf.name} not written: PDF output needs cairosvg (pip install cairosvg) '
                'or rsvg-convert (librsvg); the SVG is vector too')
    return None


def _warn_fallbacks(series: Series, failed: list[str]) -> None:
    if series._fallback:
        log.warning(f"{series.name}: atom types {', '.join(sorted(series._fallback))} have no "
                    'MASS line in the prep or toppar; their elements come from atom names')
    if failed:
        log.warning(f"{series.name}: bond orders not assigned for {', '.join(failed)}; drawn "
                    'with single bonds')


def rgroup_figure(series: Series, stem, formats=('svg', 'png', 'pdf'),
                  per_row: int = PER_ROW, core: str = 'chemical',
                  color: bool = True) -> list[Path]:
    """The core with an R label at every varied position, then each site's substituents
    as R groups, as in the series figures of MSλD papers.

    With ``core='chemical'`` (default) the core is the largest substructure every ligand
    of the series shares, keeping only whole rings (RDKit FMCS), and the R groups are what
    each ligand holds beyond it. Each ligand is aligned to the core on the prep's atom
    names, and each group belongs to the site whose patch atoms it holds. Every site gets
    one R\\ :sub:`k`, as the MSλD papers draw them: a site that varies several positions
    (a decorated ring, a branched chain) takes the smallest piece of the core holding
    them all into its R group, where one non-ring bond joins it to the rest of the core,
    and a core ring that a substituent is fused onto (a naphthyl in place of a phenyl)
    goes into the R group too. A site keeps several positions only where no such bond
    exists, the ring being the whole core: R\\ :sub:`ka`, R\\ :sub:`kb` ... (R\\ :sub:`1`,
    R\\ :sub:`2` ... in a one-site series), each substituent's panel then showing its
    groups other than hydrogen at their labelled positions. Every R group is drawn with its
    attachment bond pointing the way the core's R bond does.

    With ``core='msld'``, or when the series shares no core (ring systems replaced
    whole), the figure shows the MSλD partition itself: the core atoms with R\\ :sub:`k`
    where site k's fragment attaches, and each fragment as the atoms its patch adds.

    Parameters
    ----------
    series : Series
        From :func:`read_series`.
    stem : str or Path
        Output path without extension.
    formats : sequence of str
        Of ``svg``, ``png`` and ``pdf``.
    per_row : int
        Structures per row (default 3).
    core : {'chemical', 'msld'}
        Which core to draw.
    color : bool
        Draw O, N, S, P and the halogens in their element colours (ATOM_COLOURS;
        default), else every atom in black.

    Returns
    -------
    list of Path
        The files written.
    """
    if core not in ('chemical', 'msld'):
        raise ValueError(f"core={core!r}; choose 'chemical' or 'msld'")
    failed = []
    rows = _chemical_rows(series, failed) if core == 'chemical' else None
    if rows is None:
        if core == 'chemical':
            log.info(f'{series.name}: no common core across the ligands; drawing the MSλD '
                     'partition')
        rows = _msld_rows(series, failed)
    _warn_fallbacks(series, failed)
    return _draw(rows[1:], stem, formats, per_row, header=rows[0][0], color=color)


def _series_ligands(series: Series, failed: list[str]):
    """[((site, sub), ligand without hydrogens)] for every substituent, the other sites
    at their reference."""
    from rdkit import Chem
    ref = series.reference
    out = []
    for site in series.sites:
        for sub in sorted(series.subs[site]):
            mol, ok = series.ligand({**ref, site: sub})
            if not ok:
                failed.append(f'site {site} sub {sub}')
            out.append(((site, sub), Chem.RemoveHs(mol, sanitize=ok)))
    return out


def _common_core(mols):
    """SMARTS of the core the ligands share, or None (see :func:`rgroup_figure`).

    The largest common substructure with whole rings only (FMCS, bond orders compared,
    else any bond), less any ring atom whose ring is not wholly in it, and less any core
    ring that a substituent is fused onto (a group attached at two or more of its atoms,
    as a naphthyl in place of a phenyl): that ring belongs to the R group. The largest
    connected piece that remains is the core. If moving fused rings out would leave less
    than MIN_CORE_ATOMS (a few ligands replace part of the scaffold itself, as tricyclics
    in a quinazoline series), the whole-ring core is kept and those groups attach at
    several points."""
    from rdkit.Chem import rdFMCS
    from rdkit import Chem
    for bond_compare in (rdFMCS.BondCompare.CompareOrder, rdFMCS.BondCompare.CompareAny):
        res = rdFMCS.FindMCS(mols, ringMatchesRingOnly=True, completeRingsOnly=True,
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=bond_compare, timeout=MCS_TIMEOUT_S)
        if res.numAtoms >= MIN_CORE_ATOMS:
            break
    else:
        return None
    ref = mols[0]
    keep = set(ref.GetSubstructMatch(Chem.MolFromSmarts(res.smartsString)))
    rings = [set(r) for r in ref.GetRingInfo().AtomRings()]
    first = None        # the whole-ring core, kept if moving fused rings out empties it
    for _ in range(len(rings) + 1):
        keep = {i for i in keep if not any(i in r for r in rings)
                or any(r <= keep for r in rings if i in r)}
        smarts = _largest_piece(ref, keep)
        if smarts is None:
            return first
        first = first or smarts
        query = Chem.MolFromSmarts(smarts)
        ref_match = ref.GetSubstructMatch(query)
        keep = set(ref_match)
        fused = set()
        for mol in mols:
            match = mol.GetSubstructMatch(query)
            if not match:
                return first
            query_of = {a: q for q, a in enumerate(match)}
            for comp in _components(mol, set(range(mol.GetNumAtoms())) - set(match)):
                attach = {query_of[n.GetIdx()] for a in comp
                          for n in mol.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() in query_of}
                if len(attach) >= 2:
                    at_ref = {ref_match[q] for q in attach}
                    for r in rings:
                        if r & at_ref and r <= keep:
                            fused |= r
        if not fused:
            return smarts
        keep -= fused
    return first


def _components(mol, atoms: set[int]) -> list[set[int]]:
    """Connected pieces of ``atoms`` in ``mol``."""
    out, left = [], set(atoms)
    while left:
        stack, comp = [left.pop()], set()
        while stack:
            a = stack.pop()
            comp.add(a)
            for n in mol.GetAtomWithIdx(a).GetNeighbors():
                if n.GetIdx() in left:
                    left.discard(n.GetIdx())
                    stack.append(n.GetIdx())
        out.append(comp)
    return out


def _largest_piece(mol, atoms: set[int]) -> str | None:
    """SMARTS of the largest connected piece of ``atoms``, None if under MIN_CORE_ATOMS."""
    from rdkit import Chem
    if not atoms:
        return None
    best = max(_components(mol, atoms), key=len)
    if len(best) < MIN_CORE_ATOMS:
        return None
    return Chem.MolFragmentToSmarts(mol, atomsToUse=sorted(best))


def _chemical_rows(series: Series, failed: list[str]):
    """Rows of the chemical-core figure, or None when the series shares no core.

    Each ligand is matched to the core by the alignment that keeps the most core atoms
    on the reference ligand's atom names (the prep names its core atoms alike in every
    ligand), so a symmetric core never swaps groups between positions. What is left of a
    ligand falls into groups, one per connected piece; a group belongs to the site whose
    patch atoms it holds, and a position belongs to the site of the groups found there.
    """
    from rdkit import Chem
    ligands = _series_ligands(series, failed)
    smarts = _common_core([m for _, m in ligands])
    if smarts is None:
        return None
    ref = series.reference
    ref_key = (series.sites[0], ref[series.sites[0]])
    ref_mol = dict(ligands)[ref_key]
    site_of = {n: site for site in series.sites for sub in series.subs[site]
               for n in series.subs[site][sub][0]}
    # One R per site, as the MSλD papers draw them: a site that varies several positions
    # takes the piece of the core holding them all (the ring they decorate, a branch of a
    # chain) into its R group, where one non-ring bond joins that piece to the rest
    for _ in range(MAX_CORE_REFINEMENTS):
        found = _decompose(ligands, smarts, ref_mol, site_of)
        if found is None:
            return None
        ref_match, decomposed, owner = found
        cut = _single_exit_pieces(ref_mol, ref_match, owner)
        if not cut:
            break
        smarts = _largest_piece(ref_mol, set(ref_match) - cut)
        if smarts is None:
            return None
    # position labels: R<site> for a site with one position, R<site>a, b ... for several,
    # R1, R2 ... in a one-site series (positions in core-atom order)
    names = {}
    for site in series.sites:
        mine = sorted(q for q, s in owner.items() if s == site)
        for i, q in enumerate(mine):
            if len(series.sites) == 1:
                names[q] = f'R<sub>{i + 1}</sub>'
            elif len(mine) == 1:
                names[q] = f'R<sub>{site}</sub>'
            else:
                names[q] = f'R<sub>{site}{chr(ord("a") + i)}</sub>'
    core, direction = _core_with_positions(ref_mol, ref_match, decomposed, names, ref_key)
    rows = [[(core, 'core', [], [], False)]]
    multisite = len(series.sites) > 1
    for site in series.sites:
        mine = sorted(q for q, s in owner.items() if s == site)
        if not mine:
            continue
        row = []
        for sub in sorted(series.subs[site]):
            mol, best, groups = decomposed[(site, sub)]
            label_at = {mol.GetAtomWithIdx(best[q]).GetProp('name'): names[q] for q in mine}
            parts = []
            for comp, attach, g_site in groups:
                if g_site != site or not set(attach) & set(mine):
                    continue
                keep = {mol.GetAtomWithIdx(a).GetProp('name') for a in comp}
                part = _depict(_piece(mol, keep, (lambda n: label_at.get(n, 'R'))
                                      if len(mine) > 1 else None))
                _orient(part, direction.get(attach[0]))
                parts.append(part)
            if not parts:
                if len(mine) == 1:        # H at the position: drawn on a wavy bond
                    h = _depict(Chem.MolFromSmiles('[H]*'))
                    _orient(h, direction.get(mine[0]))
                    parts = [h]
                else:                     # every position H (any position not shown is H)
                    h = Chem.MolFromSmiles('[H]')
                    h.GetAtomWithIdx(0).SetNumRadicalElectrons(0)
                    parts = [_depict(h)]
            tag = series.tags.get((site, sub), '')
            head = (names[mine[0]].replace('<sub>', '').replace('</sub>', '') + ': '
                    if len(mine) == 1 else (f'site {site}: ' if multisite else ''))
            label = head + f'{sub}' + (f' ({tag})' if tag else '') + \
                (', reference' if sub == ref[site] else '')
            row.append((_side_by_side(parts), label, [], [], len(mine) == 1))
        rows.append(row)
    return rows


def _decompose(ligands, smarts, ref_mol, site_of):
    """Match every ligand to the core and split off its groups: (reference match,
    {key: (ligand, match, [(atoms, positions, site)])}, {position: site}), or None."""
    from rdkit import Chem
    query = Chem.MolFromSmarts(smarts)
    ref_match = ref_mol.GetSubstructMatch(query)
    if not ref_match:
        return None
    ref_names = [ref_mol.GetAtomWithIdx(i).GetProp('name') for i in ref_match]
    decomposed, owner = {}, {}
    for key, mol in ligands:
        matches = mol.GetSubstructMatches(query, uniquify=False, maxMatches=MAX_MATCHES)
        if not matches:
            return None
        best = max(matches, key=lambda m: sum(mol.GetAtomWithIdx(a).GetProp('name') == ref_names[q]
                                              for q, a in enumerate(m)))
        query_of = {a: q for q, a in enumerate(best)}
        groups = []
        for comp in _components(mol, set(range(mol.GetNumAtoms())) - set(best)):
            attach = sorted({query_of[n.GetIdx()] for a in comp
                             for n in mol.GetAtomWithIdx(a).GetNeighbors()
                             if n.GetIdx() in query_of})
            sites = [site_of[mol.GetAtomWithIdx(a).GetProp('name')] for a in comp
                     if mol.GetAtomWithIdx(a).GetProp('name') in site_of]
            site = max(set(sites), key=sites.count) if sites else key[0]
            groups.append((comp, attach, site))
            for q in attach:
                owner.setdefault(q, site)
        decomposed[key] = (mol, best, groups)
    return ref_match, decomposed, owner


def _single_exit_pieces(ref_mol, ref_match, owner) -> set[int]:
    """Reference-ligand atoms to move out of the core so that each site varying several
    positions varies one: for each such site, the smallest piece of the core that holds
    all its positions and meets the rest of the core at one non-ring bond (none when no
    such bond exists, as when the core is the ring itself, or when moving the piece would
    leave less than MIN_CORE_ATOMS of core)."""
    core = set(ref_match)
    ring_bonds = {b.GetIdx() for b in ref_mol.GetBonds() if b.IsInRing()}
    bridges = [b for b in ref_mol.GetBonds() if b.GetIdx() not in ring_bonds
               and b.GetBeginAtomIdx() in core and b.GetEndAtomIdx() in core]
    cut = set()
    for site in set(owner.values()):
        at = {ref_match[q] for q, s in owner.items() if s == site}
        if len(at) < 2:
            continue
        best = None
        for bond in bridges:
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            for start, other in ((i, j), (j, i)):
                side = _side(ref_mol, core, start, other)
                if at <= side and (best is None or len(side) < len(best)):
                    best = side
        # never so much that the core falls below MIN_CORE_ATOMS (a site decorating the
        # scaffold itself, as a quinazoline's benzo ring, keeps its positions instead)
        if best is not None and len(core - cut - best) >= MIN_CORE_ATOMS:
            cut |= best
    return cut


def _side(mol, atoms: set[int], start: int, blocked: int) -> set[int]:
    """Atoms of ``atoms`` reachable from ``start`` without passing ``blocked``."""
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for n in mol.GetAtomWithIdx(a).GetNeighbors():
            k = n.GetIdx()
            if k in atoms and k != blocked and k not in seen:
                seen.add(k)
                stack.append(k)
    return seen


def _core_with_positions(ref_mol, ref_match, decomposed, names, ref_key=None):
    """The core atoms of the reference ligand with a labelled dummy atom at every
    position, depicted; and each position's bond direction (core atom -> R)."""
    from rdkit import Chem
    src = Chem.Mol(ref_mol)
    Chem.Kekulize(src, clearAromaticFlags=True)
    core = Chem.RWMol()
    index = {}
    for q, a in enumerate(ref_match):
        atom = src.GetAtomWithIdx(a)
        b = Chem.Atom(atom.GetAtomicNum())
        b.SetFormalCharge(atom.GetFormalCharge())
        b.SetNumExplicitHs(atom.GetTotalNumHs())
        b.SetNoImplicit(True)
        index[q] = core.AddAtom(b)
    for bond in src.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in ref_match and j in ref_match:
            core.AddBond(index[ref_match.index(i)], index[ref_match.index(j)], bond.GetBondType())
    dummies = {}
    for q, label in names.items():
        # the bond order a group makes at this position, from any ligand that has one
        order = Chem.BondType.SINGLE
        for mol, best, groups in decomposed.values():
            for comp, attach, _ in groups:
                if q in attach:
                    for n in mol.GetAtomWithIdx(best[q]).GetNeighbors():
                        if n.GetIdx() in comp:
                            order = mol.GetBondBetweenAtoms(best[q], n.GetIdx()).GetBondType()
                    break
        # where the reference ligand has H at the position, that H becomes the R group;
        # where it has a group, the bond to it does
        ref_groups = decomposed[ref_key][2] if ref_key in decomposed else []
        if not any(q in attach for _, attach, _ in ref_groups):
            atom = core.GetAtomWithIdx(index[q])
            atom.SetNumExplicitHs(max(0, atom.GetNumExplicitHs() - 1))
        d = Chem.Atom(0)
        d.SetProp('atomLabel', label)
        d.SetNoImplicit(True)
        dummies[q] = core.AddAtom(d)
        core.AddBond(index[q], dummies[q], order if order != Chem.BondType.AROMATIC
                     else Chem.BondType.SINGLE)
    mol = core.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001  (drawn as built)
        mol.UpdatePropertyCache(strict=False)
    mol = _depict(mol)
    return mol, {q: _attachment_direction(mol, d) for q, d in dummies.items()}


def _side_by_side(parts):
    """Depicted molecules combined into one, laid out left to right with a gap."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    mol, right = None, 0.0
    for part in parts:
        xs = [part.GetConformer().GetAtomPosition(i).x for i in range(part.GetNumAtoms())]
        shift = right - min(xs) + (1.5 if mol is not None else 0.0)
        mol = part if mol is None else Chem.CombineMols(mol, part, Point3D(shift, 0, 0))
        right = max(xs) + shift
    return mol


def _msld_rows(series: Series, failed: list[str]):
    """Rows of the MSλD-partition figure."""
    ref = series.reference
    multisite = len(series.sites) > 1
    ref_mol, ok = series.ligand(ref)
    if not ok:
        failed.append('the reference')
    site_of = {n: s for s in series.sites for n in series.subs[s][ref[s]][0]}
    core = _depict(_piece(ref_mol, set(series.core),
                          lambda n: f'R<sub>{site_of.get(n, "?")}</sub>'))
    rows = [[(core, 'core', [], [], False)]]
    for site in series.sites:
        row = []
        for sub in sorted(series.subs[site]):
            mol, ok = series.ligand({**ref, site: sub})
            if not ok:
                failed.append(f'site {site} sub {sub}')
            frag = _depict(_piece(mol, set(series.subs[site][sub][0])))
            row.append((frag, _site_label(site, sub, series.tags.get((site, sub), ''),
                                          sub == ref[site], multisite), [], [], True))
        rows.append(row)
    return rows


def ligand_figure(series: Series, stem, formats=('svg', 'png', 'pdf'),
                  per_row: int = PER_ROW, color: bool = True) -> list[Path]:
    """Every substituent as the whole ligand it makes (the other sites at their
    reference), the core shaded and in the reference ligand's 2D layout; the reference
    ligand first, then each site's other substituents. Parameters as for
    :func:`rgroup_figure`."""
    from rdkit import Chem
    ref = series.reference
    multisite = len(series.sites) > 1
    core_names = set(series.core)
    ref_mol, ok = series.ligand(ref)
    failed = [] if ok else ['the reference']
    template = _depict(Chem.RemoveHs(ref_mol))
    panels = [(series.sites[0], ref[series.sites[0]])] + [
        (s, m) for s in series.sites for m in sorted(series.subs[s]) if m != ref[s]]
    row = []
    for site, sub in panels:
        mol, ok = series.ligand({**ref, site: sub})
        if not ok:
            failed.append(f'site {site} sub {sub}')
        mol = _depict(Chem.RemoveHs(mol, sanitize=ok), template)
        core_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetProp('name') in core_names]
        core_set = set(core_idx)
        bonds = [b.GetIdx() for b in mol.GetBonds()
                 if b.GetBeginAtomIdx() in core_set and b.GetEndAtomIdx() in core_set]
        tag = series.tags.get((site, sub), '')
        legend = ('reference' + (f' ({tag})' if tag else '')) if (site, sub) == panels[0] \
            else _site_label(site, sub, tag, False, multisite)
        row.append((mol, legend, core_idx, bonds, False))
    _warn_fallbacks(series, failed)
    return _draw([row], stem, formats, per_row, color=color)


# ---------------------------------------------------------------- embeddings
def substituent_embeddings(series: Series, ligand_other_sites: bool = True,
                           cache_dir=None, use_cuda: bool = False):
    """(``[(site, sub)]``, ``[N, 512]`` array) of the substituents' Uni-Mol ligand
    embeddings: the half of each node input that the model reads for the ligand (core,
    substituent and, with ``ligand_other_sites``, the other sites' references), from the
    unrelaxed prep files, as pretraining and online training compute it."""
    from mllf.cb.unimol_representation import get_substituent_dual_embeddings
    keys, vecs = [], []
    core = str(series.prep / 'core.pdb')
    for site in series.sites:
        for sub in sorted(series.subs[site]):
            lig, _ = get_substituent_dual_embeddings(
                sub_pdb=str(series.prep / f'site{site}_sub{sub}_frag.pdb'), core_pdb=core,
                prep_dir=series.prep, skip_minimized=True, env_input='phase',
                ligand_other_sites=ligand_other_sites, use_cuda=use_cuda,
                cache_dir=Path(cache_dir) if cache_dir else None,
                save_cache=cache_dir is not None)
            v = lig.detach().cpu().numpy() if hasattr(lig, 'detach') else np.asarray(lig)
            keys.append((site, sub))
            vecs.append(np.asarray(v, float).reshape(-1))
    return keys, np.array(vecs)


def embedding_figure(series: Series, keys, X, stem, formats=('pdf', 'png')):
    """The substituents' ligand embeddings on their first two principal components, one
    marker per site, each point numbered with its substituent (as in
    :func:`rgroup_figure`); the reference of each site outlined. Returns the files
    written and a table of the projection."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from mllf.analysis import style as bs
    from mllf.analysis.pretrain_plots import pca
    bs.apply_style()
    scores, var = pca(X, n=2)
    ref = series.reference
    fig, ax = plt.subplots(figsize=bs.figsize('single', 1.0))
    ax.set_box_aspect(1)
    ax._bowling_no_zero = True
    styles = bs.styles(len(series.sites), 'marker')
    for st, site in zip(styles, series.sites):
        idx = [i for i, k in enumerate(keys) if k[0] == site]
        ax.scatter(scores[idx, 0], scores[idx, 1], s=30, linewidths=0.6, zorder=2,
                   label=f'R{site}' if len(series.sites) > 1 else None, **st)
        for i in idx:
            sub = keys[i][1]
            ax.annotate(str(sub), (scores[i, 0], scores[i, 1]), xytext=(3, 3),
                        textcoords='offset points', fontsize=bs.mpl.rcParams['font.size'] - 1,
                        fontweight='bold' if sub == ref[site] else 'normal')
    ax.set_xlabel(f'PC1 ({var[0]:.0f}%)')
    ax.set_ylabel(f'PC2 ({var[1]:.0f}%)' if len(var) > 1 else 'PC2')
    if len(series.sites) > 1:
        ax.legend(loc='best')
    bs.finalize(fig)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        fig.savefig(stem.with_suffix(f'.{ext}'))
        written.append(stem.with_suffix(f'.{ext}'))
    plt.close(fig)
    table = pd.DataFrame({'site': [k[0] for k in keys], 'sub': [k[1] for k in keys],
                          'source': [series.tags.get(k, '') for k in keys],
                          'PC1': scores[:, 0],
                          'PC2': scores[:, 1] if scores.shape[1] > 1 else 0.0})
    return written, table
