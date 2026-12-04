# Documentation style and word list

This file records the conventions the pages under `docs/` already follow, so a new page
or a new contributor matches them. Check a draft against it before opening a pull
request. It covers naming, terminology, units and headings; it is not a general writing
guide.

## Software and method names

| Write | Not | Note |
|---|---|---|
| mllf | MLLF, Mllf | The package, the command and the project. Lower case everywhere, including at the start of a sentence. `MLLF` appears only as a series label inside figures. |
| multisite λ-dynamics (MSλD) | MSLD, MS-λD, msld | Spell it out on first use per page, then MSλD. `msld` stays lower case in file names and config keys. |
| λ-dynamics (λD) | LD, lambda dynamics | Use λD for the single-site method and MSλD when several sites change at once. Define both on the page that uses them. |
| Adaptive Landscape Flattening (ALF) | alf, A.L.F. | Defined in `background.rst`; other pages use ALF directly. `alf_root` and `alf_groups` are config keys and stay in code font. |
| iterative flattening | — | The preferred prose term for what ALF does, for readers who have not met the abbreviation. Hyphenate as a modifier (*iterative-flattening runs*). |
| Uni-Mol | UniMol, unimol | `unimol` lower case only as a config key or module name, in code font. |
| pyCHARMM, CHARMM, CGenFF, BLaDE | pycharmm, Charmm | As the projects write them. |
| FEP+, LaDyBUGS, TI/MBAR, FreeSolv | FEP plus, Ladybugs | As the source papers write them. |
| OpenMM, RDKit, SLURM | openmm, rdkit, Slurm | |

## Terminology

One name per concept. Where synonyms compete, these win.

- **site**: a position on the ligand that changes. Not *position*.
- **substituent**: the chemical group occupying a site. Not *fragment* in prose.
- **fragment**: reserved for the non-core atoms of the hybrid ligand's partition, the
  thing a `site<k>_sub<j>_frag.pdb` holds.
- **core**: the atoms every ligand of a series shares.
- **leg**: one system in one environment (solvent, protein or vacuum).
- **series**: a set of ligands sharing a core, whatever the study called it.
- **group**: a set of substituents run together in one simulation.
- **pair**: two substituents at one site whose free-energy difference a run measures.
- **combination**: one end state of the hybrid ligand, one substituent per site.
- **combo**: the run directory for a combination, and the config keys and API names built
  on it (`combo_sets`, `combo_dir`, per-combo). Use it when the directory is the subject,
  and *combination* when the chemistry is.
- **prep**: the directory of topology and coordinate files a simulation reads.
- **environment**: solvent, protein or vacuum, as a leg of a system.
- **phase**: the model's phase flags and the `phase` value of `env_input`, not a synonym
  for environment.

Name systems by their chemistry or protein target, never by the directory name they
have in this repository. Write *monosubstituted benzenes*, not `1benz`; *MCL1*, not
`luis_mcl1`. `docs/systems.rst` holds the name and citation for every system.

Describe the method as improving on iterative flattening, and credit ALF for what it
does well before naming its cost. Do not put results from small internal tests in the
documentation.

## Units, numbers and quantities

- A space between number and unit: `5 ns`, `8 Å`, `0.5 kcal/mol`, `298.15 K`.
- Ranges with an en dash: `10–20 ns`, `500–600 atoms`.
- Free energies as ΔG and ΔΔG, with the subscript in reStructuredText:
  `ΔG\ :sub:`bind``, `ΔG\ :sub:`hyd``. Potencies as `IC\ :sub:`50``, `EC\ :sub:`50``.
- Every numeric parameter gets its unit and its default. Every performance claim gets a
  number and the conditions behind it; `much faster` is not a claim.
- Report an average with its uncertainty, and say how many runs it came from when few.

## Headings and formatting

- Title case for every heading, matching the rest of `docs/`. The underline is at least
  as long as the heading.
- Underline characters by level: `=` for the page title, `-` for sections, `~` for
  subsections. Do not skip a level.
- Code font for anything the user types or the software prints: commands, paths, file
  names, config keys, values, function names.
- Bold only for a table's term being defined, or the one warning that matters on a page.
- At most two admonitions (Note, Warning, Tip) per page, or they stop being read.
- Every figure needs `:alt:` text stating what to notice in it, not `screenshot` or the
  file name.
- Link text names its destination. No `click here` or `this page`.
- Cite with `:cite:` and a key from `references.bib`. Keys are the first three letters
  of the first three authors' surnames plus the two-digit year (`WanWuDen15`).

## Building the docs

```bash
python -m sphinx -b html docs docs/_build/html
```

The build should finish with no new warnings. A change to a documented feature is not
complete until its page is updated in the same commit.
