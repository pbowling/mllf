Preparing a System
==================

``mllf prep`` turns aligned ligand structures, and optionally a protein, into the
solvent and protein legs that ``mllf train`` and ``mllf production`` run. Each leg is a
directory you set as a system's ``input_dir``.

For each ligand series it:

1. finds the common core and the substituents at each site;
2. renormalizes the partial charges so every substituent at a site carries the same
   charge;
3. writes the solvent leg (``NAME_solv``) and, with ``--protein``, the protein leg
   (``NAME_prot``): the hybrid ligand moved to the center of a cubic water box, counter
   ions where the box is charged, and the simulation script ``msld_flat.py``;
4. splits the substituents into the fewest groups that every ligand can be simulated in
   (`Groups`_), and writes a starter workflow configuration with both legs and those
   groups, so the series can go straight to ``mllf train`` and then production.

Both legs use the same hybrid ligand, so the thermodynamic cycle closes on identical
substituents and charges: the relative binding free energy of two substituents is their
free-energy difference in the protein leg minus that in the solvent leg.

What You Need
-------------

* For every ligand, in one directory:

  * ``NAME.mol2``: the ligand with hydrogens, aligned with the others in one coordinate
    frame (common atoms within about 1 Å), with unique atom names.
  * ``NAME.str``: its CGenFF topology and parameters, as written by the ``cgenff``
    program or the CGenFF web server. ``NAME.rtf`` with ``NAME.prm`` also work and are
    used when both are present.

  The atom names in the mol2 file and the topology must match. An optional
  ``mol_list.txt`` lists the ligands in order; otherwise every ``.mol2`` file is used in
  natural order (``2`` before ``10``). The order numbers the substituents at each site
  after the reference ligand's.

* For the protein leg, a protein PDB file ready for CHARMM:

  * in the same frame as the ligands, with the ligands posed in the binding site;
  * CHARMM residue names (``HSD``, ``HSE`` or ``HSP`` for histidine, chosen for each
    one; ``CYM`` for a deprotonated cysteine, as at a zinc site);
  * a segment ID in columns 73–76 for every chain (for example ``PROA``);
  * no missing residues inside a chain. CHARMM bonds every residue to the next, so model
    missing loops first (for example with MODELLER), or split the chain into segments
    and use ``--termini capped``. Missing hydrogens and side-chain atoms are built when
    the simulation starts.

* The CHARMM36 topology and parameter files, in the directory named by
  ``CHARMM_TOPPAR`` (or ``--toppar``). ``mllf prep`` reads residue charges from them
  for the protein leg, and every simulation reads them.

Steps
-----

1. Check the common core. Write the search without building anything:

   .. code-block:: bash

      mllf prep ligands --name kinase --out systems --mcs-only

   ``systems/kinase_build/MCS_for_MSLD.txt`` lists the core atoms of every ligand, the
   anchor atom of each site and the atoms of every substituent, in msld-py-prep's
   format. To move atoms between the core and a site, edit the atom lists. The next run
   reads the file instead of searching again (delete it to search again).

2. Build both legs:

   .. code-block:: bash

      export CHARMM_TOPPAR=/path/to/toppar
      mllf prep ligands --name kinase --protein protein.pdb --out systems

   This writes:

   .. code-block:: text

      systems/
      ├── kinase_build/          # MCS_for_MSLD.txt, the hybrid ligand, crn_report.txt,
      │                          # groups.txt
      ├── kinase_solv/           # solvent leg: prep/ and msld_flat.py
      ├── kinase_prot/           # protein leg: prep/ and msld_flat.py
      └── kinase_workflow.yaml   # starter workflow configuration for both legs

   Without ``--protein`` only the solvent leg is written.

3. Check the result:

   * ``kinase_build/crn_report.txt`` lists each substituent's charge before and after
     renormalization. A large change on a small substituent usually means a core atom
     whose charge varies across the series; move it into the site in
     ``MCS_for_MSLD.txt``.
   * ``prep/prep_summary.json`` in each leg gives the box edge, PME grid, waters and
     ions, the ligand and protein charges, and the closest ligand–protein contact.
   * ``kinase_build/groups.txt`` lists the groups, the class and size of every
     substituent, and each ligand's substituents (`Groups`_).

4. Open ``systems/kinase_workflow.yaml``, set ``model_path`` to the trained model and
   the ``slurm:`` block for your cluster (both marked ``SET``), and run it:

   .. code-block:: bash

      mllf train systems/kinase_workflow.yaml

   The configuration is the one of :doc:`running`, with one system per leg, each with an
   ``out_dir`` whose name keeps the phase. Both legs run the same groups, so each group
   gives a set of relative binding free energies, and each group's biases are exported
   for :doc:`production`. A rerun of ``mllf prep`` keeps an existing configuration
   unless you give ``--overwrite``.

Try It on the Minimal Example
-----------------------------

``examples/minimal/ligands`` holds the 11 ligands of the minimal example (1,4-substituted
benzenes) as mol2 and CGenFF stream files:

.. code-block:: bash

   mllf prep examples/minimal/ligands --name 14benz --out systems

It takes about a second and prints:

.. code-block:: text

   11 ligands: 11 12 13 14 15 21 22 23 24 25 26
   common core: 2 heavy atoms; reference ligand 11; substituents per site [6, 5]
   site 1: 6 substituents set to +0.001667 e; largest change 0.028333 e
   site 2: 5 substituents set to +0.010400 e; largest change 0.029600 e
   charges renormalized; core changed by -0.006795 e, net charge +0.000000 e
   hybrid ligand in systems/14benz_build: substituents per site [6, 5], net charge +0.000 e
   1 group of at most 6 substituents per site covers the 11 ligands
   14benz_solv: box 36.00 A (PME grid 36), 1469 waters, 0 SOD and 0 CLA

The 11 ligands fit in one group, ``{1: [1, 2, 3, 4, 5, 6], 2: [1, 2, 3, 4, 5]}``, the
group the minimal example runs. The core, substituents and charges in ``systems/14benz_build`` are those of
``examples/minimal/14benz/prep``, which msld-py-prep wrote for the same ligands.

Groups
------

A group passes only when one run visits every substituent, and convergence falls as a
site grows: in refinement runs of the trained model, 98% of groups whose largest site
had 4–5 substituents passed, 82% at 6, 59% at 7–8 and none at 9 or more. Every group also
costs simulations. ``mllf prep`` therefore makes the fewest groups that follow the rules
of :ref:`Building Groups That Converge`:

* **Size.** At most ``--max-per-site`` substituents per site in a group (default 6). A
  site that fits stays whole; a larger one is cut into the fewest lists that fit, each
  holding the site's reference.
* **Similar size.** Before cutting, substituents are sorted by the heavy atoms they add
  to the site's reference substituent, so each list holds substituents of similar size
  whatever their chemistry; their class (small, halogen, carbonyl, amide or acid, ring by
  heteroatom, ring system, sulfonyl, phosphorus) breaks ties. Groups converged about as
  often with a spread of up to 8 added heavy atoms (80–85%) as with none, and less often
  with 9 or more (67%), which ``groups.txt`` flags. Sulfonyl substituents, which trapped
  the groups they shared, get lists of their own when a site is cut anyway.
* **Charge.** Substituents of different net charge never share a list. A substituent's
  charge is counted relative to its site's reference, so a fractional charge that
  renormalization leaves on every substituent of a site (+0.74 e, say) does not make
  them charged. Charged ones are grouped by charge without the neutral reference, and a
  bridge pair links each charged group to the reference. Bridges change the net charge,
  so they are listed apart (``charge_bridges`` in the configuration) to run as separate
  perturbations with a charge correction.
* **Every ligand in some group.** Lists at different sites run together, so a series
  needs as many groups as its most crowded site: the 14benz example (6 and 5
  substituents) is one group, and a series with 8 substituents at each of three sites is
  two. A ligand with substituents at two or more sites joins the group that needs the
  fewest additions, so every ligand is an end state of some group.

On a 54-ligand series of monosubstituted benzenes (with charged substituents), this gives
12 groups and 3 bridges, compared with 16 groups chosen by hand with the same rules.
``groups.txt`` names every substituent's ligand, so the groups are easy to adjust in
the configuration. Use ``--max-per-site 5`` to follow the guideline's five per site, or
a larger cap for a series of substituents that exchange readily.

Box, Water and Ions
-------------------

The box is cubic, with ``--padding`` (default 12 Å) between the widest extent of the
solute (the hybrid ligand with all its substituents, and the protein) and each face.
It is never smaller than 24 Å, twice the 12 Å nonbonded cutoff of ``msld_flat.py``.
The PME grid is the smallest even number of points at least the box edge whose only
prime factors are 2, 3 and 5, so the grid spacing is at most 1 Å.

Water comes from tiling OpenMM's pre-equilibrated, periodic TIP3P box (30 Å, 895
waters) over the whole box, however large. Waters within ``--clearance`` (default 2.8 Å,
a hydrogen-bonded contact) of a solute heavy atom are removed, and so are waters that
come closer than 2.0 Å to another across the box faces. The box starts 2–4% below the
water density of the tile, which the constant-pressure dynamics recovers; the
minimization at the start of every simulation relaxes the remaining contacts. For the
c-Met kinase domain (285 residues) with an 11-ligand series, the protein leg is an
80.2 Å box with 15,137 waters, built in under 3 s on one CPU core.

Counter ions (``SOD`` or ``--cation POT``, and ``CLA``) neutralize the box, and
``--salt`` adds that concentration of salt (mol/L, from the number of waters). Each ion
replaces a randomly chosen water at least 5 Å from the solute and from the other ions;
``--seed`` makes the choice reproducible. The protein's charge is the sum of its
residues and terminal patches in the CHARMM topology (``--protein-charge`` gives it
directly). For the c-Met kinase domain, the protein carries +5 e and the leg gets 5
``CLA``.

Waters are split into segments of at most 9,999 residues (``WT00``, ``WT01``, ...),
since a PDB residue number has four columns.

Where the Method Comes From
---------------------------

The common-core search and charge renormalization follow msld-py-prep
(https://github.com/Vilseck-Lab/msld-py-prep) :cite:`VilCerHay22`. mllf reimplements its rules
rather than including its code, so that mllf stays installable from PyPI with one
license:

* A heavy atom belongs to the core when every ligand has an atom of the same CGenFF type,
  with the same neighbor types, at the same place. Hydrogens follow their heavy atom.
* The remaining atoms form one fragment per site. A site bonded to the core by one bond
  has an anchor atom, which moves into every substituent with its hydrogens so that the
  substituents absorb its charge differences.
* Core atoms take their charge averaged over the ligands, every substituent at a site is
  shifted to the site's mean charge in steps of 1e-6 e, and the core takes up the rest.

On ten ligand series prepared with msld-py-prep (6 to 54 ligands; five of them for
protein targets, two with charge changes), mllf finds the same core, sites and
substituents, and from msld-py-prep's own ``MCS_for_MSLD.txt`` it writes identical
charges (to 1e-6 e), bonds and coordinates. The differences are deliberate: ambiguous
atom matches are settled by distance, core atoms are listed in the reference ligand's
file order (so the new atom names can be numbered differently), and mllf never asks for
input; edit ``MCS_for_MSLD.txt`` instead.

Limitations
-----------

* **Charge-changing series.** When the ligands differ in net charge, each substituent
  keeps its integer charge (msld-py-prep's ``ChkQChange``) and the end states differ in
  charge. The counter ions neutralize the reference ligand's end state, and the free
  energies between end states of different charge need a correction that mllf does not
  make.
* **Lone pairs** (CGenFF halogen sites) are carried into the topology and
  ``lpsites.inp``, which ``msld_flat.py`` streams, but no series with lone pairs has
  been run through CHARMM with ``mllf prep`` yet.
* **Vacuum legs** are not written; ``msld_flat.py`` uses PME in a periodic box.
* **Restraints.** The protein leg has none. Add backbone restraints to the leg's
  ``msld_flat.py`` if your protein needs them.

Troubleshooting
---------------

``the ligands share no core atoms``
   The ligands are not aligned, or were typed with different CGenFF versions. Align
   them on the common scaffold and type them together.

``segment PROA has chain breaks between residues ...``
   Residues are missing inside the chain. Model the loop, or end the segment at the gap
   with capped termini (``--termini capped``).

``the ligand is ... A from the nearest protein heavy atom``
   The mol2 files and the protein PDB are in different frames. Pose the ligands in the
   protein's binding site.

``no topology charge for HIS``
   Rename each histidine to ``HSD``, ``HSE`` or ``HSP``, or give the charge with
   ``--protein-charge``.
