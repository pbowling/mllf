"""System preparation for multisite lambda dynamics (``mllf prep``).

From aligned ligands (mol2 with CGenFF topologies) and, optionally, a protein:
the common core and per-site substituents (:mod:`mllf.prep.mcs`), charge
renormalization (:mod:`mllf.prep.crn`), the hybrid ligand's files
(:mod:`mllf.prep.hybrid`) and solvated solvent and protein legs
(:mod:`mllf.prep.system`). The core search and charge renormalization follow
msld-py-prep (Vilseck et al., J. Chem. Inf. Model. 2022, 62, 1479-1488).
"""
