Analysis
========

``mllf analyze`` draws the figures and writes the report of a pretrained model or an
online-training run, and draws the structures of a system's ligands (`Structures of a
System`_). Each model or run analysis writes one directory:

* ``figures/``: each figure as a PNG (``--format pdf`` for a vector PDF with editable
  text; ``--grayscale`` adds a grayscale PNG, to check print legibility), in a single
  house style (``mllf.analysis.style``) at ACS column widths
* ``tables/``: the data behind each figure and table as CSV
* ``report.txt``: the statistics of the run in plain text
* ``analysis.log``: every message, and ``cache/``, which makes a rerun fast

The figures need matplotlib, pandas and pillow:

.. code-block:: bash

   pip install "mllf[analysis]"

``--only FIGURE ...`` draws only the named figures (the report and tables are always
written), and ``--rescan`` ignores the cache.

Pretrained Model
----------------

.. code-block:: bash

   mllf analyze pretrain models/pretraining_model     # writes models/.../analysis

The model predicts the runs of its own ``pretraining_manifest.json``, embedded exactly
as pretraining embedded them (the unimol settings of its ``pretrain_metadata.json``). A
run's coefficient is scored only where the run's biases were good for it: the pair passed
online training's success test for a run of its length and, for c, x and s, the run
measured that coefficient's signal. Each dataset contributes the
``--max-runs-per-dataset`` runs (default 10) with the most such targets, of 50 of its
runs read at random (0 reads and analyzes every run, which takes hours for a full
pretraining set). ``--workers`` threads read the runs. The predictions are cached, so
redrawing the figures takes about a minute. ``--config``
names the pretraining config when the model directory holds none; its
``unimol.cache_dir`` reuses pretraining's embeddings.

``parity_all``
   Predicted against actual b, c, x and s for every scored target, with the systems of
   the largest errors labelled; the gray band is ±1 (kcal/mol for b).
``parity_systems/<system>``
   The same for each system.
``embedding_pca``
   The first principal components of the substituents' Uni-Mol ligand embeddings, the
   six most common families highlighted, and the variance each component explains.
``embedding_pca_families``
   PC1 against PC2 once per family, its substituents highlighted over every other
   substituent, so each system of the pretraining set can be found.
``similarity``
   Distance between systems in Uni-Mol ligand-embedding space, one row per system (a
   substituent counts once across environments): for each substituent of one system, the
   distance to the nearest substituent of the other (each dimension standardized),
   averaged and symmetrized. ``--similarity-full`` adds ``similarity_full``, one row per
   system and environment, from the full 515-D node input the model sees (ligand
   embedding, phase flags and site size).
``dataset_stats``
   With ``--dataset-stats`` only, since it lists every pretraining directory (minutes for
   a full set; cached afterwards): runs per dataset, substituents and sites per run, and
   the distribution of each scored coefficient.

The report gives N, R², Pearson r, the mean unsigned error (MUE), the root-mean-square
error (RMSE) and the median posterior predictive sd per
coefficient, the same per family (``tables/metrics_by_system.csv`` per system), and each
system's three closest systems of other families. ``tables/predictions.csv`` holds every
directed pair and coefficient of every analyzed run.

Online Training
---------------

.. code-block:: bash

   mllf analyze online online_workflow.yaml                    # writes <output.base_dir>/analysis
   mllf analyze online online_workflow.yaml --pretraining-root ../pretraining

The run is read from what training wrote to ``output.base_dir`` (``epoch_summary.log``,
``cost_ledger.json``, ``system_stages.json``, ``validation_combos.json`` and each run's
``epoch_results.pt``); ``--run-dir`` points at another directory. ALF's runs of the same
systems come from the pretraining datasets (``--pretraining-root``, by default the
config's ``alf_root``; ``none`` leaves ALF out). Reading them takes minutes, so they are
cached once per pretraining root in ``~/.cache/mllf`` and shared by every analysis.

Runs are judged by online training's tests for convergence.
``--group-test balance`` judges every group run, ours and ALF's, by the less strict
balance test instead (``--balance-test RATIO TRANSITIONS``, default 0.5 and 10), with
convergence recomputed from those outcomes, and writes to ``<run dir>/analysis_balance``.
``--group-test sampling`` applies the sampling criterion, the least strict: a group
passes at its first run in which every substituent reached its endpoint at least once,
with no floor on the time there or on transitions and no pooling over runs, and writes
to ``<run dir>/analysis_sampling``.

``success_over_epochs``
   Percent of pairs, group runs and held-out pairs that passed their test per epoch
   (``--no-validation`` leaves out the held-out pairs). Pairs are every pair sampled in the
   epoch's runs, the pairs inside group runs included.
``outcomes_by_epoch`` / ``outcomes_by_system``
   Training runs by outcome, as counts: success, unbalanced, few crossings, one-sided or
   neither sampled for pairs; passed, uneven, few transitions or an unsampled substituent
   for groups.
``stage_timeline``
   The epochs each system spent in each stage: solid where it met the stage's criterion,
   lighter and hatched where it did not (stopped at the epoch limit, or still running), a
   diamond for a system that converged on its scouting runs, and its groups passed.
``convergence_systems`` / ``convergence_groups`` (pages of 12 systems)
   Simulated time to convergence for ``mllf`` (MLLF in the figures) and ALF, per system
   and per group. Solid bars
   converged (every group passed the group test); hatched bars never did and show every
   ns that method ran. MLLF's time includes scouting and leaves out validation; a group's
   time is its own runs plus its share of its pair runs. ALF's groups are compared one to
   one only when the stage's ``group_set`` is ALF's groups (``alf_groups``).
``free_energy/<system>_<group>_site<N>``
   With ``--free-energy [SYSTEM ...]`` only, since it reads every run's trajectory
   (minutes per system): free-energy profiles of each passed group's run from its λ
   trajectory, next to ALF's best run of the same group (its full-length run with the most
   pairs passing), with G(λ) for each substituent and the profile along each pair's edge.

The report gives the systems and groups converged by each method, the simulated time to
convergence and in all, run outcomes, and the last epoch's success.

.. _Structures of a System:

Structures of a System
----------------------

``mllf analyze structures`` draws a system's ligands from its prep, the files its
simulations read, as the series figures of MSλD papers show them:

.. code-block:: bash

   mllf analyze structures training/systems/luis_mcl1_solvent --out structures
   mllf analyze structures systems/benz_solv systems/benz_prot --embeddings

Give one or more system directories (holding ``prep/``) or prep directories. For each,
the command writes to ``--out`` (default ``structures/``):

``<system>_rgroups``
   The default style (``--style rgroups``): the core with R\ :sub:`1`, R\ :sub:`2` ...
   where the substituents attach, then each site's substituents as R groups on a wavy
   bond, every one attached the way the core's R bond points. The core is the largest substructure every ligand shares, with whole
   rings only, and each site gets one R: a ring the site decorates, or a ring a
   substituent is fused onto, goes into the R group, so a site that varies a phenyl's
   ortho, meta and para positions shows each whole aryl at R\ :sub:`1`. Groups are
   assigned to sites from the prep's atom names, so a symmetric core cannot swap them.
   ``--core msld`` draws the hybrid ligand's own partition instead: its core, whose
   atoms carry identical charges in every ligand, and each substituent's fragment. A
   series with no common core (ring systems replaced whole) gets that partition too.
``<system>_ligands``
   With ``--style ligands`` (or ``both``): every substituent as the whole ligand it
   makes, the other sites at their reference substituent, the core atoms shaded and in
   the same place in every panel.
``<system>_embedding`` and ``.csv``
   With ``--embeddings``: each substituent's Uni-Mol ligand embedding, the input the
   model reads for it, on the first two principal components, one marker per site and
   each point numbered as in the structure figures; the CSV holds the projection.
   Embedding needs the Uni-Mol weights; embeddings are cached in ``<out>/cache``, so a
   rerun only draws.

Bond orders and formal charges are assigned from each ligand's 3D coordinates, bonds
and net charge, since the topologies hold none; stereochemistry is not drawn. Elements
come from the atom types' ``MASS`` lines in the prep and in ``--toppar`` (default
``$CHARMM_TOPPAR``). O, N, S, P and the halogens are drawn in element colours
(``--bw`` for black only). Figures are written as SVG, PNG and PDF (``--formats``),
three structures to a row (``--per-row``); the PDF needs ``cairosvg`` or ``rsvg-convert``,
and the SVG is vector too.

Running the Analysis Automatically
----------------------------------

``analysis: true`` in a workflow config analyzes the run when training finishes, before
any archiving (``archive.remove`` deletes the run directories it reads). A mapping sets
the options:

.. code-block:: yaml

   analysis:
     out: runs/checkpoints/analysis       # default: <output.base_dir>/analysis
     pretraining_root: ../pretraining     # default: alf_root
     validation: true
     free_energy: [ligand_solv]           # or true for every system; default: none
     format: png                          # or pdf

For pretraining, ``mllf pretrain --analyze`` (or ``analysis: true`` in the pretraining
config) writes ``<output-dir>/analysis``. In both cases a failed analysis is a warning,
and the trained model stands.
