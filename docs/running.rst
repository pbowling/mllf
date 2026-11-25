Running on Your System
======================

This page takes a new system from its prepared legs to production biases with the
trained model. The model proposes biases for every pair of substituents, each simulation
corrects those proposals, and the run ends when every substituent group you will simulate
in production samples all of its endpoints. :doc:`cb_setup` explains how the
corrections work.

What You Need
-------------

* ``mllf`` installed, CHARMM with pyCHARMM, and a Slurm cluster (:doc:`installation`).
* The trained model (below).
* The system, prepared for MSLD: for each leg, fragment files for every substituent
  (``site{N}_sub{M}_pres.rtf`` and ``site{N}_sub{M}_frag.pdb``), the core (``core.rtf``,
  ``core.pdb``), the environment and a simulation script, ``msld_flat.py``.
  ``mllf prep`` writes the solvent and protein legs from aligned ligands
  (:doc:`preparing`), and ``examples/minimal/14benz/`` is a complete solvent leg.

The Model
~~~~~~~~~

The trained model will be released on Hugging Face as a checkpoint,
``best_policy_bayesian.pt``, with its ``pretrain_metadata.json``, which records the inputs
it was trained on. The run checks your config against that file, so keep the two files in
one directory and leave the ``unimol:`` settings at their defaults, which are the model's.

.. _Check the Installation First:

Check the Installation First
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``examples/minimal/`` runs the whole pipeline on 1,4-benzene in water with everything it
needs included, among them a small model it pretrains itself from bundled runs. From the
repository root:

.. code-block:: bash

   export CHARMM_TOPPAR=/path/to/toppar       # the CHARMM36 topology and parameter files
   sbatch examples/minimal/run_pipeline.sh

It pretrains, scouts the system's group, runs one online epoch and reports the simulated
time, with each simulation submitted as its own job (set ``slurm:`` in
``examples/minimal/workflow.yaml`` for your cluster). Its runs are shortened, so it tests
the installation rather than the biases. Outputs and a log per step go to
``examples/minimal/output/``; delete that directory to start over.

Preparing the System
--------------------

``mllf prep`` writes each leg ready to use (:doc:`preparing`). To bring files prepared
another way, put the fragment files in ``prep/`` and ``msld_flat.py`` beside it, and set
the system's ``input_dir`` to that directory, not to ``prep/``. For each simulation,
``mllf`` copies the files of that run's substituents, renumbers them, writes the proposed
biases to ``variables.py``, and runs::

   python3 msld_flat.py --vars-file variables.py --out-dir <run directory>

The script must therefore read its biases from ``--vars-file``, write its outputs (the λ
trajectory and the CHARMM output) under ``--out-dir``, and set its run length in two
lines, ``esteps = ...`` (equilibration) and ``nsteps = ...`` (production). ``mllf`` edits
only these two lines, and only in its copies. The script ``mllf prep`` writes, like
``examples/minimal/14benz/msld_flat.py``, meets these requirements and reads the
CHARMM36 parameter files from ``CHARMM_TOPPAR``.

Naming the Phase
~~~~~~~~~~~~~~~~

The model tells vacuum, solvent and protein apart by the name of the system's output
directory (``out_dir``):

* ``vac``, ``vacuum`` or ``gas`` as a ``_``-separated word means vacuum.
* ``prot`` anywhere in the name means protein.
* Any other name means solvent.

For example, name the directories ``ligand_vac``, ``ligand_solv`` and ``ligand_prot``.

Choosing the Groups
~~~~~~~~~~~~~~~~~~~

A *group* is a set of substituents simulated together in one production run, and the run
works toward biases for each group. Groups are written as ``{site: [substituents]}``,
with the first substituent at each site as the site's reference:

.. code-block:: yaml

   combo_sets:
     groups: [{1: [1, 2, 3, 4, 5], 2: [1, 2, 3]},     # one group, two sites
              {1: [1, 6, 7, 8]}]                     # another, site 1 only
     ref_pairs: {pairs_of: groups, reference_only: true}
     no_pairs: []

A site with a single substituent in a group is held fixed rather than perturbed. A
large site is often split into several groups that share a reference. ``ref_pairs``
lists each group's reference against its other substituents, which the reports use, and
``no_pairs`` is the empty pair pool of a groups-only stage.

``mllf prep`` writes groups for a new series by the rules below, together with a
starter configuration that runs them (:doc:`preparing`).

.. _Building Groups That Converge:

Building Groups That Converge
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

How you group the substituents decides whether a group can converge, whatever the biases.
A group passes only when one run visits every substituent at every site, so one
substituent that rarely exchanges with the others holds the whole group open. Iterative
flattening with ALF stalls on the same groups, which shows the limit is sampling and not
the bias model.

.. note::

   This guidance comes from groups that never converged under ALF, under ``mllf`` training
   or in production, and from ALF runs that regrouped the same substituents by these rules.
   In those runs, more groups converged in every system tested, in both environments.
   Expect the guidance to be refined as more series are tested.

Follow these rules when you choose the groups:

1. **Keep each site to about five substituents per group.** Convergence falls steadily
   as a site grows past five, and sites of nine or more rarely sample every endpoint in
   one run. Split a large site into several groups that share its reference.
2. **Group like with like.** Put substituents of the same functional-group class and
   similar size together: halides with halides, small alkyl and ether substituents
   together, fused or bulky ring systems together, and ring systems with the same
   heteroatom together. A substituent that rarely exchanges holds back every substituent
   it shares a group with, so moving it out often lets the rest of the group converge.
3. **Try not to mix net charges in a group.** Substituents that change the ligand's net
   charge, including protonation states of the same group, belong in groups of their own
   charge. Connect them to the neutral series with separate perturbations that include a
   charge correction.
4. **Keep every group connected.** Free energies are relative to each group's reference,
   so a group that shares no substituent with the rest of the series needs a bridge: a
   pair or small group linking its reference to the main reference.

Recognizing Trapped Substituents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A kinetically trapped substituent looks the same no matter how the biases change. Its
endpoint is reached, but the run stays there, or its pair with the reference never
crosses across many runs. The model cannot fix this, because no bias makes one run cross
a barrier that the dynamics do not cross.

Regrouping does not free every trapped substituent. Aryl sulfonamides, for example, did
not exchange even in groups made only of sulfonamides: the barrier belongs to each
substituent, not to its difference from the reference. Use pair screening to
tell the two cases apart:

* If the substituent crosses with some partners but not others, regroup it with the
  partners it exchanges with.
* If it crosses with no partner, simulate it as a separate perturbation, or sample it
  with an enhanced-sampling method such as λ replica exchange, and leave it out of the
  groups so that it does not hold the others back.

The Configuration
-----------------

One configuration describes the systems, the model and the stage. This one runs the
model on one system with its corrections kept to that system's pairs:

.. code-block:: yaml

   mode: deploy
   deploy:
     model_path: models/mllf/best_policy_bayesian.pt
     update_shared_model: false        # learn per-pair corrections only (below)

   systems:
     - name: ligand_solv
       input_dir: systems/ligand_solv  # prep/ and msld_flat.py
       out_dir: runs/ligand_solv/      # its name sets the phase (solvent here)
       solvent_state: solv
       include_patterns: [msld_flat.py]
       combo_sets:
         groups: [{1: [1, 2, 3, 4, 5], 2: [1, 2, 3]}]
         ref_pairs: {pairs_of: groups, reference_only: true}
         no_pairs: []
       export_combo_set: groups        # write production biases per group

   curriculum:
     enabled: true
     per_system: true
     stages:
       - name: groups_only
         combo_set: no_pairs
         reference_set: ref_pairs
         group_set: groups
         group_ready_fraction: 0.0     # every group runs from the first epoch
         group_min_resolved_per_site: 0
         epochs: 20                    # the most epochs before the run stops
         advance:
           type: groups_done
           min_population_ratio: 0.0
           min_site_transitions: 0
           production: {min_end_share: 0.02, min_visits_per_ns: 2.0}

   bandit:
     algorithm: hindsight

   unimol:
     cache_dir: runs/embeddings_cache  # the substituents' embeddings, reused on reruns
   output:
     base_dir: runs/checkpoints        # logs, state and the exported biases
   slurm:                              # one job per simulation (Launching Simulations)
     partition: gpu
     gres: gpu:1
     time: '02:00:00'
     module: charmm/charmm/c51a1

Run it from a node that can submit jobs; the driver itself needs no GPU:

.. code-block:: bash

   sbatch --time=2-00:00:00 --wrap "mllf train ligand.yaml"
   tail -f runs/checkpoints/epoch_summary.log

Several systems (for example the vacuum, solvent and protein legs of one ligand series)
can go in one ``systems:`` list. Each moves through the stage on its own and finishes
when its own groups pass.

What Happens in an Epoch
------------------------

Each epoch runs every group that has not yet passed, all at once, one Slurm job each.

1. The model proposes biases. For each group, it predicts the four bias coefficients
   (linear b, quadratic c, skew x and end s) of every pair at each site, adds the pair's
   correction learned so far, and draws the proposal from its uncertainty, so a pair it
   is unsure about is explored more widely.
2. The group is simulated. The proposal is written to ``variables.py`` and the group
   runs at the full length of ``msld_flat.py``.
3. The trajectory shows which biases were off. How often each substituent is visited,
   how often λ crosses between substituents, and the shape of the λ profile between each
   pair show which biases were off and in which direction.
4. Each pair's correction is updated. Each pair's coefficients get a target, the biases the run shows it should
   have used, and the pair's correction moves toward it, weighted by how well the run
   measured it. In a group, end terms from several partners can stack at one endpoint
   and hold it off; the run detects this and lowers those terms for that group.
5. The group is tested. A group passes when, in a single run, every substituent spends
   at least ``min_end_share / n`` of the frames at its endpoint (λ ≥ 0.99; n is the
   number of substituents at its site) and enters it at least ``min_visits_per_ns`` times
   per ns. This is what production free-energy analysis needs: every endpoint sampled.
   A group that passes stops running.

The system finishes when all of its groups have passed, or after ``epochs`` epochs, in
which case the groups that never passed are exported with the best biases found and
labelled unconverged.

Settings You Choose
-------------------

Most settings have defaults chosen for this design and can be left out. These are the
ones that depend on your system and cluster.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - What it means for you
   * - ``systems[].combo_sets.groups``
     - The substituent groups you will simulate in production.
   * - ``systems[].out_dir``
     - Where the simulations go; its name sets the phase.
   * - ``stages[].epochs``
     - The most epochs before the run stops. Each epoch costs one full-length run per
       unfinished group.
   * - ``advance.production``
     - How strictly a group must sample its endpoints. ``min_end_share: 0.02`` asks 1%
       of the frames of each substituent at a site of two and 0.4% at a site of five,
       which is enough for free-energy estimates; raise it for more sampling per
       endpoint.
   * - ``deploy.update_shared_model``
     - Whether your runs also update the model itself (below).
   * - ``stages[].group_max_failures``, ``group_reopen_set``, ``group_reopen_hold``
     - Optional: after this many failed runs, a group also runs short simulations of its
       reference pairs, alongside it or before its next run (:ref:`Stage Designs`).
   * - ``slurm``
     - How each simulation is submitted (:ref:`Launching Simulations`).
   * - ``max_concurrent_jobs``
     - The most simulations queued at once (default 10).
   * - ``archive``
     - Pack each system's simulation directories into one file when it finishes
       (:ref:`Archiving Combinations`).

Learning Only Your Pairs, or the Model Too
------------------------------------------

With ``update_shared_model: false`` (the default), your runs correct each pair of your
system and leave the model unchanged. Results then depend only on your system's runs,
and the model you downloaded stays the one you started from. This is the right choice in
most cases.

With ``update_shared_model: true``, the corrections also train the model, so what one
group learns improves the first proposal for the system's other groups and for later
systems. This helps most for a large series in which many groups share chemistry. A shared
update replays the pretraining data alongside your runs, so that the model does not
forget what it knew. Download the replay set published with the model and point
``bandit.regression.replay_cache`` at it, or set ``bandit.regression.replay_weight: 0``
to train on your runs alone, which risks moving the model away from other chemistry.

Following a Run
---------------

* ``<output.base_dir>/epoch_summary.log`` has one block per epoch: groups run and
  passed, and each system's progress.
* ``training.log`` in the same directory has every message, including the per-group
  detail.
* ``mllf cost <output.base_dir>`` reports the simulated nanoseconds so far, per system.
* ``mllf analyze online CONFIG`` writes figures of the run's progress (:doc:`analysis`).

A run stopped by its time limit continues from its last completed epoch when started
again with the same command (:ref:`Checkpointing and Resume`).

Results
-------

Each finished system's biases are written to
``<output.base_dir>/final_biases/<system>/<group>/variables.py``, one per group: the
model's prediction plus each pair's learned correction, without sampling. A
``CONFIDENCE.txt`` beside it records whether the group passed, the run that passed, and
how well each of its pairs was measured. The passing run's own biases, the exact values
shown to sample, are in that run's directory (``variables.py`` under the group's
``out_dir``). A group that never passed is named ``<group>_unconverged``; its biases are
the best found but have not been shown to sample, so check them before production.

Couplings between substituents at different sites are not predicted and are written as
0, so the biases are complete for groups that perturb one site and a starting point for
multi-site groups.

``mllf production`` then runs replicas of each group with these biases fixed and
estimates the free energies (:doc:`production`).
