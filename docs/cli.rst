Command Line
============

Installing the package provides one command, ``mllf``, with a subcommand for each step
of the pipeline (``python -m mllf`` is the same command):

.. code-block:: text

   mllf [-h] [--version] [-v | -q] COMMAND [options]

``mllf COMMAND -h`` lists a command's options.

Running the Trained Model
-------------------------

These commands take a system from aligned ligands to production free energies
(:doc:`preparing`, :doc:`running`, :doc:`production`):

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Command
     - What it does
   * - ``prep``
     - Prepares aligned ligands, or ligands given as SMILES, for MSLD: the common core,
       renormalized charges, and the solvated solvent leg and (with ``--protein``)
       protein leg.
   * - ``train``
     - Proposes and corrects biases for the systems of a config (rerun to resume).
   * - ``export``
     - Writes production biases from a trained model. A run of ``train`` exports its own
       at the end, so use it to export again or, with ``--label``, to record each
       exported group's confidence.
   * - ``production``
     - Runs replicas with fixed biases, then estimates their free energies.
   * - ``cost``
     - Reports the simulated nanoseconds per system.
   * - ``archive``
     - Packs a run's simulation directories into one ``.tar.gz`` per system.

For example, with the config of :doc:`running`:

.. code-block:: bash

   mllf prep ligands --name ligand --protein protein.pdb --out systems
   mllf train ligand.yaml
   mllf cost runs/checkpoints
   mllf production run production.yaml
   mllf archive ligand.yaml

Training the Model
------------------

These commands build and evaluate the model itself (:doc:`workflow`,
:doc:`cb_pretraining`, :doc:`analysis`):

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Command
     - What it does
   * - ``combos``
     - Generates combination directories from site and substituent files.
   * - ``collect``
     - Collects finished MSLD runs into pretraining records.
   * - ``pretrain``
     - Behavior-clones the policy on collected runs.
   * - ``replay``
     - Prebuilds the regression replay set of a workflow config.
   * - ``scout``
     - Runs the scouting simulations before a stage, and summarizes them.
   * - ``analyze``
     - Draws the figures and writes the report of a pretrained model or an online run,
       or the structures of a system's ligands (:ref:`Structures of a System`).

For example:

.. code-block:: bash

   mllf collect previous_runs/14benz_solv --output-dir pretraining/14benz_solv
   mllf pretrain --pretraining-dir pretraining/14benz_solv --output-dir models/14benz \
       --config examples/workflow_pretrain.yaml --bayesian-heads
   mllf replay workflow.yaml --cache replay.pt
   mllf scout workflow.yaml --out scouting --wait
   mllf analyze pretrain models/14benz
   mllf analyze online workflow.yaml
   mllf analyze structures systems/14benz_solv --embeddings

Output and Verbosity
--------------------

Each run writes two streams. The console (standard output, and so a SLURM job's output
file) shows progress at the level of phases and epochs: setup totals, the per-epoch
summary that also goes to ``epoch_summary.log``, stage changes, warnings and errors. A log
file in the run's output directory records every message with a time stamp, including the
per-combo, per-run and per-embedding detail (cache hits, job submissions, retries,
coverage lines):

* ``mllf train``: ``training.log`` in ``output.base_dir`` (appended to on resume)
* ``mllf pretrain``: ``pretrain.log`` in ``--output-dir``
* ``mllf collect``: ``collect.log`` in ``--output-dir``
* ``mllf replay``: the replay cache path with the suffix ``.log``

``-q`` and ``-v`` set the console level and may come before or after
the command:

* ``-q``: warnings and errors only.
* default: progress messages.
* ``-v``: verbose detail as well; for ``mllf train`` this is the config's
  ``verbose: true``.
* ``-vv``: every message, prefixed with its level and module.

The live job status line (``[running=... | queued=...]``) and Uni-Mol's progress bars
appear only in an interactive terminal. When mllf is used as a library (a notebook, a job
script), it adds no console output of its own: its messages follow the application's
logging configuration (``logging.basicConfig(level=logging.INFO)`` shows progress).
``mllf.log.setup_logging()`` gives the command's console output instead (``-1`` keeps only
warnings), and ``mllf.log.log_to_file(path)`` records everything in a file.

Older Entry Points
------------------

The module paths used before the ``mllf`` command still work and run the same code:

* ``python -m mllf.cli.train_workflow CONFIG``: ``mllf train CONFIG``
* ``python -m mllf.cb.pretrain_policy``: ``mllf pretrain``
* ``python -m mllf.cli.collect_pretraining_data``: ``mllf collect``
* ``python -m mllf.cb.export_biases``: ``mllf export``
* ``python -m mllf.cb.cost_ledger``: ``mllf cost``
* ``python -m mllf.file_handling.generate_combinations``: ``mllf combos``
