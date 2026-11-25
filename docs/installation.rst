Installation
============

This page installs ``mllf`` and checks that the ``mllf`` command works.

Requirements
------------

* Linux with Python 3.10 or newer.
* PyTorch, in the build that matches your hardware (installed in step 2).
* For running simulations: CHARMM with pyCHARMM, and a Slurm cluster to submit the
  simulations to. ``pip`` installs neither. Each simulation job loads CHARMM through the
  ``module`` and ``setup`` settings of the config's ``slurm:`` block
  (:ref:`Launching Simulations`).
* The CHARMM36 topology and parameter files, which each system's simulation script reads.
  The minimal example's script reads them from the directory in ``CHARMM_TOPPAR``
  (:doc:`running`).

Installing
----------

1. Create a fresh environment:

   .. code-block:: bash

      conda create -n mllf python=3.10
      conda activate mllf

   A venv works as well (``python -m venv .venv && source .venv/bin/activate``).

2. Install PyTorch. The right build depends on your hardware, so choose it at
   `pytorch.org <https://pytorch.org/get-started/locally/>`_. For example, the CPU-only
   build:

   .. code-block:: bash

      pip install torch --index-url https://download.pytorch.org/whl/cpu

3. Install ``mllf`` from a clone of the repository:

   .. code-block:: bash

      git clone https://github.com/pbowling/mllf.git
      cd mllf
      pip install -e ".[analysis]"

   The ``analysis`` extra adds matplotlib, pandas, scipy and pillow, which the figures of
   ``mllf production`` and ``mllf analyze`` need. Leave it out for a smaller install
   without figures.

4. Check that the command is installed:

   .. code-block:: bash

      mllf --version

   It prints the installed version, for example:

   .. code-block:: text

      mllf 0.1.0

   ``mllf -h`` lists the subcommands (:doc:`cli`).

The trained model is downloaded separately, from Hugging Face (:doc:`running`). To check
the whole pipeline, including CHARMM and Slurm, run the minimal example described in
:ref:`Check the Installation First`.

For Developers
--------------

The ``dev`` extra adds the test and lint tools. To run the tests:

.. code-block:: bash

   pip install -e ".[analysis,dev]"
   python -m pytest tests/ -v

To build the documentation locally, see ``docs/README.md`` in the repository.
