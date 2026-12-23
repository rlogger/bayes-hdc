Installation
============

Requirements
------------

* Python 3.9+
* JAX 0.4.25+
* jaxlib 0.4.27+

The current PyPI release is a pre-release:

.. code-block:: bash

   pip install "bayes-hdc>=0.5.0a1"

Installing from Source
----------------------

.. code-block:: bash

   git clone https://github.com/rlogger/bayes-hdc.git
   cd bayes-hdc
   pip install -e .

For development (testing, linting, type checking):

.. code-block:: bash

   pip install -e ".[dev]"

For running examples (matplotlib, scikit-learn):

.. code-block:: bash

   pip install -e ".[examples]"

GPU/TPU
-------

JAX automatically uses GPU when available. For CUDA:

.. code-block:: bash

   pip install --upgrade "jax[cuda12]"

For TPU, install JAX with TPU support as per the `JAX installation guide <https://jax.readthedocs.io/en/latest/installation.html>`_.
