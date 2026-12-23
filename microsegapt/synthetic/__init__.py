"""Synthetic labelled APT specimens: the generator of the MicroSegAPT training bank.

Two versions of the generator are included, each unchanged except for relative imports:

``frozen_20261020``
    The generator as of 20 October 2026. It produced the 1,158 synthetic records of the
    families ``legacy``, ``v109`` and ``v110``. Its spectrum model predates the corrected
    isotope masses and the field-dependent charge-state ratios.
``current``
    The generator with NIST isotope masses and Tegg et al. (2024) charge-state ratios. It
    produced the 180 records of the ``v120`` families. Use it for new data.

``microsegapt.synthetic.families`` defines the 39 published families and writes
labelled specimens that ``microsegapt-prepare-bank`` turns into a training bank.
"""
