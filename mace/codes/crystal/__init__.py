"""The CRYSTAL code (CODES contract §1, §3; SPEC §5.6).

This package holds MACE's backend for CRYSTAL: ``backend`` (``CrystalBackend``, the registry target
``mace.codes.crystal.backend:CrystalBackend``, and ``CrystalModel``), composed from the mixins
``read`` (outputs and input decks, by delegation to the existing parsers), ``site`` and ``schema``.
"Code" is the user-facing word; "backend" appears only in identifiers and internal docs (CODES L4).

Importing this package loads nothing else (CODES G1, L2): ``mace.codes.get("crystal")`` imports
``backend`` on first use.
"""
