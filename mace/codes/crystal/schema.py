"""CRYSTAL's settings side: the legacy Setup schema adapter (CODES contract §4, §9, §12; decision 58).

``CrystalSchema`` is a mixin with no state, composed by ``CrystalBackend``. CRYSTAL keeps its own
Setup path (``capabilities.schema == "legacy"``): the opt2d12/opt2d3 prompts, the GUI Setup pane
driven by ``answer_driver`` and the workflow-plan overrides. This adapter only reads that path and
never writes or wraps it (CODES §12 A1-A5):

- ``setup_schema(mode)``: ``mace.gui.setup.schema()`` unchanged (no key added, removed or
  reordered; ``cli_hash`` as computed);
- ``option_specs(selection)``: ``()``, a legacy-schema code has no option specs;
- ``override_keys(kind)``: the keys ``mace.workflow.spec.validate_spec`` accepts in a plan step's
  ``overrides`` for ``kind``, by its own rule;
- ``manual_default(setting, calc_kind)``: ``KeyError``, CRYSTAL resolves no setting through
  ``resolve_default`` (its frozen path writes its values, CODES §9).

Every CRYSTAL default stays adjustable where it is adjusted today (decision 58). Stdlib only at
module level; ``mace.gui.setup`` (which imports the deck generators' modules) and
``mace.workflow.spec`` are imported inside the methods (CODES §12 A3, L6).
"""
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from mace.core.options import OptionSpec
    from mace.core.selection import PartialSelection


class CrystalSchema:
    """The schema side of ``CrystalBackend``: CRYSTAL's own Setup schema and plan override keys."""

    def setup_schema(self, mode: str) -> Dict[str, Any]:
        """``mace.gui.setup.schema()`` for a Setup ``mode`` of ``mace.gui.setup.MODES``. The schema is
        the same for every mode; an unknown mode raises ``ValueError``."""
        from mace.gui import setup
        if mode not in setup.MODES:
            raise ValueError("unknown CRYSTAL Setup mode %r (modes: %s)" % (mode, ", ".join(setup.MODES)))
        return setup.schema()

    def option_specs(self, selection: "PartialSelection") -> Tuple["OptionSpec", ...]:
        """Always ``()``: CRYSTAL is a legacy-schema code (CODES §12 A1)."""
        return ()

    def override_keys(self, kind: str) -> Tuple[str, ...]:
        """The ``overrides`` keys a workflow-plan step of ``kind`` may set, as ``validate_spec`` allows
        them: ``OVERRIDE_KEYS`` of the step's kind (``step_kind`` maps the properties kinds to
        ``"d3"``), plus ``relaxation_time`` for a TRANSPORT step."""
        from mace.workflow import spec
        base = kind.rstrip("0123456789") or kind
        return tuple(spec.OVERRIDE_KEYS.get(spec.step_kind(kind), ())) + \
            ((spec.RELAXATION_KEY,) if base == "TRANSPORT" else ())

    def manual_default(self, setting: str, calc_kind: str) -> Any:
        """Raises ``KeyError(setting)`` for every setting: CRYSTAL's defaults are written by its own
        prompt path, not resolved here (CODES §9)."""
        raise KeyError(setting)
