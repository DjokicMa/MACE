"""The workflow engine's deck writers and restart helpers, reached through ``CrystalBackend`` (CODES §4 B6a).

``CrystalBackend.write_input`` and ``stage_restart`` take an ``EngineStep`` from the workflow engine and
hand it to ``EngineWriters``, which calls the engine's own generator or restart helper by name and
returns its value unchanged (a calc id or None; a bool for a restart). The names are looked up on the
engine instance on every call, so a generator replaced on the instance (as tests do) is the one that
runs. ``EngineStep``, the ``writers=`` keyword and the restart kinds stay inside ``mace/codes/crystal/``.

Imports: the standard library only.
"""
from dataclasses import dataclass
from typing import Any, Optional

# route -> the WorkflowEngine generator the dispatch sites called before the facade
ROUTES = {
    "numbered": "generate_numbered_calculation",
    "freq_from_opt": "generate_freq_from_opt",
    "d3": "generate_d3_calculation_new",
    "property": "generate_property_calculation",
    "sp_from_opt": "generate_sp_from_opt",
    "doss_from_sp": "generate_doss_from_sp",
    "band_from_sp": "generate_band_from_sp",
}

# the routes whose generator takes only the source calculation
SOURCE_ONLY = frozenset({"sp_from_opt", "doss_from_sp", "band_from_sp"})

# restart kind -> the WorkflowEngine helper that stages it
RESTARTS = {"guessp": "_stage_guessp_restart", "move_2c": "_move_staged_2c_guess",
            "d3_wavefunction": "_copy_d3_wavefunction"}

# the steps that record their Fermi source
FERMI_SOURCE_KINDS = ("TRANSPORT", "DOSS")
# the own SCF's runs read first
OWN_SCF_FERMI_KINDS = ("BAND", "DOSS")


@dataclass(frozen=True)
class EngineStep:
    """One engine call: the route (or restart kind), the source calculation and the target type
    (not passed to the ``SOURCE_ONLY`` generators)."""
    route: str
    source_calc_id: Optional[str]
    target_calc_type: Optional[str] = None


class EngineWriters:
    """The engine's generators and restart helpers, resolved by name at call time (no caching)."""

    def __init__(self, engine):
        self._engine = engine

    def write(self, step: EngineStep) -> Any:
        generator = getattr(self._engine, ROUTES[step.route])
        if step.route in SOURCE_ONLY:
            return generator(step.source_calc_id)
        return generator(step.source_calc_id, step.target_calc_type)

    def restart(self, kind: str, *args) -> Any:
        return getattr(self._engine, RESTARTS[kind])(*args)
