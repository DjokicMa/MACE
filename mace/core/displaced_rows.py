"""Single points of displaced supercells in a materials.db: samples for a phonon calculation's forces.

A phonopy displacement set holds one single point per displaced supercell, named ``<set>_disp-NNN`` as phonopy numbers
them (``mace.phonopy_bridge.writer.job_names``). Read into a database like any output, such a run is a row of the
material, but its cell is not the material's: it gives the material no value and no primary method
(``mace.properties.select``, ``mace.properties.rows``), and it is no step of a workflow (:func:`steps`), unless a
workflow was started on the displaced input itself. The readers that list every run keep it.

The name decides, whatever the code, so that a database without its files gives the same answer. Stdlib only.
"""
import json
import re
from pathlib import PurePath
from typing import Any, Iterable, List, Mapping

from mace.core import screen_rows

__all__ = ["is_displaced", "is_sample", "own_runs", "steps"]

_NAME = re.compile(r".+_disp-\d{3,}\Z")
#: the columns that name a run's files (``file``: the output's name, as ``rows.calculations`` gives it)
_FILES = ("output_file", "file", "input_file")
#: what a launch or the engine records on the row of a step (a run that a scan of the folder found has none of them)
_STEP = ("workflow_calc_type", "workflow_step", "step_number")


def is_displaced(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` (a calculation as a dict) is the single point of a displaced supercell."""
    if row.get("calc_type") != "SP":
        return False
    name = next((str(row[k]) for k in _FILES if row.get(k)), "")
    return bool(_NAME.match(PurePath(name).stem))


def own_runs(rows: Iterable[Mapping[str, Any]]) -> List[Any]:
    """``rows`` of the material itself, in their order: no machine-learned pre-screen, no displaced supercell."""
    return [r for r in screen_rows.runs(rows) if not is_displaced(r)]


def is_sample(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` is the single point of a displaced supercell that no workflow started as a step of its own."""
    if not is_displaced(row):
        return False
    try:
        settings = json.loads(row.get("settings_json") or "{}")
    except (TypeError, ValueError):
        return True
    return not (isinstance(settings, dict) and any(settings.get(k) is not None for k in _STEP))


def steps(rows: Iterable[Mapping[str, Any]]) -> List[Any]:
    """``rows`` that can be a step of a workflow, in their order: no machine-learned pre-screen, no sample."""
    return [r for r in screen_rows.runs(rows) if not is_sample(r)]
