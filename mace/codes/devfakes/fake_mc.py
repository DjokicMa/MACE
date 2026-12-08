"""``FakeMCCode``: the development fake of a grand-canonical Monte Carlo code (CODES §3, §4, §6 G4-G6).

A batch force-field code with the forcefield facet only (no dynamics facet, so no ensemble tables, C4)
that runs nothing real. It offers ``OPT`` and the test-only ``MC`` kind, which ``register_all`` adds to
the kind table with it (CORE CK3). An ``MC`` calculation may carry an ``MDIntent`` (CORE CS1): the
writer refuses, before disk, an ensemble other than ``muvt`` and then anything but exactly one
``Reservoir``. ``offer()`` never sees that ensemble, since the ``ensemble`` axis counts only for
time-evolving kinds (CODES §7), so the check is the code's own. ``run_fake`` (dev and tests only)
writes the output a real run would leave: for ``MC`` a loading series per cycle. Recognition, reading,
the job side and the settings side are those of ``fake_md`` (``_FakeClassical``); ``OPT`` resolves the
five ``min.*`` settings, so the code takes every decision-58 check (``MC`` has no setting ids).

Imports: the standard library, ``mace.core``, ``mace.codes``, ``mace.codes.base`` and
``mace.codes.devfakes.fake_md`` at module level (CODES §1, L6); ``mace.codes.schema`` inside methods.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from mace.codes.base import CodeCapabilities, ModelSupport
from mace.codes.devfakes.fake_md import (OUTPUT_MARK, _FakeClassical, _output_path, _structure, _write_json)
from mace.core.calculation import CalculationSpec
from mace.core.dynamics import md_gaps
from mace.core.refusal import NOT_RUN, Refusal

_SUPPORTED = ("supported", "")
_3D_ONLY = ("unsupported", "FAKEMC runs 3D frameworks only")
_CYCLES = 50


def _reservoir(deck: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The deck's reservoir: the MD settings' one reservoir, else the ``mc.reservoirs`` option, else None."""
    md = deck["calc"].get("md")
    if md and md.get("reservoirs"):
        return md["reservoirs"][0]
    value = (deck.get("options") or {}).get("mc.reservoirs", {}).get("value")
    return value if isinstance(value, dict) else None


def run_fake(inp: Path) -> Path:
    """Run a ``fake_mc`` deck: write ``output_for(inp)``."""
    inp = Path(inp)
    deck = json.loads(inp.read_text(encoding="utf-8"))
    out = {OUTPUT_MARK: FakeMCCode.name, "calc": deck["calc"]}
    structure = _structure(deck.get("structure"))
    if structure is None:
        out.update(status="failed", error="no structure")
    elif deck["calc"]["calc_type"] == "MC":
        loading = [2.0 + 1.5 * (1 - math.exp(-c / 8)) for c in range(_CYCLES)]
        half = loading[_CYCLES // 2:]
        out.update(status="completed", loading_count=loading, average_loading_count=math.fsum(half) / len(half),
                   reservoir=_reservoir(deck))
    else:
        out.update(status="completed", energy_ev=-1.0 * len(structure.numbers), final_structure=structure.to_dict())
    path = _output_path(inp)
    _write_json(path, out)
    return path


class FakeMCCode(_FakeClassical):
    """FAKEMC: a Monte Carlo code for 3D frameworks that runs nothing (dev entry ``fake_mc``)."""
    name = "fake_mc"
    label = "FAKEMC"
    _KINDS = ("OPT", "MC")

    def _record(self) -> CodeCapabilities:
        return CodeCapabilities(
            domain=frozenset({"classical"}), facets=frozenset({"forcefield"}), drive="batch",
            model_kind=self.model.kind, schema="optionspec",
            periodicities={3: _SUPPORTED, 2: _3D_ONLY, 1: _3D_ONLY, 0: _3D_ONLY},
            calc_kinds={k: _SUPPORTED for k in self._KINDS},
            method_classes={"forcefield": _SUPPORTED}, models={"forcefield": ModelSupport(("UFF",), "native")},
            charged_cells=(True, ""), property_kinds=frozenset({"energy", "loading_series", "isotherm_point"}),
            input_suffixes={k: ".json" for k in self._KINDS})

    def _setting_refusals(self, calc: CalculationSpec) -> List[Refusal]:
        """``muvt`` first; only then exactly one reservoir and the other MD settings (CORE M3)."""
        md = calc.md
        if calc.calc_type != "MC" or md is None:
            return []
        if md.ensemble != "muvt":
            return [Refusal(NOT_RUN.format(code=self.label, what="the %s ensemble" % md.ensemble, listing="muvt"),
                            axis="ensemble", value=md.ensemble, code=self.name, category="setting")]
        refusals = []
        if len(md.reservoirs) != 1:
            n = len(md.reservoirs)
            refusals.append(Refusal("FAKEMC needs exactly one reservoir (this run has %d)" % n, axis="reservoirs",
                                    value=str(n), code=self.name, category="setting"))
        refusals.extend(md_gaps(md, code=self.name, label=self.label, thermostats={}, reservoirs=True))
        return refusals

    def extract(self, out: Path, material_id: str, calc_id: str) -> Dict[str, Any]:
        doc = self._doc(out, OUTPUT_MARK) or {}
        if doc.get("loading_count") is None:
            return super().extract(out, material_id, calc_id)
        return {"mc_loading_series": doc["loading_count"], "mc_average_loading_count": doc["average_loading_count"]}
