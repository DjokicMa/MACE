"""Test-only fake codes (CODES §6 G5): ``fake_py``, a python-driven code, and the ``dev_fakes`` fixture
that registers it with the development fakes of ``mace.codes.devfakes``.

MACE's own modules never import this file. ``fake_py`` is a test double registered only by the
fixture, never by the development switch, so decision 58 does not apply to it: it declares no option
spec and resolves no setting.

Use: ``from fake_code import dev_fakes  # noqa: F401``; parametrize it indirectly with
``{"submittable": True}`` (fake-SLURM end-to-end tests) or ``{"with_py": False}`` (the dev fakes alone).
"""
import sys
from pathlib import Path

import pytest

from mace import codes
from mace.codes import devfakes
from mace.codes.base import CodeCapabilities, ModelSupport, Refusal, RefusedError, Resources, Runtime, offer
from mace.core.calculation import intent_of
from mace.core.run import Outcome, RunFacts, dotted_version_key
from mace.core.selection import PartialSelection

# The script fake_py runs: reads a JSON structure, writes a JSON energy (one notional eV per atom).
SCRIPT = '''\
import json
import sys

with open(sys.argv[1]) as fh:
    structure = json.load(fh)
energy = -1.0 * len(structure.get("numbers", []))
with open(sys.argv[2], "w") as fh:
    json.dump({"mace_fake_output": "fake_py", "status": "completed", "energy_ev": energy}, fh)
'''


class FakePyModel:
    kind = "ml-model"

    def describe(self, calc):
        return {}

    def refusals(self, structure, calc):
        return []

    def licenses(self):
        return []

    def choices(self, selection, ctx):
        return []


class FakePyCode:
    """FAKEPY: a python-driven classical code that recognizes nothing."""
    name = "fake_py"
    label = "FAKEPY"

    def __init__(self):
        supported = ("supported", "")
        self.model = FakePyModel()
        self.capabilities = CodeCapabilities(
            domain=frozenset({"classical"}), facets=frozenset({"python_driven"}), drive="python",
            model_kind=self.model.kind, periodicities={3: supported}, calc_kinds={"SP": supported},
            method_classes={"mlip": supported}, models={"mlip": ModelSupport(("fake-py-model",), "native")})

    def claims_output(self, path, head):
        return False

    def claims_input(self, path, text):
        return False

    def calc_kind_of_input(self, path, text):
        return None

    def calc_kind_of_output(self, path, text):
        return None

    def classify(self, out):
        return ("unknown", None)

    def facts(self, out):
        return RunFacts(outcome=Outcome.UNKNOWN)

    def output_for(self, inp):
        inp = Path(inp)
        return inp.with_name(inp.stem + ".out.json")

    def detect_version(self, text):
        return None

    def version_key(self, version):
        return dotted_version_key(version)

    def final_structure(self, out):
        return None

    def input_structure(self, inp):
        return None

    def extract(self, out, material_id, calc_id):
        return {}

    def extractor_script(self):
        return ""

    def find_sibling(self, out, kind):
        return None

    def write_input(self, calc, work_dir, *, structure, parent, job_name):
        """``<job_name>.py``: the script; refused by ``offer()`` before anything is written (B3)."""
        verdict = offer(self.name, calc.calc_type, structure, intent_of(calc))
        if isinstance(verdict, Refusal):
            raise RefusedError([verdict])
        path = Path(work_dir) / (job_name + ".py")
        path.write_text(self.script_for(calc))
        return [path]

    def restart_artifacts(self, run):
        return []

    def job_template(self, stage):
        refusal = codes.submission_refusal(self.name)
        if refusal is not None:
            raise RefusedError([refusal])
        raise NotImplementedError("job_template: FAKEPY has no job fragment yet")

    def runtime(self, site):
        return Runtime(self.name, (), {}, {})

    def scratch_subdir(self, stage):
        return self.name

    def default_resources(self, stage, kind, node_type=None):
        return Resources(ntasks=1)

    def site_tables(self):
        return {}

    def recovery_handlers(self):
        return {}

    def setup_schema(self, mode):
        from mace.codes import schema
        return schema.to_form_json((), PartialSelection(code=self.name))

    def option_specs(self, selection):
        return ()

    def override_keys(self, kind):
        return ()

    def manual_default(self, setting, calc_kind):
        raise KeyError(setting)

    def accepts_handoff(self, calc, parent, parent_code):
        return []

    # -- the python-driven facet ----------------------------------------------------------------------

    def script_for(self, calc):
        return SCRIPT

    def environment(self, site):
        return Path(sys.executable)


@pytest.fixture
def dev_fakes(monkeypatch, request):
    """The development fakes (and ``fake_py`` unless ``with_py=False``) registered for one test, the
    switch read as off; ``{name: backend}``. Teardown unregisters every one of them."""
    param = dict(getattr(request, "param", None) or {})
    submittable = param.get("submittable", False)
    monkeypatch.delenv("MACE_DEV_FAKE_CODES", raising=False)
    codes._reset_dev_switch()
    added = []
    try:
        # each name is remembered as it registers, so a register_all that fails partway leaves none (CODES §6 G5)
        devfakes.register_all(lambda e: (codes.register(e), added.append(e.name)), submittable=submittable)
        if param.get("with_py", True):
            codes.register(codes.CodeEntry("fake_py", "fake_code:FakePyCode", "FAKEPY", dev=True,
                                           submittable=submittable))
            added.append("fake_py")
        yield {name: codes.get(name) for name in added}
    finally:
        for name in added:
            codes._unregister(name)
        devfakes.release_kinds()          # the test-only MC kind registered with fake_mc
