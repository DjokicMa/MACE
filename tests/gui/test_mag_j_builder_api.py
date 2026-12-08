"""The workflow builder with a magnetic order rule (MAG-SPEC §12.2), server side.

* The first step's Magnetic order rows (one rule for every structure, as Batch Setup's) become the spec's
  ``inputs.magnetic`` (a version 2 spec); the conversion settings never get them.
* What continues after the first step is the plan's choice (built since MAG-n1:
  ``mace.magnetic.workflow.choice_available``): with no choice asked "the lowest" continues and the check prints SPEC
  §12.2's lowest count line; "within" and "every" give their own rules. A rule that gives one ordering per structure
  gets no choice (the spec refuses one).
* With the order not set the spec is the plain spec.
* The first step's form holds the rows after Spin polarized; workflow/templates says why a TAU step is grayed; the
  review's preview carries the job count the spec check prints.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import submit_util as SU
from test_mag_b_cli_block import folder  # noqa: F401  (NiO.cif of SPEC §11.2's sample folder)

SEQ = ["SP", "OPT", "SP2", "BAND", "DOSS"]
ANSWERS = {"magnetic.order": "antiferromagnetic", "magnetic.cell": "2x", "magnetic.pick": "first:3",
           "magnetic.with_fm": True, "magnetic.with_nm": False, "magnetic.moments": {"Ni": 2.0}}
# SPEC §12.2's sample
RULE = {"order": "antiferromagnetic", "cell": "2x", "pick": "first:3", "with_fm": True, "with_nm": False,
        "moments": {"Ni": 2.0}}
ROWS = ["magnetic.order", "magnetic.cell", "magnetic.pick", "magnetic.with_fm", "magnetic.with_nm", "magnetic.moments"]


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the orderings are planned from the structure (ASE, spglib)")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")


@pytest.fixture(scope="module")
def nio(tmp_path_factory, folder):  # noqa: F811
    d = tmp_path_factory.mktemp("magj_wf") / "wf"
    d.mkdir()
    shutil.copyfile(folder[0] / "NiO.cif", d / "NiO.cif")
    return d


def _spec(nio, steps, **extra):
    from mace.gui import workflow_build as wb
    inp = wb.Inputs("cif", nio, [nio / "NiO.cif"], ["NiO"])
    draft = {"label": "NiO-orderings", "sequence": SEQ, "steps": steps, "execution": {}, **extra}
    return json.loads(wb.spec_files(inp, draft)["spec.json"])


def _cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG="none", HOME=str(cwd / "home"), XDG_CONFIG_HOME=str(cwd / "xdg"))
    return subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=900)


def test_with_no_choice_asked_the_lowest_continues(nio, tmp_path):
    from mace.magnetic import workflow as mag_wf
    assert mag_wf.choice_available() is True
    spec = _spec(nio, {"SP_1": {"answers": ANSWERS}})
    assert spec["version"] == 2 and spec["inputs"]["magnetic"] == RULE, spec
    assert spec["steps"]["SP_1"] == {"magnetic_choice": {"rule": "lowest"}}, spec
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    p = _cli(tmp_path, "workflow", "--spec", "spec.json", "--work-dir", str(tmp_path / "wd"))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert ("Jobs: 7 if one ordering continues, at most 15 (1 structure: 3 first-step runs, then 4 steps for each "
            "ordering that continues; not counting resubmitted jobs)") in p.stdout, p.stdout


@pytest.mark.parametrize("asked, want", [({"rule": "lowest"}, {"rule": "lowest"}), (None, {"rule": "lowest"}),
                                         ({"rule": "within", "within_mev": 5}, {"rule": "lowest", "within_mev": 5.0}),
                                         ({"rule": "all"}, {"rule": "all"})])
def test_what_continues_when_the_choice_is_built(nio, monkeypatch, asked, want):
    from mace.magnetic import workflow as mag_wf
    monkeypatch.setattr(mag_wf, "choice_available", lambda: True)
    step = {"answers": ANSWERS, **({"magnetic_choice": asked} if asked else {})}
    spec = _spec(nio, {"SP_1": step})
    files = spec["inputs"].pop("files")
    assert [os.path.basename(f) for f in files] == ["NiO.cif"]
    assert spec == {"version": 2, "label": "NiO-orderings", "inputs": {"type": "cif", "magnetic": RULE},
                    "sequence": SEQ, "steps": {"SP_1": {"magnetic_choice": want}}}, spec


def test_one_ordering_for_each_structure_has_no_choice(nio):
    spec = _spec(nio, {"SP_1": {"answers": {"magnetic.order": "ferromagnetic"}}})
    assert spec["inputs"]["magnetic"] == {"order": "ferromagnetic"} and "steps" not in spec, spec


def test_not_set_is_the_plain_spec(nio):
    spec = _spec(nio, {"SP_1": {"answers": {}}})
    spec["inputs"]["files"] = [os.path.basename(f) for f in spec["inputs"]["files"]]
    assert spec == {"version": 1, "inputs": {"type": "cif", "files": ["NiO.cif"]}, "label": "NiO-orderings",
                    "sequence": SEQ}, spec


# ---------------------------------------------------------------- the routes
@pytest.fixture(scope="module")
def srv(tmp_path_factory, nio):
    s = SU.Served(tmp_path_factory.mktemp("magj_wfsrv"), MACE_SITE_CONFIG="none")
    (s.root / "wf").mkdir()
    shutil.copyfile(nio / "NiO.cif", s.root / "wf" / "NiO.cif")
    yield s
    s.stop()


def _task(srv, route, body, timeout=1200):
    return srv.task_result(srv.req(f"api/{route}", {**body, "wait": 60}), timeout=timeout)


def _draft(steps, sequence=SEQ):
    return {"inputs": {"type": "cif", "files": ["wf/NiO.cif"]}, "label": "NiO-orderings", "template": None,
            "sequence": list(sequence), "steps": steps, "execution": {}}


def test_the_first_steps_form_has_the_rows_after_spin_polarized(srv):
    st, r = _task(srv, "workflow/step-form", {"draft": _draft({"SP_1": {"answers": ANSWERS}}), "step": "SP_1",
                                              "answers": ANSWERS, "patches": {}})
    assert st == 200, r
    keys = [f["key"] for f in r["optionform"]["fields"]]
    at = keys.index("spin") + 1
    assert keys[at:at + len(ROWS)] == ROWS, keys
    assert not any(str(k).startswith("magnetic") for k in r["overrides"]), r["overrides"]
    assert r["magnetic"]["rule"] == RULE and r["magnetic"]["choice_available"] is True
    assert {f["id"] for f in r["form"]} >= set(ROWS) and set(ROWS) <= set(r["editable"])


def test_templates_say_why_a_tau_step_is_grayed(srv):
    from mace.magnetic import workflow as mag_wf
    st, _, r = srv.req("api/workflow/templates")
    assert st == 200 and r["magnetic"]["tau_refused"] == mag_wf.TAU_REFUSED, r.get("magnetic")
    assert r["magnetic"]["every"] == mag_wf.EVERY_ORDERING and r["magnetic"]["choice_available"] is True


def test_the_review_says_the_job_count(srv):
    gen = srv.req("api/info")[2]["root_gen"]
    st, p = _task(srv, "workflow/preview", {"root_gen": gen, "draft": _draft({"SP_1": {"answers": ANSWERS}})})
    assert st == 200 and not p.get("code"), p
    assert p["magnetic_jobs"] == "Jobs: 7 if one ordering continues, at most 15 (1 structure: 3 first-step runs, then 4 steps for each ordering that continues; not counting resubmitted jobs)", p
    plain = _task(srv, "workflow/preview", {"root_gen": gen, "draft": _draft({})})[1]
    assert "magnetic_jobs" not in plain, plain.get("magnetic_jobs")
