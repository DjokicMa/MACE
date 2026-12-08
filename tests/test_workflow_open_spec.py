"""Open Workflow Spec… (round 99 item 7 "7 b", round 100 "q7 b", Marcus Djokic, 2026-11-14: "(b) Add 'Open Workflow
Spec…' to the GUI's workflow builder in 1.1.7"): the builder opens the file `mace workflow --spec` runs.

11. Each spec of a set (a version 1 template on a CIF folder with a description and execution.walltime; a sequence
    with a settings file on an SCF step and on a BAND step; a first-step CIF-conversion override; a later step with
    settings beyond the functional; a version 2 mixed-code spec with code, options and an edge answer;
    examples/workflows/*.json when they exist) opens, and its draft written back by spec_files with no edit is the
    spec itself (json.dumps(sort_keys=True, indent=2)); a Clone of a workflow launched from the same spec gives the
    same draft (one conversion); `mace workflow --spec` writes the same plan from the original and from the
    rewritten spec (ids, times and paths aside).
12. A spec the CLI refuses is refused with the CLI's reason word for word (the spec's path aside); a structure outside
    the served folder is refused with the route's own text.
13. A spec with a refused edge opens, and the draft's check (workflow/defaults) gives the CLI's refusal; one the edge
    check refuses after loading (an unanswered MD supercell question) likewise.
14. The route reads nothing outside the served folder: a spec naming ../outside.json (or an absolute path) as a
    settings file, or a structure outside, is refused with the route's text and that file is never opened.

Every expected text is read at test time (V2): the CLI's from `mace workflow --spec` itself, the route's from
mace.gui.workflow_actions."""
import builtins
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.gui import workflow_actions as wa
from mace.gui import workflow_build as wb

MACE_CLI = REPO_ROOT / "mace_cli"
MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
SI = REPO_ROOT / "examples" / "gui" / "structures" / "Si.cif"


def _ase():
    pytest.importorskip("ase", reason="mace workflow --spec converts the CIFs with ASE (NewCifToD12)")


def _env(tmp):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MACE_SITE_CONFIG="none", HOME=str(tmp / "home"), XDG_CONFIG_HOME=str(tmp / "xdg"),
               XDG_CACHE_HOME=str(tmp / "cache"))
    return env


def _cli(cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd), env=_env(cwd.parent),
                          capture_output=True, text=True, timeout=900)


def _canon(spec):
    return json.dumps({k: v for k, v in spec.items() if k not in ("_source", "_flag_notes")}, sort_keys=True, indent=2)


def _project(tmp):
    root = tmp / "root"
    d = root / "proj"
    d.mkdir(parents=True)
    shutil.copyfile(MGO, d / "MgO.cif")
    shutil.copyfile(SI, d / "Si.cif")
    return root, d


# the band settings file: opt2d3's own envelope for BAND (names its run, as validate_spec asks)
BAND = {"calculation_type": "BAND"}
SP_FILE = {"calculation_type": "SP"}


def specs():
    """{name: (spec, {settings file: content})}: one case per field the draft carries back."""
    v2 = {"version": 2, "label": "mixed", "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
          "steps": {"SP_2": {"code": "qe", "options": {"method.dispersion": "D3BJ"},
                             "handoff": {"dispersion_drop": "drop"}}}}
    out = {
        "template_folder": ({"version": 1, "label": "byfolder", "description": "two structures, by their folder",
                             "inputs": {"type": "cif", "directory": "."}, "template": "opt_sp",
                             "execution": {"walltime": "2:00:00", "max_jobs": 5}}, {}),
        "settings_files": ({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]},
                            "sequence": ["OPT", "SP", "BAND"],
                            "steps": {"SP_2": {"settings_file": "sp_settings.json"},
                                      "BAND_3": {"settings_file": "band_settings.json", "resources": {"ntasks": 4}}}},
                           {"sp_settings.json": SP_FILE, "band_settings.json": BAND}),
        "first_step_override": ({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
                                 "steps": {"OPT_1": {"overrides": {"dft_functional": "PBE0"}}}}, {}),
        "later_settings": ({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
                            "steps": {"SP_2": {"overrides": {"method_modifications": {"new_functional": "PBE0"},
                                                             "tolerance_modifications": {"custom_tolerances": {"TOLDEE": 8}}},
                                               "note": "tighter SCF"}}}, {}),
        "method_only": ({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
                         "steps": {"SP_2": {"overrides": {"method_modifications": {"new_functional": "PBE0",
                                                                                   "use_dispersion": True}}}}}, {}),
        "version2": (v2, {}),
    }
    for f in sorted((REPO_ROOT / "examples" / "workflows").glob("*.json")):
        out[f"example_{f.stem}"] = (json.loads(f.read_text()), "example")
    return out


def _write(d, name, spec, files):
    if files == "example":
        return None
    for n, content in files.items():
        (d / n).write_text(json.dumps(content) + "\n")
    p = d / f"{name}.json"
    p.write_text(json.dumps(spec, indent=2) + "\n")
    return p


def _inputs(root, r):
    files = [root / t for t in r["targets"]]
    return wb.Inputs(r["kind"], files[0].parent, files, [f.stem for f in files])


# ---------------------------------------------------------------- 11
@pytest.mark.parametrize("name", list(specs()))
def test_an_opened_spec_is_written_back_as_it_was(tmp_path, name):
    spec, files = specs()[name]
    root, d = _project(tmp_path)
    if files == "example":
        pytest.skip("the example specs are checked where their structures are (QL-EX)")
    path = _write(d, name, spec, files)
    r = wa.open_spec(root, path.resolve())
    assert r["available"] is True, r
    assert r["source"] == "file" and r["file"] == f"proj/{name}.json" and not r["notes"], r
    assert r["draft"]["label"] == (spec.get("label") or "")
    out = wb.spec_files(_inputs(root, r), r["draft"], d)
    assert _canon(json.loads(out["spec.json"])) == _canon(spec)
    for n, content in files.items():
        assert json.loads(out[n]) == content, n


PLAN_VOLATILE = [(re.compile(r"\d{8}_\d{6}_[0-9a-f]{4}"), "WID"), (re.compile(r"\d{8}_\d{6}"), "TIME"),
                 (re.compile(r"\d{4}-\d{2}-\d{2}[T ][0-9:.]+"), "TIME")]


def _plan(folder, spec_name):
    p = _cli(folder, "workflow", "--spec", spec_name, "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    doc = json.loads(p.stdout[p.stdout.index("{"):])
    text = Path(doc["plan_file"]).read_text().replace(str(folder.resolve()), "<F>")
    for rx, sub in PLAN_VOLATILE:
        text = rx.sub(sub, text)
    plan = json.loads(text)
    for k in ("spec", "created", "created_at", "plan_file"):
        plan.pop(k, None)
    return plan, doc["workflow_id"]


@pytest.mark.parametrize("name", ["settings_files", "later_settings", "first_step_override", "version2"])
def test_the_rewritten_spec_writes_the_same_plan_and_clone_gives_the_same_draft(tmp_path, name):
    _ase()
    spec, files = specs()[name]
    plans, drafts = [], []
    for side in ("orig", "back"):
        root, d = _project(tmp_path / side)
        path = _write(d, name, spec, files)
        r = wa.open_spec(root, path.resolve())
        drafts.append(r["draft"])
        if side == "back":
            out = wb.spec_files(_inputs(root, r), r["draft"], d)
            for n, text in out.items():
                (d / ("back.json" if n == "spec.json" else n)).write_text(text)
            path = d / "back.json"
        plan, wid = _plan(d, path.name)
        plans.append(plan)
        if side == "orig":
            # a Clone of the workflow launched from this spec: the same draft but its "-copy" label
            c = wa.clone(root, d, wid, wa.wf_status.load_plan(d, wid))
            assert c["available"] and c["source"] == "spec", c
            mine = {k: v for k, v in r["draft"].items() if k not in ("label", "template")}
            theirs = {k: v for k, v in c["draft"].items() if k not in ("label", "template")}
            assert theirs == mine, (theirs, mine)
            assert c["draft"]["label"] == wa._copy_label(spec.get("label")) and not c["notes"]
    assert plans[0] == plans[1]


def test_a_clone_keeps_execution_walltime_where_the_spec_put_it(tmp_path):
    """CRT-R100 B3: execution.walltime stays the workflow's one time limit (it was copied into each step)."""
    spec = {"version": 1, "inputs": {"type": "cif", "files": ["A.cif"]}, "sequence": ["OPT", "SP"],
            "execution": {"walltime": "3:00:00"}, "description": "x"}
    draft, notes = wa._draft_of_spec(tmp_path, spec, ["OPT", "SP"], tmp_path, "wf", "lab")
    assert draft["execution"] == {"walltime": "3:00:00"} and draft["steps"] == {} and draft["description"] == "x"
    assert draft["label"] == "lab-copy" and not notes


# ---------------------------------------------------------------- 12
BAD = {
    "not_json": "{not json",
    "unknown_type": {"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "WIBBLE"]},
    "missing_structure": {"version": 1, "inputs": {"type": "cif", "files": ["Gone.cif"]}, "sequence": ["OPT"]},
    "unknown_code": {"version": 2, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
                     "steps": {"SP_2": {"code": "nocode"}}},
    "unknown_answer": {"version": 2, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "SP"],
                       "steps": {"SP_2": {"code": "qe", "handoff": {"dispersion_drop": "maybe"}}}},
}


def _no_path(text, path, root):
    """``text`` with the spec's path in any of its forms (absolute, inside the served folder, its name) and the
    served folder's own path as <P>: the longest form first."""
    forms = {str(path.resolve()), str(path), path.resolve().relative_to(root.resolve()).as_posix(), path.name}
    for p in sorted(forms, key=len, reverse=True):
        text = text.replace(p, "<P>")
    for p in (f"{root.resolve()}/", f"{root}/", str(path.resolve().parent) + "/"):
        text = text.replace(p, "")
    return text


@pytest.mark.parametrize("name", list(BAD))
def test_a_spec_the_cli_refuses_is_refused_with_its_reason(tmp_path, name):
    root, d = _project(tmp_path)
    path = d / f"{name}.json"
    path.write_text(BAD[name] if isinstance(BAD[name], str) else json.dumps(BAD[name]))
    r = wa.open_spec(root, path.resolve())
    p = _cli(d, "workflow", "--spec", path.name)
    assert p.returncode == 2, p.stdout + p.stderr
    cli = p.stderr.strip().splitlines()[-1]
    assert cli.startswith("Error: ")
    assert r == {"available": False, "reason": r["reason"]}
    assert _no_path(r["reason"], path, root.resolve()) == _no_path(cli[len("Error: "):], path, root.resolve())


def test_a_structure_outside_the_folder_is_the_routes_own_refusal(tmp_path):
    root, d = _project(tmp_path)
    shutil.copyfile(MGO, tmp_path / "Far.cif")
    path = d / "far.json"
    path.write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "files": ["../../Far.cif"]}, "sequence": ["OPT"]}))
    r = wa.open_spec(root, path.resolve())
    assert r == {"available": False, "reason": wa.OUTSIDE_INPUTS.format(names="../../Far.cif")}
    assert _cli(d, "workflow", "--spec", path.name).returncode == 0       # the CLI has no served folder


# ---------------------------------------------------------------- 13
def test_a_spec_with_a_refused_edge_opens_and_its_check_gives_the_clis_refusal(tmp_path):
    _ase()
    root, d = _project(tmp_path)
    cases = {"band": {"version": 2, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "BAND"],
                      "steps": {"OPT_1": {"code": "qe"}}},
             "md": {"version": 2, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["MD", "SP"],
                    "steps": {"MD_1": {"code": "lammps"}, "SP_2": {"code": "qe"}}}}
    for name, spec in cases.items():
        path = d / f"{name}.json"
        path.write_text(json.dumps(spec))
        r = wa.open_spec(root, path.resolve())
        assert r["available"] is True, r
        p = _cli(d, "workflow", "--spec", path.name, "--json")
        assert p.returncode == 2, p.stdout + p.stderr
        want = json.loads(p.stdout[p.stdout.index("{"):])["error"]
        draft = {**r["draft"], "inputs": {"type": r["kind"], "files": r["targets"]}}
        res = wb.check_spec(root, _inputs(root, r), draft, tmp_path / f"w_{name}")
        assert res["ok"] is False and res["error"] == want, (res.get("error"), want)


# ---------------------------------------------------------------- 14
def test_a_spec_naming_a_file_outside_is_refused_before_it_is_read(tmp_path, monkeypatch):
    root, d = _project(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(BAND))
    opened = []
    real = builtins.open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real(file, *a, **k)
    real_read = Path.read_text

    def spy_read(self, *a, **k):
        opened.append(str(self))
        return real_read(self, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(Path, "read_text", spy_read)
    for name, sf in (("rel", "../../outside.json"), ("abs", str(outside))):
        path = d / f"{name}.json"
        path.write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "BAND"],
                                    "steps": {"BAND_2": {"settings_file": sf}}}))
        r = wa.open_spec(root, path.resolve())
        assert r == {"available": False, "reason": wa.OUTSIDE_FILE.format(name=sf)}
    os.symlink(outside, d / "link.json")
    path = d / "linked.json"
    path.write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "files": ["MgO.cif"]}, "sequence": ["OPT", "BAND"],
                                "steps": {"BAND_2": {"settings_file": "link.json"}}}))
    assert wa.open_spec(root, path.resolve()) == {"available": False, "reason": wa.OUTSIDE_FILE.format(name="link.json")}
    assert not [f for f in opened if Path(f).name == "outside.json" or f.endswith("link.json")], opened
