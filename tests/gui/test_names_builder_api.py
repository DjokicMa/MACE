"""The workflow builder takes files that give one material name (PLAN-NAMES N-41 and section 3.8; S-55, S-70).

1. Two decks of one name and one calculation type (``NiO_PBE.d12``, ``NiO_HSE06.d12``) are both accepted: each
   runs under a name of its own (``NiO-PBE``, ``NiO-HSE06``), the file list says why, and the plan the CLI writes
   holds the two names. 1.1.6 refused them ("These files give the same material name: NiO (rename one)").
2. An OPT deck and an SP deck of one structure are one material: the file list shows the two steps (the OPT deck
   the first step, the SP deck the settings of the SP step) and the plan holds them as ``input_steps``; one job
   is the first step. A pair MACE cannot show to hold one structure is shown with the sentence that names both,
   and the workflow is not started.
3. Two CIFs of one name run under names of their own; a name typed in "Runs as" is written into the workflow file
   as ``{"file", "name"}`` and checked as the CLI checks it.
4. A folder without repeated names: the answer and the workflow file are what they were.

Through a real ``mace gui`` (the builder's routes) and the CLI it runs, with the logging fake SLURM. The decks are
the real CRYSTAL23 diamond OPT deck of tests/data/existing_calcs and that deck as a single point.
"""
import json
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

DATA = H.REPO_ROOT / "tests" / "data" / "existing_calcs"
OPT = (DATA / "fresh_opt.d12").read_text()
STATIC = H.REPO_ROOT / "mace" / "gui" / "static"


def _sp(text=OPT, scale=None):
    """The deck as a single point (its OPTGEOM block taken out), with a functional and a k-point mesh of its own;
    ``scale`` sets another lattice parameter (a structure that is not the OPT deck's)."""
    lines = text.splitlines(keepends=True)
    start, end = lines.index("OPTGEOM\n"), lines.index("ENDOPT\n")
    sp = "".join(lines[:start] + lines[end + 1:])
    sp = sp.replace("B3LYP-D3", "PBE0-D3").replace("SHRINK\n12 24\n", "SHRINK\n8 16\n")
    if scale is not None:
        cell = next(x for x in sp.splitlines() if re.fullmatch(r"\s*\d+\.\d+\s*", x))
        sp = sp.replace(cell, "%.8f" % (float(cell) * scale), 1)
    return sp


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("names_builder"), MACE_SITE_CONFIG="none")
    yield s
    s.stop()


def _gen(srv):
    return srv.req("api/info")[2]["root_gen"]


def _decks(srv, folder, decks):
    d = srv.root / folder
    d.mkdir(parents=True, exist_ok=True)
    for name, text in decks.items():
        (d / name).write_text(text)
    return d


def _inputs(srv, targets, **extra):
    return srv.req("api/workflow/inputs", {"targets": targets, **extra})


def _preview(srv, draft):
    return srv.task_result(srv.req("api/workflow/preview", {"root_gen": _gen(srv), "draft": draft, "wait": 60}),
                           timeout=600)


def _deck_draft(files, sequence=("OPT", "SP")):
    return {"inputs": {"type": "d12", "files": list(files)}, "label": "names", "template": None,
            "sequence": list(sequence), "steps": {}, "execution": {}}


def _plan(prev):
    return json.loads(prev["plan"]["text"])


def _names(r):
    return {x["file"]: (x["runs_as"], x["why"]) for x in r["names"]}


@H.needs_ase
def test_two_decks_of_one_type_run_under_two_names(srv):
    pbe = OPT
    hse = OPT.replace("B3LYP-D3", "HSE06-D3")
    _decks(srv, "two", {"NiO_PBE.d12": pbe, "NiO_HSE06.d12": hse})
    st, _, r = _inputs(srv, ["two"])
    assert st == 200, r
    assert {m["file"]: m["material_id"] for m in r["materials"]} == {"two/NiO_HSE06.d12": "NiO-HSE06",
                                                                     "two/NiO_PBE.d12": "NiO-PBE"}
    why = "2 files are named NiO: each gets the rest of its file name"
    assert _names(r) == {"two/NiO_HSE06.d12": ("NiO-HSE06", why), "two/NiO_PBE.d12": ("NiO-PBE", why)}
    assert "refusal" not in r
    st, prev = _preview(srv, _deck_draft(["two/NiO_HSE06.d12", "two/NiO_PBE.d12"]))
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    plan = _plan(prev)
    assert sorted(plan["input_names"].values()) == ["NiO-HSE06", "NiO-PBE"], plan.get("input_names")
    # each first-step job runs in its material's own folder (step_001_OPT/<run name>/)
    assert sorted(Path(f["deck_rel"]).parent.name for f in prev["first_step"]) == ["NiO-HSE06", "NiO-PBE"]


@H.needs_ase
def test_an_opt_and_an_sp_deck_of_one_structure_are_one_material(srv):
    _decks(srv, "pair", {"NiO_opt.d12": OPT, "NiO_sp.d12": _sp()})
    st, _, r = _inputs(srv, ["pair/NiO_opt.d12", "pair/NiO_sp.d12"])
    assert st == 200, r
    assert [m["material_id"] for m in r["materials"]] == ["NiO", "NiO"]
    assert _names(r) == {
        "pair/NiO_opt.d12": ("NiO", "OPT: the first step"),
        "pair/NiO_sp.d12": ("NiO", "SP: the settings of the SP step; it runs on the optimized structure")}
    assert r["names_line"] == "Inputs: 2 files, 1 material to run."
    assert "refusal" not in r
    st, prev = _preview(srv, _deck_draft(["pair/NiO_opt.d12", "pair/NiO_sp.d12"]))
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    plan = _plan(prev)
    steps = plan["input_steps"]["NiO"]
    assert [Path(steps[k]).name for k in ("OPT", "SP")] == ["NiO_opt.d12", "NiO_sp.d12"], steps
    assert [(Path(f["deck_rel"]).parent.name, f["calc_type"]) for f in prev["first_step"]] == [("NiO", "OPT")]
    assert prev["title"].endswith("for 1 structure"), prev["title"]


@H.needs_ase
def test_a_pair_not_shown_to_hold_one_structure_names_both_and_does_not_start(srv):
    _decks(srv, "other", {"NiO_opt.d12": OPT, "NiO_sp.d12": _sp(scale=1.25)})
    st, _, r = _inputs(srv, ["other"])
    assert st == 200, r
    assert r["refusal"] == ("NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) are two steps of the material NiO, but MACE "
                            "cannot show they hold one structure: neither is started. List one of them (in the "
                            "workflow file, or to mace submit --progress).")
    st, prev = _preview(srv, _deck_draft(["other/NiO_opt.d12", "other/NiO_sp.d12"]))
    assert st == 200 and prev["code"] != 0 and not prev["first_step"]
    assert "cannot show they hold one structure" in (prev.get("refused") or "")


@H.needs_ase
def test_two_cifs_of_one_name_and_a_name_typed_in_runs_as(srv):
    d = srv.root / "cifs"
    d.mkdir()
    shutil.copy2(H.EXAMPLES / "structures" / "NaCl.cif", d / "NiO_PBE.cif")
    shutil.copy2(H.EXAMPLES / "structures" / "LiF.cif", d / "NiO_HSE06.cif")
    st, _, r = _inputs(srv, ["cifs"])
    assert st == 200, r
    assert sorted(m["material_id"] for m in r["materials"]) == ["NiO-HSE06", "NiO-PBE"]
    assert r["names_editable"] is True
    given = [{"file": "cifs/NiO_HSE06.cif", "name": "NiOhse"}, "cifs/NiO_PBE.cif"]
    st, _, r = _inputs(srv, given)
    assert st == 200, r
    assert _names(r)["cifs/NiO_HSE06.cif"] == ("NiOhse", "named by you")
    assert _names(r)["cifs/NiO_PBE.cif"][0] == "NiO"
    st, _, bad = _inputs(srv, [{"file": "cifs/NiO_HSE06.cif", "name": "NiO_opt"}, "cifs/NiO_PBE.cif"])
    assert st == 400 and bad["error"] == 'the name "NiO_opt" would be read as the material "NiO"; choose another'
    draft = {"inputs": {"type": "cif", "files": given}, "label": "names", "template": None,
             "sequence": ["OPT", "SP"], "steps": {}, "execution": {}}
    st, prev = _preview(srv, draft)
    assert st == 200 and prev["code"] == 0, prev.get("cli_log")
    spec = json.loads(prev["spec"]["text"])
    assert {"file": "../../../NiO_HSE06.cif", "name": "NiOhse"} in spec["inputs"]["files"], spec["inputs"]
    assert sorted(Path(f["deck_rel"]).parent.name for f in prev["first_step"]) == ["NiO", "NiOhse"]


def test_a_folder_without_repeated_names_is_unchanged(srv):
    _decks(srv, "plain", {"m0.d12": OPT, "m1.d12": OPT.replace("B3LYP-D3", "PBE0-D3")})
    st, _, r = _inputs(srv, ["plain"])
    assert st == 200, r
    assert r == {"type": "d12", "folder_rel": "plain", "files": ["plain/m0.d12", "plain/m1.d12"],
                 "materials": [{"file": "plain/m0.d12", "material_id": "m0"},
                               {"file": "plain/m1.d12", "material_id": "m1"}],
                 "deck_types": ["OPT"], "refused": {}}


def test_no_color_literal_in_the_builders_file_list():
    """Colors only from css/tokens.css in the files this change touches."""
    for p in ("js/lazy/workflow_dialog.js",):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", (STATIC / p).read_text()), p
