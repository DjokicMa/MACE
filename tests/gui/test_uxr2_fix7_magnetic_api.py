"""Calculation Setup on a structure ``mace convert`` asks Magnetic order about (NiO), without a browser.

Setup runs ``mace convert`` with its answers piped in (answer_driver). The Magnetic order question is answered with
its own default, Not set, the one ``--batch`` takes, so the deck and the settings file are the bytes the same
answers write at the command line; Starting spins (``--atomspin``) still write the antiferromagnetic deck. A
question Setup does not know (here the same question worded anew in the CLI) stops the run at once, and the error
names the question first, in the Setup result and in the Tasks row.
"""
import json
import re
import shutil
import time

import pytest

import guiharness as H
import p4util as U
import setup_routes as R

pytest.importorskip("numpy")
pytest.importorskip("ase")

from mace.gui import setup as S  # noqa: E402

NIO = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm.cif"
ASKED = "Select Magnetic order (1-6) [1]:"
REWORDED = "Select the magnetic order, worded anew (1-6) [1]: "
# loaded by the CLI child only (MACE_GUI_TEST_CLI_PYTHONPATH): CRYSTAL's Magnetic order prompt worded anew, a
# question no Setup pattern names
SITECUSTOMIZE = '''import importlib.abc, importlib.util, sys


class _Reword(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "mace.codes.crystal.backend":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            module.MAGNETIC_TEXTS["PROMPTS"]["order"] = %r

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Reword())
''' % REWORDED


def _run(work, flags=None, answers=None):
    store = {}
    req = S.Request({"answers": answers or {}, "patches": {}, "flags": flags or {}, "preview": True})
    return S.run_setup(req, "cif2d12", "OPT", work, NIO, NIO.name, S.source_key("cif2d12", NIO),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


def _manual(tmp, extra=()):
    """The command line: mace convert with Enter at every question (the Magnetic order question among them)."""
    d = tmp / "manual"
    (d / "cif").mkdir(parents=True)
    shutil.copyfile(NIO, d / "cif" / NIO.name)
    r = R.run_cli_manual(["convert", "--cif_dir", "cif", "--output_dir", "out", "--save_options", "--options_file",
                          "m.json", *extra], R.ENTER, d)
    assert ASKED in r.stdout, r.stdout[-3000:]
    return d


def _reworded(tmp):
    hook = tmp / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(SITECUSTOMIZE)
    return hook


def test_setup_answers_the_question_with_its_default_and_writes_the_command_lines_deck(tmp_path):
    r = _run(tmp_path / "w")
    d = _manual(tmp_path)
    m = next((d / "out").glob("*.d12"))
    assert (r["deck_name"], r["deck"]) == (m.name, m.read_text())
    assert r["json_text"] == (d / "m.json").read_text() and "magnetic" not in r["json_text"]
    lines = r["deck"].splitlines()
    assert "SPIN" in lines and "ATOMSPIN" not in lines


def test_the_starting_spins_write_the_afm_deck_the_command_line_writes(tmp_path):
    r = _run(tmp_path / "w", flags={"atomspin": {"Ni1": 1, "Ni2": -1}})
    assert "--atomspin Ni1=1 --atomspin Ni2=-1" in r["command"], r["command"]
    d = _manual(tmp_path, ("--atomspin", "Ni1=1", "--atomspin", "Ni2=-1"))
    m = next((d / "out").glob("*.d12"))
    assert r["deck"] == m.read_text()
    lines = r["deck"].splitlines()
    assert lines[3] == "166" and lines[lines.index("ATOMSPIN") + 1:lines.index("ATOMSPIN") + 3] == ["2", "1 1 2 -1"]


def test_the_pattern_is_the_questions_own_and_never_an_other_questions_row(tmp_path):
    from mace.magnetic import texts
    own = texts.for_code("crystal")["PROMPTS"]["order"].strip()
    assert S.magnetic_order_question("cif2d12") == re.escape(own)
    assert S.magnetic_order_question("cif2d12") in S.known_questions("cif2d12")
    assert S.magnetic_order_question("opt2d12") is None and S.magnetic_order_question("opt2d3") is None
    # an answered run lists the questions no field names as "Other questions": Magnetic order is not one of them
    r = _run(tmp_path / "w", answers={"fmixing": "40"})
    assert not [f for f in r["form"] if "agnetic order" in str(f.get("question", "")) + str(f.get("label", ""))]


def test_a_question_setup_does_not_know_stops_at_once_and_names_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MACE_GUI_TEST_HOOKS", "1")
    monkeypatch.setenv("MACE_GUI_TEST_CLI_PYTHONPATH", str(_reworded(tmp_path)))
    t0 = time.monotonic()
    with pytest.raises(S.SetupError) as exc:
        _run(tmp_path / "w")
    assert time.monotonic() - t0 < 60
    text = str(exc.value)
    assert text.startswith("mace convert did not ask what Setup expected: a question Setup does not know "
                           "(not answered): " + repr(REWORDED.strip())), text
    assert len(text.split(REWORDED.strip())[0]) < 160      # the Setup line shows the first 160 characters


def test_the_tasks_row_names_the_question(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    shutil.copyfile(NIO, root / NIO.name)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1",
                                   MACE_GUI_TEST_CLI_PYTHONPATH=str(_reworded(tmp_path)))
    try:
        t0 = time.monotonic()
        st, _, r = U.post(base, "api/setup/run", {"source": {"path": NIO.name}, "calc_type": "OPT", "preview": True,
                                                  "wait": 120}, timeout=200)
        assert time.monotonic() - t0 < 60
        assert st == 500 and repr(REWORDED.strip()) in r["error"], r
        st, _, tasks = U.req(base, "api/tasks")
        row = next(t for t in tasks["tasks"] if t["id"] == r["task"]["id"])
        assert row["state"] == "failed" and repr(REWORDED.strip()) in row["error"], row
    finally:
        proc.terminate()
        proc.wait(timeout=15)
