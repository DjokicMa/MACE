"""F456-207 (route parity, round 67): GUI Setup writes the CRYSTAL deck after another code's run as ``mace next --code
crystal`` writes it, byte for byte. ``setup/next/form`` answers the command, the hand-off rows and the options files of
the run's folder; ``setup/next/write`` runs that command as a task (Preview writes nothing). n's decision 7: the step's
settings as one mapping (an options file in mace convert's names) reach the deck: ``dft_functional`` PBE0, the DFT
block's functional keyword (CRYSTAL23 manual p. 135), as ``mace next --options-file`` writes it.

Run: the suite's Quantum ESPRESSO SP of diamond (pw.x, HSE06-D3, examples/suite/qe/2-dense-3d/diamond/SP) with its run
record. Expected files and refusals: ``mace_cli next`` on a copy of the same folder, read at test time (never retyped).
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H

pytest.importorskip("ase", reason="the QE run's structure is read with ASE")

REPO = H.REPO_ROOT
QE_SP = REPO / "examples" / "suite" / "qe" / "2-dense-3d" / "diamond" / "SP"
PWO = "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"
DECK = "diamond_sp.d12"


def _copy(dst):
    dst.mkdir(parents=True)
    for f in QE_SP.iterdir():
        shutil.copyfile(f, dst / f.name)
    return dst


def _cli(cwd, *argv):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none")
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "next", *argv], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=300)


def _cli_files(tmp_path, kind, *extra, setup=None):
    """{path: bytes} of what ``mace next <run> --code crystal --calc-type <kind> --batch <extra>`` writes in a copy of
    the run's folder (``setup(folder)`` first)."""
    work = _copy(tmp_path / "cli")
    if setup is not None:
        setup(work)
    before = {p for p in work.rglob("*")}
    p = _cli(work, PWO, "--code", "crystal", "--calc-type", kind, "--batch", *extra)
    assert p.returncode == 0, p.stdout + p.stderr
    return {p.relative_to(work).as_posix(): p.read_bytes() for p in sorted(work.rglob("*"))
            if p.is_file() and p not in before}


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import submit_util as SU
    tmp = tmp_path_factory.mktemp("next_srv")
    s = SU.Served(tmp, MACE_SITE_CONFIG="none")
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture
def folder(served, request):
    """The run copied into a folder of its own in the served root: (its name from the root, the folder)."""
    name = "qe_" + request.node.name.replace("[", "_").replace("]", "")[:40]
    return name, _copy(served.root / name)


def _form(served, body):
    st, _, res = served.req("api/setup/next/form", body)
    return st, res


def _write(served, body):
    st, res = served.task_result(served.req("api/setup/next/write", {"wait": 120, **body}), timeout=300)
    return st, res


def test_the_form_names_mace_next_s_command_rows_and_refusal(served, folder):
    rel, d = folder
    st, f = _form(served, {"path": f"{rel}/{PWO}", "calc_type": "FREQ", "values": {}})
    assert st == 200, f
    assert f["command"] == f"mace next --code crystal --calc-type FREQ --batch {rel}/{PWO}", f["command"]
    row = next(x for x in f["fields"] if x["key"] == "freq_geometry")
    assert row["default"]["value"] == "reoptimize" and row["cli_flag"] == "--freq-geometry"
    assert [c["value"] for c in row["choices"]] == ["reoptimize", "direct"]
    # FREQ on this geometry reoptimized first: mace next refuses to write it (run from the root, the same path)
    p = _cli(served.root, f"{rel}/{PWO}", "--code", "crystal", "--calc-type", "FREQ", "--batch")
    assert p.returncode == 2, p.stdout + p.stderr
    assert f["refusal"] == p.stderr.strip().splitlines()[-1]
    st, f = _form(served, {"path": f"{rel}/{PWO}", "calc_type": "FREQ", "values": {"freq_geometry": "direct"}})
    assert st == 200 and f["refusal"] is None, f
    assert f["argv"][-3:] == ["--freq-geometry", "direct", f"{rel}/{PWO}"], f["argv"]
    assert "child" not in f, "the child's absolute paths stay in the server"


def test_write_input_is_mace_next_s_deck_byte_for_byte(served, folder, tmp_path):
    rel, d = folder
    want = _cli_files(tmp_path, "SP")
    assert DECK in want and "diamond_sp.handoff/handoff.json" in want, sorted(want)
    st, res = _write(served, {"path": f"{rel}/{PWO}", "calc_type": "SP", "values": {}})
    assert st == 200 and res["code"] == 0, res
    assert res["input"] == f"{rel}/{DECK}"
    assert f"{rel}/{DECK}" in res["written"] and f"{rel}/diamond_sp.handoff/handoff.json" in res["written"]
    assert (d / DECK).read_bytes() == want[DECK]
    for name in ("handoff.json", "cif2d12_options.json", "diamond_sp.cif"):
        key = "diamond_sp.handoff/" + name
        assert (d / key).read_bytes() == want[key], name        # the record names the parent from the deck's folder
    assert not [p for p in d.iterdir() if p.name.startswith(".mace-input-")]


def test_the_freq_direct_answer_is_mace_next_s_flag(served, folder, tmp_path):
    rel, d = folder
    want = _cli_files(tmp_path, "FREQ", "--freq-geometry", "direct")
    st, res = _write(served, {"path": f"{rel}/{PWO}", "calc_type": "FREQ", "values": {"freq_geometry": "direct"}})
    assert st == 200 and res["code"] == 0, res
    assert (d / "diamond_freq.d12").read_bytes() == want["diamond_freq.d12"]


def test_preview_is_the_deck_and_writes_nothing(served, folder, tmp_path):
    rel, d = folder
    want = _cli_files(tmp_path, "SP")
    before = sorted(p.name for p in d.iterdir())
    st, res = _write(served, {"path": f"{rel}/{PWO}", "calc_type": "SP", "values": {}, "preview": True})
    assert st == 200 and res["code"] == 0, res
    assert res["preview_name"] == DECK and res["preview"].encode() == want[DECK]
    assert sorted(p.name for p in d.iterdir()) == before and res["written"] == []


def test_the_options_file_is_the_step_s_settings(served, folder, tmp_path):
    """n's decision 7: the converter options as one mapping (``mace next --options-file``) reach the deck."""
    rel, d = folder
    opts = {"dft_functional": "PBE0"}
    (d / "o.json").write_text(json.dumps(opts))
    want = _cli_files(tmp_path, "SP", "--options-file", "o.json",
                      setup=lambda w: (w / "o.json").write_text(json.dumps(opts)))
    lines = want[DECK].decode().splitlines()
    at = lines.index("DFT")
    assert "PBE0" in lines[at + 1:at + 3], lines[at:at + 4]          # the keyword the file names, not HSE06
    st, f = _form(served, {"path": f"{rel}/{PWO}", "calc_type": "SP", "values": {}})
    assert st == 200 and "o.json" in f["options_files"], f
    assert not [n for n in f["options_files"] if n.endswith(".mace.json")], f["options_files"]
    body = {"path": f"{rel}/{PWO}", "calc_type": "SP", "values": {}, "options_file": "o.json"}
    st, f = _form(served, body)
    assert st == 200 and f["argv"][-3:] == ["--options-file", f"{rel}/o.json", f"{rel}/{PWO}"], f
    st, res = _write(served, body)
    assert st == 200 and res["code"] == 0, res
    assert (d / DECK).read_bytes() == want[DECK]
    st, f = _form(served, {**body, "options_file": "nothere.json"})
    assert st == 400, f


def test_a_kind_mace_next_refuses_and_a_cif_are_refused_with_its_text(served, folder):
    rel, d = folder
    p = _cli(served.root, f"{rel}/{PWO}", "--code", "crystal", "--calc-type", "BAND", "--batch")
    assert p.returncode == 2, p.stdout + p.stderr
    st, f = _form(served, {"path": f"{rel}/{PWO}", "calc_type": "BAND", "values": {}})
    assert st == 400 and f["error"] == p.stderr.strip().splitlines()[-1], f
    st, f = _write(served, {"path": f"{rel}/diamond.cif", "calc_type": "SP", "values": {}})
    assert st == 400 and "is not a finished run of another code" in f["error"], f


def test_an_existing_deck_is_replaced_only_with_overwrite(served, folder):
    rel, d = folder
    body = {"path": f"{rel}/{PWO}", "calc_type": "SP", "values": {}}
    st, res = _write(served, body)
    assert st == 200 and res["code"] == 0, res
    first = (d / DECK).read_bytes()
    st, res = _write(served, body)
    assert st != 200 and "already exists" in json.dumps(res), res
    assert (d / DECK).read_bytes() == first
    st, res = _write(served, {**body, "overwrite": True})
    assert st == 200 and res["code"] == 0 and res["backups"], res
