"""UXR2-SF3c row 6 (round 225 item 3, the GUI half; C3-744): GUI Setup's CRYSTAL follow-up of a Quantum ESPRESSO or
LAMMPS run shows CRYSTAL's full form and writes the deck ``mace next --code crystal`` writes with the same answers.

``setup/next/form`` with ``full`` answers the form of the questions ``mace next <run> --code crystal`` asks without
``--batch`` (NX), made by the single Setup's own tables: every row it shows has the key, label, choices and default
source of the single Setup's row for that question on the CIF the deck is written from (``<job>.handoff/<job>.cif``),
but where the hand-off carries the value ("· from the parent"); the rows ``mace next`` does not ask are not drawn. A
Functional changed to PBE0 writes the deck the CLI writes when the same answers are typed into it; with nothing changed
the deck is ``mace next --batch``'s, byte for byte. Runs: the suite's Quantum ESPRESSO SP and LAMMPS SP of diamond.
Expected decks: ``mace_cli next`` on a copy of the same folder, read at test time (never retyped). No browser."""
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H

pytestmark = pytest.mark.gui
pytest.importorskip("ase", reason="the parent run's structure is read with ASE")
pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")

REPO = H.REPO_ROOT
SUITE = REPO / "examples" / "suite"
RUNS = {"qe": ("qe/2-dense-3d/diamond/SP", "diamond_dft_qe_sp_HSE06-D3_pdnc04.pwo"),
        "lammps": ("lammps/2-dense-3d/diamond/SP", "diamond_ff_lmp_sp_UFF4MOF.log")}
DECK = "diamond_sp.d12"
HANDOFF_CIF = "diamond_sp.handoff/diamond_sp.cif"
# the rows of the single Setup that mace next does not ask (NX design points 1-2): the hand-off settles the structure's
# dimensionality, the calculation type and the symmetry; the charged-system switches and the spin-orbit keys are no
# question of the flow
NOT_ASKED_SECTIONS = ("structure", "calculation", "charged", "soc")
FROM_PARENT = " · from the parent"


def _copy(dst, code):
    dst.mkdir(parents=True)
    for f in (SUITE / RUNS[code][0]).iterdir():
        shutil.copyfile(f, dst / f.name)
    return dst


def _cli(cwd, *argv, stdin=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_NO_BANNER="1", MACE_SITE_CONFIG="none")
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "next", *argv], cwd=str(cwd), env=env,
                       capture_output=True, text=True, timeout=300, input=stdin)
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def _cli_deck(tmp_path, code, *extra, stdin=None):
    """The files ``mace next <run> --code crystal --calc-type SP <extra>`` writes in a copy of the run's folder."""
    work = _copy(tmp_path / ("cli-" + code), code)
    _cli(work, RUNS[code][1], "--code", "crystal", "--calc-type", "SP", *extra, stdin=stdin)
    return work


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    import submit_util as SU
    s = SU.Served(tmp_path_factory.mktemp("sf3c_next"), MACE_SITE_CONFIG="none")
    try:
        yield s
    finally:
        s.stop()


@pytest.fixture
def run(served, request):
    """(the run's path from the served root, its folder) for the parametrized code, in a folder of its own."""
    code = request.node.callspec.params["code"]
    name = f"{code}_{request.node.originalname[5:40]}"
    return f"{name}/{RUNS[code][1]}", _copy(served.root / name, code)


def _form(served, path, answers=None):
    st, res = served.task_result(served.req("api/setup/next/form", {"path": path, "calc_type": "SP", "values": {},
                                                                     "full": True, "answers": answers or {},
                                                                     "wait": 300}), timeout=400)
    assert st == 200, res
    assert not res.get("problems") or all(p["severity"] != "error" for p in res["problems"]), res["problems"]
    return res


def _write(served, path, answers=None):
    st, res = served.task_result(served.req("api/setup/next/write", {"path": path, "calc_type": "SP", "values": {},
                                                                      "answers": answers or {}, "wait": 300}),
                                 timeout=400)
    assert st == 200 and res["code"] == 0, res
    return res


def _source(line):
    return line.rsplit(" · ", 1)[-1] if " · " in line else line


@pytest.mark.parametrize("code", sorted(RUNS))
def test_the_form_is_the_single_setup_s_rows_that_mace_next_asks(served, run, code, tmp_path):
    path, folder = run
    f = _form(served, path)
    doc = f["optionform"]
    secs = [s["id"] for s in doc["sections"]]
    method = [x["key"] for x in doc["fields"] if x["section"] == "method"]
    assert "method" in secs and {"functional", "dispersion", "basis_set"} <= set(method), (secs, method)
    assert not {"dimensionality", "calc_type"} & {x["key"] for x in doc["fields"]}
    # the single Setup of the CIF the deck is written from (the hand-off's own CIF, as mace next --batch keeps it)
    cif = _cli_deck(tmp_path, code, "--batch") / HANDOFF_CIF
    (folder.parent / ("cif_" + code)).mkdir()
    shutil.copyfile(cif, folder.parent / ("cif_" + code) / "diamond_sp.cif")
    st, one = served.task_result(served.req("api/setup/run", {
        "source": {"path": f"cif_{code}/diamond_sp.cif"}, "calc_type": "SP", "answers": {}, "patches": {},
        "preview": False, "host": "setup", "wait": 300}), timeout=400)
    assert st == 200, one
    single = {x["key"]: x for x in one["optionform"]["fields"]}
    from mace.gui.setup import CUSTOM_BASIS     # your own basis folder: picked in the single Setup's folder picker only
    mine = [x for x in doc["fields"] if x["section"] != "handoff"]
    # every row it shows is the single Setup's row for that question: key, label, choices, where the default comes from
    for x in mine:
        assert x["key"] in single, (x["key"], sorted(single))
        s = single[x["key"]]
        assert (x["label"], x["section"]) == (s["label"], s["section"]), (x, s)
        assert [(c["value"], c["label"]) for c in x.get("choices") or []] == \
            [(c["value"], c["label"]) for c in s.get("choices") or [] if c["value"] != CUSTOM_BASIS], x["key"]
        line = x["default"]["line"]
        if line.endswith(FROM_PARENT):           # a value the hand-off carries
            assert code == "qe" and x["default"]["value"] == s["default"]["value"], (x, s)
        else:
            assert _source(line) == _source(s["default"]["line"]), (x["key"], line, s["default"]["line"])
    # the single Setup's rows it leaves out are the questions mace next does not ask (no placeholder drawn)
    # (Magnetic order is a new deck's: a follow-up keeps its parent's spins, so mace next asks none of its rows)
    left = {k for k, s in single.items() if s["section"] not in NOT_ASKED_SECTIONS and not k.startswith("q:")
            and not k.startswith("magnetic.")}
    assert left == {x["key"] for x in mine}, (sorted(left - {x["key"] for x in mine}),
                                             sorted({x["key"] for x in mine} - left))
    if code == "qe":                             # QE's HSE06-D3 is carried: the method's rows say so
        fn = next(x for x in mine if x["key"] == "functional")
        assert fn["default"]["line"].endswith(FROM_PARENT), fn["default"]
    else:                                        # a force field's method is not carried: CRYSTAL's own default
        assert not [x["key"] for x in mine if x["default"]["line"].endswith(FROM_PARENT)]


@pytest.mark.parametrize("code", sorted(RUNS))
def test_pbe0_writes_the_deck_mace_next_writes_with_the_same_answers_typed(served, run, code, tmp_path):
    path, folder = run
    f = _form(served, path, {"functional": "PBE0"})
    fn = next(x for x in f["optionform"]["fields"] if x["key"] == "functional")
    assert fn["default"]["line"].endswith(" · yours"), fn["default"]
    assert f["command"] == f"mace next --code crystal --calc-type SP {path}", f["command"]
    res = _write(served, path, {"functional": "PBE0"})
    assert res["input"] == path.rsplit("/", 1)[0] + "/" + DECK, res
    mine = (folder / DECK).read_text()
    # the CLI with the same answers typed, one per question as it asks them (no answer driver)
    want = (_cli_deck(tmp_path, code, stdin="\n".join(f["piped"]) + "\n") / DECK).read_text()
    lines = want.splitlines()
    at = lines.index("DFT")
    assert "PBE0-D3" in lines[at + 1:at + 4], lines[at:at + 4]
    assert mine == want and f["preview"] == want
    base = (_cli_deck(tmp_path / "b", code, "--batch") / DECK).read_text()
    assert mine != base


@pytest.mark.parametrize("code", sorted(RUNS))
def test_with_nothing_changed_the_deck_is_mace_next_batch_s(served, run, code, tmp_path):
    path, folder = run
    want = _cli_deck(tmp_path, code, "--batch")
    f = _form(served, path)
    assert f["command"] == f"mace next --code crystal --calc-type SP --batch {path}", f["command"]
    assert f["preview"] == (want / DECK).read_text()           # the form's defaults run writes the same deck
    res = _write(served, path)
    assert (folder / DECK).read_bytes() == (want / DECK).read_bytes()
    assert (folder / "diamond_sp.handoff" / "cif2d12_options.json").read_bytes() == \
        (want / "diamond_sp.handoff" / "cif2d12_options.json").read_bytes()
    assert res["written"]
