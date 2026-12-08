"""UXR2-CF2 row 1 (round 229 item 9; C3-904, C3-907): ``GET setup/code/features``, the route of the Code row's
"What This Build Runs…" popover. It answers the document ``mace codes CODE --json`` prints (the rows of
``versions.feature_rows``: group, feature, status, note) for the installed build, plus the code's name as the Code menu
shows it and the line ``mace codes CODE`` prints under its versions. With ``path`` a finished run's document is read
under that run's banner version, as Setup's version note beside the row is. An unknown code is refused with
``mace codes``' words. Expected values come from ``mace_cli codes`` in a subprocess with the server's own site file,
read at test time. No browser."""
import json
import re
import shutil
import subprocess
import sys
import urllib.parse

import pytest

import guiharness as H
import p4util as U

pytestmark = pytest.mark.gui

REPO = H.REPO_ROOT
QE_RUN = REPO / "tests" / "data" / "qe" / "F01_banner_72"      # "Program PWSCF v.7.2 starts" (a finished run)
STATIC = REPO / "mace" / "gui" / "static"


def _site(d, pinned):
    d.mkdir(parents=True, exist_ok=True)
    (d / "site.toml").write_text("", encoding="utf-8")
    (d / "site_detected.json").write_text(json.dumps({"schema": "mace.site_detected/1", "codes": {}, "pinned": pinned}),
                                          encoding="utf-8")
    return d / "site.toml"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cf2_api")
    root = H.examples_copy(tmp)
    shutil.copytree(QE_RUN, root / "qe72")
    site = _site(tmp / "site", {"crystal": "17 v1.0.2"})
    extra = dict(MACE_SITE_CONFIG=str(site), MACE_VERSION_PROBE="0", MACE_MODULES_NO_PROFILE="1")
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", **extra)
    try:
        yield base, tmp, extra
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _cli(tmp, extra, *argv):
    """``mace_cli codes ...`` with the server's environment: (status, stdout, stderr)."""
    env = H.env(tmp / "xdg-cli", **extra)
    p = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "codes", *argv], cwd=str(tmp), env=env,
                       capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout, p.stderr


def _get(base, code, path=None):
    q = {"code": code, **({"path": path} if path else {})}
    return U.req(base, "api/setup/code/features?" + urllib.parse.urlencode(q))


@pytest.mark.parametrize("code", ["crystal", "qe", "lammps"])
def test_the_answer_is_mace_codes_json(served, code):
    base, tmp, extra = served
    rc, out, err = _cli(tmp, extra, code, "--json")
    assert rc == 0, err
    want = json.loads(out)
    st, _, got = _get(base, code)
    assert st == 200, got
    assert {k: v for k, v in got.items() if k not in ("label", "note")} == want
    assert got["rows"] and [r["group"] for r in got["rows"]] == sorted(
        (r["group"] for r in got["rows"]), key=("Calculation types", "Methods", "Keywords").index)
    from mace import codes
    assert got["label"] == codes.entry(code).display_name


def test_the_note_is_the_line_mace_codes_prints(served):
    """No version known (Quantum ESPRESSO here): the reference version's line; a pinned version that is not the
    reference (CRYSTAL 17 here): no line, and the version check's statuses."""
    base, tmp, extra = served
    rc, text, _ = _cli(tmp, extra, "qe")
    st, _, got = _get(base, "qe")
    assert st == 200 and got["installed"] is None and got["note"]
    assert "  " + got["note"] in text.splitlines()
    st, _, got = _get(base, "crystal")
    assert st == 200 and got["installed"] == "17 v1.0.2" and got["note"] == ""
    assert sum(r["status"] == "needs CRYSTAL 23" for r in got["rows"]) == 19


def test_a_finished_run_is_read_under_its_banner_version(served, tmp_path):
    """The run's output names Quantum ESPRESSO 7.2: its document's popover holds the rows ``mace codes qe --json``
    prints when 7.2 is the installed version, not the reference's."""
    base, tmp, extra = served
    st, _, got = _get(base, "qe", "qe72/F01_banner_72.pwo")
    assert st == 200, got
    assert got["installed"] == "7.2"
    rc, out, err = _cli(tmp_path, {**extra, "MACE_SITE_CONFIG": str(_site(tmp_path / "site", {"qe": "7.2"}))},
                        "qe", "--json")
    assert rc == 0, err
    assert got["rows"] == json.loads(out)["rows"]
    st, _, plain = _get(base, "qe")
    assert {r["status"] for r in plain["rows"]} == {"validated"} != {r["status"] for r in got["rows"]}
    # a CIF is no run: the installed build's rows
    st, _, cif = _get(base, "qe", "structures/MgO.cif")
    assert st == 200 and cif == plain


def test_an_unknown_code_is_refused_with_mace_codes_words(served):
    base, tmp, extra = served
    rc, out, err = _cli(tmp, extra, "qee")
    assert rc == 2 and out == ""
    st, _, got = _get(base, "qee")
    assert st == 400 and "mace codes: " + got["error"] + "\n" == err, (got, err)
    assert got["error"] == "unknown code 'qee'. Nearest: qe."


def test_no_color_literal_in_the_lines_this_row_added():
    """Common section 5: the popover's rules and script use the theme's tokens only (the form of
    ``test_bld_screen_e2e.py::test_no_sleep_and_no_color_literal``), read from the marked block to the end of each file."""
    for rel, mark in (("js/setup/code_switch.js", "What This Build Runs… (round 229 item 9)"),
                      ("css/setup.css", "the Code row's \"What this build runs…\" (round 229 item 9")):
        text = (STATIC / rel).read_text(encoding="utf-8")
        assert mark in text, rel
        block = text[text.index(mark):]
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\(", block), rel
