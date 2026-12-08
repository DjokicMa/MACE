"""FIX-P456m: the commands and sentences of the docs are what the code does.

- R456-E-1: ``mace examples path`` prints only the suite folder on stdout, so ``$(mace examples path)`` in
  ``examples/workflows/README.md`` and ``docs/cli.md`` is a folder (the banner went to stdout before).
- R456-E-6, R456-B-11's docs half: the routes of ``### mace next`` list ``next.OPT2D12_KINDS`` and
  ``next.OPT2D3_KINDS`` (SPOLBP included) and name SPOLBP's ``--reference``.
- F456-151: ``--cif-dir`` reads ``*.cif`` and ``*.mcif`` (``mace.codes.cli.convert_folder``): its help and
  ``docs/cli.md`` say so.
- F456-155: ``docs/citations.md`` holds every reference ``docs/QE.md`` and ``docs/LAMMPS.md`` cite.
- R456-F-9: the GUI serving the example suite lists every output of its cells (``api/files``; the listing
  stops at ``MAX_DEPTH`` folders, 1.1.6's 4).
- R456-E-8 (question 23, answer b): a QE cell below MACE's default method says so and why, in its
  manifest's ``below_default`` and in the suite README (the NiO SP stays at PBE).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request

import pytest

from conftest import REPO_ROOT
from mace import examples_suite as ES

MACE_CLI = REPO_ROOT / "mace_cli"
DOCS = REPO_ROOT / "docs"
TOKEN = "fix-p456m-token-1234"


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_NO_BANNER", "PYTHONPATH")}
    env.update(extra)
    return env


def _section(text, heading):
    """The text of a markdown section, from its heading to the next heading of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    start = text.index(heading + "\n")
    m = re.compile(r"^#{1,%d} " % level, re.M).search(text, start + len(heading) + 1)
    return text[start:m.start() if m else len(text)]


def _flat(text):
    return re.sub(r"\s+", " ", text)


# --- R456-E-1 ------------------------------------------------------------------------------------------------

def test_examples_path_prints_only_the_folder(tmp_path):
    """The command is for ``$(…)``: one line, the folder (the 13-line banner came first at the base). ``path``
    unpacks the install's own suite, so it runs in a copy of the install (mace_cli, mace/ without the RCSR nets,
    the suite unpacked by nothing yet): the checkout's suite stays packed for the golden items that read it."""
    inst = tmp_path / "inst"
    inst.mkdir()
    shutil.copy2(MACE_CLI, inst / "mace_cli")
    shutil.copytree(REPO_ROOT / "mace", inst / "mace", ignore=shutil.ignore_patterns("RCSR", "__pycache__"))
    ES.copy_suite(inst / "examples" / "suite", hydrated=False)
    r = subprocess.run([sys.executable, str(inst / "mace_cli"), "examples", "path"], capture_output=True, text=True,
                       cwd=str(tmp_path), stdin=subprocess.DEVNULL, timeout=300, env=_env())
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 1, r.stdout[:600]
    assert os.path.realpath(lines[0]) == os.path.realpath(inst / "examples" / "suite")


# --- R456-E-6, R456-B-11 (docs) ------------------------------------------------------------------------------

def _next_section():
    return _flat(_section((DOCS / "cli.md").read_text(encoding="utf-8"), "### mace next"))


def _route_list(flat, command):
    m = re.search(re.escape(command) + r" RUN` \(([^)]*)\)", flat)
    assert m, f"no route list after `{command} RUN` in docs/cli.md's mace next"
    return tuple(x.strip() for x in m.group(1).split(","))


def test_next_routes_list_the_kinds_of_next_py():
    from mace.codes import next as nx
    flat = _next_section()
    assert _route_list(flat, "mace opt2d12 --out-file") == nx.OPT2D12_KINDS
    assert _route_list(flat, "mace opt2d3 --input") == nx.OPT2D3_KINDS


def test_next_names_spolbps_reference():
    """opt2d3 asks SPOLBP's reference SCF (``--reference``, CRY-PROP-b); the route passes it on. The section names
    only ``mace next --help``'s flags (test_cli_reference_docs), so it links opt2d3's section for the flag."""
    assert re.search(r"SPOLBP's reference SCF[^.]*\]\(#mace-opt2d3\)", _next_section())


# --- F456-151 ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_cif_dir_help_names_magnetic_cifs(code):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", "--code", code, "--help"],
                       capture_output=True, text=True, cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, timeout=120,
                       env=_env(COLUMNS="200"))
    assert r.returncode == 0, r.stderr
    line = next(ln for ln in r.stdout.splitlines() if ln.strip().startswith("--cif-dir"))
    assert "every .cif and .mcif file of DIR" in line, line


def test_cif_dir_docs_name_magnetic_cifs():
    flat = _flat((DOCS / "cli.md").read_text(encoding="utf-8"))
    m = re.search(r"\*\*A folder of CIFs, and a preview\.\*\* (.*?) of DIR \(not its subfolders", flat)
    assert m and "`.mcif`" in m.group(1), m and m.group(1)


# --- F456-155 ------------------------------------------------------------------------------------------------

_REF = re.compile(r"doi:\S+?(?=[,;.)]?(?:\s|$))|\b\d+, \d{3,6} \(\d{4}\)")


@pytest.mark.parametrize("page", ["QE.md", "LAMMPS.md"])
def test_citations_hold_the_code_pages_references(page):
    cited = _flat(_section((DOCS / page).read_text(encoding="utf-8"), "## Licenses and citations"))
    refs = _REF.findall(cited)
    assert len(refs) >= 3, refs
    whole = _flat((DOCS / "citations.md").read_text(encoding="utf-8"))
    assert [r for r in refs if r not in whole] == []


# --- R456-F-9 ------------------------------------------------------------------------------------------------

def _get(base, path):
    req = urllib.request.Request(base + path, headers={"X-Mace-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def test_the_gui_lists_every_output_of_the_suite(tmp_path):
    root = ES.copy_suite(tmp_path / "suite")
    man = ES.view(ES.load_manifest(root))
    outputs = []
    for code in [man["code"]] + [n for n, s in man["sections"].items()
                                 if isinstance(s, dict) and s.get("kind") == ES.CODE_SECTION]:
        # each run's output (a CRYSTAL .out; a .pwo, a LAMMPS log): the property .DAT files the listing classifies
        # by name are not all listed kinds
        suffixes = (".out",) if code == man["code"] else tuple(man["sections"][code]["outputs"])
        for row in ES.code_cells(man, code):
            cell = row["cell"]
            if isinstance(cell, dict) and cell.get("status") in (ES.REAL, ES.FAILED):
                outputs += [f for f in cell.get("files", []) if f.endswith(suffixes)]
    assert any(f.endswith(".pwo") and "/OPT" in f for f in outputs)
    env = _env(MACE_GUI_PRINT_TOKEN="1", PYTHONDONTWRITEBYTECODE="1")
    for k in ("MACE_GUI_TOKEN", "MACE_GUI_PORT", "MACE_GUI_TEST_HOOKS", "COLORTERM", "TERM", "NO_COLOR"):
        env.pop(k, None)
    proc = subprocess.Popen([sys.executable, str(MACE_CLI), "--no-banner", "gui", "--dir", str(root),
                             "--port", "0", "--token", TOKEN], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
    try:
        base, seen = None, []
        for _ in range(40):
            line = proc.stdout.readline()
            if not line:
                break
            seen.append(line)
            m = re.search(r"(http://127\.0\.0\.1:\d+/s/[A-Za-z0-9_-]+/)\?login=", line)
            if m:
                base = m.group(1)
                break
        assert base, "".join(seen)
        listing = _get(base, "api/files")
        assert not listing.get("truncated")
        listed = {f["path"] for f in listing["files"]}
        assert sorted(f for f in outputs if f not in listed) == []
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()


# --- R456-E-8 --------------------------------------------------------------------------------------------------

def _norm(word):
    return re.sub(r"[^a-z0-9]", "", str(word).lower())


def test_a_qe_cell_below_the_default_method_says_why():
    """A QE cell whose input was written with another functional or dispersion than MACE's default
    (``mace.codes.qe.schema.FUNCTIONAL_DEFAULT``, ``DISPERSION_DEFAULT``; the cell's own ``input.args``) names the
    default and its reason in ``below_default``, and the suite README carries that sentence. NiO's SP is one
    (PBE, no dispersion; the manifest's earlier reason, "an AFM test of the moments rather than of the hybrid
    default", is gone)."""
    from mace.codes.qe import schema
    suite = REPO_ROOT / "examples" / "suite"
    man = ES.view(json.loads((suite / "MANIFEST.json").read_text(encoding="utf-8")))
    readme = _flat((suite / "README.md").read_text(encoding="utf-8"))
    below = {}
    for row in ES.code_cells(man, "qe"):
        args = (row["cell"].get("input") or {}).get("args") or []
        if not args:
            continue
        opt = dict(zip(args[::2], args[1::2]))
        if (_norm(opt.get("--method-functional", schema.FUNCTIONAL_DEFAULT)) != _norm(schema.FUNCTIONAL_DEFAULT)
                or _norm(opt.get("--method-dispersion", schema.DISPERSION_DEFAULT)) != _norm(schema.DISPERSION_DEFAULT)):
            label = row["kind"] if row["variant"] is None else f"{row['kind']} ({row['variant']})"
            below[(row["entry"], label)] = row["cell"].get("below_default", "")
    assert ("NiO", "SP") in below
    for (entry, kind), said in below.items():
        assert "below MACE's default QE method (HSE06-D3(BJ))" in said, (entry, kind)
        assert f"- {entry} {kind}: {_flat(said)}" in readme, (entry, kind)
    nio = below[("NiO", "SP")]
    for fact in ("189 k-points", "29 bands", "two spins", "12×12×12 exact-exchange mesh",
                 "did not finish in 25 minutes on 16 processes", "1.2.0 full release"):
        assert fact in nio
    entry = next(e for a in man["archetypes"] for e in a["entries"] if e["id"] == "NiO")
    assert "hybrid default" not in entry["notes"]
