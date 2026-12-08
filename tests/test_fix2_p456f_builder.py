"""FIX2-P456f, through ``mace_cli`` (subprocess, no PYTHONPATH):

- RF456-R3-1: ``mace build save``'s edit rule where this machine does not rebuild a tolerance kind's record bit for
  bit (F456-198: another OpenBLAS kernel family; a record whose fingerprint the rebuild does not give stands for that
  machine here). The rebuild is compared with the file by the kind's replay class, so "within_tolerance" tells only
  that the file is within the kind's tolerance of the rebuild. The rule (the fix round.s decision D4): unedited
  only within ``record.EXACT_TOL``; between it and the kind's tolerance the record is unchecked, and the save says
  that the record could be checked only to the kind's tolerance. R3's probe (``rev-fix-p456/r3/probe_bld.py``):
  ``molecule.from_smiles CCO``, one atom moved 0.05 A by hand.
- F2-3DNA-UNREAD (Marcus, round 209 item 9, option 1: "3DNA with an unreadable version is academic-only: opt-in,
  dated, results tagged, as v2.4.8 (13a)"; the fix round.s decision m9): a 3DNA whose version line is not a readable
  v2.4.9 or later (no ``$X3DNA``, a version file that cannot be read, a line that names no version, v2.4.8) takes
  the ``3dna-nc`` row: refused until ``mace build setup 3dna-nc --accept-academic-license``, then tagged with the
  dated acknowledgment; v2.4.10 runs untagged as before. A machine without ``fiber`` is the missing program.
- F456-216 D8: a stored kind's job candidate (``enumerate.sqs``) is unedited when its file is the job index's
  (the index line's sha256, ``stored_artifact``), edited when an atom moved.
- F456-216 D7 (option (a), the fix round.s decision D3): job.json holds what rerunning the recipe writes again;
  the clock, the probe's seconds and the folder's path hash are job.run.json's (the toluene-groups recipe's job).
- F2-SURF-FLOAT: the surface interface's match list is the cell's own (never one kept for a cell that differs in its
  last bits), so the CLI and MCP give the same structure.

Sources (V2): the refusal texts from ``mace.builder.cli`` (EDITED, UNCHECKED, SAVE_HINT, TOL_ONLY) and
``mace.builder.licenses`` (NEEDS_ACK_UNREAD, ACK_HOW, the rows); the kind's tolerance from the registry
(``replay_tol``); the verdicts from ``mace build rebuild`` on the same file; the moved atom by hand (0.05 A, half of
``molecule.from_smiles``'s 0.1 A and 5e4 times ``record.EXACT_TOL``); 3DNA's version lines as
``tests/test_fix_p456e_3dna.py`` gives them (the two tags' ``config/version`` and the forum page); ``fiber`` is that
file's stub.
"""
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

FIBER_PDB = REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"
KIND_3DNA = "bio.nucleic_3dna"
TITLE_3DNA = "DNA or RNA helix (3DNA fiber)"
NC_TAG = "(non-commercial)"


def _env(tmp, path=None, **extra):
    tmp = Path(tmp)
    env = mace_env(tmp / "env", MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"),
                   XDG_DATA_HOME=str(tmp / "xdgd"))
    env.pop("PYTHONPATH", None)
    env.pop("X3DNA", None)
    if path is not None:
        env["PATH"] = path
    env.update(extra)
    return env


def _mace(cwd, *args, env=None):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(cwd),
                          env=env or _env(cwd), text=True, capture_output=True, timeout=900, stdin=subprocess.DEVNULL)


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    assert "Traceback" not in r.stderr, r.stderr[-2000:]
    return r


def _wrote(r):
    """The file ``mace build run`` wrote (its 'Wrote <file> (...' line)."""
    return next(x for x in r.stdout.splitlines() if x.startswith("Wrote ")).split()[1]


def _saved(r):
    return any(x.startswith("Saved ") for x in r.stdout.splitlines())


def _not_reproduced(sidecar: Path) -> None:
    """The record as another machine sees it: a fingerprint the rebuild here does not give (e3's form)."""
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    pairs = data["record"]["provenance"]
    assert any(k == "fingerprint" for k, _ in pairs)
    data["record"]["provenance"] = [[k, "0" * 64 if k == "fingerprint" else v] for k, v in pairs]
    sidecar.write_text(json.dumps(data), encoding="utf-8")


def _move_first_atom(path: Path, by: float) -> None:
    from ase.io import read, write
    atoms = read(str(path))
    atoms.positions[0, 0] += by
    write(str(path), atoms, format="cif" if path.suffix == ".cif" else "extxyz")


# --------------------------------------------------------------- RF456-R3-1: an edit below the kind's tolerance

def _ethanol(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("ase")
    r = _ok(_mace(tmp_path, "build", "run", "molecule.from_smiles", "--smiles-text", "CCO", "--seed", "1",
                  "--no-input"))
    f = tmp_path / _wrote(r)
    return f, f.with_name(f.stem + ".build.json")


def _tolerance(kind_id):
    from mace.builder import default_registry
    return default_registry().get(kind_id).replay_tol


def test_an_edit_below_the_tolerance_is_unchecked_where_the_record_is_not_rebuilt_bit_for_bit(tmp_path):
    from mace.builder import cli
    f, side = _ethanol(tmp_path)
    tol = _tolerance("molecule.from_smiles")
    assert 0.05 < tol
    _not_reproduced(side)
    _move_first_atom(f, 0.05)
    r = _mace(tmp_path, "build", "rebuild", f.name)
    assert r.returncode == 0 and r.stdout.startswith("Rebuild: within_tolerance"), (r.stdout, r.stderr)
    r = _mace(tmp_path, "build", "save", f.name, "--db", "m.db")
    assert r.returncode == 2 and not _saved(r), (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
    want = cli.UNCHECKED.format(why=cli.TOL_ONLY.format(tol=tol), hint=cli.SAVE_HINT)
    assert want in r.stderr, r.stderr[-2000:]


def test_an_edit_below_the_tolerance_is_edited_where_the_record_is_rebuilt(tmp_path):
    """Guard (green before the fix): on the recording machine the same edit is edited (EXACT_TOL)."""
    from mace.builder import cli
    f, _ = _ethanol(tmp_path)
    _move_first_atom(f, 0.05)
    r = _mace(tmp_path, "build", "save", f.name, "--db", "m.db")
    assert r.returncode == 2 and cli.EDITED in r.stderr, (r.returncode, r.stderr[-1500:])


def test_an_unedited_file_still_saves_where_the_record_is_not_rebuilt_bit_for_bit(tmp_path):
    """Guard (green before the fix, F456-198): the written file differs from the rebuild by the file's own rounding
    only (below EXACT_TOL), so it is unedited."""
    f, side = _ethanol(tmp_path)
    _not_reproduced(side)
    r = _ok(_mace(tmp_path, "build", "save", f.name, "--db", "m.db"))
    assert _saved(r), r.stdout


# --------------------------------------------------------------- F2-3DNA-UNREAD: 3DNA's version decides its row

#: config/version's first line (test_fix_p456e_3dna.VERSION_LINES' form); None: no $X3DNA; "unreadable": a version
#: file that cannot be read; "3DNA": a line that names no version
VERSION_LINES = {
    "unset": None,
    "unreadable": "3DNA v2.4.10-2026nov01, created and maintained by the 3DNA authors",
    "no-version": "3DNA, created and maintained by the 3DNA authors",
    "v2.4.8": "3DNA v2.4.8-2023nov10, created and maintained by the 3DNA authors",
    "v2.4.10": "3DNA v2.4.10-2026nov01, created and maintained by the 3DNA authors",
}
#: what the record's component version says (record.component_version: "unknown" without a readable line)
RECORDED = {"unset": "unknown", "unreadable": "unknown", "no-version": "3DNA", "v2.4.8": "3DNA v2.4.8-2023nov10",
            "v2.4.10": "3DNA v2.4.10-2026nov01"}


def _fiber(folder):
    """A stand-in ``fiber`` on PATH that writes the recorded PDB to its last argument (test_fix_p456e_3dna's)."""
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "fiber"
    f.write_text(f'#!/bin/sh\nfor a in "$@"; do last="$a"; done\ncp "{FIBER_PDB}" "$last"\n')
    f.chmod(0o755)
    return folder


def _path(*folders):
    return os.pathsep.join([str(f) for f in folders] + [os.path.dirname(sys.executable), "/usr/bin", "/bin"])


def _x3dna(root, case):
    """``$X3DNA`` for a case: its config/version as the case says (None for "unset")."""
    line = VERSION_LINES[case]
    if line is None:
        return None
    (root / "config").mkdir(parents=True, exist_ok=True)
    version = root / "config" / "version"
    version.write_text(line + "\n")
    if case == "unreadable":
        version.chmod(0)
        if os.access(version, os.R_OK):              # a reader that ignores the mode: a folder cannot be read either
            version.chmod(0o644)
            version.unlink()
            version.mkdir()
    return root


def _env3dna(tmp, case):
    x = _x3dna(tmp / "x3dna", case)
    return _env(tmp, path=_path(_fiber(tmp / "bin")), **({"X3DNA": str(x)} if x is not None else {}))


def _entry(tmp, env):
    r = _ok(_mace(tmp, "build", "list", "--all", "--json", env=env))
    return {k["id"]: k for k in json.loads(r.stdout)["kinds"]}[KIND_3DNA]


def _reason(case):
    from mace.builder import licenses
    from mace.core.refusal import NEEDS_ACK
    how = licenses.ACK_HOW.format(tool="3dna-nc")
    if case == "v2.4.8":
        return NEEDS_ACK.format(what=TITLE_3DNA, how=how)
    return licenses.NEEDS_ACK_UNREAD.format(what=TITLE_3DNA, how=how)


def _run(tmp, env, out="helix.extxyz"):
    return _mace(tmp, "build", "run", KIND_3DNA, "--fiber-sequence", "ACGT", "--no-input", "--out", out, env=env)


@pytest.mark.parametrize("case", ["unset", "unreadable", "no-version", "v2.4.8"])
def test_a_3dna_that_is_not_a_readable_v249_or_later_is_academic_only(tmp_path, case):
    pytest.importorskip("ase", reason="the CLI writes the built helix with ase")
    env = _env3dna(tmp_path, case)
    entry = _entry(tmp_path, env)
    assert entry["available"] is False, entry
    assert [(r["reason"], r["value"], r["category"], r["fix"]) for r in entry["refusals"]] == [
        (_reason(case), "3dna-nc", "license", "acknowledge")]
    assert entry["license"]["verdict"] == "opt-in" and entry["license"]["tag"] == NC_TAG
    r = _run(tmp_path, env)
    assert r.returncode == 2 and _reason(case) in r.stderr, (r.returncode, r.stderr[-2000:])
    assert not (tmp_path / "helix.extxyz").exists()
    _ok(_mace(tmp_path, "build", "setup", "3dna-nc", "--accept-academic-license", "--yes", env=env))
    assert _entry(tmp_path, env)["available"] is True
    _ok(_run(tmp_path, env))
    from mace.builder import record
    rec = record.read_sidecar(tmp_path / "helix.build.json")
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    assert rec.recipe_dict()["components"]["3dna"] == RECORDED[case]
    assert ("license_tag", NC_TAG) in rec.provenance
    assert ("acknowledged", f"3dna-nc {today}") in rec.provenance


def test_v2410_runs_untagged(tmp_path):
    """Guard (green before the fix): a readable v2.4.9 or later is the BSD-3-Clause row, as before."""
    pytest.importorskip("ase", reason="the CLI writes the built helix with ase")
    env = _env3dna(tmp_path, "v2.4.10")
    entry = _entry(tmp_path, env)
    assert entry["available"] is True and entry["license"]["verdict"] == "default", entry["refusals"]
    _ok(_run(tmp_path, env))
    from mace.builder import record
    rec = record.read_sidecar(tmp_path / "helix.build.json")
    assert rec.recipe_dict()["components"]["3dna"] == RECORDED["v2.4.10"]
    assert not [p for p in rec.provenance if p[0] in ("license_tag", "acknowledged")]


def test_the_unread_refusal_says_why_and_both_ways_out():
    """The sentence names the unread version, the acknowledgment and the BSD-3-Clause release (the probe's hint)."""
    from mace.builder import deps, licenses
    text = licenses.NEEDS_ACK_UNREAD.format(what=TITLE_3DNA, how=licenses.ACK_HOW.format(tool="3dna-nc"))
    assert "could not be read" in text and "$X3DNA/config/version" in text
    assert licenses.ACK_HOW.format(tool="3dna-nc") in text
    assert deps.COMPONENTS["3dna"].hint in text                     # "install 3DNA v2.4.9 or later, BSD-3-Clause, ..."


def test_without_fiber_the_kind_needs_the_program_not_an_acknowledgment(tmp_path):
    """No ``fiber`` on PATH and no ``$X3DNA``: nothing is installed, so the one refusal is the missing program."""
    from mace.builder import deps
    bare = tmp_path / "bare"
    bare.mkdir()
    env = _env(tmp_path, path=_path(bare))
    entry = _entry(tmp_path, env)
    assert [(r["value"], r["category"]) for r in entry["refusals"]] == [("3dna", "build")], entry["refusals"]
    assert entry["license"]["verdict"] == "default"
    want = deps.MISSING_PROGRAM.format(kind=TITLE_3DNA, program="fiber", hint=deps.COMPONENTS["3dna"].hint)
    assert entry["refusals"][0]["reason"] == want


# ------------------------------------------------------------------- RF456-R3-N1: the acknowledgment names the tool

def test_the_acknowledgment_names_3dna_v248_not_its_row_id(tmp_path, monkeypatch):
    """The GUI's route (what its dialog shows, title and first sentence) names the tool as the CLI's setup does; the
    row id stays the component's (the record's)."""
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path / "cfg"))
    from mace.builder import licenses
    from mace.gui import builder_routes
    lic = builder_routes._license("3dna-nc")
    assert lic["component"] == "3dna-nc" and lic["label"] == "3DNA v2.4.8"
    assert lic["text"].startswith("3DNA v2.4.8 is for ACADEMIC"), lic["text"]
    assert "3dna-nc" not in lic["text"]
    assert builder_routes._license("materials-project-nc")["label"] == "materials-project-nc"   # no name: the id
    assert licenses.COMPONENTS["3dna-nc"].label == "3DNA v2.4.8"


# --------------------------------------------------------------- F456-216 D8: a stored kind's job candidate

def _sqs_candidate(tmp_path):
    for m in ("ase", "spglib", "icet"):
        pytest.importorskip(m)
    _ok(_mace(tmp_path, "build", "run", "crystal.build", "--crystal-group", "225", "--crystal-a", "3.61",
              "--crystal-sites", "Cu 0 0 0", "--no-input"))
    _ok(_mace(tmp_path, "build", "run", "enumerate.sqs", "--input", "Cu4_build.cif", "--sqs-composition",
              "Cu=0.5, Au=0.5", "--sqs-supercell", "2 0 0 0 2 0 0 0 2", "--jobs-max-candidates", "1", "--seed", "1",
              "--out", "sqs", "--no-input"))
    (cand,) = sorted((tmp_path / "sqs" / "candidates").iterdir())
    from mace.builder import default_registry
    assert default_registry().get("enumerate.sqs").replay == "stored"
    return cand


def test_a_stored_kinds_candidate_saves_as_unedited(tmp_path):
    cand = _sqs_candidate(tmp_path)
    r = _mace(tmp_path, "build", "save", str(cand.relative_to(tmp_path)), "--db", "m.db")
    assert r.returncode == 0 and _saved(r), (r.returncode, r.stdout[-1500:], r.stderr[-1500:])


def test_a_stored_kinds_candidate_with_a_moved_atom_is_edited(tmp_path):
    from mace.builder import cli
    cand = _sqs_candidate(tmp_path)
    _move_first_atom(cand, 0.01)
    r = _mace(tmp_path, "build", "save", str(cand.relative_to(tmp_path)), "--db", "m.db")
    assert r.returncode == 2 and cli.EDITED in r.stderr, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])


# --------------------------------------------------------------- F456-216 D7: job.json holds what reproduces

def _toluene_job(tmp_path, out):
    """The toluene-groups recipe's job step (examples/suite/MANIFEST.json's commands) into ``out``."""
    if not (tmp_path / "C7H8.extxyz").exists():
        _ok(_mace(tmp_path, "build", "run", "molecule.from_smiles", "--smiles-text", "Cc1ccccc1", "--seed", "1",
                  "--no-input"))
    _ok(_mace(tmp_path, "build", "run", "enumerate.groups", "--input", "C7H8.extxyz", "--groups-sites",
              "8,9,10,11,12,13,14,15", "--groups-set", "F", "--groups-max-per-cell", "1", "--jobs-max-candidates", "8",
              "--seed", "1", "--out", out, "--no-input"))
    return tmp_path / out


def test_the_same_recipe_writes_the_same_job_json_in_any_folder(tmp_path):
    """Option (a) of D7 (the fix round.s decision D3): two runs of one recipe into two folders write job.json byte
    for byte; the clock, the probe's seconds and the folder's path hash are job.run.json's; ``mace build jobs``
    still lists them; each candidate's record names the job by job.json's id."""
    pytest.importorskip("rdkit")
    pytest.importorskip("ase")
    from mace.builder import jobs
    a, b = _toluene_job(tmp_path, "ga"), _toluene_job(tmp_path, "gb")
    assert (a / "job.json").read_bytes() == (b / "job.json").read_bytes()
    job = json.loads((a / "job.json").read_text(encoding="utf-8"))
    assert not {"started_utc", "finished_utc", "folder"} & set(job) and "seconds" not in job["estimate"]
    for folder in (a, b):
        run = json.loads((folder / jobs.RUN_FILE).read_text(encoding="utf-8"))
        assert run["started_utc"] and run["finished_utc"] and isinstance(run["seconds"], float)
        assert run["folder"] == jobs.job_id(folder)
        listed = json.loads(_ok(_mace(tmp_path, "build", "jobs", folder.name)).stdout)["job"]
        assert (listed["started_utc"], listed["finished_utc"], listed["folder"]) == (
            run["started_utc"], run["finished_utc"], run["folder"])
        assert listed["estimate"]["seconds"] == run["seconds"]
        cand = sorted((folder / "candidates").iterdir())[0]
        shown = dict(map(tuple, json.loads(_ok(_mace(tmp_path, "build", "show", str(cand.relative_to(tmp_path)),
                                                     "--json")).stdout)))
        assert any(v == job["id"] for v in shown.values()), shown


# --------------------------------------------------------------- F2-SURF-FLOAT: the interface's match list

def test_a_match_list_is_never_reused_for_a_cell_that_differs_in_its_last_bits(tmp_path):
    """The cause of F2-SURF-FLOAT's CLI/MCP difference: ``surfaces._matches`` kept its lists by the two cells rounded
    to 10 decimals, so in one process a graphene cell read from the suite's output (b = -1.2305999999999995) got the
    list made for the SLAB deck's cell (b = -1.2306), which ZSL can start with another, equivalent match (a 1 x 1
    supercell turned by 60 degrees), while a new process (``mace build run``) makes its own. Each cell's list is its
    own: the output's cell after the deck's gives what it gives alone."""
    pytest.importorskip("pymatgen")
    pytest.importorskip("ase")
    import lzma
    from mace.builder import cli, surfaces
    from mace.builder.base import NOCTX
    suite = REPO_ROOT / "examples" / "suite" / "3-slab-2d"

    def output(name):
        f = tmp_path / f"{name}_sp.out"
        f.write_text(lzma.open(suite / name / "SP" / f"{name}_sp.out.xz", "rt").read())
        return cli.read_structure(f)

    def deck(name, numbers_from):
        from mace.core.structure import Structure
        a = float((suite / name / "SP" / f"{name}_sp.d12").read_text().splitlines()[3].split()[0])
        return Structure.from_cell(list(numbers_from.numbers), [list(p) for p in numbers_from.positions],
                                   [[a, 0.0, 0.0], [-a / 2.0, a * 3 ** 0.5 / 2.0, 0.0], None], pbc=(True, True, False))

    out_g, out_b = output("graphene"), output("hBN")
    film = surfaces.layer_of(out_b)
    limits = surfaces._limits(surfaces._values("surface.interface", {"interface.film": {"path": "x"}}))
    tags = lambda ms: [(m.film.tolist(), m.substrate.tolist()) for m in ms[:6]]          # noqa: E731
    surfaces._MATCH_CACHE.clear()
    alone = tags(surfaces._matches(film, surfaces.layer_of(out_g), limits, NOCTX))
    surfaces._MATCH_CACHE.clear()
    surfaces._matches(film, surfaces.layer_of(deck("graphene", out_g)), limits, NOCTX)
    after = tags(surfaces._matches(film, surfaces.layer_of(out_g), limits, NOCTX))
    surfaces._MATCH_CACHE.clear()
    assert after == alone


# --------------------------------------------------------------- F2-MCP-ROOT: builder_rebuild takes the CLI's --root

MGO = REPO_ROOT / "examples" / "suite" / "builder" / "cell" / "mgo-supercell" / "MgO.extxyz"


def _mcp_call(root, tool, args):
    """One in-process MCP call served from ``root`` (test_bld_surfaces._mcp's form: File History's served folder is
    one value per process, cleared for the call and given back)."""
    from mace.gui import history
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    before = history.root()
    history.configure(None)
    try:
        return Dispatcher(ServerConfig(root=root)).call_tool(tool, args)
    finally:
        history.configure(before)


def test_mcp_rebuild_takes_a_root_inside_the_served_folder_as_the_cli_does(tmp_path):
    pytest.importorskip("ase")
    sub = tmp_path / "work"
    sub.mkdir()
    shutil.copyfile(MGO, sub / "MgO.extxyz")
    built = sub / _wrote(_ok(_mace(sub, "build", "run", "cell.supercell", "--input", "MgO.extxyz",
                                   "--supercell-matrix", "2 0 0 0 2 0 0 0 2", "--no-input")))
    target = f"work/{built.name}"
    cli = _mace(tmp_path, "build", "rebuild", target, "--root", "work")
    assert cli.returncode == 0 and cli.stdout.startswith("Rebuild: same"), (cli.stdout, cli.stderr)
    got = _mcp_call(tmp_path, "builder_rebuild", {"target": target, "root": "work"})
    assert not got.get("isError"), got
    res = got["structuredContent"]
    assert res["verdict"] == "same" and res["exit"] == cli.returncode, res
    assert [f"  {n}" for n in res["notes"]] == cli.stdout.splitlines()[1:], (res, cli.stdout)
    outside = _mcp_call(sub, "builder_rebuild", {"target": built.name, "root": str(tmp_path)})
    assert outside.get("isError") and "outside the served folder" in json.dumps(outside), outside


# --------------------------------------------------------------- EFG-6: what Refusal.code holds

def _code_values():
    """Every ``code=`` value the tree passes to ``Refusal(...)`` or to ``dataclasses.replace(<refusal>, ...)``, as
    source text, by file."""
    import ast
    out = {}
    for path in sorted((REPO_ROOT / "mace").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name not in ("Refusal", "replace"):
                continue
            for kw in node.keywords:
                if kw.arg == "code" and (name == "Refusal" or path.name == "frameworks.py"):
                    out.setdefault(path.relative_to(REPO_ROOT).as_posix(), set()).add(ast.unparse(kw.value))
    return out


def test_refusal_code_holds_a_code_name_or_a_builder_table_id():
    """The field's comment names both (the fix round.s decision D5, no behavior change); every constant the tree
    passes is one of them: a code's name, or an id of the framework kinds' tables (``frameworks._CODES``, and
    "overlap", the overlap check's refusal they skip)."""
    import inspect
    from mace.builder import frameworks
    from mace.core import refusal
    line = next(x for x in inspect.getsource(refusal.Refusal).splitlines() if x.strip().startswith("code:"))
    assert "Builder table" in line and "the code" in line, line
    builder_ids = set(frameworks._CODES) | {"overlap"}
    codes = {"crystal", "qe", "lammps"}
    values = _code_values()
    constants = {v for vs in values.values() for v in vs if v.startswith(("'", '"'))}
    assert {ast_text.strip("'\"") for ast_text in constants} <= codes | builder_ids, (constants, values)
    assert values["mace/builder/frameworks.py"] == {"rid", "'overlap'"}, values["mace/builder/frameworks.py"]
    assert frameworks.SKIPPED_CODES <= builder_ids


# --------------------------------------------------------------- F456-131 (4): the kind's sentence for an unknown value

def test_trim_names_an_unknown_residue_in_its_own_words(tmp_path):
    """``mace build run bio.trim --trim-residue A:XXX:99`` on 1P9I: R-bio-4 ("Residue {group} is not in this
    structure", ``bio.R_BIO_4``), not the schema's list of every residue."""
    pytest.importorskip("ase")
    from mace.builder import bio
    shutil.copyfile(REPO_ROOT / "tests" / "data" / "builder_bio" / "1P9I.pdb", tmp_path / "1P9I.pdb")
    r = _mace(tmp_path, "build", "run", "bio.trim", "--input", "1P9I.pdb", "--trim-residue", "A:XXX:99", "--out",
              "o.extxyz", "--no-input")
    assert r.returncode == 2, (r.returncode, r.stderr[-1500:])
    assert bio.R_BIO_4.format(group="A:XXX:99") in r.stderr and "must be one of" not in r.stderr, r.stderr[-1500:]
    assert not (tmp_path / "o.extxyz").exists()


# --------------------------------------------------------------- F2-MGO-WATER: the water recipe builds water

def _water_recipe(tmp_path):
    """(the recipe "water-on-mgo-001" of examples/gui/build_recipes.py, its last structure read by ase), its steps run
    through ``mace build run`` in ``tmp_path`` from the suite's MgO.extxyz."""
    for m in ("ase", "pymatgen", "rdkit", "spglib"):
        pytest.importorskip(m)
    import importlib.util
    from ase.io import read
    spec = importlib.util.spec_from_file_location("build_recipes", REPO_ROOT / "examples" / "gui" / "build_recipes.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    rec = gen.by_id("water-on-mgo-001")
    shutil.copyfile(REPO_ROOT / "examples" / "suite" / "builder" / "surfaces" / "water-on-mgo-001" / "MgO.extxyz",
                    tmp_path / "MgO.extxyz")
    wrote = []
    for step in rec["steps"]:
        args = [wrote[int(str(a)[1]) - 1] if str(a).startswith("{") else a for a in step]
        wrote.append(_wrote(_ok(_mace(tmp_path, "build", "run", *args, "--no-input"))))
    return rec, read(str(tmp_path / wrote[-1]))


def _water_o_neighbors(atoms):
    """The water's O (the last O) and its slab neighbors, nearest first: [(distance in Å, element)], through the
    periodic cell."""
    symbols = atoms.get_chemical_symbols()
    o = max(i for i, s in enumerate(symbols) if s == "O")
    return sorted((atoms.get_distance(o, i, mic=True), symbols[i]) for i, s in enumerate(symbols)
                  if s in ("Mg", "O") and i != o)


def test_the_water_on_mgo_recipe_puts_the_water_o_above_a_surface_mg(tmp_path):
    """F456-V2F-3: the water's O sits above a surface Mg (the cation it binds to on MgO (001)), at about 2.1-2.2 Å,
    not straight above a surface O (the first ontop site in the site finder's order is an O: the recipe built
    O...O 2.00 Å)."""
    _, final = _water_recipe(tmp_path)
    near = _water_o_neighbors(final)
    assert near[0][1] == "Mg" and 2.1 <= near[0][0] <= 2.2, near[:3]
    assert min(d for d, s in near if s == "O") > 2.8, near[:3]


def test_the_water_on_mgo_recipe_puts_h2o_on_the_slab(tmp_path):
    """The recipe "A water molecule on MgO (001)" (examples/gui/build_recipes.py) through ``mace build run``: its
    adsorbate is H2O. ``surface.adsorbate`` reads "O" without ``--adsorbate-hydrogens`` as one oxygen atom (R456-D-10,
    the kind's help), so the recipe built Mg4O5; with hydrogens added it is water. The O-H distance is the adsorbate
    source's own: ``molecule.from_smiles`` of "O" with the adsorbate's default force field and the recipe's seed."""
    rec, final = _water_recipe(tmp_path)          # skips without ase, pymatgen, rdkit or spglib
    from ase.io import read
    assert final.get_chemical_formula() == "H2Mg4O5", final.get_chemical_formula()
    symbols = final.get_chemical_symbols()
    o = max(i for i, s in enumerate(symbols) if s == "O")
    h = [i for i, s in enumerate(symbols) if s == "H"]
    free = tmp_path / "free"
    free.mkdir()
    seed = rec["steps"][-1][rec["steps"][-1].index("--seed") + 1]
    from mace.builder import default_registry
    reg = default_registry()
    ff = {s.key: s for s in reg.specs(reg.get("surface.adsorbate"))}["adsorbate.forcefield"].default
    _ok(_mace(free, "build", "run", "molecule.from_smiles", "--smiles-text", "O", "--smiles-forcefield", ff,
              "--seed", seed, "--no-input", "--out", "h2o.extxyz"))
    water = read(str(free / "h2o.extxyz"))
    want = sorted(water.get_distance(0, i) for i in (1, 2))
    assert sorted(final.get_distance(o, i) for i in h) == pytest.approx(want, abs=1e-3)
