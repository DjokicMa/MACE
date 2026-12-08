"""Folder batches and ``--preview`` of ``mace convert --code qe|lammps`` (round 70, 2026-11-07: "7a", "add folder
batches for every code in pair P2"; "10a", "…and add ``--preview`` for ``--code`` (QE/LAMMPS)"; "9a", both spellings
of every setup flag).

(1)/(2) ``--cif-dir DIR --output-dir OUT`` writes each CIF of DIR as ``mace convert --code <code> --batch <cif>``
writes it alone; a CIF the code refuses is reported with the reason and skipped. The exit status is CRYSTAL's
``mace convert --cif-dir``'s (``NewCifToD12.main``: 1 only when CIFs were found and nothing was written).
(3) Without ``--batch`` the questions are asked once, for the first CIF, and "use these answers for the other N
files?" once. (4)/(5) ``--preview`` shows the name and the text of each input file and writes nothing. (6) ``mace_cli``'s
``code_input_files`` is ``mace.codes.inputs.code_input_files`` (one rule). (6b) One CIF without ``--cif-dir`` still
writes in the current folder; ``--output-dir`` names another. (10) Batch Setup's scan never takes a Builder screen's
row (code "mlip") for a child of a run. (11) The Settings method (``MACE_SETUP_QE_FUNCTIONAL``,
``MACE_SETUP_LAMMPS_FORCE_FIELD``, the folder file's keys) writes every file of a folder as it writes one CIF. Batch
Setup's own cases are ``tests/gui/test_batch_codes_e2e.py``.

The run names are the ones ``mace convert --code <code> --batch <cif>`` wrote for the suite's CIFs before this change
(the folder ``examples/suite``: diamond_opt.cif, hBN.cif, EC_opt.cif). Every case runs ``mace_cli`` as a subprocess
with ``cwd=`` set, an isolated home and site file, and the test's pseudopotential root (``tests/conftest.py``)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env

CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
SUITE = REPO_ROOT / "examples" / "suite"
CIFS = {"diamond_opt.cif": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
        "hBN.cif": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
        "EC_opt.cif": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}
#: the names ``mace convert --code <code> --batch <cif>`` wrote at the base for these CIFs (one CIF per run)
QE_SP = {"diamond_opt.cif": "diamond_dft_qe_sp_HSE06-D3_pdnc04", "hBN.cif": "hBN_dft_qe_sp_HSE06-D3_pdnc04"}
LMP_OPT = {"diamond_opt.cif": "diamond_ff_lmp_opt_UFF4MOF", "hBN.cif": "hBN_ff_lmp_opt_UFF4MOF",
           "EC_opt.cif": "EC_ff_lmp_opt_UFF4MOF"}
OWN_VARS = ("MACE_FOLDER_SETTINGS", "MACE_SETUP_QE_FUNCTIONAL", "MACE_SETUP_LAMMPS_FORCE_FIELD",
            "MACE_SETUP_FUNCTIONAL", "MACE_SETUP_BASIS_SET", "MACE_DEV_FAKE_CODES", "PYTHONPATH")
TIMEOUT = 300


def _ase():
    return pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _env(tmp):
    env = mace_env(tmp, USER="tester")
    for var in OWN_VARS:
        env.pop(var, None)
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    return env


def _mace(env, *args, cwd, stdin=""):
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *[str(a) for a in args]], cwd=str(cwd), env=env,
                          input=stdin, capture_output=True, text=True, timeout=TIMEOUT)


def _cifs(folder, names=tuple(CIFS)):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(CIFS[n], folder / n)
    return folder


def _inputs(folder):
    """{name: bytes} of what a run wrote in ``folder``, a run record as its ``run.options`` (its notes name the
    pseudopotential table unpacked on first use); CIFs, options files and the site file left out."""
    out = {}
    for p in sorted(Path(folder).iterdir()):
        if p.name.endswith(".mace.json"):
            out[p.name] = json.loads(p.read_text(encoding="utf-8"))["run"]["options"]
        elif p.is_file() and p.suffix not in (".cif", ".json", ".toml"):
            out[p.name] = p.read_bytes()
    return out


def _listing(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*"))


def _one_by_one(tmp, env, code, names, *flags):
    """Each CIF written alone (``mace convert --code <code> --batch <cif>``) in a folder of its own: {name: inputs}."""
    out = {}
    for n in names:
        work = _cifs(tmp / ("one-" + code + "-" + n), (n,))
        p = _mace(env, "convert", "--code", code, "--batch", *flags, n, cwd=work)
        out[n] = (p.returncode, _inputs(work), p.stderr.strip())
    return out


def _qe_0d_refusal():
    """``offer("qe", "SP", <EC>)`` now: the reason QE gives for the 0D molecule, or None when QE runs it (gate Q0,
    QE's 0D validation, is open)."""
    _ase()
    from mace.codes import base
    from mace.codes.cli import _read_cif, _structure, detected_pbc
    atoms = _read_cif(CIFS["EC_opt.cif"])
    found = base.offer("qe", "SP", _structure(atoms, detected_pbc(atoms)), None)
    return getattr(found, "reason", None)


# --- (1) a folder of three CIFs, QE --------------------------------------------------------------------------------

@pytest.mark.parametrize("spelling", [("--cif-dir", "--output-dir"), ("--cif_dir", "--output_dir")])
def test_qe_folder_writes_each_cif_as_one_cif_run(tmp_path, spelling):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs")
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", spelling[0], "cifs", spelling[1], "out",
              cwd=work)
    alone = _one_by_one(tmp_path, env, "qe", CIFS, "--calc-type", "SP")
    written = _inputs(work / "out")
    for n, stem in QE_SP.items():
        assert alone[n][0] == 0 and stem + ".pwi" in alone[n][1], alone[n]
        assert {k: v for k, v in written.items() if k.startswith(stem + ".")} == alone[n][1], n
    assert "Found 3 CIF files to process" in p.stdout
    reason = _qe_0d_refusal()
    if reason is not None:                                  # QE refuses 0D: EC is skipped with QE's reason
        assert alone["EC_opt.cif"][0] == 2 and reason in alone["EC_opt.cif"][2]
        assert "Error processing cifs/EC_opt.cif: %s" % reason in p.stderr
        assert not [k for k in written if k.startswith("EC")]
    else:                                                   # gate Q0 opened: EC is written as alone
        ec = {k: v for k, v in written.items() if k.startswith("EC")}
        assert ec and ec == alone["EC_opt.cif"][1]
    assert p.returncode == (0 if reason is None else 1), p.stdout[-3000:] + p.stderr[-3000:]  # 1: a CIF refused
    assert sorted(_listing(work / "cifs")) == sorted(CIFS)                # nothing beside the CIFs


def test_a_partial_folder_and_a_folder_with_nothing_written(tmp_path):
    """A per-file refusal: a net charge, which QE runs on 3D cells and molecules only (R8_2D, R8_1D, read from QE's
    capability table): diamond and EC (a charged molecule, under Martyna-Tuckerman) are
    written, hBN is skipped, exit 0; with hBN and polyacetylene alone nothing is written and the exit status is 1
    (CRYSTAL's ``No D12 file was written ...``, its exit 1)."""
    _ase()
    from mace.codes.qe import capabilities as caps
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs")
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--net-charge", "1", "--qe-cell",
              "input", "--cif-dir", "cifs", "--output-dir", "out", cwd=work)
    assert p.returncode == 1, p.stdout[-3000:] + p.stderr[-3000:]          # hBN refused: 1, the others written
    written = sorted(k for k in _inputs(work / "out") if k.endswith(".pwi"))
    assert len(written) == 2 and written[0].startswith("EC_") and written[1].startswith("diamond_"), written
    assert "Error processing cifs/hBN.cif: " in p.stderr and caps.R8_2D in p.stderr
    assert "Error processing cifs/EC_opt.cif" not in p.stderr                  # a charged molecule is written now
    none = tmp_path / "n"
    _cifs(none / "cifs", ("hBN.cif",))
    shutil.copyfile(SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif",
                    none / "cifs" / "polyacetylene.cif")
    q = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--net-charge", "1", "--qe-cell",
              "input", "--cif-dir", "cifs", cwd=none)
    assert q.returncode == 1, q.stdout[-3000:] + q.stderr[-3000:]
    assert caps.R8_2D in q.stderr and caps.R8_1D in q.stderr
    assert "No QE input was written for the 2 CIF file(s) in cifs." in q.stderr
    assert _listing(none / "cifs") == ["hBN.cif", "polyacetylene.cif"]


def test_a_folder_without_cifs_and_a_cif_dir_with_a_source(tmp_path):
    env = _env(tmp_path)
    work = tmp_path / "w"
    (work / "empty").mkdir(parents=True)
    p = _mace(env, "convert", "--code", "qe", "--batch", "--cif-dir", "empty", cwd=work)
    assert p.returncode == 0 and "No CIF files found in empty" in p.stdout, p.stdout + p.stderr
    _cifs(work, ("diamond_opt.cif",))
    q = _mace(env, "convert", "--code", "qe", "--batch", "--cif-dir", "empty", "diamond_opt.cif", cwd=work)
    assert q.returncode == 2 and "argument --cif-dir: not allowed with argument source" in q.stderr, q.stderr
    r = _mace(env, "convert", "--code", "qe", "--batch", "--cif-dir", "missing", cwd=work)
    assert r.returncode == 2 and "missing does not exist" in r.stderr, r.stderr


def test_a_folder_saves_its_options_once_in_this_folder(tmp_path):
    """``--save-options`` with ``--cif-dir``: the first file's answers, saved once, in the current folder (where
    ``--batch`` reads ``<code>_options.json``, as CRYSTAL's ``--cif-dir`` saves its options file), never with the
    inputs. The file names the first file's dimensionality (diamond, 3D), which a later ``--batch`` run gives every
    file, as CRYSTAL's options file does; diamond's input is written again byte for byte."""
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif", "hBN.cif"))
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--save-options", "--cif-dir", "cifs",
              "--output-dir", "out", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert p.stdout.count("Saved the options to qe_options.json") == 1
    assert (work / "qe_options.json").is_file() and not (work / "out" / "qe_options.json").exists()
    q = _mace(env, "convert", "--code", "qe", "--batch", "--cif-dir", "cifs", "--output-dir", "again", cwd=work)
    assert q.returncode == 0 and "Loaded options from qe_options.json" in q.stdout, q.stderr[-3000:]
    assert json.loads((work / "qe_options.json").read_text(encoding="utf-8"))["dimensionality"] is None
    stem = QE_SP["diamond_opt.cif"] + "."
    assert {k: v for k, v in _inputs(work / "again").items() if k.startswith(stem)} ==         {k: v for k, v in _inputs(work / "out").items() if k.startswith(stem)}


# --- (2) LAMMPS ------------------------------------------------------------------------------------------------------

def test_lammps_folder_writes_three_inputs(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs")
    p = _mace(env, "convert", "--code", "lammps", "--batch", "--cif-dir", "cifs", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    written = _inputs(work / "cifs")                        # the CIF folder, as CRYSTAL's --cif-dir writes
    alone = _one_by_one(tmp_path, env, "lammps", CIFS)
    for n, stem in LMP_OPT.items():
        assert {stem + ".lmp", stem + ".data", stem + ".mace.json"} <= set(written), (n, sorted(written))
        assert {k: v for k, v in written.items() if k.startswith(stem + ".")} == alone[n][1], n
    assert [ln for ln in p.stdout.splitlines() if ln.startswith("Processing ")] == \
        ["Processing cifs/%s..." % n for n in sorted(CIFS)]


# --- (3) interactive: the questions once ----------------------------------------------------------------------------

def test_interactive_answers_are_asked_once(tmp_path):
    """The calculation type answered once (SP) writes both files as SP; the dimensionality of each file stays its own
    detected one (hBN 2D); "use these answers for the other 1 file?" is asked once."""
    _ase()
    from mace import codes
    from mace.codes import cli, schema
    from mace.core.selection import PartialSelection
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    layout = codes.get("qe").prompt_layout(sel)
    rx = cli.axis_regexes("QE")
    known = schema.tui_known_questions(specs, label="QE", layout=layout) + list(rx.values())
    rules = [{"match": rx["calc_type"], "choose": "SP"}, {"match": schema.layout_regexes("QE", layout)["defaults"],
                                                         "answer": "y"}, {"match": rx["save"], "answer": "n"}]
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif", "hBN.cif"))
    spec = tmp_path / "rules.json"
    spec.write_text(json.dumps({"rules": rules, "known": known, "max_prompts": 200}), encoding="utf-8")
    transcript = tmp_path / "transcript.json"
    proc = subprocess.run([sys.executable, str(DRIVER), str(spec), str(transcript), str(CLI), "--no-banner",
                           "convert", "--code", "qe", "--cif-dir", "cifs", "--output-dir", "out"], cwd=str(work),
                          env=env, capture_output=True, text=True, timeout=TIMEOUT)
    tr = json.loads(transcript.read_text(encoding="utf-8"))
    assert proc.returncode == 0, (proc.stderr[-3000:], tr.get("error"))
    prompts = [q.get("prompt") or q["question"] for q in tr["questions"]]
    assert sum(1 for q in prompts if re.search(rx["calc_type"], q)) == 1, prompts
    assert sum(1 for q in prompts if re.search(rx["reuse"], q)) == 1, prompts
    assert "QE use these answers for the other 1 file? [Y/n] " in prompts
    alone = _one_by_one(tmp_path, env, "qe", ("diamond_opt.cif", "hBN.cif"), "--calc-type", "SP")
    written = _inputs(work / "out")
    for n, stem in QE_SP.items():
        assert {k: v for k, v in written.items() if k.startswith(stem + ".")} == alone[n][1], n


# --- (4)/(5) --preview -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code,shown", [("qe", (".pwi",)), ("lammps", (".lmp", ".data"))])
def test_preview_shows_what_batch_writes_and_writes_nothing(tmp_path, code, shown):
    _ase()
    env = _env(tmp_path)
    work = _cifs(tmp_path / "w", ("diamond_opt.cif",))
    before = _listing(work)
    p = _mace(env, "convert", "--code", code, "--batch", "--preview", "diamond_opt.cif", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _listing(work) == before
    other = _cifs(tmp_path / "o", ("diamond_opt.cif",))
    q = _mace(env, "convert", "--code", code, "--batch", "diamond_opt.cif", cwd=other)
    assert q.returncode == 0, q.stderr[-3000:]
    files = sorted(f for f in other.iterdir() if f.suffix in shown)
    assert sorted(f.suffix for f in files) == sorted(shown)
    heads = [ln for ln in p.stdout.splitlines() if ln.startswith("Would write ")]
    assert heads == ["Would write %s:" % f.name for f in sorted(files, key=lambda f: shown.index(f.suffix))]
    for f in files:
        assert ("Would write %s:\n" % f.name) + f.read_text(encoding="utf-8") in p.stdout
    assert "Wrote " not in p.stdout and ".mace.json" not in p.stdout


def test_preview_refuses_save_options(tmp_path):
    env = _env(tmp_path)
    work = _cifs(tmp_path / "w", ("diamond_opt.cif",))
    p = _mace(env, "convert", "--code", "qe", "--batch", "--preview", "--save-options", "diamond_opt.cif", cwd=work)
    assert p.returncode == 2 and "argument --preview: not allowed with argument --save-options" in p.stderr
    assert _listing(work) == ["diamond_opt.cif"]


def test_preview_of_a_folder_shows_every_file_and_writes_nothing(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif", "hBN.cif"))
    before = _listing(work)
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--preview", "--cif-dir", "cifs",
              "--output-dir", "out", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _listing(work) == before                        # no input, no record, no options file, no out/
    alone = _one_by_one(tmp_path, env, "qe", ("diamond_opt.cif", "hBN.cif"), "--calc-type", "SP")
    for n, stem in QE_SP.items():
        text = alone[n][1][stem + ".pwi"].decode("utf-8")
        assert "Would write %s.pwi:\n%s" % (stem, text) in p.stdout


# --- (6) one input-file rule ---------------------------------------------------------------------------------------

LISTED = """
import importlib.machinery, importlib.util, json, sys
sys.path.insert(0, sys.argv[1].rsplit("/", 1)[0])
loader = importlib.machinery.SourceFileLoader("mace_cli_mod", sys.argv[1])
spec = importlib.util.spec_from_loader("mace_cli_mod", loader)
mod = importlib.util.module_from_spec(spec)
loader.exec_module(mod)
from mace.codes import inputs
out = {}
for folder in sys.argv[2:]:
    out[folder] = [[p.name for p in mod.code_input_files(folder)], [p.name for p in inputs.code_input_files(folder)],
                   {n: getattr(mod.claimed_input(folder + "/" + n), "name", None) for n in sorted(__import__("os").listdir(folder))}]
print(json.dumps(out))
"""


def test_code_input_files_is_the_one_rule(tmp_path):
    """MCP-CODES's rule (``mace.codes.inputs``): a QE ``.pwi`` and a LAMMPS ``.lmp`` claimed by content, sorted by
    name; never the job log, the data file, a record, a backup copy or a deck; through ``mace_cli`` and through
    ``mace submit --nosubmit <folder>`` (the job scripts it writes)."""
    _ase()
    env = _env(tmp_path)
    qe, lmp = tmp_path / "qe", tmp_path / "lmp"
    work = _cifs(tmp_path / "w", ("diamond_opt.cif",))
    for code, folder in (("qe", qe), ("lammps", lmp)):
        p = _mace(env, "convert", "--code", code, "--batch", "--calc-type", "SP", "--output-dir", folder,
                  "diamond_opt.cif", cwd=work)
        assert p.returncode == 0, p.stderr[-3000:]
    pwi = next(qe.glob("*.pwi"))
    shutil.copyfile(pwi, qe / ("b" + pwi.name))
    shutil.copyfile(pwi, qe / (pwi.name + ".bak"))
    (qe / "notes.txt").write_text("not an input\n")
    stem = next(lmp.glob("*.lmp")).stem
    (lmp / "job.log").write_text("LAMMPS (29 Aug 2024)\n")
    p = subprocess.run([sys.executable, "-c", LISTED, str(CLI), str(qe), str(lmp)], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=TIMEOUT)
    assert p.returncode == 0, p.stderr[-3000:]
    got = json.loads(p.stdout)
    assert got[str(qe)][0] == got[str(qe)][1] == ["b" + pwi.name, pwi.name]      # by name
    assert got[str(lmp)][0] == got[str(lmp)][1] == [stem + ".lmp"]
    # claimed_input is the content claim alone (the backup copy too); code_input_files adds the suffix rule
    assert {n for n, c in got[str(qe)][2].items() if c} == {pwi.name, "b" + pwi.name, pwi.name + ".bak"}
    assert {n: c for n, c in got[str(lmp)][2].items() if c} == {stem + ".lmp": "lammps"}
    # mace submit <folder> through it (the submit tests' QE input, its pseudopotential beside it)
    from fake_slurm import FakeSlurm
    from test_submit_code_inputs import env_for, golden_pwi
    sub = tmp_path / "sub"
    golden_pwi(sub, "a")
    golden_pwi(sub, "b")
    shutil.copyfile(sub / "a.pwi", sub / "a.pwi.bak")
    (sub / "job.log").write_text("Program PWSCF v.7.2 starts on 14Nov2026\n")
    s = _mace(env_for(tmp_path, FakeSlurm(tmp_path)), "submit", "--nosubmit", "sub", cwd=tmp_path)
    assert s.returncode == 0, s.stdout[-2000:] + s.stderr[-3000:]
    assert sorted(x.name for x in sub.glob("*.sh")) == ["a.sh", "b.sh"]


# --- (6b) one CIF: the current folder, or --output-dir --------------------------------------------------------------

def test_one_cif_writes_here_unless_output_dir(tmp_path):
    _ase()
    env = _env(tmp_path)
    work = tmp_path / "w"
    _cifs(work / "cifs", ("diamond_opt.cif",))
    p = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "cifs/diamond_opt.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    here = _inputs(work)
    assert sorted(here) == [QE_SP["diamond_opt.cif"] + s for s in (".mace.json", ".pseudo.sha256", ".pwi")]
    assert _listing(work / "cifs") == ["diamond_opt.cif"]
    q = _mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--output-dir", "out/sub",
              "cifs/diamond_opt.cif", cwd=work)
    assert q.returncode == 0, q.stderr[-3000:]
    assert _inputs(work / "out" / "sub") == here


# --- (10) Batch Setup's children: a Builder screen's row is not one --------------------------------------------------

def _db(folder, rows, with_code=True):
    import sqlite3
    folder.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(folder / "materials.db"))
    cols = "material_id, calc_type, status, output_file, input_file" + (", code" if with_code else "")
    con.execute("CREATE TABLE calculations (%s)" % cols)
    con.executemany("INSERT INTO calculations VALUES (%s)" % ", ".join("?" * len(cols.split(", "))),
                    [r if with_code else r[:5] for r in rows])
    con.commit()
    con.close()


def test_a_screen_row_is_not_a_batch_child(tmp_path):
    """The batch scan's children of a CRYSTAL OPT parent: its SP child, never the Builder's screening row of the same
    material (code "mlip"); a database without the code column reads as before."""
    from mace.gui.batch import db_children
    parent = str(tmp_path / "with" / "dia_opt.out")
    rows = [("dia", "OPT", "completed", parent, "", None),
            ("dia", "SP", "completed", str(tmp_path / "with" / "dia_sp.out"), "", "crystal"),
            ("dia", "SCREEN", "completed", str(tmp_path / "with" / "screen.json"), "", "mlip")]
    _db(tmp_path / "with", rows)
    got = db_children(tmp_path / "with")
    assert got[os.path.realpath(parent)] == [("SP", "completed")]
    old = str(tmp_path / "without" / "dia_opt.out")
    _db(tmp_path / "without", [("dia", "OPT", "completed", old, ""), ("dia", "SP", "completed", "x_sp.out", "")],
        with_code=False)
    assert db_children(tmp_path / "without")[os.path.realpath(old)] == [("SP", "completed")]


# --- (11) the Settings method (M6): a folder takes it as one CIF does ------------------------------------------------

#: code -> (variable, folder key, the settings value, MACE's default without it) (tests/test_code_opts.py's values)
SETTING = {"qe": ("MACE_SETUP_QE_FUNCTIONAL", "qe_functional", "PBESOL", "HSE06"),
           "lammps": ("MACE_SETUP_LAMMPS_FORCE_FIELD", "lammps_force_field", "UFF", "UFF4MOF")}


def _methods(folder):
    """{run record: the method it names} of each run record in ``folder``."""
    return {p.name: json.loads(json.loads(p.read_text(encoding="utf-8"))["run"]["method_json"])["name"]
            for p in sorted(Path(folder).glob("*.mace.json"))}


@pytest.mark.parametrize("code", ["qe", "lammps"])
@pytest.mark.parametrize("how", ["variable", "folder key", "unset"])
def test_a_folder_takes_the_settings_method_as_one_cif(tmp_path, code, how):
    """``--cif-dir`` with the Settings method set (its variable, or the folder file's key) writes every file with that
    method, each as one CIF writes it with the same setting; the variable set empty is MACE's own default even with
    the folder file's key (as for one CIF)."""
    _ase()
    var, key, value, default = SETTING[code]
    names = ("diamond_opt.cif", "hBN.cif")
    env = _env(tmp_path)
    if how != "folder key":
        env[var] = value if how == "variable" else ""
    folder_file = '[setup]\n%s = "%s"\n' % (key, value)
    work = tmp_path / "w"
    _cifs(work / "cifs", names)
    if how != "variable":
        (work / "mace-folder.toml").write_text(folder_file, encoding="utf-8")
    p = _mace(env, "convert", "--code", code, "--batch", "--calc-type", "SP", "--cif-dir", "cifs", "--output-dir", "out",
              cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    want = default if how == "unset" else value
    assert list(_methods(work / "out").values()) == [want, want], _methods(work / "out")
    alone = {}
    for n in names:                                          # each CIF alone, its folder file beside it
        one = _cifs(tmp_path / ("one-" + n), (n,))
        if how != "variable":
            (one / "mace-folder.toml").write_text(folder_file, encoding="utf-8")
        q = _mace(env, "convert", "--code", code, "--batch", "--calc-type", "SP", n, cwd=one)
        assert q.returncode == 0, q.stderr[-3000:]
        alone.update(_inputs(one))
    assert _inputs(work / "out") == alone
