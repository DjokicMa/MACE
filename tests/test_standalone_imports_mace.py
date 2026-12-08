"""Golden gap G8 (P3M-0): the entry scripts give the golden decks when run outside ``mace_cli``.

One golden case per item, run through the script itself instead of ``mace convert``/``opt2d12``/``opt2d3``:
item 1 through Crystal_d12/NewCifToD12.py, item 2 through Crystal_d12/CRYSTALOptToD12.py, item 3 through
Crystal_d3/CRYSTALOptToD3.py. Each runs twice through ``listed_ps.launch`` (PYTHONPATH and MACE_HOME unset, cwd an
empty folder outside the repository): in the repository layout, and from a copy_dependencies flat copy with only
MACE_HOME set. Every deck the script writes, normalized as the harness normalizes it, has the digest the item's
manifest holds for that case id. The item-1 case is G7's ECP case, so the flat copy also reads the bundled basis
library through MACE_HOME. Corpus cases: they skip without test/ (or with WS_NOCORPUS set).
"""
import ast
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from helpers import REPO_ROOT, new_isolated_dir, require_corpus
from listed_ps import launch

from corpus_golden import item_01, item_02, item_03
from corpus_golden import normalize as N
from corpus_golden import run as R

CASES = (
    (item_01, "Crystal_d12/NewCifToD12.py",
     "CIFs__Ag1Br1_sym_CRYSTAL_OPT_symm_PBE-D3_full.basis.triplezeta_opt_B3LYP-D3-D3_optimized.cif@ext-tz"),
    (item_02, "Crystal_d12/CRYSTALOptToD12.py", "OPT__1_dia_opt_BULK_OPTGEOM.out@SP"),
    (item_03, "Crystal_d3/CRYSTALOptToD3.py", "SP__1_dia_opt_rev1_sp_B3LYP-D3-D3_optimized.out@BAND_auto"),
)


def _stage(mod, case, corpus, work):
    """The case's inputs in work/ (as the item's produce stages them) and the script's arguments."""
    p, out = case.params, work / "out"
    if mod is item_01:
        (work / "cif").mkdir()
        shutil.copyfile(corpus / p["cif"], work / "cif" / "input.cif")
        opts = item_01._options_for(p, work, REPO_ROOT)
        return "--batch --options_file %s --cif_dir %s --output_dir %s" % (opts, work / "cif", out), ".d12"
    src = corpus / (p["path"] if mod is item_02 else p["src"])
    stem = src.name[:-len(".out")]
    shutil.copyfile(src, work / (stem + ".out"))
    if src.with_name(stem + ".d12").is_file():
        shutil.copyfile(src.with_name(stem + ".d12"), work / (stem + ".d12"))
    if mod is item_02:
        return ("--out-file %s --calc-type %s --non-interactive --output-dir %s"
                % (work / (stem + ".out"), p["calc"], out)), ".d12"
    (work / (stem + ".f9")).write_text("fort9 placeholder\n")
    args = " ".join(str(REPO_ROOT / a) if a.endswith(".json") else a for a in item_03.VARIANTS[p["variant"]])
    return "-i %s --non-interactive -o %s %s" % (work / (stem + ".out"), out, args), ".d3"


@pytest.mark.parametrize("where", ["repo", "flat+home"])
@pytest.mark.parametrize("mod, script, case_id", CASES, ids=["item1", "item2", "item3"])
def test_script_outside_mace_cli_gives_the_golden_decks(mod, script, case_id, where, tmp_path):
    if os.environ.get("WS_NOCORPUS"):
        pytest.skip("WS_NOCORPUS: corpus cases skip")
    corpus = require_corpus()
    case = {c.id: c for c in R.item_cases(mod, corpus)}[case_id]
    if R.missing_modules(case.requires):     # as the harness skips the case
        pytest.skip("needs %s" % ", ".join(R.missing_modules(case.requires)))
    expected = R.read_manifest(R.manifest_path(mod.ITEM))[case_id][1]["artifacts"]
    work = new_isolated_dir(tmp_path, "work")
    text, suffix = _stage(mod, case, corpus, work)
    rc, last = launch(text, script, where)
    assert rc == 0, last
    decks = sorted(f for f in (work / "out").iterdir() if f.suffix == suffix)
    stem = "deck" + suffix
    names = [stem] if len(decks) == 1 else ["deck_%02d%s" % (i, suffix) for i in range(1, len(decks) + 1)]
    assert sorted(names) == sorted(k for k in expected if k.endswith(suffix))
    table = N.path_table(corpus=corpus, workdir=work, repo=REPO_ROOT, python=os.path.abspath(sys.executable),
                         home=work / "home", prefixes=(sys.prefix, sys.base_prefix))
    for name, deck in zip(names, decks):
        got = N.normalize_text(deck.read_text(encoding="utf-8", errors="replace"), table, mod.MASKS)
        assert N.digest(got) == expected[name], "%s %s (%s)" % (case_id, name, where)


# -- every entry script that imports _mace_path first, launched with --help (corpus-free) --------------------
ENTRY_SCRIPTS = (
    "Crystal_d12/CRYSTALOptToD12.py", "Crystal_d12/CrystalOutToCif.py", "Crystal_d12/NewCifToD12.py",
    "Crystal_d12/check_geometry_mismatch.py", "Crystal_d12/d12_from_config.py", "Crystal_d12/ion_charges.py",
    "Crystal_d3/CRYSTALOptToD3.py", "Crystal_d3/seekpath_interface.py",
)
# not in copy_dependencies' frozen list (decision 42): their flat copy is the script copied beside a
# copy_dependencies flat copy, as a user copies a script out of the install
NOT_COPIED = ("Crystal_d12/CrystalOutToCif.py", "Crystal_d12/check_geometry_mismatch.py",
              "Crystal_d12/d12_from_config.py")


def _not_found():
    """_mace_path.NOT_FOUND, read from the file (importing it would run the search)."""
    tree = ast.parse((REPO_ROOT / "Crystal_d12" / "_mace_path.py").read_text(encoding="utf-8"))
    return next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["NOT_FOUND"])


def _direct(script, where):
    """python <flat copy of script> --help as listed_ps.launch runs it ("flat" or "flat+home"), the flat copy made
    here: [exit status, stderr]."""
    from mace.utils.copy_dependencies import copy_dependencies
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        cwd, flat = tmp / "cwd", tmp / "job"
        cwd.mkdir()
        flat.mkdir()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            copy_dependencies(str(flat))
        name = Path(script).name
        assert (flat / name).is_file() == (script not in NOT_COPIED), name
        if script in NOT_COPIED:
            shutil.copy2(REPO_ROOT / script, flat / name)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM")}
        env["COLUMNS"] = "80"
        if where == "flat+home":
            env["MACE_HOME"] = str(REPO_ROOT)
        r = subprocess.run([sys.executable, str(flat / name), "--help"], cwd=str(cwd), env=env,
                           capture_output=True, text=True, timeout=180)
        return [r.returncode, r.stderr.replace(str(tmp), "<tmp>")]


def _last(stderr):
    lines = [ln for ln in stderr.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


@pytest.mark.parametrize("where", ["repo", "flat+home", "flat"])
@pytest.mark.parametrize("script", ENTRY_SCRIPTS, ids=[Path(s).stem for s in ENTRY_SCRIPTS])
def test_entry_script_launches(script, where):
    """In the repository and in a flat copy with MACE_HOME the script starts; a flat copy with neither exits 2 with
    the one NOT_FOUND line (PYTHONPATH and MACE_HOME unset, an empty cwd outside the repository)."""
    not_found = _not_found()
    if where == "repo" or script not in NOT_COPIED:
        rc, last = launch("--help", script, where)
    else:
        rc, err = _direct(script, where)
        last = _last(err)
    if where == "flat":
        assert [rc, last] == [2, not_found]
        assert _direct(script, where) == [2, not_found + "\n"]
    else:
        assert rc == 0, last
        assert not_found not in last and "Error" not in last, last
