"""Audit M10 (fifteenth round Q3, "Approve, plain sort"): three small fixes.

1. `mace opt2d3 --non-interactive -t TRANSPORT` on an output with no trustworthy Fermi energy (the
   example suite's spin-locked diamond, copied alone as golden item 3 copies it) asked "Minimum μ (eV,
   absolute)", which has no default, and stopped after three empty answers. It now asks nothing it
   cannot answer and refuses the deck with the settings-file route's text (one helper).
2. Building a database from a folder registers its outputs in sorted path order (`sorted(key=str)`),
   not in the file system's order.
3. `mace submit` (with or without `--array`) and a workflow's first step take a folder's decks in
   plain sorted name order (`m10` before `m2`), so array task numbers are the same on every file system.
"""
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite"
MACE_CLI = REPO_ROOT / "mace_cli"
ABS_MU = "Minimum μ (eV, absolute)"
CFG = REPO_ROOT / "mace" / "codes" / "crystal" / "d3" / "example_configs" / "transport_auto_fermi.json"

# measured at the base (6b6a1453), step 0: these decks keep their bytes
GRAPHENE_SP_DECK = "d7925ff27c4d7087b778dc579b4096ae11cd38c0903872246e61440b6f5c9a91"
DIAMOND_PIPED_DECK = "5c1a79cc56904d2acecc81c5d95594a9a9ba28281975cbd98b27e3b54feb2925"


def _env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    env.update(MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1", **extra)
    return env


def _alone(rel, root, band=False):
    """A suite output copied alone (golden item 3's layout): the .out, its .d12, a placeholder .f9;
    with ``band`` the suite's diamond BAND run beside it (an E_F source)."""
    src = SUITE / rel
    stem = src.name[:-len(".out.xz")]
    root.mkdir(parents=True)
    (root / f"{stem}.out").write_bytes(lzma.decompress(src.read_bytes()))
    d12 = src.with_name(f"{stem}.d12")
    if d12.is_file():
        shutil.copyfile(d12, root / f"{stem}.d12")
    (root / f"{stem}.f9").write_text("fort9 placeholder\n")
    if band:
        for n in ("diamond_band.out", "diamond_band.BAND.DAT"):
            data = (SUITE / "2-dense-3d" / "diamond" / "BAND" / f"{n}.xz").read_bytes()
            (root / n).write_bytes(lzma.decompress(data))
    return stem


def _transport(root, stem, *extra, answers=None):
    cmd = [sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "-i", f"{stem}.out", "-o", "out",
           "-t", "TRANSPORT", "--transport-k", "standard", *extra]
    if answers is None:
        cmd.append("--non-interactive")
    return subprocess.run(cmd, cwd=str(root), env=_env(), input=answers,
                          stdin=subprocess.DEVNULL if answers is None else None,
                          capture_output=True, text=True, timeout=300)


def _decks(root):
    out = root / "out"
    return sorted(out.glob("*.d3")) if out.is_dir() else []


def _refusal_line(text):
    # from "Error:" on (an unanswered prompt may precede it on the line)
    lines = [ln[ln.index("Error: no TRANSPORT deck for"):].strip() for ln in text.splitlines()
             if "Error: no TRANSPORT deck for" in ln]
    assert len(lines) == 1, text[-3000:]
    return lines[0]


# ---------------------------------------------------------------- 1. the μ question
@pytest.mark.parametrize("rel", ["2-dense-3d/diamond/SP/diamond_sp.out.xz",
                                 "2-dense-3d/diamond/OPT/diamond_opt.out.xz"])
def test_non_interactive_transport_without_e_f_refuses_without_asking(tmp_path, rel):
    stem = _alone(rel, tmp_path / "w")
    p = _transport(tmp_path / "w", stem)
    text = p.stdout + p.stderr
    assert ABS_MU not in text, text[-3000:]
    assert "out of step" not in text, text[-3000:]
    assert f"no TRANSPORT deck for {stem}.out" in text and "SPINLOCK" in text, text[-3000:]
    assert p.returncode == 1, text[-3000:]
    assert not _decks(tmp_path / "w")
    written = [f for f in (tmp_path / "w" / "out").rglob("*") if f.is_file()]
    assert not [f.name for f in written if "MURANGE" in f.read_text(errors="replace")]


def test_both_routes_give_one_refusal_text(tmp_path):
    stem = _alone("2-dense-3d/diamond/SP/diamond_sp.out.xz", tmp_path / "a")
    single = _transport(tmp_path / "a", stem)
    _alone("2-dense-3d/diamond/SP/diamond_sp.out.xz", tmp_path / "b")
    settings = _transport(tmp_path / "b", stem, "-c", str(CFG))
    assert settings.returncode == 1 and not _decks(tmp_path / "b")
    assert _refusal_line(single.stdout + single.stderr) == _refusal_line(settings.stdout + settings.stderr)
    assert "Give an absolute range (mu_reference \"absolute\", mu_range in eV) or run BAND or DOSS" \
        in settings.stdout + settings.stderr


def test_decks_with_a_fermi_energy_keep_their_bytes(tmp_path):
    # graphene's SCF prints E_F: --non-interactive writes its deck as before
    stem = _alone("3-slab-2d/graphene/SP/graphene_sp.out.xz", tmp_path / "g")
    p = _transport(tmp_path / "g", stem)
    (deck,) = _decks(tmp_path / "g")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == GRAPHENE_SP_DECK
    # piped answers with an E_F (diamond's BAND run beside it): the interactive deck is unchanged
    stem = _alone("2-dense-3d/diamond/SP/diamond_sp.out.xz", tmp_path / "d", band=True)
    p = _transport(tmp_path / "d", stem, answers="\n" * 40)
    (deck,) = _decks(tmp_path / "d")
    assert ABS_MU not in p.stdout
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == DIAMOND_PIPED_DECK


# ---------------------------------------------------------------- 2. registration order
TREE = ["a-b/x.out", "a/b.out", "b/a.out", "A/z.out"]


def _tree(root):
    text = lzma.decompress((SUITE / "3-slab-2d" / "graphene" / "SP" / "graphene_sp.out.xz").read_bytes())
    for rel in TREE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(text)


def test_registration_walk_is_sorted(tmp_path, monkeypatch):
    from mace.database.populate_completed_jobs import scan_for_completed_calculations
    root = tmp_path / "tree"
    _tree(root)
    given = [root / r for r in reversed(sorted(TREE))]       # a known unsorted listing
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: iter(given))
    got = [Path(c["output_file"]).relative_to(root).as_posix() for c in scan_for_completed_calculations(root)]
    assert got == ["A/z.out", "a-b/x.out", "a/b.out", "b/a.out"]
    # one run's explicit list keeps the caller's order
    files = [root / "b/a.out", root / "A/z.out"]
    got = [Path(c["output_file"]).relative_to(root).as_posix()
           for c in scan_for_completed_calculations(root, files=files)]
    assert got == ["b/a.out", "A/z.out"]


# ---------------------------------------------------------------- 3. launch order
# os.listdir returns its names reversed: a known order on every file system
REVERSED = ("import os, sys, runpy; _l = os.listdir; "
            "os.listdir = lambda p='.': sorted(_l(p), reverse=True); "
            "sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[2:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
NAMES = ["X", "Y", "m10", "m2"]
BAND_D3 = "BAND\nX\n2 8 50 1 8 1 0\n 0 0 0  4 0 4\n 4 0 4  4 2 4\nEND\n"


def _mace_reversed(tmp_path, env, *args, cwd=None, stdin=""):
    return subprocess.run([sys.executable, "-c", REVERSED, str(REPO_ROOT), str(MACE_CLI), "--no-banner", *args],
                          cwd=str(cwd or tmp_path), env=env, input=stdin, capture_output=True, text=True,
                          timeout=600)


def _decks_folder(tmp_path, kind):
    from array_helpers import SP_D12
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import _env as array_env
    fake = FakeSlurm(tmp_path)
    env = array_env(tmp_path, fake)
    d = tmp_path / "decks"
    d.mkdir()
    for n in NAMES:
        if kind == "d12":
            (d / f"{n}.d12").write_text(SP_D12)
        else:
            (d / f"{n}.d3").write_text(BAND_D3)
            (d / f"{n}.f9").write_text("wavefunction")
    return env, d


def _manifest_jobs(d):
    (manifest,) = sorted(d.glob(".mace_arrays/arr_*/manifest.tsv"))
    rows = [ln.split("\t") for ln in manifest.read_text().splitlines() if ln and not ln.startswith("#")]
    assert [r[0] for r in rows] == [str(i) for i in range(len(rows))]
    return [r[2] for r in rows]


@pytest.mark.parametrize("kind", ["d12", "d3"])
def test_array_tasks_follow_sorted_names(tmp_path, kind):
    env, d = _decks_folder(tmp_path, kind)
    p = _mace_reversed(tmp_path, env, "submit", "--array", "--nosubmit", "decks")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert _manifest_jobs(d) == ["X", "Y", "m10", "m2"]


@pytest.mark.parametrize("kind", ["d12", "d3"])
def test_one_job_per_deck_follows_sorted_names(tmp_path, kind):
    env, d = _decks_folder(tmp_path, kind)
    p = _mace_reversed(tmp_path, env, "submit", "--nosubmit", "decks")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    order = [ln.split("Generating script for:", 1)[1].strip() for ln in p.stdout.splitlines()
             if "Generating script for:" in ln]
    assert order == [f"{n}.{kind}" for n in ("X", "Y", "m10", "m2")]


# ---------------------------------------------------------------- 4. the executor's first step
def _executor(tmp_path):
    from mace.workflow.executor import WorkflowExecutor
    ex = WorkflowExecutor.__new__(WorkflowExecutor)
    ex.work_dir = tmp_path / "work"
    ex.outputs_dir = ex.work_dir / "workflow_outputs"
    ex.configs_dir = ex.work_dir / "workflow_configs"
    ex.temp_dir = ex.work_dir / "workflow_temp"
    for p in (ex.outputs_dir, ex.configs_dir, ex.temp_dir):
        p.mkdir(parents=True)
    ex.db = None
    ex.queue_manager = None
    ex._held = []
    seen = []
    ex.execute_step = lambda plan, wid, calc, num, files, step_dir: seen.append([f.name for f in files]) or []
    return ex, seen


def _reversed_glob(monkeypatch):
    real = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter(sorted(real(self, pattern), reverse=True)))


def _put_decks(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        (folder / f"{n}.d12").write_text("deck\n")
    return [folder / f"{n}.d12" for n in reversed(NAMES)]


@pytest.mark.parametrize("branch", ["step_folder", "generated_d12s", "input_files", "input_folder"])
def test_first_step_takes_the_decks_sorted(tmp_path, monkeypatch, branch):
    ex, seen = _executor(tmp_path)
    plan = {"workflow_sequence": ["OPT"]}
    if branch == "step_folder":
        _put_decks(ex.outputs_dir / "wf" / "step_001_OPT")
    elif branch == "generated_d12s":
        plan["generated_d12s"] = [str(p) for p in _put_decks(tmp_path / "gen")]
    elif branch == "input_files":
        plan["input_files"] = {"d12": [str(p) for p in _put_decks(tmp_path / "in")]}
    else:
        _put_decks(tmp_path / "cifdir")
        plan.update(input_type="cif", input_directory=str(tmp_path / "cifdir"))
    _reversed_glob(monkeypatch)
    ex.execute_workflow_steps(plan, "wf")
    assert seen == [[f"{n}.d12" for n in ("X", "Y", "m10", "m2")]]


def test_cif_conversion_records_its_decks_sorted(tmp_path, monkeypatch):
    import mace.workflow.executor as E
    ex, _ = _executor(tmp_path)
    (tmp_path / "cifs").mkdir()

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kwargs):
        _put_decks(Path(cmd[cmd.index("--output_dir") + 1]))
        return Done()

    monkeypatch.setattr(E.subprocess, "run", fake_run)
    _reversed_glob(monkeypatch)
    plan = {"cif_conversion_config": {"x": 1}, "workflow_sequence": ["OPT"],
            "input_directory": str(tmp_path / "cifs")}
    ex.convert_cifs_with_config(plan, "wf")
    assert [Path(p).name for p in plan["generated_d12s"]] == [f"{n}.d12" for n in ("X", "Y", "m10", "m2")]


# ---------------------------------------------------------------- 5. the zombie rule, order-free
@pytest.mark.parametrize("which, canceled", [("own", True), ("other", False)])
def test_zombie_rule_under_a_reversed_listing(tmp_path, monkeypatch, which, canceled):
    import test_array_submit_cli as Z
    monkeypatch.setattr(Z, "_mace", _mace_reversed)
    Z.test_zombie_removal_cancels_the_task(tmp_path, which, canceled)
