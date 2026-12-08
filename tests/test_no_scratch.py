"""`--no-scratch` (Marcus, forty-second round, "c, --no-scratch"; amends third-round B7 "a"; REV-W18 finding 21;
contracts/LAMMPS.md LC7).

`mace submit --no-scratch` and `mace run --no-scratch` run a LAMMPS input in its own folder: its job template
(submitlammps.sh) gets one line, `MACE_NO_SCRATCH=1`, after its anchor `MACE_NO_SCRATCH=""`, and the scratch guard,
the run directory, the copy back and the removals of "$MACE_RUN" are in the other branch. CRYSTAL decks and QE
inputs take the flag too since round 207 (tests/test_fix_p456h_noscratch.py: local_run.NO_SCRATCH_GUARD in the
written script; their generators unchanged); a generator with neither form refuses it: "<code> always runs in a
scratch folder". `--no-scratch` with `--scratch DIR` is refused. `--scratch DIR` is a folder path for every code, the word
`here` included (CRYSTAL's behavior at 43ccc33f, so no listed change). The GUI's Submit and Run dialog passes the
same flag from its "No scratch folder" choice.

The run itself (inputs kept, no .job.scratch, no $SCRATCH/lammps/job) is
tests/test_local_run_lammps.py::test_no_scratch_runs_in_the_input_folder.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import MACE_CLI, SP_D12, _env
from test_submitlammps_template import TEMPLATE, render
from test_submitqe_template import FIXTURE_SITE

from mace.submission import local_run, site

SUB = REPO_ROOT / "mace" / "submission"
QE_GOLDEN = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp"
LMP_GOLDEN = REPO_ROOT / "tests" / "data" / "lammps" / "golden_inputs" / "EC-sp"
REFUSAL = "always runs in a scratch folder"
BOTH = "give --scratch DIR or --no-scratch, not both"


def _inputs(kind, folder, stem=None):
    """One input of ``kind`` (d12, d3, pwi or lmp) named ``stem`` (x for a deck, else job) in ``folder``, with the
    files beside it that `mace submit` reads; its file name."""
    if kind in ("d12", "d3"):
        stem = stem or "x"
        (folder / f"{stem}.{kind}").write_text(SP_D12)
        return f"{stem}.{kind}"
    stem = stem or "job"
    golden = QE_GOLDEN if kind == "pwi" else LMP_GOLDEN
    for p in golden.iterdir():
        shutil.copy(p, folder / p.name.replace("job", stem, 1))
    return f"{stem}.{kind}"


def _submit(root, kind, args, names=None):
    """`mace submit --nosubmit <args>` of one input of ``kind`` (or of the folder holding ``names``) in a fresh
    folder under ``root``, with the logging fake SLURM and the fixture site."""
    fake = FakeSlurm(root)
    env = _env(root, fake)
    env["MACE_SITE_CONFIG"] = str(root / "site.toml")
    (root / "site.toml").write_text(FIXTURE_SITE)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
    work = root / "w"
    work.mkdir()
    target = _inputs(kind, work) if names is None else "."
    for name in names or ():
        _inputs(name.rsplit(".", 1)[1], work, name.rsplit(".", 1)[0])
    proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--nosubmit", *args, target],
                          cwd=str(work), env=env, input="y\n", capture_output=True, text=True, timeout=600)
    return work, proc, fake


def _run(work, name, *args):
    """`mace run <name> --dry-run <args>` in ``work`` (no site file: the built-ins)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env.update(MACE_SITE_CONFIG="none", HOME=str(work.parent), MACE_NO_BANNER="1")
    return subprocess.run([sys.executable, str(MACE_CLI), "run", name, "--dry-run", *args], cwd=str(work), env=env,
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def _out(proc):
    return proc.stdout[-2000:] + proc.stderr[-2000:]


# -- the choice and the anchors ---------------------------------------------------------------------------------

def test_here_is_a_folder_and_no_scratch_is_no_path(tmp_path):
    """--scratch takes a folder path for every code (here and ./here alike); the in-place choice is reached only
    through the flag: no --scratch value resolves to it."""
    for value in ("here", "./here", "here/", str(tmp_path / "here")):
        assert local_run.scratch_choice(value, tmp_path) == str(tmp_path / "here")
    assert local_run.scratch_choice(".mace_scratch", tmp_path) == ".mace_scratch"
    assert local_run.scratch_choice(local_run.NO_SCRATCH, tmp_path) == str(tmp_path / local_run.NO_SCRATCH)
    assert local_run.no_scratch_refusal("CRYSTAL") == "CRYSTAL always runs in a scratch folder"


def test_only_the_lammps_template_has_the_in_place_branch():
    """Only LAMMPS's template has the in-place branch; the others (QE's with its prelude expanded) take
    --no-scratch through the scratch guard's $TMPDIR candidate (round 207)."""
    texts = {p.name: p.read_text() for p in (TEMPLATE, SUB / "submitqe.sh", SUB / "submitcrystal23.sh",
                                             SUB / "submit_prop.sh")}
    assert {n: local_run.NO_SCRATCH_ANCHOR in t.splitlines() for n, t in texts.items()} == {
        "submitlammps.sh": True, "submitqe.sh": False, "submitcrystal23.sh": False, "submit_prop.sh": False}
    texts["submitqe.sh"] = site.expand_prelude(texts["submitqe.sh"], generator=SUB / "submitqe.sh")
    assert all(local_run.has_scratch_anchors(t, local_run.NO_SCRATCH) for n, t in texts.items()
               if n != "submitlammps.sh")
    expanded = site.expand_prelude(TEMPLATE.read_text(), generator=TEMPLATE)
    assert local_run.has_scratch_anchors(expanded, local_run.NO_SCRATCH) and local_run.has_scratch_anchors(expanded)
    assert "--scratch here" not in TEMPLATE.read_text() and "MACE_SCRATCH_HERE" not in TEMPLATE.read_text()


def _blocks(lines):
    """{index of each column-0 `if`: (index of its column-0 `else` or None, index of its `fi`)} of a job script
    (one-line `if ...; fi` lines are skipped)."""
    out, stack = {}, []
    for i, l in enumerate(lines):
        if l.startswith("if ") and not re.search(r";\s*fi$", l):
            stack.append([i, None])
        elif l == "else" and stack:
            stack[-1][1] = i
        elif l == "fi" and stack:
            start, other = stack.pop()
            out[start] = (other, i)
    assert not stack
    return out


def test_the_in_place_render(tmp_path):
    """with_scratch(NO_SCRATCH) adds exactly MACE_NO_SCRATCH=1 after the anchor (no chosen directory, no cleanup);
    in the rendered script the scratch guard is inside `if [ -z "$MACE_NO_SCRATCH" ]`, and the run directory, the
    copy back, the fallback cleanup and both removals of "$MACE_RUN" are in the `else` of the two in-place
    branches."""
    _, job = render(tmp_path)
    lines = job.split("\n")
    here = local_run.with_scratch(job, local_run.NO_SCRATCH).split("\n")
    i = lines.index(local_run.NO_SCRATCH_ANCHOR)
    assert here == lines[:i + 1] + [local_run.NO_SCRATCH_LINE] + lines[i + 1:]
    assert local_run.carries_scratch("\n".join(here), local_run.NO_SCRATCH)
    assert not local_run.carries_scratch(job, local_run.NO_SCRATCH)
    with pytest.raises(ValueError, match="already names"):
        local_run.with_scratch("\n".join(here), local_run.NO_SCRATCH)
    with pytest.raises(ValueError, match="already names"):
        local_run.with_scratch("\n".join(here), str(tmp_path))
    blocks = _blocks(here)
    guard_if = here.index('if [ -z "$MACE_NO_SCRATCH" ]; then')
    guard = here.index(next(l for l in here if l.startswith("# SCRATCH GUARD.")))
    assert guard_if == i + 2 and guard_if < guard < blocks[guard_if][1] and blocks[guard_if][0] is None
    branches = [k for k, l in enumerate(here) if l == 'if [ -n "$MACE_NO_SCRATCH" ]; then']
    assert len(branches) == 2
    (stage_else, stage_fi), (copy_else, copy_fi) = (blocks[b] for b in branches)
    assert here[branches[0] + 1] == "MACE_RUN=$DIR" and here[branches[1] + 1] == "rm -f .mace_run_start"
    removals = [k for k, l in enumerate(here) if l.strip() == 'rm -rf "$MACE_RUN"']
    assert len(removals) == 2
    assert stage_else < removals[0] < stage_fi and copy_else < removals[1] < copy_fi
    for line in ('MACE_RUN="$scratch/$JOB/run-${SLURM_JOB_ID:-local-$$}"', 'echo "$MACE_RUN" > "$DIR/.$JOB.scratch"'):
        assert stage_else < here.index(line) < stage_fi
    for start in ("for MACE_F in ", 'if [ "$scratch" != "$MACE_SCRATCH_WANTED" ]; then'):
        assert copy_else < here.index(next(l for l in here if l.startswith(start))) < copy_fi
    assert here[copy_fi + 1] == "# END SCRATCH FALLBACK CLEANUP"


def test_the_scratch_dir_render_is_unchanged_by_the_branch(tmp_path):
    """--scratch DIR on the LAMMPS script still puts DIR first and adds its cleanup after the fallback cleanup,
    outside the in-place branch (DIR and --no-scratch never meet in one script)."""
    _, job = render(tmp_path)
    chosen = str(tmp_path / "chosen")
    text = local_run.with_scratch(job, chosen, out=".log", finished="Total wall time:").split("\n")
    assert local_run.scratch_line(chosen) in text and local_run.NO_SCRATCH_LINE not in text
    end = text.index("# END SCRATCH FALLBACK CLEANUP")
    assert text[end + 1].startswith("# CHOSEN SCRATCH CLEANUP")


# -- mace submit, through mace_cli ------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["d12", "d3"])
def test_crystal_decks_take_no_scratch(tmp_path, kind):
    """Round 207: a CRYSTAL deck's script carries --no-scratch (NO_SCRATCH_GUARD); was refused before."""
    work, proc, fake = _submit(tmp_path, kind, ["--no-scratch"])
    assert proc.returncode == 0, _out(proc)
    lines = (work / "x.sh").read_text().split("\n")
    i = lines.index(local_run.SCRATCH_ANCHORS[0])
    assert lines[i + 1:i + 3] == list(local_run.NO_SCRATCH_GUARD) and REFUSAL not in _out(proc)
    assert fake.calls("sbatch") == []


@pytest.mark.parametrize("kind", ["d12", "pwi", "lmp"])
def test_scratch_here_is_a_folder_called_here(tmp_path, kind):
    """--scratch here puts ./here first in the scratch list for every code, as CRYSTAL did at 43ccc33f."""
    work, proc, _ = _submit(tmp_path, kind, ["--scratch", "here"])
    assert proc.returncode == 0, _out(proc)
    lines = next(iter(sorted(work.glob("*.sh")))).read_text().split("\n")
    assert local_run.scratch_line(str(work / "here")) in lines
    assert local_run.NO_SCRATCH_LINE not in lines


def test_qe_takes_no_scratch(tmp_path):
    work, proc, fake = _submit(tmp_path, "pwi", ["--no-scratch"])
    assert proc.returncode == 0, _out(proc)
    assert local_run.carries_scratch((work / "job.sh").read_text(), local_run.NO_SCRATCH)
    assert fake.calls("sbatch") == []


def test_lammps_submit_writes_the_in_place_script(tmp_path):
    work, proc, _ = _submit(tmp_path, "lmp", ["--no-scratch"])
    assert proc.returncode == 0, _out(proc)
    lines = (work / "job.sh").read_text().split("\n")
    assert lines[lines.index(local_run.NO_SCRATCH_ANCHOR) + 1] == local_run.NO_SCRATCH_LINE
    assert not any(l.startswith("MACE_SCRATCH_CHOSEN=") for l in lines)


@pytest.mark.parametrize("order", [("a.pwi", "b.lmp"), ("a.lmp", "b.pwi")], ids=["qe-first", "lammps-first"])
def test_a_mixed_batch_takes_it_whole(tmp_path, order):
    """A folder of a QE and a LAMMPS input: each script in its code's form (round 207; refused before)."""
    work, proc, fake = _submit(tmp_path, "pwi", ["--no-scratch"], names=order)
    assert proc.returncode == 0, _out(proc)
    scripts = {p.name: p.read_text().split("\n") for p in work.glob("*.sh")}
    qe, lmp = (scripts[n.rsplit(".", 1)[0] + ".sh"] for n in sorted(order, key=lambda n: n.endswith(".lmp")))
    assert qe[qe.index(local_run.SCRATCH_ANCHORS[0]) + 1] == local_run.NO_SCRATCH_LINE
    assert lmp[lmp.index(local_run.NO_SCRATCH_ANCHOR) + 1] == local_run.NO_SCRATCH_LINE
    assert fake.calls("sbatch") == []


@pytest.mark.parametrize("kind", ["d12", "lmp"])
def test_submit_refuses_no_scratch_with_scratch_dir(tmp_path, kind):
    work, proc, fake = _submit(tmp_path, kind, ["--no-scratch", "--scratch", ".mace_scratch"])
    assert proc.returncode == 2, _out(proc)
    assert f"Error: {BOTH}" in proc.stdout + proc.stderr
    assert sorted(work.glob("*.sh")) == [] and fake.calls("sbatch") == []


def test_submit_refuses_no_scratch_when_tracked(tmp_path):
    work, proc, fake = _submit(tmp_path, "lmp", ["--no-scratch", "--track"])
    assert proc.returncode == 2, _out(proc)
    assert local_run.NO_SCRATCH_TRACKED_REFUSAL in proc.stdout + proc.stderr
    assert fake.calls("sbatch") == []


def test_submit_help_names_the_flag():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    for argv in (["submit", "--help"], ["run", "--help"]):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], env=env, capture_output=True,
                           text=True, timeout=120, stdin=subprocess.DEVNULL)
        assert p.returncode == 0 and "--no-scratch" in p.stdout, argv
        assert "here:" not in p.stdout and "./here" not in p.stdout, argv


# -- mace run, through mace_cli ---------------------------------------------------------------------------------

def test_mace_run_takes_no_scratch_for_crystal_and_qe(tmp_path, monkeypatch):
    """mace run: check_scratch_generators passes CRYSTAL decks and QE inputs (round 207; refused before); the
    run itself is tests/test_fix_p456h_noscratch.py."""
    for kind in ("d12", "pwi"):
        work = tmp_path / kind
        work.mkdir()
        name = _inputs(kind, work)
        monkeypatch.chdir(work)
        decks = local_run.plan(local_run.collect_decks([name]), local_run.NO_SCRATCH)
        local_run.check_scratch_generators(decks, local_run.NO_SCRATCH)


def test_mace_run_refuses_no_scratch_with_scratch_dir(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    proc = _run(work, _inputs("lmp", work), "--no-scratch", "--scratch", ".mace_scratch")
    assert proc.returncode == 2, _out(proc)
    assert f"mace run: {BOTH}" in proc.stderr
    assert not (work / ".mace_local").exists()


def test_mace_run_scratch_here_is_a_folder(tmp_path, monkeypatch):
    """mace run --scratch here of a CRYSTAL deck: the steps of _main before the node check (the CRYSTAL module
    is not loadable here) take ./here as a folder, as at 43ccc33f."""
    work = tmp_path / "w"
    work.mkdir()
    _inputs("d12", work)
    monkeypatch.chdir(work)
    choice = local_run.scratch_choice("here", work)
    decks = local_run.plan(local_run.collect_decks(["x.d12"]), choice)
    local_run.check_scratch_generators(decks, choice)
    (deck,) = decks
    assert local_run.scratch_text(deck, choice) == (f"{work / 'here'}/{deck.scratch_subdir}/x "
                                                    "(first; then the job script's list)")


# -- GUI parity -------------------------------------------------------------------------------------------------

def _gui_selections(root):
    from mace.gui import submit as sub
    d = root / "p" / "decks"
    d.mkdir(parents=True)
    (d / "a.d12").write_text(SP_D12)
    lmp = root / "p" / "md"
    lmp.mkdir()
    _inputs("lmp", lmp)
    qe = root / "p" / "qe"
    qe.mkdir()
    _inputs("pwi", qe)
    # mace/gui/submit.selection takes CRYSTAL decks in this tree; a LAMMPS or QE selection is built as it will be
    return (sub.selection(root, [d]), sub.Selection(lmp, ["job.lmp"], [lmp / "job.lmp"], False),
            sub.Selection(qe, ["job.pwi"], [qe / "job.pwi"], False))


def test_the_gui_passes_no_scratch_as_the_cli_does(tmp_path):
    """The dialog's "No scratch folder" choice is `--no-scratch` on both routes for a LAMMPS input (CRYSTAL decks
    and QE inputs take it too since round 207: tests/test_fix_p456h_noscratch.py), refused with a Scratch
    directory or on a tracked SLURM route as the CLI refuses it."""
    from mace.gui import submit as sub
    crystal, lmp, qe = _gui_selections(tmp_path)
    assert sub.no_scratch_why(crystal) == "" and sub.no_scratch_why(qe) == ""
    assert sub.no_scratch_why(lmp) == ""
    (c,) = sub.build_commands(tmp_path, "slurm", lmp, {"no_scratch": True})
    assert c.argv == ["submit", "--no-scratch", "job.lmp"]
    (c,) = sub.build_commands(tmp_path, "local", lmp, {"cores": 2, "no_scratch": True}, dry_run=True)
    assert c.argv == ["run", "-n", "2", "--no-scratch", "--dry-run", "job.lmp"]
    (c,) = sub.build_commands(tmp_path, "slurm", lmp, {"no_scratch": False})
    assert c.argv == ["submit", "job.lmp"]
    for where in ("slurm", "local"):
        with pytest.raises(sub.SubmitError) as e:
            sub.build_commands(tmp_path, where, lmp, {"no_scratch": True, "scratch": ".mace_scratch"})
        assert str(e.value) == BOTH
    with pytest.raises(sub.SubmitError) as e:
        sub.build_commands(tmp_path, "slurm", lmp, {"no_scratch": True, "managed": True})
    assert str(e.value) == local_run.NO_SCRATCH_TRACKED_REFUSAL


def test_the_gui_scratch_field_takes_here_as_a_folder(tmp_path):
    from mace.gui.submit import _scratch
    assert _scratch({"scratch": "here"}, tmp_path) == str(tmp_path / "here")
    assert _scratch({"scratch": "./here"}, tmp_path) == str(tmp_path / "here")


def test_the_dialog_offers_the_choice_grayed_with_the_reason():
    """The Submit/Run dialog's choice: a checkbox sent as options.no_scratch, disabled with the server's reason
    (the preview's no_scratch_why) and the Scratch directory field disabled while it is ticked."""
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "submit_dialog.js").read_text()
    assert "<span>No scratch folder</span>" in js and 'data-o="no_scratch"' in js
    assert "no_scratch_why" in js and 'data-part="no-scratch-why"' in js
    assert "./here" not in js and "--scratch here" not in js
