"""mace run / mace submit --scratch DIR (decision 29, P5-D).

The flag puts a chosen directory (an absolute path, or .mace_scratch: the deck
folder's) first in the job script's SCRATCH GUARD list. The generators are not
changed for it: the job script is generated exactly as without the flag, and
two blocks go into the written <job>.sh after their anchor lines (the $TMPDIR
candidate and the end of the fallback cleanup), which is then stamped again.
Nothing reaches the generator or the environment, so a job script generated
without the flag keeps its bytes whatever the parent environment holds. After a
normal end the per-deck directory MACE made under the chosen directory is
removed with its empty parents, never the chosen directory itself. The tracked
routes (--track, --progress, --progress-plan) refuse the flag in 1.1.7, and a
generator or reused script that cannot carry it stops the submission (exit 2)
before anything is submitted."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import REPO_ROOT
from corpus_golden import item_04
from corpus_golden.run import _child_env
from fake_slurm import FakeSlurm
from test_array_default_path_golden import BAND_D3, SP_D12
from test_scratch_guard import DECK, NO_HPCC_USER, ROOT_USER, _run, _stub
from test_site_jobscript import PROP, SCF, _deck, _env, _mace, _template_output

from mace.submission import job_script_age, local_run, site
from mace.utils import folder_settings


@pytest.fixture(autouse=True)
def _keep_the_folder_discovery_start(monkeypatch):
    """crystal.main() runs in process here and calls site.use_folder(<the decks' folder>), which sets
    folder_settings.DISCOVERY_START for the rest of the process; restore it after each test so a later
    file on the same worker (test_folder_settings.py) finds the folder file from its own working folder."""
    monkeypatch.setattr(folder_settings, "DISCOVERY_START", folder_settings.DISCOVERY_START)

TEMPLATES = {"scf": SCF, "prop": PROP}
SUFFIX = {"scf": "/crys23", "prop": "/crys23/prop"}
TMPDIR_LINE = '[ -n "$TMPDIR" ] && MACE_SCRATCH_TRY+=("$TMPDIR$MACE_SCRATCH_SUFFIX")'
PREPEND = ('MACE_SCRATCH_TRY=("$MACE_SCRATCH_CHOSEN$MACE_SCRATCH_SUFFIX" "${MACE_SCRATCH_TRY[@]}"); '
           'MACE_SCRATCH_WANTED=$MACE_SCRATCH_CHOSEN$MACE_SCRATCH_SUFFIX')
END_FALLBACK = "# END SCRATCH FALLBACK CLEANUP"
CLEANUP = [
    "# CHOSEN SCRATCH CLEANUP (--scratch): after a normal end, the per-deck directory MACE made under the",
    "# chosen directory is removed with its empty parents, never the chosen directory itself.",
    'if [ "$scratch" = "$MACE_SCRATCH_WANTED" ]; then',
    '  if grep -q "EEEEEEEEEE TERMINATION" "$DIR/$JOB.out" 2>/dev/null; then',
    '    rm -rf "$scratch/$JOB"',
    "    MACE_D=$scratch",
    '    while [ "$MACE_D" != "$MACE_SCRATCH_STOP" ] && [ "$MACE_D" != "/" ] && rmdir "$MACE_D" 2>/dev/null; '
    'do MACE_D=$(dirname "$MACE_D"); done',
    '    echo "scratch: removed $scratch/$JOB after the run (--scratch)" | tee -a "$DIR/$JOB.out"',
    "  else",
    '    echo "scratch: kept $scratch/$JOB, as the run did not reach its normal end (remove it by hand once no '
    'restart needs it)" | tee -a "$DIR/$JOB.out"',
    "  fi",
    "fi",
]
# variables a parent shell may hold; none of them may reach a job script
STRAY = {"MACE_SCRATCH_FIRST": "/x", "MACE_SCRATCH_CHOSEN": "/y", "MACE_SCRATCH": "/z", "SCRATCH_CHOICE": "/w"}
TRACKED = "--scratch is not applied to tracked submissions in this release"


def _hook(choice):
    first = ("MACE_SCRATCH_CHOSEN=$DIR/.mace_scratch; MACE_SCRATCH_STOP=$DIR" if choice == ".mace_scratch"
             else f"MACE_SCRATCH_CHOSEN={choice}; MACE_SCRATCH_STOP={choice}")
    return [first, PREPEND]


def _render(gen, cwd, job, *args, env=None):
    """Run a generator as crystal.py runs it (`bash <gen> <job> 100`); a further
    argument is the --scratch choice, written into the script as mace submit
    writes it (local_run.add_scratch)."""
    cwd.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["bash", str(gen), job, *args[:1]], cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    if args[1:] and args[1]:
        local_run.add_scratch(cwd / f"{job}.sh", args[1])
    return (cwd / f"{job}.sh").read_bytes()


def _without_hooks(text, choice):
    """The flagged script with the hook lines and the checksum line taken out."""
    lines = text.splitlines()
    j = lines.index(END_FALLBACK)
    assert lines[j + 1:j + 1 + len(CLEANUP)] == CLEANUP
    del lines[j + 1:j + 1 + len(CLEANUP)]
    i = lines.index(TMPDIR_LINE)
    assert lines[i + 1:i + 3] == _hook(choice)
    del lines[i + 1:i + 3]
    return [l for l in lines if not l.startswith("# MACE-generated; cksum")]


def _fake_crystal(tmp):
    """EBROOTCRYSTAL and mpirun stand-ins, so mace run --dry-run passes its node check."""
    for exe in ("cry/bin/Pcrystal", "cry/bin/Pproperties", "bin/mpirun"):
        p = tmp / exe
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    return {"EBROOTCRYSTAL": str(tmp / "cry")}, str(tmp / "bin")


def _run_env(tmp, **extra):
    env_extra, bindir = _fake_crystal(tmp)
    env = _env(tmp, **env_extra, **extra)
    env["PATH"] = bindir + ":" + env["PATH"]
    return env


# ---------------------------------------------------------------- 1. no flag: the bytes of today

def _fixture_env(tmp, fixture):
    """The subprocess environment of golden item 4's site setup ``fixture``."""
    work = tmp / "work"
    work.mkdir(parents=True, exist_ok=True)
    ctx = SimpleNamespace(env=_child_env(work, tmp / "mpl", item_04.ENV), workdir=str(work))
    env, _fake = item_04._setup(ctx, fixture)
    return env


@pytest.mark.parametrize("kind", ["scf", "prop"])
@pytest.mark.parametrize("fixture", item_04.FIXTURES)
def test_no_flag_render_ignores_the_environment_and_the_site_keeps_both_anchors(tmp_path, fixture, kind):
    env = _fixture_env(tmp_path, fixture)
    code = ("import sys; from pathlib import Path; from mace.submission import site; "
            "print(site.generator_for(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), out=lambda t: None)[0])")
    gen = subprocess.run([sys.executable, "-c", code, str(TEMPLATES[kind]), kind, str(tmp_path)], env=env,
                         cwd=str(REPO_ROOT), capture_output=True, text=True, check=True).stdout.strip()
    plain = _render(gen, tmp_path / "a", "m", "100", env=env)
    assert _render(gen, tmp_path / "b", "m", "100", env={**env, **STRAY}) == plain
    assert _render(gen, tmp_path / "c", "m", "100", "", env=env) == plain     # an empty choice is no flag
    # the generator takes no choice: a third argument changes nothing
    r = subprocess.run(["bash", gen, "m", "100", "/x/y"], cwd=tmp_path / "c", env=env, capture_output=True)
    assert r.returncode == 0 and (tmp_path / "c" / "m.sh").read_bytes() == plain
    assert b"MACE_SCRATCH_CHOSEN" not in plain and b"CHOSEN SCRATCH CLEANUP" not in plain
    # the site rewrite (every item-4 setup) keeps each anchor once, so each block goes where it belongs
    for choice in (".mace_scratch", "/x/y"):
        text = _render(gen, tmp_path / "d", "m", "100", choice, env=env).decode()
        lines = text.splitlines()
        i = lines.index(TMPDIR_LINE)
        assert lines[i + 1:i + 3] == _hook(choice)
        j = lines.index(END_FALLBACK)
        assert lines[j + 1:j + 1 + len(CLEANUP)] == CLEANUP
        assert sum(l.startswith("MACE_SCRATCH_CHOSEN=") for l in lines) == 1 and lines.count(PREPEND) == 1
        assert lines.count(CLEANUP[0]) == 1
        assert _without_hooks(text, choice) == [l for l in plain.decode().splitlines()
                                                if not l.startswith("# MACE-generated; cksum")]


def test_no_flag_cli_scripts_ignore_the_environment(tmp_path, monkeypatch):
    env = _env(tmp_path, **STRAY)
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    _deck(d, "m_band.d3", BAND_D3)
    for name, tmpl in (("m.d12", SCF), ("m_band.d3", PROP)):
        p = _mace(d, env, "submit", "--nosubmit", name)
        assert p.returncode == 0, p.stdout + p.stderr
        stem = Path(name).stem
        assert (d / f"{stem}.sh").read_bytes() == _template_output(tmp_path, tmpl, stem)
    # array
    fake = FakeSlurm(tmp_path / "fs")
    aenv = _env(tmp_path, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
                FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME="dev-amd20.hpcc.msu.edu", **STRAY)
    a = tmp_path / "arr"
    for n in ("a", "b"):
        _deck(a, f"{n}.d12", SP_D12)
    p = _mace(tmp_path, aenv, "submit", "--array", "arr")
    assert p.returncode == 0, p.stdout + p.stderr
    for n in ("a", "b"):
        assert (a / f"{n}.sh").read_bytes() == _template_output(tmp_path, SCF, n)
    # mace run: the dry run and the local script
    r = _mace(d, _run_env(tmp_path, **STRAY), "run", "--dry-run", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "scratch $SCRATCH/crys23/m (resolved by the job script)" in r.stdout
    assert "first; then" not in r.stdout
    for k, v in STRAY.items():
        monkeypatch.setenv(k, v)
    for k in ("MACE_SLURM_ACCOUNT", "MACE_SLURM_PARTITION", "MACE_CRYSTAL_MODULE", "MODULEPATH", "LMOD_CMD",
              "MODULESHOME", "BASH_ENV", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-none"))
    monkeypatch.setenv("MACE_MODULES_NO_PROFILE", "1")
    monkeypatch.setenv("MACE_HOME", str(REPO_ROOT))
    site._MEMO.clear()
    script = local_run.generate_script(local_run.Deck(d / "m.d12"))
    twin = tmp_path / "twin_run" / ".mace_local"
    assert script.read_bytes() == _render(SCF, twin, "m")


# ---------------------------------------------------------------- 2. the hook text

@pytest.mark.parametrize("kind", ["scf", "prop"])
@pytest.mark.parametrize("choice", [".mace_scratch", "/x/y"])
def test_hook_text(tmp_path, kind, choice):
    text = _render(TEMPLATES[kind], tmp_path / "g", "m", "100", choice).decode()
    lines = text.splitlines()
    i = lines.index(TMPDIR_LINE)
    assert lines[i + 1:i + 3] == _hook(choice)
    assert lines[i + 3] == '[ -z "$SCRATCH" ] && echo "scratch: \\$SCRATCH is empty on $(hostname)"'
    j = lines.index(END_FALLBACK)
    assert lines[j + 1:j + 1 + len(CLEANUP)] == CLEANUP
    assert lines[j + 1 + len(CLEANUP):j + 3 + len(CLEANUP)] == ["", "# LOCAL RUN. mace run runs this script on "
                                                               "the node it is on, without SLURM,"]
    assert sum(l.startswith("MACE_SCRATCH_CHOSEN=") for l in lines) == 1 and lines.count(CLEANUP[0]) == 1
    assert subprocess.run(["bash", "-n", str(tmp_path / "g" / "m.sh")]).returncode == 0
    # stamped again: still a script MACE wrote and nobody changed (mace submit may write it again)
    assert lines[-1].startswith(job_script_age.MARKER_PREFIX)
    assert job_script_age.generated_unmodified(tmp_path / "g" / "m.sh")


def test_an_unstamped_script_stays_unstamped(tmp_path):
    script = tmp_path / "m.sh"
    script.write_text("#!/bin/bash\n" + "\n".join(local_run.SCRATCH_ANCHORS) + "\n")
    local_run.add_scratch(script, "/x/y")
    assert script.read_text().splitlines() == ["#!/bin/bash", TMPDIR_LINE, *_hook("/x/y"), END_FALLBACK,
                                               *CLEANUP]


@pytest.mark.parametrize("text,choice,why", [
    ("#!/bin/bash\necho old\n", "/x/y", "is not in it exactly once"),
    (TMPDIR_LINE + "\n" + END_FALLBACK + "\n" + END_FALLBACK + "\n", "/x/y", "is not in it exactly once"),
    (TMPDIR_LINE + "\nMACE_SCRATCH_CHOSEN=/a; MACE_SCRATCH_STOP=/a\n" + END_FALLBACK + "\n", "/x/y",
     "already names"),
    (TMPDIR_LINE + "\n" + END_FALLBACK + "\n", "rel/dir", "neither .mace_scratch nor an absolute directory"),
], ids=["no-anchor", "twice", "already", "relative"])
def test_add_scratch_refuses_and_writes_nothing(tmp_path, text, choice, why):
    script = tmp_path / "m.sh"
    script.write_text(text)
    with pytest.raises(ValueError, match=why):
        local_run.add_scratch(script, choice)
    assert script.read_text() == text


def _site_gen(tmp, kind, scratch):
    s = site.Site()
    s.scratch = scratch
    text = site.customize_generator_text(TEMPLATES[kind].read_text(), kind, s, None)[0]
    g = tmp / f"site_{kind}.sh"
    g.write_text(text)
    return g


@pytest.mark.skipif(ROOT_USER, reason="root writes through the read-only folders")
@pytest.mark.parametrize("kind", ["scf", "prop"])
def test_order_with_a_site_scratch(tmp_path, kind):
    ro = tmp_path / "ro"
    (ro / "site").mkdir(parents=True)
    g = _site_gen(tmp_path, kind, str(ro / "site"))
    submit = tmp_path / "submit"
    deck = "diamond.d12" if kind == "scf" else "diamond.d3"
    _deck(submit, deck, DECK)
    if kind == "prop":
        (submit / "diamond.f9").write_text("fort9\n")
    chosen = ro / "chosen"
    lines = _render(g, submit, "diamond", "100", str(chosen)).decode().splitlines()
    # in the text: today's candidates in today's order, the chosen one put in front after them
    adds = [i for i, l in enumerate(lines) if "MACE_SCRATCH_TRY+=(" in l]
    want = ['[ -n "$SCRATCH" ] && MACE_SCRATCH_TRY+=("$scratch")',
            f'  MACE_SCRATCH_TRY+=("$(readlink -f "{ro}/site")$MACE_SCRATCH_SUFFIX")',
            site.SCRATCH_LINES[1],
            '[ -n "$DIR" ] && MACE_SCRATCH_TRY+=("$DIR/.mace_scratch$MACE_SCRATCH_SUFFIX")', TMPDIR_LINE]
    assert [lines[i] for i in adds] == want
    assert lines.index(PREPEND) == adds[-1] + 2
    # in the job: every candidate unwritable, so the error line lists the order it tried
    # (/mnt/scratch/<user> is skipped: no such user there)
    (submit / ".mace_scratch").write_text("a file, so no directory can be made here\n")
    os.chmod(ro / "site", 0o555)
    os.chmod(ro, 0o555)
    try:
        r = _run(tmp_path, submit / "diamond.sh", {"SCRATCH": str(ro / "scr"), "TMPDIR": str(ro / "t"),
                                                    "USER": NO_HPCC_USER})
    finally:
        os.chmod(ro, 0o755)
        os.chmod(ro / "site", 0o755)
    sfx = SUFFIX[kind]
    tried = [f"{chosen}{sfx}", f"{ro}/scr{sfx}", f"{os.path.realpath(ro / 'site')}{sfx}",
             f"{submit}/.mace_scratch{sfx}", f"{ro}/t{sfx}"]
    assert r.returncode == 1, r.stdout
    assert f"tried: {' '.join(tried)}" in r.stdout, r.stdout


# ---------------------------------------------------------------- 3. the guard runs

def _job(tmp, choice, env_extra, kind="scf"):
    submit = tmp / "submit"
    _deck(submit, "diamond.d12", DECK)
    script = submit / "diamond.sh"
    _render(TEMPLATES[kind], submit, "diamond", "100", choice)
    return submit, script, _run(tmp, script, {"USER": NO_HPCC_USER, **env_extra})


@pytest.mark.parametrize("scratch", ["set", "empty"])
def test_the_job_runs_in_the_chosen_directory(tmp_path, scratch):
    chosen = tmp_path / "chosen"
    env = {"SCRATCH": str(tmp_path / "scr") if scratch == "set" else ""}
    (tmp_path / "scr").mkdir()
    submit, _script, r = _job(tmp_path, str(chosen), env)
    assert r.returncode == 0, r.stdout + r.stderr
    job_dir = f"{chosen}/crys23/diamond"
    assert _stub(submit, "diamond")["CWD"] == job_dir
    assert (submit / ".diamond.scratch").read_text().strip() == job_dir
    assert "instead of" not in r.stdout
    assert not (tmp_path / "scr" / "crys23").exists()


@pytest.mark.skipif(ROOT_USER, reason="root writes through the read-only folder")
def test_an_unwritable_chosen_directory_falls_back_to_todays_order(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o555)
    try:
        submit, _script, r = _job(tmp_path, str(ro / "chosen"), {"SCRATCH": str(tmp_path / "scr")})
    finally:
        os.chmod(ro, 0o755)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"scratch: cannot write to {ro}/chosen/crys23/diamond" in r.stdout
    assert _stub(submit, "diamond")["CWD"] == f"{tmp_path}/scr/crys23/diamond"
    assert (submit / ".diamond.scratch").read_text().strip() == f"{tmp_path}/scr/crys23/diamond"
    assert (tmp_path / "scr" / "crys23" / "diamond").is_dir()          # today's directory, kept as today


def test_the_token_runs_in_the_deck_folder(tmp_path):
    (tmp_path / "scr").mkdir()
    submit, _script, r = _job(tmp_path, ".mace_scratch", {"SCRATCH": str(tmp_path / "scr")})
    assert r.returncode == 0, r.stdout + r.stderr
    assert _stub(submit, "diamond")["CWD"] == f"{submit}/.mace_scratch/crys23/diamond"
    assert "instead of" not in r.stdout


# ---------------------------------------------------------------- 4. cleanup

def test_a_normal_end_removes_the_per_deck_directory_and_keeps_the_chosen_one(tmp_path):
    chosen = tmp_path / "chosen"
    (chosen / "mine").mkdir(parents=True)
    submit, _script, r = _job(tmp_path, str(chosen), {"SCRATCH": "", "STUB_ENDS": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (chosen / "crys23").exists()                  # the job folder and its empty parent
    assert (chosen / "mine").is_dir()
    note = f"scratch: removed {chosen}/crys23/diamond after the run (--scratch)"
    assert note in r.stdout and note in (submit / "diamond.out").read_text()


def test_a_shared_parent_is_kept(tmp_path):
    chosen = tmp_path / "chosen"
    (chosen / "crys23" / "other").mkdir(parents=True)
    _submit, _script, r = _job(tmp_path, str(chosen), {"SCRATCH": "", "STUB_ENDS": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (chosen / "crys23" / "diamond").exists() and (chosen / "crys23" / "other").is_dir()


def test_an_abnormal_end_keeps_it_with_a_note(tmp_path):
    chosen = tmp_path / "chosen"
    submit, _script, r = _job(tmp_path, str(chosen), {"SCRATCH": ""})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (chosen / "crys23" / "diamond").is_dir()
    note = f"scratch: kept {chosen}/crys23/diamond, as the run did not reach its normal end"
    assert note in r.stdout and note in (submit / "diamond.out").read_text()


def test_the_token_removes_the_empty_mace_scratch(tmp_path):
    (tmp_path / "scr").mkdir()
    submit, _script, r = _job(tmp_path, ".mace_scratch", {"SCRATCH": str(tmp_path / "scr"), "STUB_ENDS": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (submit / ".mace_scratch").exists()
    assert submit.is_dir()


# ---------------------------------------------------------------- 5. refusals

@pytest.mark.parametrize("value,expected", [(".mace_scratch", ".mace_scratch"), ("/x/y/", "/x/y"),
                                            ("/x/./y/../z", "/x/z"), ("rel/dir", "{cwd}/rel/dir"),
                                            ("~/s", "{home}/s")])
def test_scratch_choice_values(tmp_path, monkeypatch, value, expected):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    want = expected.format(cwd=tmp_path, home=tmp_path / "home")
    assert local_run.scratch_choice(value, tmp_path) == want


@pytest.mark.parametrize("value", ["", "/", "/..", "/a b", "/x/$HOME", "/x/{a}", "/x/a}", "/x/a;b", "/x/a'b",
                                   "/x/`id`", "/x/a\nb", "/x/" + "a" * 260])
def test_scratch_choice_refusals(tmp_path, value):
    with pytest.raises(local_run.Refusal) as e:
        local_run.scratch_choice(value, tmp_path)
    msg = str(e.value)
    assert msg.startswith("--scratch") and "\n" not in msg and len(msg) <= 200 and not msg.endswith(".")


def test_scratch_choice_refuses_a_file(tmp_path):
    (tmp_path / "f").write_text("x")
    with pytest.raises(local_run.Refusal, match="not a directory"):
        local_run.scratch_choice(str(tmp_path / "f"), tmp_path)


@pytest.mark.parametrize("command", ["submit", "run"])
def test_cli_refusals_exit_2_with_one_line(tmp_path, command):
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    args = ["--nosubmit"] if command == "submit" else ["--dry-run"]
    for value in ("", "/a b"):
        r = _mace(d, _run_env(tmp_path), command, *args, "--scratch", value, "m.d12")
        assert r.returncode == 2, r.stdout + r.stderr
        lines = [l for l in (r.stdout + r.stderr).splitlines() if "--scratch" in l]
        assert len(lines) == 1, r.stdout + r.stderr
        assert not (d / "m.sh").exists() and not (d / ".mace_local").exists()


@pytest.mark.parametrize("extra", [["--track"], ["--progress", "opt_sp"], ["--progress-plan", "plan.json"]])
def test_tracked_routes_refuse_the_flag(tmp_path, extra):
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    r = _mace(d, _env(tmp_path), "submit", "--nosubmit", "--scratch", "/x/y", *extra, "m.d12")
    assert r.returncode == 2, r.stdout + r.stderr
    assert TRACKED in r.stdout + r.stderr
    assert sorted(f.name for f in d.iterdir()) == ["m.d12"]


def test_a_generator_without_the_hook_is_refused_before_anything_is_written(tmp_path, monkeypatch, capsys):
    from mace.submission import crystal
    old = tmp_path / "old_generator.sh"
    old.write_text("echo '#!/bin/bash' > $1.sh\necho 'echo old' >> $1.sh\n")
    monkeypatch.setattr(crystal, "_site_generator", lambda *a: old)
    monkeypatch.setattr(crystal, "_site_check", lambda: None)
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    monkeypatch.setattr(sys, "argv", ["crystal.py", str(d / "m.d12"), "--nosubmit", "--scratch", "/x/y"])
    with pytest.raises(SystemExit) as e:
        crystal.main()
    assert e.value.code == 2
    out = capsys.readouterr().out
    assert f"m.sh would be written by a generator that predates --scratch ({old}); nothing was submitted" in out
    assert not (d / "m.sh").exists()


@pytest.mark.parametrize("name,text", [("m.d12", SP_D12), ("m_band.d3", BAND_D3)], ids=["d12", "d3"])
def test_a_written_script_without_the_anchors_is_refused(tmp_path, monkeypatch, capsys, name, text):
    """The generator's text holds both anchors; the script it writes has neither."""
    from mace.submission import crystal, properties
    module = crystal if name.endswith(".d12") else properties
    odd = tmp_path / "odd_generator.sh"
    odd.write_text("echo '#!/bin/bash' > $1.sh\necho 'echo odd' >> $1.sh\nexit 0\n"
                   + "\n".join(local_run.SCRATCH_ANCHORS) + "\n")
    monkeypatch.setattr(module, "_site_generator", lambda *a: odd)
    monkeypatch.setattr(crystal, "_site_check", lambda: None)
    d = tmp_path / "decks"
    _deck(d, name, text)
    # main() changes into the deck folder and exits from there: monkeypatch puts the worker's folder back
    monkeypatch.chdir(os.getcwd())
    monkeypatch.setattr(sys, "argv", ["x.py", str(d / name), "--nosubmit", "--scratch", "/x/y"])
    with pytest.raises(SystemExit) as e:
        module.main()
    assert e.value.code == 2
    stem = Path(name).stem
    out = capsys.readouterr().out
    assert f"{stem}.sh was written by a generator that predates --scratch ({odd}); nothing was submitted" in out
    assert (d / f"{stem}.sh").read_text() == "#!/bin/bash\necho odd\n"


def test_mace_run_refuses_a_generator_without_the_anchors(tmp_path, monkeypatch):
    old = tmp_path / "old_generator.sh"
    old.write_text("echo '#!/bin/bash' > $1.sh\necho '# LOCAL RUN.' >> $1.sh\n")
    rt = SimpleNamespace(generators=lambda: {"scf": old, "prop": old}, SCRATCH_SUBDIR={"scf": "crys23"})
    monkeypatch.setattr(local_run, "_rt", lambda: rt)
    decks = _decks(tmp_path)[:1]
    with pytest.raises(local_run.Refusal, match=r"m\.sh would be written by a generator that predates "
                                                r"--scratch \(.*old_generator\.sh\); nothing was run$"):
        local_run.check_scratch_generators(decks)
    monkeypatch.setattr(local_run, "_site_mod", lambda: SimpleNamespace(
        generator_for=lambda g, k, d: (g, lambda: None, None)))
    with pytest.raises(RuntimeError, match="was written by a generator that predates --scratch"):
        local_run.generate_script(decks[0], "/x/y")


def test_a_script_set_in_place_is_refused(tmp_path):
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    env = _env(tmp_path)
    r = _mace(d, env, "submit", "--nosubmit", "--walltime", "2:00:00", "m.d12")     # a customized generator
    assert r.returncode == 0, r.stdout + r.stderr
    r = _mace(d, env, "submit", "--nosubmit", "--walltime", "3:00:00", "--scratch", "/x/y", "m.d12")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "m.sh was not written again, so --scratch would not reach it" in r.stdout
    assert "MACE_SCRATCH_CHOSEN" not in (d / "m.sh").read_text()


# ---------------------------------------------------------------- 6. local_run

def _decks(tmp):
    a, b = tmp / "a" / "m.d12", tmp / "b" / "m.d12"
    for p in (a, b):
        _deck(p.parent, p.name, SP_D12)
    return [local_run.Deck(a), local_run.Deck(b)]


def test_clash_keys_follow_the_chosen_directory(tmp_path):
    with pytest.raises(local_run.Refusal, match=r"share the scratch directory \$SCRATCH/crys23/m; run them"):
        local_run.plan(_decks(tmp_path))
    with pytest.raises(local_run.Refusal, match="share the scratch directory /x/y/crys23/m; run them"):
        local_run.plan(_decks(tmp_path), "/x/y")
    assert len(local_run.plan(_decks(tmp_path), ".mace_scratch")) == 2       # each folder's own


def test_lock_names(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()
    deck = _decks(tmp_path)[:1]
    held = local_run.acquire_locks(deck, "host")
    held += local_run.acquire_locks(deck, "host", "/x/y")
    held += local_run.acquire_locks(deck, "host", ".mace_scratch")
    try:
        names = sorted(p.name for p in (tmp_path / "run" / f"mace-run-{os.getuid()}").iterdir())
        short = {r: hashlib.sha256(r.encode()).hexdigest()[:10] for r in ("/x/y", f"{tmp_path}/a/.mace_scratch")}
        assert names == sorted(["scf-m.lock", f"scf-m-{short['/x/y']}.lock",
                                f"scf-m-{short[str(tmp_path / 'a' / '.mace_scratch')]}.lock"])
        with pytest.raises(local_run.Refusal, match=r"another mace run has m \(/x/y/crys23/m\)"):
            local_run.acquire_locks(deck, "host", "/x/y")
    finally:
        for fd in held:
            os.close(fd)


def test_generate_script_with_the_flag(tmp_path, monkeypatch):
    for k in ("MACE_SLURM_ACCOUNT", "MACE_SLURM_PARTITION", "MACE_CRYSTAL_MODULE", "MODULEPATH", "LMOD_CMD",
              "MODULESHOME", "BASH_ENV", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-none"))
    monkeypatch.setenv("MACE_MODULES_NO_PROFILE", "1")
    monkeypatch.setenv("MACE_HOME", str(REPO_ROOT))
    site._MEMO.clear()
    _deck(tmp_path / "d", "m.d12", SP_D12)
    deck = local_run.Deck(tmp_path / "d" / "m.d12")
    lines = local_run.generate_script(deck, "/x/y").read_text().splitlines()
    assert lines[lines.index(TMPDIR_LINE) + 1:lines.index(TMPDIR_LINE) + 3] == _hook("/x/y")
    assert local_run.scratch_used(deck, None, "/x/y") == "/x/y/crys23/m (first; then the job script's list)"
    assert local_run.scratch_used(deck, None) == "$SCRATCH/crys23/m"


@pytest.mark.parametrize("value", ["/x/y", ".mace_scratch"])
def test_dry_run_text(tmp_path, value):
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    r = _mace(d, _run_env(tmp_path), "run", "--dry-run", "--scratch", value, "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    root = "/x/y" if value == "/x/y" else f"{d}/.mace_scratch"
    assert f"scratch {root}/crys23/m (first; then the job script's list)" in r.stdout
    assert not (d / ".mace_local").exists()


# ---------------------------------------------------------------- 7. through mace_cli

@pytest.mark.parametrize("name,text", [("m.d12", SP_D12), ("m_band.d3", BAND_D3)], ids=["d12", "d3"])
def test_submit_writes_the_hook(tmp_path, name, text):
    d = tmp_path / "decks"
    _deck(d, name, text)
    r = _mace(d, _env(tmp_path), "submit", "--scratch", ".mace_scratch", "--nosubmit", name)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = (d / (Path(name).stem + ".sh")).read_text().splitlines()
    assert lines[lines.index(TMPDIR_LINE) + 1:lines.index(TMPDIR_LINE) + 3] == _hook(".mace_scratch")
    assert lines.count(CLEANUP[0]) == 1


def test_array_scripts_carry_the_hook(tmp_path):
    fake = FakeSlurm(tmp_path / "fs")
    env = _env(tmp_path, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME="dev-amd20.hpcc.msu.edu")
    a = tmp_path / "arr"
    for n in ("a", "b"):
        _deck(a, f"{n}.d12", SP_D12)
    r = _mace(tmp_path, env, "submit", "--array", "--scratch", "rel/scr", "arr")
    assert r.returncode == 0, r.stdout + r.stderr
    for n in ("a", "b"):
        assert _hook(f"{tmp_path}/rel/scr")[0] in (a / f"{n}.sh").read_text().splitlines()


@pytest.mark.parametrize("command", ["submit", "run"])
def test_help_lists_the_flag(tmp_path, command):
    r = _mace(tmp_path, _env(tmp_path), command, "--help")
    assert r.returncode == 0 and "--scratch DIR" in r.stdout


def test_an_edited_script_is_refused_and_overwrite_sh_rewrites_it(tmp_path):
    d = tmp_path / "decks"
    _deck(d, "m.d12", SP_D12)
    env = _env(tmp_path)
    assert _mace(d, env, "submit", "--nosubmit", "m.d12").returncode == 0
    with open(d / "m.sh", "a") as fh:
        fh.write("# edited by hand\n")
    r = _mace(d, env, "submit", "--nosubmit", "--scratch", "/x/y", "m.d12")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "Error: --scratch would not reach 1 job script(s)" in r.stdout
    assert "MACE_SCRATCH_CHOSEN" not in (d / "m.sh").read_text()
    r = _mace(d, env, "submit", "--nosubmit", "--scratch", "/x/y", "--overwrite-sh", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _hook("/x/y")[0] in (d / "m.sh").read_text().splitlines()
    # and an unchanged MACE script is written again with the flag
    r = _mace(d, env, "submit", "--nosubmit", "--scratch", "/x/z", "m.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _hook("/x/z")[0] in (d / "m.sh").read_text().splitlines()
