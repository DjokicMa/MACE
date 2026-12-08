"""Site portability: the job scripts' fallback scratch directory is a site setting ([paths] scratch_fallback,
MACE_SCRATCH_FALLBACK) that the generator, `mace run`, `mace site check` and the OPT restart read through one
function (site.fallback_scratch); MSU HPCC's paths and host names stay in the files the allowlist names
(test_site_literals.py); and on a PBS site a reused job script's walltime and a job array's request are read
from its #PBS lines.

V2 sources: the built-in fallback directory is the shipped templates' own guard line, read from the files (never
typed here); the byte oracle is the template run by hand (test_site_jobscript._template_output); the PBS
walltime form is the PBS renderer's (pbs.duration_text); the PBS request is the generated script's own #PBS -l
lines. Every subprocess case runs the real mace_cli with an isolated site file; no SLURM or PBS tool is real."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import BAND_D3, OPT_D12, SP_D12
from test_scratch_guard import DECK, _run, _stub
from test_site_jobscript import PROP, SCF, _deck, _env, _mace, _template_output, _toml

from mace.submission import site

SUB = REPO_ROOT / "mace" / "submission"
GUARD_RE = re.compile(r'^if \[ -n "\$MACE_USER" \] && \[ -d "([^"]+)" \]; then$', re.M)
NO_FALLBACK = '# MACE: no fallback scratch directory ([paths] scratch_fallback = "")'


@pytest.fixture(autouse=True)
def _fresh():
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    yield
    site._MEMO.clear()
    site._SLURM_MEMO.clear()


def _template_fallback():
    """The fallback directory the three shipped scratch guards try, as the job scripts write it
    ($MACE_USER), read from the templates themselves."""
    found = {GUARD_RE.findall(p.read_text()).pop() for p in (SCF, PROP, SUB / "prelude.sh")}
    assert len(found) == 1, found
    return found.pop()


def _default_setting():
    """The built-in setting: the templates' directory with $USER (the job scripts' $MACE_USER)."""
    return _template_fallback().replace("$MACE_USER", "$USER")


def _guard_block(text):
    """(start, the three lines) of the template's fallback guard in ``text``."""
    lines = text.split("\n")
    i = next(i for i, l in enumerate(lines) if GUARD_RE.match(l))
    return i, lines[i:i + 3]


def _code_lines(text):
    return [l for l in text.splitlines() if not l.lstrip().startswith("#")]


# ---------------------------------------------------------------- 1. the ratchet
def test_the_msu_literal_ratchet_holds_and_catches_a_new_one(tmp_path):
    from test_site_literals import MSU_ALLOWED, msu_literal_problems
    assert msu_literal_problems() == []
    # a new module with an MSU path in a string fails; the same path in a comment is a note, not a setting
    mod = tmp_path / "mace" / "new_module.py"
    mod.parent.mkdir()
    mod.write_text('# measured on /mnt/scratch/x\nROOT = "/mnt/scratch/x"\n')
    problems = msu_literal_problems(tmp_path, ["mace/new_module.py"], allowed={})
    assert len(problems) == 1 and problems[0].startswith("mace/new_module.py: 1 "), problems
    mod.write_text('# measured on /mnt/scratch/x\n')
    assert msu_literal_problems(tmp_path, ["mace/new_module.py"], allowed={}) == []
    # a count above its entry, and an entry with nothing left, fail too
    mod.write_text('A = "/mnt/scratch/x"\nB = f"dev-amd20 {A}"\n')
    reason = "a generic probe list"
    assert msu_literal_problems(tmp_path, ["mace/new_module.py"], allowed={"mace/new_module.py": (2, reason)}) == []
    assert len(msu_literal_problems(tmp_path, ["mace/new_module.py"],
                                    allowed={"mace/new_module.py": (1, reason)})) == 1
    assert len(msu_literal_problems(tmp_path, [], allowed={"mace/new_module.py": (2, reason)})) == 1
    # every entry has its reason in words, never a planning path
    for rel, (n, why) in MSU_ALLOWED.items():
        assert n >= 1 and len(why.split()) >= 3 and ".planning" not in why and "/" not in why.split()[0], rel


# ---------------------------------------------------------------- 2. the one reader
def test_fallback_scratch_reads_the_setting(tmp_path):
    env = _env(tmp_path)                                                  # USER=tester
    assert site.load(env).scratch_fallback == _default_setting()
    assert site.DEFAULT_SCRATCH_FALLBACK == _default_setting()
    assert site.fallback_scratch(env=env) == _default_setting().replace("$USER", "tester")
    assert site.fallback_scratch(env=env, user="other") == _default_setting().replace("$USER", "other")
    assert site.fallback_scratch(env=dict(env, USER="", LOGNAME=""), user="") is None   # $USER and no user
    _toml(tmp_path, '[paths]\nscratch_fallback = "/work/$USER"\n')
    site._MEMO.clear()
    assert site.fallback_scratch(env=env) == "/work/tester"
    assert site.fallback_scratch(site.load(env), env) == "/work/tester"
    # the environment wins over the file, as MACE_SCRATCH_BASE does for [paths] scratch
    site._MEMO.clear()
    assert site.fallback_scratch(env=dict(env, MACE_SCRATCH_FALLBACK="/env/$USER/s")) == "/env/tester/s"
    _toml(tmp_path, '[paths]\nscratch_fallback = ""\n')
    site._MEMO.clear()
    assert site.load(env).scratch_fallback == "" and site.fallback_scratch(env=env) is None


@pytest.mark.parametrize("bad", ["/scratch/../etc", "/scratch/$(id)", "relative/dir", "/scratch;id"])
def test_an_invalid_fallback_generates_nothing(tmp_path, bad):
    _toml(tmp_path, "[paths]\nscratch_fallback = " + json.dumps(bad) + "\n")
    d = tmp_path / "decks"
    _deck(d, "m.d12")
    p = _mace(d, _env(tmp_path), "submit", "--nosubmit", "m.d12")
    assert p.returncode == 2 and "[paths] scratch_fallback" in p.stdout, p.stdout + p.stderr
    assert not (d / "m.sh").exists()


# ---------------------------------------------------------------- 3. the generated scripts
@pytest.mark.parametrize("kind", ["d12", "d3"])
@pytest.mark.parametrize("setting", [None, "/work/$USER", ""])
def test_generated_scripts(tmp_path, kind, setting):
    env = _env(tmp_path)
    if setting is not None:
        _toml(tmp_path, "[paths]\nscratch_fallback = " + json.dumps(setting) + "\n")
    d = tmp_path / "decks"
    name, text, tmpl = ("m.d12", SP_D12, SCF) if kind == "d12" else ("m_band.d3", BAND_D3, PROP)
    _deck(d, name, text)
    p = _mace(d, env, "submit", "--nosubmit", name)
    assert p.returncode == 0, p.stdout + p.stderr
    got = (d / (Path(name).stem + ".sh")).read_text()
    plain = _template_output(tmp_path, tmpl, Path(name).stem).decode()
    if setting is None:
        assert got == plain                                               # no setting: the template's bytes
        return
    i, block = _guard_block(plain)
    lines = plain.split("\n")
    if setting:
        new = ['if [ -n "$MACE_USER" ] && [ -d "/work/$MACE_USER" ]; then',
               '  MACE_SCRATCH_TRY+=("$(readlink -f "/work/$MACE_USER")$MACE_SCRATCH_SUFFIX")', "fi"]
    else:
        new = [NO_FALLBACK]
    assert block[2] == "fi"
    # only the guard changed, and with it the comment item naming the built-in directory (FIX-P3 F3-45: its
    # "1. <directory> resolved" line and the lines continuing it): it names the directory set in its place, or with
    # "" goes and the items after it are numbered from 1 (F456-134; FIX2-P456c, the common part's 5.3 (a): the old
    # expectation was the defect's form, an item list starting at "2."); the last line (the cksum of the lines
    # above it) follows them
    k = next(j for j, l in enumerate(lines) if l.startswith("#   1. ") and _default_setting() + " resolved" in l)
    e = k + 1
    while lines[e].startswith("#      "):
        e += 1
    assert k < e < i
    if setting:
        item, rest = [f"#   1. {setting} resolved - the [paths] scratch_fallback directory of this site;"], lines[e:i]
    else:
        item = []
        rest = [l.replace("#   2. ", "#   1. ").replace("#   3. ", "#   2. ") for l in lines[e:i]]
    body = "\n".join(lines[:k] + item + rest + new + lines[i + 3:])
    assert got.rstrip("\n").rpartition("\n")[0] == body.rstrip("\n").rpartition("\n")[0]
    from mace.submission.job_script_age import generated_unmodified
    assert generated_unmodified(d / (Path(name).stem + ".sh"))
    # no non-comment line names the built-in directory (the templates' comments record where it was measured)
    root = _template_fallback().split("$")[0].rstrip("/")
    assert not [l for l in _code_lines(got) if root in l]
    assert subprocess.run(["bash", "-n"], input=got, text=True).returncode == 0


def test_set_fallback_and_scratch_together_keep_their_order(tmp_path):
    env = _env(tmp_path)
    _toml(tmp_path, '[paths]\nscratch = "/scratch/$USER"\nscratch_fallback = ""\n')
    d = tmp_path / "decks"
    _deck(d, "m.d12")
    assert _mace(d, env, "submit", "--nosubmit", "m.d12").returncode == 0
    lines = (d / "m.sh").read_text().split("\n")
    i = lines.index('if [ -d "/scratch/$MACE_USER" ]; then')
    assert lines[i + 3] == NO_FALLBACK and lines[i + 4].startswith('[ -n "$DIR" ]')
    # applied twice: the same text (the rewrite is idempotent)
    s = site.Site()
    s.scratch, s.scratch_fallback = "/scratch/$USER", ""
    once = site.customize_generator_text(SCF.read_text(), "scf", s, None)[0]
    assert site.customize_generator_text(once, "scf", s, None)[0] == once


@pytest.mark.parametrize("template, code", [("submitqe.sh", "qe"), ("submitlammps.sh", "lammps")])
def test_the_shared_prelude_guard_is_rewritten_too(template, code):
    """QE's and LAMMPS's job scripts take the scratch guard from the shared prelude: the same rewrite."""
    text = site.expand_prelude((SUB / template).read_text(), generator=SUB / template)
    assert len(GUARD_RE.findall(text)) == 1
    for value, want in (("/work/$USER", 'if [ -n "$MACE_USER" ] && [ -d "/work/$MACE_USER" ]; then'),
                        ("", NO_FALLBACK)):
        s = site.Site()
        s.scratch_fallback = value
        new = site.customize_generator_text(text, "scf", s, None, code=code)[0]
        assert want in new.split("\n") and _template_fallback() not in new
    s = site.Site()
    assert site.customize_generator_text(text, "scf", s, None, code=code)[0].count(_template_fallback()) == 2


@pytest.mark.parametrize("setting", ["fb", ""])
def test_the_job_uses_the_fallback_it_was_given(tmp_path, setting):
    """$SCRATCH empty: the job runs in the fallback directory set, or, with "", skips straight to the submit
    directory's .mace_scratch."""
    (tmp_path / "fb" / "tester").mkdir(parents=True)
    s = site.Site()
    s.scratch_fallback = f"{tmp_path}/fb/$USER" if setting else ""
    gen = tmp_path / "gen.sh"
    gen.write_text(site.customize_generator_text(SCF.read_text(), "scf", s, None)[0])
    submit = tmp_path / "submit"
    submit.mkdir()
    (submit / "diamond.d12").write_text(DECK)
    subprocess.run(["bash", str(gen), "diamond"], cwd=submit, check=True, capture_output=True)
    script = submit / "diamond.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    r = _run(tmp_path, script, {"SCRATCH": "", "USER": "tester"})
    want = (f"{os.path.realpath(tmp_path / 'fb' / 'tester')}/crys23/diamond" if setting
            else f"{submit}/.mace_scratch/crys23/diamond")
    assert _stub(submit, "diamond").get("CWD") == want, r.stdout + r.stderr
    assert (submit / ".diamond.scratch").read_text().strip() == want


# ---------------------------------------------------------------- 4. the readers agree
def _reader_env(tmp_path, monkeypatch, setting):
    for k in list(os.environ):
        if k.startswith(("MACE_SLURM_", "MACE_SCRATCH", "MACE_SITE", "SLURM_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("SCRATCH", raising=False)
    monkeypatch.setenv("USER", "tester")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("MACE_SITE_GROUP_CONFIG", "none")
    if setting is not None:
        _toml(tmp_path, "[paths]\nscratch_fallback = " + json.dumps(setting) + "\n")
    site._MEMO.clear()
    return dict(os.environ)


def test_the_four_readers_name_the_set_directory(tmp_path, monkeypatch):
    from mace.recovery import opt_restart
    from mace.submission import local_run, site_check
    fb = tmp_path / "fb" / "tester"
    fb.mkdir(parents=True)
    env = _reader_env(tmp_path, monkeypatch, f"{tmp_path}/fb/$USER")
    assert local_run.claim_dir() == fb / ".mace_run"
    assert opt_restart.default_scratch() == str(fb.resolve())
    item = site_check._scratch_item(site.load(env), env)
    assert item["status"] == "ok" and item["detail"].startswith(f"[paths] scratch_fallback: {fb} is writable"), item
    assert site.scratch_order(site.load(env)) == ["$SCRATCH", f"{tmp_path}/fb/$USER", "the submit directory",
                                                   "$TMPDIR"]
    # the recovery rebuilds an empty $SCRATCH from the same directory
    script = "export JOB=mat_opt\nexport scratch=$SCRATCH/crys23\n"
    monkeypatch.setenv("SCRATCH", "")
    assert opt_restart.job_scratch_dir(script, "mat_opt") == fb.resolve() / "crys23" / "mat_opt"


def test_with_no_fallback_no_reader_tries_one(tmp_path, monkeypatch):
    from mace.recovery import opt_restart
    from mace.submission import local_run, site_check
    env = _reader_env(tmp_path, monkeypatch, "")
    want = _template_fallback().replace("$MACE_USER", "tester")
    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: p == want or real_isdir(p))
    assert local_run.claim_dir() is None
    assert opt_restart.default_scratch() is None
    assert site_check._scratch_item(site.load(env), env)["status"] == "warn"
    assert site.scratch_order(site.load(env)) == ["$SCRATCH", "the submit directory", "$TMPDIR"]


def test_the_default_candidate_keeps_its_label(tmp_path, monkeypatch):
    from mace.submission import site_check
    env = _reader_env(tmp_path, monkeypatch, None)
    want = _template_fallback().replace("$MACE_USER", "tester")
    real_isdir, real_access = os.path.isdir, os.access
    monkeypatch.setattr(os.path, "isdir", lambda p: p == want or real_isdir(p))
    monkeypatch.setattr(os, "access", lambda p, m: p == want or real_access(p, m))
    item = site_check._scratch_item(site.load(env), env)
    assert item["detail"] == f"{_default_setting()}: {want} is writable here (compute nodes may differ)", item
    assert site.scratch_order(site.load(env)) == ["$SCRATCH", _default_setting(), "the submit directory", "$TMPDIR"]


# ---------------------------------------------------------------- 5. mace site
def test_site_show_init_and_set(tmp_path):
    env = _env(tmp_path)
    r = _mace(tmp_path, env, "site", "--init")
    assert r.returncode == 0, r.stdout + r.stderr
    text = (tmp_path / "xdg" / "mace" / "site.toml").read_text()
    block = text.split("[paths]\n", 1)[1].split("\n[", 1)[0].splitlines()
    assert block[0].startswith("# scratch = ") and block[1].startswith('# scratch_fallback = "/work/$USER"'), block
    assert f"built-in: {_default_setting()}" in block[1] and '"" = none' in block[1]
    r = _mace(tmp_path, env, "site", "set", "paths.scratch_fallback", "/work/$USER")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Set [paths] scratch_fallback = \"/work/$USER\"" in r.stdout and "Now: /work/$USER  (site.toml)" in r.stdout
    r = _mace(tmp_path, dict(env, MACE_SCRATCH_FALLBACK="/env/$USER"), "site", "set", "paths.scratch_fallback",
              "/work/$USER")
    assert "Note: MACE_SCRATCH_FALLBACK=/env/$USER is set in this shell and wins over site.toml" in r.stdout
    r = _mace(tmp_path, env, "site", "--json")
    d = json.loads(r.stdout)
    (paths,) = [t for t in d["tables"] if t["table"] == "paths"]
    (key,) = [k for k in paths["keys"] if k["key"] == "scratch_fallback"]
    assert key["set"] and key["value"] == "/work/$USER" and key["source"] != "built-in", key
    assert d["scratch"]["order"] == ["$SCRATCH", "/work/$USER", "the submit directory", "$TMPDIR"]
    assert d["scratch"]["fallback"] == {"value": "/work/$USER", "source": key["source"], "origin": key["origin"]}
    r = _mace(tmp_path, env, "site")
    assert "Scratch:     $SCRATCH, then /work/$USER, then the submit directory, then $TMPDIR  (" in r.stdout


# ---------------------------------------------------------------- routes: GUI, MCP, workflow
def _slurm_env(tmp_path, site_text):
    fake = FakeSlurm(tmp_path / "fs")
    # the test hooks keep the fake SLURM's variables in the GUI's and MCP's submit environment
    env = _env(tmp_path, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME="login1.cluster.example.edu",
               MACE_GUI_TEST_HOOKS="1")
    _toml(tmp_path, site_text)
    return fake, env


def _has_set_guard(script):
    return 'if [ -n "$MACE_USER" ] && [ -d "/work/$MACE_USER" ]; then' in script.split("\n")


def test_gui_submit_writes_the_same_guard(tmp_path):
    from mace.gui import clirun
    from mace.gui import submit as gsub
    fake, env = _slurm_env(tmp_path, '[paths]\nscratch_fallback = "/work/$USER"\n')
    root = tmp_path / "root"
    _deck(root / "d", "m.d12")
    sel = gsub.selection(root, [root / "d" / "m.d12"])
    (cmd,) = gsub.build_commands(root, "slurm", sel, {})
    r = clirun.run(gsub.mace_argv(*cmd.argv), sel.cwd, None, env=gsub.submit_env(env), timeout=300)
    assert r.returncode == 0, r.log[-3000:]
    (call,) = fake.calls("sbatch")
    assert _has_set_guard(call["script_text"])


def test_mcp_job_submit_writes_the_same_guard(tmp_path):
    from test_mcp_server import Client
    fake, env = _slurm_env(tmp_path, '[paths]\nscratch_fallback = "/work/$USER"\n')
    root = tmp_path / "root"
    _deck(root / "d", "m.d12")
    c = Client(root, "--transport", "builtin", env=env)
    c.initialize()
    try:
        r = c.call("job_submit", {"paths": ["d"], "confirm": True})
        assert not r["isError"], r["content"][0]["text"]
    finally:
        assert c.close() == 0
    (call,) = fake.calls("sbatch")
    assert _has_set_guard(call["script_text"])


def test_workflow_plan_scripts_carry_the_setting(tmp_path):
    fake, env = _slurm_env(tmp_path, '[paths]\nscratch_fallback = "/work/$USER"\n')
    root = tmp_path / "wf"
    _deck(root, "m.d12", OPT_D12)
    (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["m.d12"]},
                                                "template": "opt_sp"}))
    p = _mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    w = json.loads(p.stdout)
    copies = [c for c in root.rglob("workflow_scripts/submitcrystal23*.sh")]
    assert copies and all(_has_set_guard(c.read_text()) for c in copies), copies
    p = _mace(root, env, "submit", "--progress-plan", w["plan_file"], "m.d12")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    (call,) = fake.calls("sbatch")
    assert _has_set_guard(call["script_text"])


# ---------------------------------------------------------------- part B: PBS scripts MACE wrote
PBS_SITE = '[scheduler]\nbackend = "pbs"\npbs_variant = "openpbs"\n'


def _pbs_script(tmp_path, site_text=PBS_SITE, name="m"):
    from test_scheduler_pbs import _deck as pbs_deck, _env as pbs_env, _mace as pbs_mace
    env = pbs_env(tmp_path, site_text=site_text)
    d = tmp_path / "d"
    if not (d / f"{name}.d12").exists():
        pbs_deck(d, name)
    r = pbs_mace(d, env, "submit", "--nosubmit", f"{name}.d12")
    assert r.returncode == 0, r.stdout + r.stderr
    return env, d, d / f"{name}.sh"


def _pbs_l(text):
    return re.findall(r"^#PBS -l (\S+)$", text, re.M)


def test_set_in_place_sets_a_pbs_walltime_and_refuses_an_exclusion(tmp_path):
    from mace.submission import job_script_age as age
    from mace.submission.scheduler import pbs
    env, d, sh = _pbs_script(tmp_path)
    before = sh.read_text()
    assert age.generated_unmodified(sh) and "#SBATCH" not in before
    want = f"walltime={pbs.duration_text(site.parse_walltime('2:00:00'))}"
    assert want not in _pbs_l(before)
    age.set_in_place(sh, walltime="2:00:00")
    after = sh.read_text()
    assert [l for l in _pbs_l(after) if l.startswith("walltime=")] == [want], _pbs_l(after)
    assert [l for l in _pbs_l(after) if not l.startswith("walltime=")] == \
        [l for l in _pbs_l(before) if not l.startswith("walltime=")]                 # its cores and memory kept
    assert age.generated_unmodified(sh)                                             # stamped again
    # a node exclusion has no PBS form: refused with the PBS renderer's reason, the script left as it was
    with pytest.raises(site.SiteConfigError) as exc:
        age.set_in_place(sh, walltime="3:00:00", exclude="node-[1-2]")
    assert pbs._refusal("--exclude", "node-[1-2]", None) in str(exc.value)
    assert sh.read_text() == after


def test_submit_walltime_keeps_a_pbs_scripts_own_size(tmp_path):
    """A PBS script written with other cores than the plain template's (a plan's, -i): --walltime sets its
    #PBS -l walltime and keeps its select line, as on SLURM."""
    env, d, sh = _pbs_script(tmp_path, PBS_SITE + "[resources]\nntasks = 8\n")
    own = [l for l in _pbs_l(sh.read_text()) if l.startswith("select=")]
    (tmp_path / "site.toml").write_text(PBS_SITE)                    # the plain template now asks for more
    from test_scheduler_pbs import _mace as pbs_mace
    r = pbs_mace(d, env, "submit", "--nosubmit", "--walltime", "2:00:00", "m.d12")
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "keeps its cores and memory" in out, out
    from mace.submission.scheduler import pbs
    lines = _pbs_l(sh.read_text())
    assert [l for l in lines if l.startswith("select=")] == own, lines
    assert f"walltime={pbs.duration_text(site.parse_walltime('2:00:00'))}" in lines, lines


def test_array_summary_shows_the_pbs_request(tmp_path):
    from test_scheduler_pbs import _deck as pbs_deck, _env as pbs_env, _mace as pbs_mace
    env = pbs_env(tmp_path, site_text=PBS_SITE)
    d = tmp_path / "d"
    for n in ("1_a", "2_b"):
        pbs_deck(d, n)
    r = pbs_mace(d, env, "submit", "--array", "--nosubmit", str(d))
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "(no #SBATCH request)" not in out
    request = _pbs_l((d / "1_a.sh").read_text())
    assert request == _pbs_l((d / "2_b.sh").read_text()) and any(l.startswith("select=") for l in request)
    (line,) = [l for l in out.splitlines() if "2 task(s), each " in l]
    shown = line.split("each ", 1)[1]
    assert all(f"-l {l}" in shown for l in request), (shown, request)
