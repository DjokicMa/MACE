"""docs/schedulers.md says what the code does: every key, backend name, default,
quoted refusal, job-script line and command of the page is checked against the
code here, so a renamed key, a changed text or a removed flag fails this file.

The page's job-script examples are rendered by MACE's own PBS renderer from a
small SLURM generator (``_GENERATOR``) and run with bash; its ``site.toml``
blocks are read by ``mace site --json``; its ``mace`` command lines are checked
against ``mace_cli <command> --help`` (subprocesses through ``mace_cli``, the
real invocation path). ASE-free.
"""
import json
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from helpers import mace_env, run_mace

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "schedulers.md"
FENCE = re.compile(r"^( *)```([a-z]*)\n(.*?)^\1```", re.M | re.S)

# the sections of the page, in this order
SECTIONS = ["Which scheduler MACE uses", "SLURM", "PBS Pro, OpenPBS and Torque", "The local queue (no scheduler)",
            "The compatibility block", "Settings that make MACE portable", "Checking a site", "What works where",
            "For developers: the test clusters"]

# The SLURM header the page's PBS examples are rendered from (the form of the templates' header lines,
# mace/submission/submitcrystal23.sh): 16 tasks on 2 nodes, 2 CPUs per task, 2 GB per CPU, a day, one partition.
_GENERATOR = """#!/bin/bash
echo '#!/bin/bash --login' > $1.sh
outfile="$1-%J.o"
echo '#SBATCH -J '$1 >> $1.sh
echo '#SBATCH -o '$outfile >> $1.sh
echo '#SBATCH --cpus-per-task=2' >> $1.sh
echo '#SBATCH --ntasks=16' >> $1.sh
echo '#SBATCH -N 2' >> $1.sh
echo '#SBATCH -t 1-00:00:00' >> $1.sh
echo '#SBATCH --mem-per-cpu=2G' >> $1.sh
echo '#SBATCH -p batch' >> $1.sh
echo 'export JOB='$1 >> $1.sh
echo 'mpirun -n "$SLURM_NTASKS" Pcrystal' >> $1.sh
"""

# the MACE_* environment variables the page may name: the overrides it documents and the opt-in test variables
ENV_ALLOWED = {"MACE_SCRATCH_FALLBACK", "MACE_TZ_BASIS_PATH", "MACE_DZ_BASIS_PATH", "MACE_BASIS_DIR",
               "MACE_LOCAL_QUEUE_DIR", "MACE_SLURM_SIF", "MACE_LOCAL_QUEUE_LIVE",
               "MACE_SLURM_ACCOUNT"}         # the account a PBS job script names (docs/cli.md, Site settings)


def _page():
    return PAGE.read_text(encoding="utf-8")


def _section(title):
    text = _page()
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert m, f"no section {title!r} in {PAGE.name}"
    return m.group(1)


def _prose(text):
    """The page without its fenced blocks (inline code kept)."""
    return FENCE.sub("", text)


def _norm(text):
    return " ".join(text.replace("&lt;", "<").split())


def _quotes():
    """The page's quoted product texts: its blockquote lines (the HTML escape of "<" read back)."""
    return [_norm(m.group(1)) for m in re.finditer(r"^\s*> (.+)$", _prose(_page()), re.M)]


def _blocks(lang=None):
    return [textwrap.dedent(body) for _, kind, body in FENCE.findall(_page()) if lang is None or kind == lang]


def _sched():
    from mace.submission import scheduler
    return scheduler


def test_the_page_has_its_sections_in_order():
    heads = re.findall(r"^## (.+)$", _prose(_page()), re.M)
    assert heads == SECTIONS


# ------------------------------------------------------------------ (a) the keys, both ways
def _keys_named():
    """table.key for every `[table] key` and `[table.sub] key` the page names, in its prose and its toml blocks."""
    text = _page()
    named = {f"{t}.{k}" for t, k in re.findall(r"`\[([a-z_.]+)\]\s+([a-z_]+)", text)}
    named |= {f"{t}.{k}" for t, k in re.findall(r"`\[([a-z_.]+)\]`\s*\n?\s*`([a-z_]+)", text)}
    for body in _blocks("toml"):
        table = None
        for line in body.splitlines():
            h = re.match(r"^\[([a-z_.]+)\]", line)
            if h:
                table = h.group(1)
                continue
            kv = re.match(r"^([a-z_]+)\s*=", line)
            if kv and table:
                named.add(f"{table}.{kv.group(1)}")
    named |= set(re.findall(r"mace site (?:un)?set ((?:scheduler|paths|slurm|crystal|qe|lammps|mpi)[a-z_.]*)", text))
    return named


def test_every_key_the_page_names_is_a_site_key():
    from mace.submission import site_edit
    valid = set(site_edit.valid_keys())
    named = _keys_named()
    assert {"scheduler.backend", "scheduler.pbs_variant", "scheduler.none.cores", "paths.scratch_fallback"} <= named
    assert sorted(named - valid) == []


# the two PBS account keys (the page's "The account line")
PBS_ACCOUNT_KEYS = {"scheduler.pbs_account_directive", "scheduler.pbs_account_default"}


def test_every_scheduler_key_the_reader_takes_is_on_the_page():
    from mace.submission import site
    taken = {f"scheduler.{k}" for k in site.KNOWN["scheduler"] if k not in site.SUB_TABLES["scheduler"]}
    taken |= {f"scheduler.{sub}.{k}" for sub, keys in site.SUB_TABLES["scheduler"].items() for k in keys}
    assert PBS_ACCOUNT_KEYS <= taken
    assert taken == {k for k in _keys_named() if k.startswith("scheduler.")}


def test_the_pbs_account_keys_are_on_the_page():
    assert PBS_ACCOUNT_KEYS <= _keys_named()


# ------------------------------------------------------------------ (b) the backends and the auto order
def test_the_backend_table_names_every_choice():
    rows = re.findall(r"^\| `([a-z]+)` \| ", _section("Which scheduler MACE uses"), re.M)
    assert rows == _sched().choices()


def test_the_auto_order_is_the_registry_order():
    order = re.findall(r"^\d\. \*\*`([a-z]+)`\*\*", _section("Which scheduler MACE uses"), re.M)
    assert tuple(order) == _sched().names()


def test_the_login_node_rules(tmp_path):
    """The machines the page calls login or gateway nodes, and auto staying with slurm there."""
    from mace.submission.scheduler import none
    empty = tmp_path / "bin"
    empty.mkdir()
    base = {"PATH": str(empty), "MACE_HOSTNAME": "ws1.example.org", "MACE_SLURM_CONF_PATHS": str(tmp_path / "x"),
            "MACE_LOCAL_QUEUE_DIR": str(tmp_path / "q"), "HOME": str(tmp_path)}
    assert none.login_reason(base) is None
    assert none.login_reason(dict(base, MACE_HOSTNAME="login1.example.org"))
    assert none.login_reason(dict(base, MACE_HOSTNAME="gateway-01.example.org"))
    assert none.login_reason(dict(base, SLURM_CONF="/etc/slurm/slurm.conf"))
    conf = tmp_path / "slurm.conf"
    conf.write_text("")
    assert none.login_reason(dict(base, MACE_SLURM_CONF_PATHS=str(conf)))
    assert none.SLURM_CONF_PATHS == ("/etc/slurm/slurm.conf",)
    for tool in ("qsub", "qstat", "bsub", "sinfo"):
        d = tmp_path / f"t-{tool}"
        d.mkdir()
        (d / tool).write_text("#!/bin/sh\n")
        (d / tool).chmod(0o755)
        assert none.login_reason(dict(base, PATH=str(d))) == f"{tool} is on PATH"
    from mace.submission import site
    sched = _sched()
    assert sched.for_site(site.Site(), env=base).name == "none"
    assert sched.for_site(site.Site(), env=dict(base, MACE_HOSTNAME="login1.example.org")).name == "slurm"
    assert "sbatch could not be run" in (REPO / "mace/queue/budget.py").read_text()


# ------------------------------------------------------------------ (c) the quoted texts
def _render_error(header_lines, **site_attrs):
    from mace.submission import site
    from mace.submission.scheduler import pbs
    s = site.Site()
    for k, v in site_attrs.items():
        setattr(s, k, v)
    lines = ["echo '#!/bin/bash --login' > $1.sh", *[f"echo '#SBATCH {h}' >> $1.sh" for h in header_lines],
             "echo 'export JOB='$1 >> $1.sh"]
    with pytest.raises(site.SiteConfigError) as err:
        pbs.render(lines, site=s, variant="openpbs", changes=[], notes=[])
    return str(err.value)


def _gpu_refusal():
    from mace.submission import site
    from mace.submission.scheduler import pbs
    lines = ["echo '#!/bin/bash --login' > $1.sh", '  echo "#SBATCH --gpus=$MACE_GPUS" >> $1.sh',
             "echo 'export JOB='$1 >> $1.sh"]
    pbs.render(lines, site=site.Site(), variant="openpbs", changes=[], notes=[])
    m = re.search(r'echo "(ERROR: [^"]+)" >&2', "\n".join(lines))
    assert m, lines
    return m.group(1)


def _expected_quotes():
    from mace.cluster import views
    from mace.submission import site, site_check
    from mace.submission.scheduler import none, pbs
    nf = site.Site()
    nf.node_features = "milan"
    extra = site.Site()
    extra.extra = ["--gres=gpu:1"]
    partition = _render_error(["-p batch,long"])
    srun = _render_error(["--ntasks=1"], launcher="srun")
    head, tail = "this site's jobs go to PBS (PBS Pro / OpenPBS): ", "; nothing was generated"
    assert partition.startswith(head) and partition.endswith(tail) and srun.startswith(head) and srun.endswith(tail)
    return [
        none.LOGIN_REASON.format(reason="qsub is on PATH"),
        pbs.VARIANT_REASON.format(why="qstat is not on PATH"),
        pbs.WRAPPER_REASON,
        pbs._refusal("--qos", "normal", site.Site()),
        pbs._refusal("--constraint", "epyc", site.Site()),
        pbs._refusal("--constraint", "milan", nf),
        pbs._refusal("--exclude", "node-042", site.Site()),
        pbs._refusal("--gres", "gpu:1", extra),
        partition[len(head):-len(tail)],
        srun[len(head):-len(tail)],
        pbs.SLURM_SCRIPT_REASON.format(name="diamond.sh"),
        pbs.MIXED_SCRIPT_REASON.format(name="diamond.sh", lines="#SBATCH --exclude=node-042"),
        _gpu_refusal(),
        views.NO_SLURM,
        site_check.PBS_SKIP,
        site.PBS_NO_ACCOUNT_NOTE.format(why=""),
        pbs.TORQUE_PROJECT_REFUSAL,
        pbs.ACCOUNT_HINT,
        none.REASON.format(folder="/home/you/.cache/mace/queue/local-ws1"),
        site_check.PBS_PARTIAL.format(missing="qstat and qdel", verb="are"),
        site_check.NO_SLURM,
    ]


def test_every_quoted_refusal_is_the_codes_text():
    expected = [_norm(t) for t in _expected_quotes()]
    quotes = _quotes()
    assert [q for q in quotes if q not in expected] == []
    assert [e for e in expected if e not in quotes] == []


def test_the_quoted_error_is_the_one_mace_submit_prints():
    from mace.submission.scheduler import pbs
    shown = re.search(r"^Error: (this site's jobs go to PBS .*)$", _page(), re.M).group(1)
    assert shown == _render_error(["--qos=normal"])
    assert "this site's jobs go to PBS (PBS Pro / OpenPBS):" in _norm(_page())
    assert f"({pbs.LABELS['torque']}):" in _page()
    assert "nothing was generated" in _page()


def test_the_unknown_variant_reason_is_what_a_machine_without_qstat_gets(tmp_path):
    from mace.submission.scheduler import pbs
    assert pbs.detect_variant({"PATH": str(tmp_path)}) == (None, "qstat is not on PATH")


def test_the_other_texts_the_page_cites():
    from mace.gui import submit as gsub
    from mace.submission.scheduler import pbs
    text = _norm(_page())
    src = {p: (REPO / p).read_text() for p in ("mace/submission/scheduler/local.py", "mace/submission/site_check.py",
                                               "mace/submission/scheduler/pbs.py", "mace/queue/budget.py")}
    # the local queue's line after a submit (local.queued_line)
    assert "Queued on this machine (MACE's local queue, at most 8 cores at once); it asked for 32 cores and runs on " \
           "8" in text
    assert "Queued on this machine (MACE's local queue, at most {limit} core" in src["mace/submission/scheduler/local.py"]
    assert "; it asked for {asked} cores and runs on {limit}" in src["mace/submission/scheduler/local.py"]
    # mace site check's scheduler item
    assert '"sbatch, squeue and scontrol found"' in src["mace/submission/site_check.py"]
    assert "qsub, qstat and qdel found: PBS Pro / OpenPBS (pbs_version = 23.06.06); [scheduler] backend = " \
           "\"auto\" submits with PBS" in text
    assert pbs.LABELS["openpbs"] == "PBS Pro / OpenPBS" and pbs.PbsScheduler.label == "PBS"
    assert 'head = f"no {missing} here; qsub, qstat and qdel found"' in src["mace/submission/site_check.py"]
    assert 'f\'[scheduler] backend = "{conf.scheduler}" submits with PBS\'' in src["mace/submission/site_check.py"]
    assert "MACE's local queue runs jobs on this machine ([scheduler] backend = \"auto\"; at most 12 cores at once)" \
           in text
    assert "MACE's local queue runs jobs on this machine ([scheduler] backend = " in src["mace/submission/site_check.py"]
    assert '"; at most {limit} core' in src["mace/submission/site_check.py"]
    assert "mace site set scheduler.backend {n}" in src["mace/submission/site_check.py"]
    # job arrays on PBS
    assert "submit these decks without --array" in src["mace/submission/scheduler/pbs.py"]
    # the budget's texts on SLURM (said only there since FIX-P456h: F456-38)
    assert "(your SLURM limit could not be read; set [queue] limit " in src["mace/queue/budget.py"]
    assert "'unknown (squeue failed)'" in src["mace/queue/budget.py"]
    # mace site's and mace queue status's "Scheduler:" line on PBS and the local queue (F456-47 N1, N4): the
    # words of the page's backend table
    from mace.submission import site as site_mod
    assert "| `none` | MACE's local queue: the jobs run on this machine |" in _page()
    assert site_mod.scheduler_words(site_mod.Site(), "none") == "MACE's local queue: the jobs run on this machine"
    assert site_mod.scheduler_words(site_mod.Site(), "pbs") == "PBS" == pbs.PbsScheduler.label
    torque = site_mod.Site()
    torque.scheduler_pbs_variant = "torque"
    assert site_mod.scheduler_words(torque, "pbs") == "PBS (Torque)" and "(or \"(Torque):\")" in text
    assert 'print(f"Scheduler: {words}")' in src["mace/queue/budget.py"]
    assert "`mace queue status` names the scheduler and counts your queued jobs from its list." in text
    # the GUI's Submit dialog: its "Run on" words
    assert gsub.QUEUE_WORDS["none"][0] == "This machine's queue (MACE's local queue)"
    assert "This machine's queue (MACE's local queue)" in text
    assert "slurm" in gsub.QUEUE_WORDS and "pbs" not in gsub.QUEUE_WORDS       # PBS: the backend's label
    from mace.submission import scheduler
    assert scheduler.get("pbs").preview == "recorded" and "qsub" in scheduler.get("pbs").preview_launchers
    assert scheduler.get("none").preview == "local"


def test_the_states_and_job_ids():
    from mace.submission.scheduler import pbs
    para = _norm(re.search(r"The states are SLURM's words:(.*?)\n\n", _page(), re.S).group(1))
    stated = {}
    for letters, word in re.findall(r"((?:`[A-Z]`(?:, | and )?)+)(?: are)? ([A-Z][A-Z_]+)",
                                    para.split("A finished job", 1)[0]):
        for letter in re.findall(r"`([A-Z])`", letters):
            stated[letter] = word
    assert stated == pbs.STATE_MAP
    assert set(re.findall(r"`([A-Z])`", para.split("A finished job", 1)[1].split(")")[0])) == set(pbs.FINISHED)
    words = {w for codes in pbs.END_CODES.values() for w in codes.values()}
    assert words == {"TIMEOUT", "OUT_OF_MEMORY"} and all(w in para for w in words)
    assert pbs.state_of({"job_state": "F"}) == ("UNKNOWN", "")
    assert pbs.state_of({"job_state": "F", "Exit_status": "0"})[0] == "COMPLETED"
    assert pbs.state_of({"job_state": "F", "Exit_status": "3"})[0] == "FAILED"
    for printed, mace_id in (("1234.server", "1234"), ("1234[].server", "1234"), ("1234[5].server", "1234_5")):
        assert f"`{printed}`" in _page() and f"`{mace_id}`" in _page()
        assert pbs.mace_id(printed) == mace_id
    assert pbs.PbsScheduler().cancel_argv(["1234_5"]) == ["qdel", "1234[5]"]
    assert pbs.PbsScheduler().release_argv(["1234"])[0] == "qrls"


def test_the_variant_detection(tmp_path):
    """auto: qstat --version's 'pbs_version = ...' is PBS Pro / OpenPBS, 'Version: ...' Torque."""
    from mace.submission.scheduler import pbs
    for line, want in (("pbs_version = 23.06.06", "openpbs"), ("Version: 6.1.2", "torque")):
        d = tmp_path / want
        d.mkdir()
        (d / "qstat").write_text(f"#!/bin/sh\necho '{line}'\n")
        (d / "qstat").chmod(0o755)
        pbs._VARIANT_CACHE.clear()
        assert pbs.detect_variant({"PATH": str(d)})[0] == want
    pbs._VARIANT_CACHE.clear()
    assert "`pbs_version = ...` is PBS Pro or OpenPBS, `Version: ...` is Torque" in _page()
    rows = re.findall(r"^\| `([a-z]+)` \| ", _section("PBS Pro, OpenPBS and Torque"), re.M)
    assert tuple(rows) == pbs.CHOICES


# ------------------------------------------------------------------ the job-script examples
@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """The SLURM, OpenPBS and Torque job scripts of _GENERATOR, as MACE's renderer writes them and bash runs them."""
    from mace.submission import site
    from mace.submission.scheduler import pbs
    d = tmp_path_factory.mktemp("gen")
    out = {}
    for variant in ("slurm", "openpbs", "torque"):
        lines = _GENERATOR.split("\n")
        if variant != "slurm":
            pbs.render(lines, site=site.Site(), variant=variant, changes=[], notes=[])
        gen = d / f"gen-{variant}.sh"
        gen.write_text("\n".join(lines))
        subprocess.run(["bash", str(gen), "diamond"], cwd=d, check=True)
        out[variant] = (d / "diamond.sh").read_text().splitlines()
        (d / "diamond.sh").unlink()
    return out


def _example(kind):
    marks = {"slurm": "#SBATCH -J", "openpbs": "select=", "torque": "nodes="}
    hits = [b.splitlines() for b in _blocks("") if b.startswith("#!/bin/bash --login\n") and marks[kind] in b]
    assert len(hits) == 1, (kind, hits)
    return hits[0]


@pytest.mark.parametrize("kind", ["slurm", "openpbs", "torque"])
def test_the_job_script_headers_are_what_mace_writes(rendered, kind):
    shown = _example(kind)
    assert rendered[kind][:len(shown)] == shown
    # the header is complete: the next line is the compatibility block (PBS) or the script body (SLURM)
    nxt = rendered[kind][len(shown)]
    from mace.submission.scheduler import compat
    assert nxt == (compat.HEADER if kind != "slurm" else "export JOB=diamond")


def test_the_compatibility_block_is_what_mace_writes(rendered):
    from mace.submission.scheduler import compat
    blocks = [b.splitlines() for b in _blocks("bash") if b.startswith(compat.HEADER)]
    assert len(blocks) == 1
    shown = blocks[0]
    for kind in ("openpbs", "torque"):
        at = rendered[kind].index(compat.HEADER)
        assert rendered[kind][at:at + len(shown)] == shown
    assert compat.HEADER not in rendered["slurm"]
    assert not [l for l in rendered["slurm"] if l.startswith("#PBS")]


# ------------------------------------------------------------------ (d) the defaults
def test_the_defaults_are_the_codes():
    from mace.submission import site
    from mace.submission.scheduler import local
    text = _norm(_page())
    days = re.findall(r"keep_days\W[^.]*?\(default (\d+)\)", text)
    assert days and set(days) == {str(local.KEEP_DAYS)}
    assert "the default is half of this machine's cores (at least 1)" in text
    assert local.default_cores() == max(1, local.machine_cores() // 2)
    big = site.Site()
    big.scheduler_none_cores = 10 ** 6
    assert local.core_limit(big)[0] == max(1, local.machine_cores() - 1)
    assert "at most the machine's cores less one" in text
    assert f"built-in `{site.DEFAULT_SCRATCH_FALLBACK}`" in text
    assert "[scheduler.none] cores" in text and "(default: half this machine's cores)" in text


# ------------------------------------------------------------------ (e) the seven variables
def test_the_seven_variables_are_the_blocks():
    from mace.submission.scheduler import compat
    line = next(p for p in _section("The compatibility block").split("\n\n") if p.startswith("`SLURM_SUBMIT_DIR`"))
    assert tuple(re.findall(r"`(SLURM_[A-Z_]+)`", line)) == compat.MAPPED
    assert "The block knows seven:" in _page() and len(compat.MAPPED) == 7


# ------------------------------------------------------------------ (f) the toml blocks
@pytest.mark.parametrize("i", range(len(_blocks("toml")) if PAGE.exists() else 1))
def test_every_toml_block_is_read_with_no_warning(tmp_path, i):
    text = _blocks("toml")[i]
    env = mace_env(tmp_path, USER="tester")
    (tmp_path / "xdg" / "mace").mkdir(parents=True)
    (tmp_path / "xdg" / "mace" / "site.toml").write_text(text)
    r = run_mace("site", "--json", cwd=tmp_path, env=env, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert json.loads(r.stdout)["warnings"] == []


# ------------------------------------------------------------------ (g) the commands
def _commands():
    """Every `mace ...` line of the page: its fenced blocks' lines and its inline code."""
    found = []
    for body in _blocks():
        for line in body.splitlines():
            line = re.sub(r"^\$ ", "", line.strip())
            if line.startswith("mace "):
                found.append(line.split("  #")[0].strip())
    for span in re.findall(r"`(mace [^`]+)`", _prose(_page())):
        found.append(span)
    return found


def _help(command, tmp_path, cache={}):
    if command not in cache:
        r = run_mace(command, "--help", cwd=tmp_path, env=mace_env(tmp_path), timeout=120)
        cache[command] = r.stdout + r.stderr
        assert r.returncode in (0, 1, 2) and "Traceback" not in cache[command], cache[command][-2000:]
    return cache[command]


# the subcommands of the commands the page runs with one (each also in the command's --help)
SUBCOMMANDS = {"site": ("show", "check", "set", "unset", "suggest"), "queue": ("drain", "status"),
               "cluster": ("overview", "nodes", "fit", "reservations", "quota", "files", "limits", "job", "estimate",
                           "devnodes")}


def _named(word, text):
    return re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text) is not None


def test_every_command_and_flag_exists(tmp_path):
    cmds = _commands()
    assert len(cmds) >= 10, cmds
    for line in cmds:
        words = shlex.split(line)
        command = words[1]
        text = _help(command, tmp_path)
        assert "Unknown command" not in text and "invalid choice" not in text, line
        if command in SUBCOMMANDS and len(words) > 2 and not words[2].startswith("-"):
            assert words[2] in SUBCOMMANDS[command] and _named(words[2], text), line
        for w in words[2:]:
            if w.startswith("--"):
                flag = w.split("=")[0]
                assert _named(flag, text), f"{line}: {flag} is not in mace {command} --help"
    # a flag the prose names on its own (`--max-running N`) is one of the page's commands' flags
    helps = "".join(_help(c, tmp_path) for c in {shlex.split(l)[1] for l in cmds})
    for span in re.findall(r"`(--[a-z][a-z-]*)", _prose(_page())):
        assert _named(span, helps), span


def test_the_site_set_and_unset_lines_run(tmp_path):
    env = mace_env(tmp_path, USER="tester")
    lines = [l for l in _commands() if re.match(r"mace site (un)?set ", l)]
    assert lines
    for line in lines:
        words = shlex.split(line)
        if words[2] == "set" and len(words) > 5:          # `... set scheduler.pbs_variant openpbs, or torque`
            words = words[:5]
        r = run_mace(*[w.rstrip(",") for w in words[1:]], cwd=tmp_path, env=env, timeout=120)
        assert r.returncode == 0, line + "\n" + r.stdout[-2000:] + r.stderr[-2000:]


# ------------------------------------------------------------------ (h) links, names, Torque
def test_no_planning_names_and_only_documented_environment_variables():
    text = _page()
    assert ".planning" not in text
    assert not re.search(r"\b(?:P[0-9][A-Z]?|PB|QL|PX|PV|PS|CRY|FIX|INT|REV|BRF|CRT|BUG)-[A-Z0-9]+\b", text)
    assert not re.search(r"\bround [0-9]+\b|\bdecision [0-9]+\b|\bdev-(?:amd|intel)[0-9]+", text, re.I)
    sys.path.insert(0, str(REPO / "tests" / "docker"))
    try:
        import clusters
        allowed = ENV_ALLOWED | set(clusters.OPT_IN.values())
    finally:
        sys.path.pop(0)
    named = set(re.findall(r"\bMACE_[A-Z0-9_]+", text))
    assert sorted(named - allowed) == []
    assert set(clusters.OPT_IN.values()) <= named


def test_no_lab_account_or_lane_setting_is_shown():
    from _private_tokens import contains_private
    text = _page()
    assert not contains_private(text)
    # account lines only in the page's account section (the directive table, with placeholders)
    m = re.search(r"^### The account line\n.*?(?=^#{2,3} )", text, re.M | re.S)
    assert m and "#PBS -A <name>" in m.group(0)
    rest = text[:m.start()] + text[m.end():]
    assert "#PBS -A" not in rest and "#SBATCH -A" not in text
    assert "exclude-amd20" not in text and "exclude-mendoza" not in text


def test_torque_is_said_to_be_tested_on_its_documented_outputs():
    text = _norm(_page())
    assert "**Torque:** tested against the outputs its documentation shows, not on a live server." in text


def test_the_tables_are_at_most_120_columns():
    """(tests/test_doc_links.py checks the page's links and anchors with every other tracked Markdown file.)"""
    long = [l for l in _page().splitlines() if l.startswith("|") and len(l) > 120]
    assert long == []


def test_the_test_files_and_variables_the_page_names_exist():
    text = _page()
    for rel in sorted(set(re.findall(r"`(tests/[\w/.]+\.py)`", text))):
        if rel == "tests/test_local_queue_live.py" and not (REPO / rel).exists():
            continue                                            # arrives with the live local-queue test
        assert (REPO / rel).is_file(), rel
    live = REPO / "tests/test_local_queue_live.py"
    if live.exists():
        assert "MACE_LOCAL_QUEUE_LIVE" in live.read_text()
    # [lammps] gpu_type in the SLURM GPU request (the LAMMPS generator: --gpus=<type>:<n>)
    assert "MACE_GPUS=$MACE_GPU_TYPE:$MACE_GPUS" in (REPO / "mace/submission/submitlammps.sh").read_text()
    assert "`#SBATCH --gpus=<type>:<n>` instead of `--gpus=<n>`" in _norm(text)
    src = (REPO / "mace/workflow/executor.py").read_text()
    for var in ("MACE_TZ_BASIS_PATH", "MACE_DZ_BASIS_PATH", "MACE_BASIS_DIR"):
        assert f'"{var}"' in src, var
    assert '"MACE_SCRATCH_FALLBACK", "scratch_fallback"' in (REPO / "mace/submission/site.py").read_text()
    assert 'env.get("MACE_LOCAL_QUEUE_DIR")' in (REPO / "mace/submission/scheduler/local.py").read_text()
    assert '"MACE_SLURM_SIF"' in (REPO / "tests/docker/clusters.py").read_text()


# ------------------------------------------------------------------ (i) the stale sentence in docs/cli.md
def test_cli_docs_do_not_call_pbs_planned():
    cli = _norm((REPO / "docs" / "cli.md").read_text())
    assert not re.search(r"PBS/Torque[^.]*planned for MACE 1\.2", cli)
    assert "docs/schedulers.md" in cli or "schedulers.md" in cli


def test_the_cli_page_names_the_schedulers_site_check_names():
    """R456-E-3 (REVIEW-P456-E:64-69): docs/cli.md's `mace site check` paragraph says what site_check.NO_SLURM prints
    about the schedulers MACE does not run (the release both name follows Marcus's Q8; only the names are made equal
    here)."""
    from mace.submission import site_check
    said = site_check.NO_SLURM.split("; ", 1)[1].split(". ", 1)[0]     # "LSF and SGE/UGE arrive in MACE 1.2.1"
    assert said.startswith("LSF and SGE/UGE arrive in MACE "), site_check.NO_SLURM
    cli = _norm((REPO / "docs" / "cli.md").read_text())
    assert f"on an LSF cluster it says {said})" in cli
