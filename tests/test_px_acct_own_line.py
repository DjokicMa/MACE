"""PX-ACCT stage 2: a job script that already names an account is used as written, and MACE says so (the ruling of
2026-11-20: "a user's own script is theirs"; brief section 8.5, "Corrected 2026-11-20").

A job script MACE reuses (a hand-written or hand-edited ``<job>.sh`` on the manual route, a 1.1.4-1.1.6 copy of a
generator in ``workflow_scripts/`` on the workflow's callback route) keeps its own ``#SBATCH -A`` line, as 1.1.6
did: SLURM refuses an account that is not the user's itself ("Invalid account ..."). What MACE says about it must
be true: one line naming the script's account and that it is used as written (so a user whose setting differs
sees why it did not apply), and NOTE_SEVERAL ("job scripts carry no #SBATCH -A") only for a script that has no
account line. The expected lines come from the 1.1.6 run of the same cases (``v1.1.6``: the reused ``grp_z`` and
the copy's ``grp_x`` reach sbatch unchanged); names are placeholders."""
import json
import re
import sys
from pathlib import Path

import pytest

from test_px_acct_ask import _cluster, _decks
from test_site_jobscript import _mace

from mace.submission import site

pytestmark = pytest.mark.account_detect

SEVERAL = "you have several SLURM accounts here"
OWN = re.compile(r"MACE: (\S+) keeps the account line already in it or in its copy, (\S+): used as written")


@pytest.fixture(autouse=True)
def _fresh():
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()
    yield
    for memo in (site._MEMO, site._SLURM_MEMO, site._SAID):
        memo.clear()


def _a_lines(text):
    return [l for l in text.splitlines() if l.startswith("#SBATCH -A") or l.startswith("#SBATCH --account")]


def _edited(tmp, env, account="grp_z"):
    """m.d12 with a job script MACE wrote, then edited by hand to name ``account``."""
    d = _decks(tmp)
    p = _mace(d, env, "submit", "--nosubmit", "m.d12")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    sh = d / "m.sh"
    lines = [l for l in sh.read_text().splitlines(keepends=True) if not l.startswith("#SBATCH -A")]
    i = next(k for k, l in enumerate(lines) if l.startswith("#SBATCH --ntasks"))
    lines.insert(i + 1, f"#SBATCH -A {account}\n")
    sh.write_text("".join(lines))
    return d


@pytest.mark.parametrize("toml,setting", [(None, None), ('[slurm]\naccount = "lab_q"\n', "lab_q")])
def test_the_manual_route_submits_a_scripts_own_account_and_says_so(tmp_path, toml, setting):
    env, fake = _cluster(tmp_path, toml=toml)
    d = _edited(tmp_path, env)
    p = _mace(d, env, "submit", "m.d12")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    scripts = [c["script_text"] for c in fake.calls("sbatch") if c.get("script_text")]
    assert len(scripts) == 1 and _a_lines(scripts[0]) == ["#SBATCH -A grp_z"]       # 1.1.6: the same line
    said = OWN.findall(out)
    assert said == [("m.sh", "grp_z")], out[-3000:]
    assert SEVERAL not in out
    if setting:
        assert f"[slurm] account ({setting}) does not replace a line that is already there" in out
    assert "MACE writes" not in out


def test_a_written_script_without_a_line_still_gets_the_several_note(tmp_path):
    env, fake = _cluster(tmp_path)
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "m.d12")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert out.count(SEVERAL) == 1 and not OWN.search(out)


def test_a_script_naming_the_set_account_says_nothing_more(tmp_path):
    env, fake = _cluster(tmp_path, toml='[slurm]\naccount = "lab_q"\n')
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "m.d12")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert not OWN.search(out) and SEVERAL not in out
    scripts = [c["script_text"] for c in fake.calls("sbatch") if c.get("script_text")]
    assert _a_lines(scripts[0]) == ["#SBATCH -A lab_q"]


# the name 1.1.6 had built in, as these tests stand it in: one of the user's two accounts, not the SLURM default
# (grp_x), and the account the parent job is charged to (its script carried the same 1.1.x line)
OLD = "grp_y"
DEFAULT = "grp_x"


def _callback(tmp, line, toml=None, detect=True, job_account=OLD):
    """The OPT step's completion callback of the recorded 1.1.6 folder opt_sp-d12-launched (fake SLURM: grp_x, the
    default, and grp_y) after every generator copy in workflow_scripts/ got ``line`` after its --ntasks line: (the
    SP job script's account lines, the callback's words). Plans as recorded (1.1.6: no account chosen). The callback
    runs as SLURM runs it inside the parent job: SLURM_JOB_ACCOUNT is the account that job is charged to (sbatch(1),
    OUTPUT ENVIRONMENT VARIABLES: "Account name associated of the job allocation"), here the old line's name."""
    import test_workflow_116_resume as R
    entry = next(f for f in R.load_index()["fixtures"] if f["name"] == "opt_sp-d12-launched")
    db = R._unpack(R.read_archive(), entry, tmp)
    wf = tmp / "wf"
    for p in sorted(wf.rglob("*.sh")):
        if "workflow_scripts" not in p.parts or "--ntasks" not in p.read_text():
            continue
        stamped = R.cksum_matches(p)
        lines = p.read_text().splitlines(keepends=True)
        i = next(k for k, l in enumerate(lines) if "--ntasks" in l)
        lines.insert(i + 1, line + "\n")
        p.write_text("".join(lines))
        if stamped:
            R.cksum_stamp(p)
    env, fake = R.setup_env(tmp, next_id=entry["slurm_next_id"])
    env.pop("MACE_ACCOUNT_DETECT", None)
    if not detect:
        env["MACE_ACCOUNT_DETECT"] = "0"
    if job_account:
        env["SLURM_JOB_ACCOUNT"] = job_account
    if toml:
        cfg = Path(env["XDG_CONFIG_HOME"]) / "mace" / "site.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(toml)
    for r in R.db_rows(db):
        if r["status"] == "submitted" and r["slurm_job_id"]:
            fake.add_record(id=str(r["slurm_job_id"]), state="RUNNING", user="tester",
                            name=Path(r["input_file"]).stem, workdir=r["work_dir"],
                            command=str(Path(r["input_file"]).with_suffix(".sh")))
    R.own(env, next(p for p in (db.parent, *db.parents) if (p / "workflow_scripts").is_dir() and ".mace_context" not in p.name))
    before = {r["calc_id"] for r in R.db_rows(db)}
    (row,) = [r for r in R.db_rows(db) if r["status"] == "submitted" and r["calc_type"] == "OPT"]
    p = R.complete_row(env, fake, R.REPO_ROOT, row)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    (new,) = [r for r in R.db_rows(db) if r["calc_id"] not in before]
    sh = Path(new["input_file"]).with_suffix(".sh")
    return _a_lines(sh.read_text()), out, sh.name


# the account lines of MACE's own 1.1.4-1.1.6 templates (submitcrystal23.sh, submit_prop.sh), with OLD standing
# in for the name 1.1.6 had built in (read from the tags: v1.1.6 submitcrystal23.sh:20, submit_prop.sh:21)
SCF_11X = f"echo '#SBATCH -A {OLD} # or general' >> $1.sh "
PROP_11X = f"echo '#SBATCH -A {OLD}' >> $1.sh"
UNKNOWN = "no account is set and your SLURM default account cannot be read here"


@pytest.mark.parametrize("line", [SCF_11X, PROP_11X], ids=["submitcrystal23", "submit_prop"])
@pytest.mark.parametrize("toml,want", [('[slurm]\naccount = "grp_w"\n', ["#SBATCH -A grp_w"]),
                                       ('[slurm]\naccount = ""\n', []),
                                       (None, [f"#SBATCH -A {DEFAULT}"])],
                         ids=["set", "set to no line", "nothing set"])
def test_a_116_copys_own_template_line_is_resolved_now(tmp_path, line, toml, want):
    """R456-C-10, round 206 "25 a1": a 1.1.6 workflow of a member continues with the account set, else the user's
    SLURM default account (the one `mace site` names), never with the name 1.1.6 had built in, which inside the
    callback is also SLURM_JOB_ACCOUNT, the parent's charge (V1-P456-late finding 1); nothing says the script
    names its own."""
    lines, out, _ = _callback(tmp_path, line, toml)
    assert lines == want, out[-3000:]
    assert f"#SBATCH -A {OLD}" not in lines
    assert not OWN.search(out) and "MACE writes" not in out and UNKNOWN not in out


@pytest.mark.parametrize("line", [SCF_11X, PROP_11X], ids=["submitcrystal23", "submit_prop"])
def test_a_116_copys_line_with_no_setting_and_no_default_known_gives_no_line_and_says_why(tmp_path, line):
    """Nothing set and the SLURM default account not known here (detection off): no #SBATCH -A, so SLURM charges
    the user's default account, never the parent job's; the callback's output (the run log) says why, once."""
    lines, out, _ = _callback(tmp_path, line, detect=False)
    assert lines == [], out[-3000:]
    assert out.count(UNKNOWN) == 1, out[-3000:]
    assert "SLURM charges your default account" in out and not OWN.search(out)


@pytest.mark.parametrize("line", ["echo '#SBATCH -A grp_z # mine' >> $1.sh", "echo '#SBATCH --account=grp_z' >> $1.sh",
                                  "echo \"#SBATCH -A grp_z\" >> $1.sh"])
def test_a_copy_whose_line_lost_the_template_form_is_used_as_written(tmp_path, line):
    """The user edited the copy's line so it no longer has either 1.1.x form: it is theirs, used as written (as
    1.1.6 did), and said in the corrected words, also with a setting that differs."""
    lines, out, name = _callback(tmp_path, line, '[slurm]\naccount = "grp_w"\n')
    assert lines == [re.match(r"echo ['\"](.*)['\"] >> \$1\.sh", line).group(1)], out[-3000:]
    assert OWN.findall(out) == [(name, "grp_z")], out[-3000:]
    assert "[slurm] account (grp_w) does not replace a line that is already there" in out
    assert "MACE writes" not in out and SEVERAL not in out


def test_the_known_limit_of_the_form_rule(tmp_path):
    """The known limit of recognizing MACE's line by its form alone: a copy in which the user changed only the name
    (grp_z, keeping the template's comment) cannot be told from MACE's own line, so it is resolved now like one
    (here to the setting grp_w). Recognition by a digest of the old name would keep it (question 25)."""
    lines, out, _ = _callback(tmp_path, "echo '#SBATCH -A grp_z # or general' >> $1.sh ", '[slurm]\naccount = "grp_w"\n')
    assert lines == ["#SBATCH -A grp_w"], out[-3000:]


# ---------------------------------------------------------------- a 1.2.0 plan's account always wins
def _workflow_120(tmp, plan_toml, callback_toml):
    """A workflow planned and launched by this MACE (SP then OPT2 on diamond) with ``plan_toml``'s account, then the
    SP step's completion callback with ``callback_toml`` as the settings and SLURM_JOB_ACCOUNT the parent's charge:
    (the copies' account lines, the OPT2 job script's account lines, the callback's words)."""
    import shutil
    import test_workflow_116_resume as R
    suite = R.REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.d12"
    wf = tmp / "wf"
    (wf / "in").mkdir(parents=True)
    shutil.copyfile(suite, wf / "in" / "diamond_sp.d12")
    (wf / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "d12", "files": ["in/diamond_sp.d12"]},
                                              "sequence": ["SP", "OPT2"]}))
    R.ancestor_guard(wf)
    env, fake = R.setup_env(tmp)
    env.pop("MACE_ACCOUNT_DETECT", None)
    cfg = Path(env["XDG_CONFIG_HOME"]) / "mace" / "site.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(plan_toml)
    p = R.mace(R.REPO_ROOT, env, wf, "workflow", "--spec", "spec.json", "--write-plan", "--json")
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    doc = json.loads(p.stdout)
    wid = doc["workflow_id"]
    (plan_file,) = wf.glob("**/workflow_configs/workflow_plan_%s.json" % wid[len("workflow_"):])
    p = R.mace(R.REPO_ROOT, env, wf, *[str(a) for a in doc["launch"][1:]], stdin="y\n" * 20)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    copies = [l for c in sorted(wf.rglob("workflow_scripts/*.sh")) for l in c.read_text().splitlines()
              if "#SBATCH -A" in l]
    db = plan_file.parent.parent / (".mace_context_%s" % wid) / "materials.db"
    if callback_toml is None:
        cfg.unlink()
    else:
        cfg.write_text(callback_toml)
    before = {r["calc_id"] for r in R.db_rows(db)}
    (row,) = [r for r in R.db_rows(db) if r["status"] == "submitted" and r["calc_type"] == "SP"]
    env["SLURM_JOB_ACCOUNT"] = "grp_v"
    q = R.complete_row(env, fake, R.REPO_ROOT, row)
    out = q.stdout + q.stderr
    assert q.returncode == 0, out[-3000:]
    (new,) = [r for r in R.db_rows(db) if r["calc_id"] not in before]
    return copies, _a_lines(Path(new["input_file"]).with_suffix(".sh").read_text()), out


@pytest.mark.parametrize("callback_toml", ['[slurm]\naccount = "grp_w"\n', None], ids=["setting changed", "setting removed"])
def test_a_120_plans_chosen_account_is_kept_on_the_callback(tmp_path, callback_toml):
    """V1-P456-late finding 2: MACE 1.2.0 writes a plan's account into its copies as
    ``echo '#SBATCH -A <name>' >> $1.sh`` (site.set_account_line), the 1.1.x submit_prop form exactly. The plan
    records the account (account_source "set"), so the plan wins: the next step keeps grp_u whatever the setting
    says by then and whatever the parent was charged (grp_v here, so the job's charge cannot pass for the plan's)."""
    copies, lines, out = _workflow_120(tmp_path, '[slurm]\naccount = "grp_u"\n', callback_toml)
    assert copies and set(copies) == {"echo '#SBATCH -A grp_u' >> $1.sh"}, copies
    assert all(site.TEMPLATE_11X_ACCOUNT_RE.match(c) for c in copies)       # what made the form rule catch it
    assert lines == ["#SBATCH -A grp_u"], out[-3000:]
    assert not OWN.search(out) and UNKNOWN not in out


# ---------------------------------------------------------------- the rule in one function
def _plan(resources):
    return {"step_configurations": {"OPT_1": {"slurm_config": {"scripts": {"submitcrystal23.sh": {
        "resources": resources}}}}}}


def test_the_form_rule_never_touches_a_copy_with_the_120_marker_or_a_plan_that_records_an_account(tmp_path):
    env, _ = _cluster(tmp_path, toml='[slurm]\naccount = "lab_q"\n', SLURM_JOB_ID="77", SLURM_JOB_ACCOUNT="site_q")
    copy = ["#!/bin/bash", "echo '#SBATCH --ntasks=32' >> $1.sh", PROP_11X, ""]
    marked = "\n".join(copy[:2] + [site.ACCOUNT_MARKER] + copy[2:])
    assert site.legacy_copy_account(marked, env, plan=_plan({})) == marked
    text = "\n".join(copy)
    for plan in (_plan({"account": "grp_u", "account_source": "set"}), _plan({"account": None, "account_source": "none"}),
                 _plan({"account": "grp_u"})):
        assert site.legacy_copy_account(text, env, plan=plan) == text, plan
    for plan in (None, {}, _plan({}), _plan({"ntasks": 32})):
        assert site.legacy_copy_account(text, env, plan=plan).split("\n")[2] == "echo '#SBATCH -A lab_q' >> $1.sh"
    assert site.legacy_copy_account(text, env, plan=lambda: _plan({"account": "grp_u", "account_source": "set"})) == text


@pytest.mark.parametrize("toml,want", [(None, "open_q"), ('[slurm]\naccount = "lab_q"\n', "lab_q"),
                                       ('[slurm]\naccount = ""\n', None)], ids=["default", "set", "set to no line"])
def test_a_legacy_plan_without_an_account_in_a_job_never_takes_the_parents_charge(tmp_path, toml, want):
    """The same rule where a 1.1.x plan without an account is replayed inside a callback (a pre-1.1.3 copy rebuilt
    from the plan, engine._rebuild_pre_guard_template): the setting, else the SLURM default account (open_q),
    never SLURM_JOB_ACCOUNT (site_q, the parent's charge)."""
    env, _ = _cluster(tmp_path, toml=toml, SLURM_JOB_ID="77", SLURM_JOB_ACCOUNT="site_q")
    assert site.plan_account({}, env, out=lambda t: None) == want
    assert site.legacy_account(site.load(env), env)[0] == want


# ---------------------------------------------------------------- conditions of the ruling
def test_an_unreadable_or_binary_script_gives_no_sentence(tmp_path, capsys):
    site._PENDING_ACCOUNT_NOTE[:] = ["MACE: a pending note", print]
    try:
        site.say_script_account(tmp_path / "missing.sh")
        (tmp_path / "bin.sh").write_bytes(b"#SBATCH -A grp_z\n\x00\xff\xfe")
        site.say_script_account(tmp_path / "bin.sh")
        (tmp_path / "latin.sh").write_bytes(b"#SBATCH -A grp_z\n\xe9\n")
        site.say_script_account(tmp_path / "latin.sh")
        site.say_script_account(tmp_path)                 # a folder
    finally:
        site._PENDING_ACCOUNT_NOTE[:] = []
    assert capsys.readouterr().out == ""


def test_a_binary_script_is_still_submitted(tmp_path, monkeypatch, capsys):
    """budget.sbatch's call never stops a submit: the fake sbatch gets the script, and nothing is said of it."""
    from mace.queue import budget
    env, fake = _cluster(tmp_path)
    (tmp_path / "bin.sh").write_bytes(b"#!/bin/bash\n#SBATCH -A grp_z\n\x00\x01")     # NUL: not text to MACE
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    res = budget.sbatch(["sbatch", "bin.sh"], tmp_path)
    assert res.job_id and fake.calls("sbatch"), res
    assert not OWN.search(capsys.readouterr().out)


def test_an_array_of_three_says_the_note_once(tmp_path):
    env, fake = _cluster(tmp_path)
    d = tmp_path / "decks"
    for n in ("a", "b", "c"):
        (d).mkdir(exist_ok=True)
        from test_array_default_path_golden import SP_D12
        (d / f"{n}.d12").write_text(SP_D12)
    p = _mace(d, env, "submit", "--array", ".")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert len(fake.calls("sbatch")) == 1, fake.calls("sbatch")
    assert out.count(SEVERAL) == 1 and not OWN.search(out)


@pytest.mark.parametrize("line", ["#PBS -A grp_z", "#PBS -W group_list=grp_z"])
def test_pbs_a_scripts_own_line_is_used_and_said(tmp_path, line):
    from test_scheduler_pbs import _pbs_site
    fake, env, _ = _pbs_site(tmp_path, "openpbs")
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "--nosubmit", "m.d12")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    sh = d / "m.sh"
    lines = sh.read_text().splitlines(keepends=True)
    i = next(k for k, l in enumerate(lines) if l.startswith("#PBS -N"))
    lines.insert(i + 1, line + "\n")
    sh.write_text("".join(lines))
    p = _mace(d, env, "submit", "m.d12")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    (call,) = fake.calls("qsub")
    assert line in call["script"].splitlines()
    assert OWN.findall(out) == [("m.sh", "grp_z")], out[-3000:]
    assert "no account line in PBS job scripts" not in out


def test_pbs_without_a_line_still_says_its_note_once(tmp_path):
    from test_scheduler_pbs import _pbs_site
    fake, env, _ = _pbs_site(tmp_path, "openpbs")
    d = _decks(tmp_path)
    p = _mace(d, env, "submit", "m.d12")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert out.count("MACE: no account line in PBS job scripts") == 1 and not OWN.search(out)


def test_writing_a_plan_says_the_note_before_anything_is_submitted(tmp_path, monkeypatch, capsys):
    """A plan with nothing chosen (its steps store "none") writes job scripts without an account line, so the
    note is true at plan time and is said there (the planner and --write-plan, before the first submit)."""
    env, _ = _cluster(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    res = site.plan_resources(calc_type="SP")
    assert res["account"] is None and res["account_source"] == "none"
    assert capsys.readouterr().out.count(SEVERAL) == 1
