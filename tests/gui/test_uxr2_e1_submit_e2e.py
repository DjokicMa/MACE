"""UXR2-e1: the Submit and Run on This Node dialog through the real `mace gui` (Firefox, and Chromium with
MACE_GUI_BROWSER=chromium), under the fake SLURM (tests/fake_slurm.py), the fake PBS (tests/fake_pbs.py) and
MACE's local queue (``[scheduler] backend = "none"``).

* U-037: the footer note names the primary button by its own label, on both routes, for 1 and 3 inputs.
* U-038: on a node where the queue cannot take jobs the primary button is disabled and its accessible description
  is the server's sentence.
* U-040: SLURM's Account line is one clause and "Change…"; the Site rows fold under one line; Exclude's text box
  sits under its choices; "Inputs (n)" for decks too; the runtime estimate is one line.
* U-043: no workflow row for another code's input; a refusal is the command's sentence, without a label of the
  dialog's and without the "[ERROR] Error:" tag.
* U-044: another code's input shows none of CRYSTAL's job sizes and node types, and Check checks its code.
* U-045: the Scratch directory box shows its default whole.
* U-048: a reused job script written for SLURM on a PBS site is a sentence beside Regenerate, not a failure.
* U-049: the local queue and PBS draw only the Site rows they can answer, say once what is left out, and still
  submit.
"""
import json
import re
import shutil
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU
from test_submit_codes_e2e import _dialog, _lammps_root, _texts
from test_scheduler_local import _env as local_env, _stop, _system_bin  # noqa: F401  (its autouse fixture: a PATH without schedulers)

pytestmark = pytest.mark.gui

OTHER_TOOLS_DIR = "otherbin"


def _decks(root, names, folder="decks"):
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / f"{n}.d12").write_text(SU.SP_D12)
    return d


def _slurm_app(tmp_path, root, **extra):
    pytest.importorskip("selenium.webdriver")
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}, **extra.pop("state", {})})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_VERSION_PROBE="0", **extra)
    return U.start_app(tmp_path, root=root, **env), fake


def _foot(drv):
    return drv.execute_script("""const d = document.querySelector('#submit-dialog');
        const b = d.querySelector('[data-act=submit]'), id = b.getAttribute('aria-describedby');
        return {note: d.querySelector('.submit-note').textContent, button: b.textContent, disabled: b.disabled,
                title: b.title, described: id && document.getElementById(id) ? document.getElementById(id).textContent : null}""")


def _to(drv, where):
    drv.execute_script(f"document.querySelector('#submit-dialog input[name=sub-where][value={where}]').click()")
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d.querySelector('[data-part=command]')"
                " && !d.querySelector('[data-part=previewing]')", 120)


def _site(drv):
    return drv.execute_script("const s = document.querySelector('#submit-dialog [data-part=site]');"
                              "return s ? s.textContent.replace(/\\s+/g, ' ').trim() : null")


def _site_keys(drv):
    return drv.execute_script("return [...document.querySelectorAll('#submit-dialog [data-part=site-details] dt')]"
                              ".map((x) => x.dataset.site)")


# ---------------------------------------------------------------- U-037, U-040 (d), U-040 (a)-(c): SLURM
def test_the_note_names_the_button_and_the_slurm_rows_read_short(tmp_path):
    root = tmp_path / "proj"
    _decks(root, ["a"], "one")
    _decks(root, ["a", "b", "c"], "three")
    a, _fake = _slurm_app(tmp_path, root)
    try:
        drv = a[0]
        for target, n in (("one/a.d12", 1), ("three", 3)):
            _dialog(drv, target)
            H.wait(drv, "return /^Submit \\d+ job/.test(document.querySelector('#submit-dialog [data-act=submit]').textContent)", 60)
            f = _foot(drv)
            # base: "Nothing is submitted until you click Submit."
            assert f["note"] == f"Nothing is submitted until you click {f['button']}.", f
            assert f["button"] == ("Submit 1 job" if n == 1 else "Submit 3 jobs"), f
            # base: "Decks (1)"
            assert _texts(drv)["inputs"] == f"Inputs ({n})", _texts(drv)
            _to(drv, "local")
            f = _foot(drv)
            assert f["button"] == ("Run 1 deck" if n == 1 else "Run 3 decks") and \
                f["note"] == f"Nothing runs until you click {f['button']}.", f
            _to(drv, "slurm")
        # the Account line: one clause and Change…, the reason in its tooltip (base: three nested brackets)
        line = drv.execute_script("""const c = document.querySelector('#submit-dialog [data-part=site] [data-act=account-change]');
            return {change: c ? c.textContent : null, tip: c ? c.title : null}""")
        head = _site(drv).split(" · Change…")[0]
        assert head.startswith("Account: ") and "))" not in head and head.count("(") <= 1, head
        assert line["change"] == "Change…" and line["tip"], line
        # the Site rows fold under one closed line that counts them
        fold = drv.execute_script("""const f = document.querySelector('#submit-dialog [data-part=site-fold]');
            return f ? {open: f.open, summary: f.querySelector('summary').textContent,
                        rows: f.querySelectorAll('dt').length} : null""")
        assert fold and fold["open"] is False, fold
        assert re.fullmatch(r"Site settings \((\d+)(, all [^)]+)?\)", fold["summary"]), fold
        assert int(re.search(r"\d+", fold["summary"]).group()) == fold["rows"], fold
        # Exclude: the text box on its own line under the choices
        drv.execute_script("document.querySelector('#submit-dialog input[name=sub-ex][value=nodes]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog [data-o=exclude-value]').disabled", 30)
        box = drv.execute_script("""const d = document.querySelector('#submit-dialog');
            const radios = [...d.querySelectorAll('input[name=sub-ex]')].map((r) => r.closest('label').getBoundingClientRect());
            const i = d.querySelector('[data-o=exclude-value]').getBoundingClientRect();
            return {top: i.top, radiosBottom: Math.max(...radios.map((r) => r.bottom))}""")
        assert box["top"] >= box["radiosBottom"] - 0.5, box
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_the_estimate_reads_one_line(tmp_path):
    from mace.cluster.history import MIN_NEIGHBORS
    root = tmp_path / "proj"
    _decks(root, ["a"])
    a, _fake = _slurm_app(tmp_path, root)
    try:
        drv = a[0]
        _dialog(drv, "decks/a.d12")
        H.wait(drv, "const e = document.querySelector('#submit-dialog [data-part=estimates]');"
                    "return e && !/Estimating/.test(e.textContent)", 120)
        # the lines in view (the CLI's words and command stay one click away, in the closed fold)
        rows = drv.execute_script("const e = document.querySelector('#submit-dialog [data-part=estimates]');"
                                  "return [...e.querySelectorAll(':scope > p, summary')].map((x) => x.textContent.replace(/\\s+/g, ' ').trim())")
        # base: "a.d12: cannot estimate. Not enough similar runs (0 found; 3 needed)" and "Advisory only: ..."
        assert rows == [f"No estimate yet: 0 similar runs found, {MIN_NEIGHBORS} needed."], rows
        # the CLI's words and its command, one click away (1.1.6)
        drv.execute_script("document.querySelector('#submit-dialog .sub-est > summary').click()")
        assert "mace cluster estimate decks/a.d12" in drv.execute_script(
            "return document.querySelector('#submit-dialog .sub-est').textContent")
    finally:
        U.stop_app(a)


# ---------------------------------------------------------------- U-040 "Change…" with several accounts
@pytest.mark.account_detect
def test_change_shows_the_account_chooser(tmp_path):
    from test_px_acct_ask_e2e import _app
    a, _fake, _site_file = _app(tmp_path)
    try:
        drv = a[0]
        _dialog(drv, "decks/mat1_sp.d12")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=account-choice]')", 120)
        drv.execute_script("document.querySelector('#submit-dialog [data-act=account-change]').click()")
        H.wait(drv, "return document.activeElement && document.activeElement.id === 'sub-acct'", 10)
        row = drv.execute_script("return document.querySelector('#submit-dialog [data-part=account-choice]').innerText")
        assert "You have more than one SLURM account here. Which should your job scripts name?" in row, row
        assert "Remember for this cluster: Submit saves your choice in" in _site(drv)
        U.no_errors(drv)
    finally:
        U.stop_app(a)


# ---------------------------------------------------------------- U-038: a queue that cannot take jobs here
def test_a_queue_that_cannot_run_here_disables_submit_with_its_reason(tmp_path):
    root = tmp_path / "proj"
    _decks(root, ["a"])
    other = tmp_path / OTHER_TOOLS_DIR
    other.mkdir()
    (other / "qsub").write_text("#!/bin/sh\nexit 1\n")
    (other / "qsub").chmod(0o755)
    (tmp_path / "site.toml").write_text('[scheduler]\nbackend = "none"\n')
    pytest.importorskip("selenium.webdriver")
    fake = SU.FakeSlurm(tmp_path / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp_path)
    env.pop("XDG_CACHE_HOME")
    env.update(PATH=f"{other}:{env['PATH']}", MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_VERSION_PROBE="0",
               MACE_HOSTNAME="ws1.example.org", MACE_SLURM_CONF_PATHS="", MACE_LOCAL_QUEUE_DIR=str(tmp_path / "queue"))
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv, base = a[0], a[1]
        st, _, caps = U.req(base, "api/submit/capabilities")
        q = caps["scheduler"]
        assert st == 200 and q["name"] == "none" and q["can_submit"] is False and q["reason"], q
        _dialog(drv, "decks/a.d12")
        f = _foot(drv)
        # base: the button was enabled ("Submit 1 job", blue) under the grayed choice and its reason
        assert f["disabled"] is True, f
        assert f["described"] == q["reason"] and f["title"] == q["reason"], (f, q)
        U.no_errors(drv)
    finally:
        U.stop_app(a)


# ---------------------------------------------------------------- U-043, U-044, U-045: another code's input
def test_another_codes_input_shows_its_own_rows(tmp_path):
    root = _lammps_root(tmp_path)
    a, fake = _slurm_app(tmp_path, root)
    try:
        drv = a[0]
        _dialog(drv, "lmp/job.lmp")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site]')", 60)
        has = drv.execute_script("""const d = document.querySelector('#submit-dialog');
            return {workflow: !!d.querySelector('[data-o=progress]'), body: d.querySelector('.dlg-body').innerText}""")
        # base: the workflow menu listed CRYSTAL's chains for a LAMMPS input
        assert has["workflow"] is False, has["body"]
        keys = _site_keys(drv)
        # base: Resources "CRYSTAL 32 tasks × 1 CPU ..." and "Node types ... CRYSTAL jobs" under a LAMMPS input
        assert not {"resources", "walltime", "by-type", "node-types"} & set(keys), keys
        # the scratch default is read whole
        fit = drv.execute_script("""const i = document.querySelector('#submit-dialog [data-o=scratch]');
            const cs = getComputedStyle(i), c = document.createElement('canvas').getContext('2d');
            c.font = cs.font;
            const room = i.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
            return {text: i.placeholder, need: c.measureText(i.placeholder).width, room}""")
        # base: "$SCRATCH/lammps (default" (the box 160 px wide)
        assert fit["text"].endswith("(default)") and fit["need"] <= fit["room"], fit
        # Check: the input's code only (base: "Skipped CRYSTAL: ..." for a LAMMPS submit)
        drv.execute_script("document.querySelector('#submit-dialog [data-act=site-check]').click()")
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=site-check]')", 300)
        items = drv.execute_script("return [...document.querySelectorAll('#submit-dialog [data-part=site-check] li')]"
                                   ".map((l) => l.textContent.replace(/\\s+/g, ' ').trim())")
        assert items and not any(re.match(r"\w+ CRYSTAL:", x) for x in items), items
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_a_refusal_is_the_commands_sentence(tmp_path):
    root = tmp_path / "proj"
    _decks(root, ["a"])
    a, _fake = _slurm_app(tmp_path, root)
    try:
        drv, base = a[0], a[1]
        # the API: a LAMMPS input with --progress (the dialog no longer offers it), the command's sentence alone
        _lammps_root(tmp_path / "l")
        shutil.copytree(tmp_path / "l" / "proj" / "lmp", root / "lmp")
        st, _, prev = U.req(base, "api/submit/preview", {"targets": ["lmp/job.lmp"], "where": "slurm",
                                                         "options": {"progress": "complete"}, "wait": 60})
        assert st == 200 and prev.get("code"), prev
        # base: "[ERROR] Error: --progress is not available for LAMMPS inputs yet: ..."
        assert re.search(r"^--progress is not available for LAMMPS inputs yet", prev["cli_log"], re.M), prev["cli_log"]
        # the dialog: a properties deck whose wavefunction is empty, which mace submit refuses
        (root / "decks" / "b_band.d3").write_text(SU.BAND_D3)
        (root / "decks" / "b_band.f9").write_bytes(b"")
        drv.execute_script("document.getElementById('submit-dialog')?.remove()")
        drv.execute_script("window.__mace.run('calc.submit', {paths: ['decks/b_band.d3']})")
        H.wait(drv, "const d = document.querySelector('#submit-dialog'); return !!d && !!d.querySelector('[data-part=log]')"
                    " && !d.querySelector('[data-part=previewing]')", 120)
        shown = drv.execute_script("""const d = document.querySelector('#submit-dialog');
            return {log: d.querySelector('[data-part=log]').textContent,
                    keys: [...d.querySelectorAll('.sub-k')].map((k) => k.textContent)}""")
        # base: the row "The CLI said" with "[ERROR] Error: ..." in it
        assert "The CLI said" not in shown["keys"], shown
        assert "b_band.f9 is empty" in shown["log"] and "[ERROR]" not in shown["log"], shown
        assert not re.search(r"^Error: ", shown["log"], re.M), shown
        U.no_errors(drv)
    finally:
        U.stop_app(a)


# ---------------------------------------------------------------- U-048, U-049: PBS
def _pbs_app(tmp_path, scripts=False):
    pytest.importorskip("selenium.webdriver")
    from fake_pbs import FakePbs
    from test_scheduler_pbs import _env as pbs_env
    root = tmp_path / "proj"
    d = _decks(root, ["mat1_sp"])
    if scripts:
        (d / "mat1_sp.sh").write_text("#!/bin/bash\n#SBATCH --ntasks=4\n#SBATCH --time=1:00:00\n#SBATCH -J mat1_sp\n"
                                      "echo run\n")
    fake = FakePbs(tmp_path / "fp")
    env = pbs_env(tmp_path, fake)
    for k in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        env.pop(k)
    return U.start_app(tmp_path, root=root, **env), fake


def test_pbs_draws_what_it_answers_and_a_slurm_script_is_a_state(tmp_path):
    a, fake = _pbs_app(tmp_path, scripts=True)
    try:
        drv = a[0]
        _dialog(drv, "decks/mat1_sp.d12")
        _to(drv, "slurm")
        body = drv.execute_script("return document.querySelector('#submit-dialog .dlg-body').innerText")
        # base: "Warning: Failed to submit mat1_sp.sh ..." and "Submission failed: none of the 1 job(s) was submitted"
        assert "mat1_sp.sh was written for SLURM (it has #SBATCH lines and no #PBS line). Regenerate job scripts to " \
               "submit it here." in re.sub(r"\s+", " ", body), body
        assert "Submission failed" not in body and "Failed to submit" not in body, body
        assert drv.execute_script("return !!document.querySelector('#submit-dialog [data-o=overwrite_sh]')")
        # base: QOS, Constraint and Node types listed for PBS
        assert not {"qos", "constraint", "node-types"} & set(_site_keys(drv)), _site_keys(drv)
        assert "PBS site: the QOS, constraint and node-type settings are SLURM's and are not shown." in _site(drv)
        # Regenerate: the script is written for PBS and the submit reaches qsub
        drv.execute_script("document.querySelector('#submit-dialog [data-o=overwrite_sh]').click()")
        H.wait(drv, "const d = document.querySelector('#submit-dialog'); return !d.querySelector('[data-part=previewing]')"
                    " && !d.querySelector('[data-part=foreign-script]') && !d.querySelector('[data-act=submit]').disabled", 180)
        drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 180)
        assert len(fake.calls("qsub")) == 1, fake.calls("qsub")
        U.no_errors(drv)
    finally:
        U.stop_app(a)


def test_the_local_queue_draws_one_line_and_submits(tmp_path):
    pytest.importorskip("selenium.webdriver")
    env = local_env(tmp_path, site_text='[scheduler]\nbackend = "none"\n[scheduler.none]\ncores = 1\n')
    root = tmp_path / "proj"
    _decks(root, ["mat1_sp"])
    a = U.start_app(tmp_path, root=root, **env)
    try:
        drv = a[0]
        _dialog(drv, "decks/mat1_sp.d12")
        _to(drv, "slurm")
        site = _site(drv)
        # base: "MACE's local queue on this machine, at most 1 core at once (...)", with QOS, Constraint, Node types
        assert site.startswith("No scheduler on this machine: jobs run in MACE's local queue, at most 1 core at once. "
                               "No account applies."), site
        assert not {"qos", "constraint", "node-types", "walltime", "extra"} & set(_site_keys(drv)), _site_keys(drv)
        assert not drv.execute_script("return !!document.querySelector('#submit-dialog [data-o=walltime]')")
        H.wait(drv, "return !document.querySelector('#submit-dialog [data-act=submit]').disabled", 60)
        drv.execute_script("document.querySelector('#submit-dialog [data-act=submit]').click()")
        H.wait(drv, "return !document.querySelector('#submit-dialog[open]')", 120)
        q = Path(env["MACE_LOCAL_QUEUE_DIR"]) / "queue.json"
        H._poll(lambda: q.is_file(), 30)
        assert [j["name"] for j in json.loads(q.read_text())["jobs"]] == ["mat1_sp"]
        U.no_errors(drv)
    finally:
        U.stop_app(a)
        _stop(env["MACE_LOCAL_QUEUE_DIR"])
