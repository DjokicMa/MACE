"""Batch Setup (Batch Prepare + Submit…) for Quantum ESPRESSO and LAMMPS (round 70, 2026-11-07: "7a", "add folder
batches for every code in pair P2"; rounds 67 and 78: GUI and CLI in parity, "be consistent with existing stuff").

Through the real `mace gui` (``batch/scan``, ``batch/plan``, ``batch/write``): (7) a QE batch of CIFs scans the CIFs,
plans each file through ``mace convert --code qe --preview`` with the form's options file, and writes
``batch_qe_<calc>_<date>/`` whose ``commands.sh`` writes the same inputs again; each input is the one ``mace convert
--code qe --batch`` writes for that CIF alone. (8) A CRYSTAL batch is the same with or without the code named.
(9) The follow-up and failed-run lists are CRYSTAL's: another code's scan of them is refused with the reason, and
the page grays them with it. The page's Settings method (Functional, Force field) is every file's, each input as the
code pane's Write Input writes it from the same page; blank, MACE's own default. In Firefox (and Chromium when the
lane names it): the QE pane's Batch Prepare + Submit… → two CIFs → Settings (the QE form) → Preview (two inputs) →
Write → Submit… on the written inputs; with the Settings method set, the batch from either pane writes it for every
file.

The CIFs are the suite's diamond_opt.cif (3D), hBN.cif (2D) and EC_opt.cif (0D). Expected inputs are written by the
CLI itself at test time; QE's 0D answer is ``offer()``'s at test time (gate Q0, QE's 0D validation, is open)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytest.importorskip("ase")

SUITE = H.REPO_ROOT / "examples" / "suite"
CIFS = {"diamond_opt.cif": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif",
        "hBN.cif": SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif",
        "EC_opt.cif": SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"}


def _copy_cifs(folder, names=tuple(CIFS)):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(CIFS[n], folder / n)
    return folder


def _site(tmp):
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    return site


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("batch_codes")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(_site(tmp)), MACE_QE_PSEUDO_ROOT=str(pseudo))
    s.pseudo = pseudo
    _copy_cifs(s.root / "cifs")
    (s.root / "crystal").mkdir()
    for n in ("MgO", "NaCl"):
        shutil.copy2(H.EXAMPLES / "structures" / f"{n}.cif", s.root / "crystal")
    try:
        yield s
    finally:
        s.stop()
        _writable(pseudo)


def _writable(pseudo):
    """The unpacked pseudopotential families are read-only (tests/conftest.py): writable again for the cleanup."""
    for d, _, names in os.walk(pseudo):
        os.chmod(d, 0o755)
        for n in names:
            os.chmod(os.path.join(d, n), 0o644)


def _api(s, route, body, timeout=900):
    r = s.req(route, {**body, "wait": 1})
    if r[0] in (400, 403, 404, 409):
        return r[0], r[2]
    return s.task_result(r, timeout=timeout)


def _tree(d, skip=()):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name not in skip}


def _inputs(folder):
    """{name: bytes} of the inputs in ``folder``, a run record as its ``run.options``."""
    out = {}
    for p in sorted(folder.iterdir()):
        if p.name.endswith(".mace.json"):
            out[p.name] = json.loads(p.read_text(encoding="utf-8"))["run"]["options"]
        elif p.is_file() and p.suffix not in (".cif", ".json", ".sh", ".lock"):
            out[p.name] = p.read_bytes()
    return out


def _alone(s, tmp, code, name, *flags):
    """The inputs ``mace convert --code <code> --batch <flags> <cif>`` writes for one CIF, in a folder of its own."""
    work = _copy_cifs(tmp / ("alone-%s-%s" % (code, name)), (name,))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    env.update(MACE_SITE_CONFIG=str(_site(tmp)), HOME=str(s.tmp / "home"), MACE_NO_BANNER="1",
               MACE_QE_PSEUDO_ROOT=str(s.pseudo))
    p = subprocess.run([sys.executable, str(SU.MACE_CLI), "--no-banner", "convert", "--code", code, "--batch", *flags,
                        name], cwd=work, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    return _inputs(work)


def _reproduce(s, out, tmp):
    """``bash commands.sh`` in a twin of the folder that holds the batch, the written inputs left out."""
    B = s.root / out["folder_rel"]
    twin = tmp / "twin"
    keep = {"options", "inputs", "commands.sh", "batch.json"}
    shutil.copytree(B.parent, twin, ignore=lambda d, names: [n for n in names if os.path.samefile(d, B)
                                                              and n not in keep])
    env = {k: v for k, v in os.environ.items() if k not in ("MACE_HOME", "PYTHONPATH")}
    env.update(MACE_SITE_CONFIG=str(_site(tmp)), HOME=str(s.tmp / "home"), MACE_QE_PSEUDO_ROOT=str(s.pseudo))
    bindir = tmp / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "mace").write_text(f"#!/bin/bash\nexec {sys.executable} {SU.MACE_CLI} --no-banner \"$@\"\n")
    (bindir / "mace").chmod(0o755)
    env["PATH"] = f"{bindir}:{env['PATH']}"
    r = subprocess.run(["bash", str(twin / B.name / "commands.sh")], cwd=twin, env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    return B, twin / B.name


def _qe_0d_refusal():
    from mace.codes import base
    from mace.codes.cli import _read_cif, _structure, detected_pbc
    atoms = _read_cif(CIFS["EC_opt.cif"])
    return getattr(base.offer("qe", "SP", _structure(atoms, detected_pbc(atoms)), None), "reason", None)


# ------------------------------------------------------------------ (7) a QE batch
def test_qe_batch_scans_plans_writes_and_commands_sh_writes_it_again(srv, tmp_path):
    st, r = _api(srv, "api/batch/scan", {"folder": "cifs", "filter": "cif", "code": "qe"})
    assert st == 200, r
    assert sorted(x["rel"] for x in r["rows"]) == ["cifs/" + n for n in sorted(CIFS)]
    assert r["product"] == "Quantum ESPRESSO"
    files = ["cifs/diamond_opt.cif", "cifs/hBN.cif", "cifs/EC_opt.cif"]
    st, plan = _api(srv, "api/batch/plan", {"folder": "cifs", "files": files, "calc": "SP", "code": "qe",
                                            "selection": {}, "values": {"qe.ecutwfc": 61},
                                            "representative": "cifs/diamond_opt.cif"})
    assert st == 200, plan
    data = json.loads(plan["template"])
    # the CLI's options file for these answers (qe/schema.py's key, 61 Ry as the canonical float); the dimensionality
    # left to each file
    assert data == {"schema": "mace.convert-options/1", "code": "qe", "calc_type": "SP", "dimensionality": None,
                    "method": None, "values": {"qe.ecutwfc": 61.0}}
    by = {f["rel"]: f for f in plan["files"]}
    # QE writes all three since QE-DIM (EC as a molecule under Martyna-Tuckerman): each is its one-file run byte for
    # byte; the refusal half is a charged 2D cell, which QE refuses with R8_2D (qe/capabilities.py)
    from mace.codes.qe import capabilities as caps
    st, charged = _api(srv, "api/batch/plan", {"folder": "cifs", "files": files[:2], "calc": "SP", "code": "qe",
                                               "selection": {}, "values": {"qe.ecutwfc": 61, "qe.tot_charge": 1},
                                               "representative": "cifs/diamond_opt.cif"})
    assert st == 200, charged
    refused = {f["rel"]: f for f in charged["files"]}["cifs/hBN.cif"]
    assert refused["status"] == "refused" and caps.R8_2D in refused["message"], refused
    alone = {rel: _alone(srv, tmp_path, "qe", rel.split("/")[1], "--calc-type", "SP", "--qe-ecutwfc", "61")
             for rel in files}
    for rel in files:
        assert by[rel]["status"] == "ok" and by[rel]["changed_lines"] >= 1, by[rel]
        st, deck = 200, srv.req(f"api/batch/deck?batch_id={plan['batch_id']}&rel={rel}")[2]
        assert deck["deck"].encode("utf-8") == alone[rel][deck["deck_name"]], rel
    st, out = _api(srv, "api/batch/write", {"batch_id": plan["batch_id"]})
    assert st == 200 and out["code"] == 0, out
    B = srv.root / out["folder_rel"]
    assert B.name.startswith("batch_qe_SP_")
    assert (B / "options" / "template.json").read_text(encoding="utf-8") == plan["template"]
    ok = [rel for rel, f in by.items() if f["status"] == "ok"]
    assert sorted(p.name for p in (B / "inputs").iterdir()) == sorted(rel.split("/")[1] for rel in ok)
    assert out["commands"] == ["mace convert --code qe --batch --options-file %s/options/template.json --cif-dir "
                               "%s/inputs --output-dir %s" % (B.name, B.name, B.name)]
    assert (B / "commands.sh").stat().st_mode & 0o777 == 0o644
    assert sorted(out["inputs"]) == sorted(f"{out['folder_rel']}/{by[rel]['deck_name']}" for rel in ok)
    for rel in ok:
        stem = by[rel]["deck_name"][:-len(".pwi")]
        assert {k: v for k, v in _inputs(B).items() if k.startswith(stem + ".")} == alone[rel], rel
    batch = json.loads((B / "batch.json").read_text())
    assert batch["code"] == "qe" and batch["mode"] == "code" and ["mace " + c for c in batch["commands"]] == out["commands"]
    B, T = _reproduce(srv, out, tmp_path)
    assert _inputs(T) == _inputs(B)
    assert _tree(B / "options") == _tree(T / "options") and _tree(B / "inputs") == _tree(T / "inputs")
    shutil.rmtree(B)


def test_lammps_batch_writes_each_cif_as_alone(srv, tmp_path):
    files = ["cifs/diamond_opt.cif", "cifs/hBN.cif", "cifs/EC_opt.cif"]
    st, plan = _api(srv, "api/batch/plan", {"folder": "cifs", "files": files, "code": "lammps", "calc": "OPT"})
    assert st == 200 and plan["refused"] == 0, plan
    assert {tuple(f["files"]) for f in plan["files"]} == {(f["deck_name"], f["deck_name"][:-4] + ".data")
                                                          for f in plan["files"]}
    st, out = _api(srv, "api/batch/write", {"batch_id": plan["batch_id"], "name": "batch_lmp_test"})
    assert st == 200 and out["code"] == 0, out
    B = srv.root / out["folder_rel"]
    for rel in files:
        alone = _alone(srv, tmp_path, "lammps", rel.split("/")[1])
        stem = next(f["deck_name"] for f in plan["files"] if f["rel"] == rel)[:-len(".lmp")]
        assert {k: v for k, v in _inputs(B).items() if k.startswith(stem + ".")} == alone, rel
    B, T = _reproduce(srv, out, tmp_path)
    assert _inputs(T) == _inputs(B)
    shutil.rmtree(B)


# ------------------------------------------------------------------ (8) CRYSTAL unchanged
def test_a_crystal_batch_is_the_same_with_the_default_code_named(srv):
    trees = []
    for code in (None, "crystal"):
        st, r = _api(srv, "api/batch/scan", {"folder": "crystal", "filter": "cif", **({"code": code} if code else {})})
        assert st == 200 and "product" not in r, r
        st, plan = _api(srv, "api/batch/plan", {"folder": "crystal", "files": ["crystal/MgO.cif", "crystal/NaCl.cif"],
                                                "calc": "SP", "template_answers": {"maxcycle": 400},
                                                **({"code": code} if code else {})})
        assert st == 200 and plan["mode"] == "cif2d12", plan
        st, out = _api(srv, "api/batch/write", {"batch_id": plan["batch_id"], "name": "batch_SP_same"})
        assert st == 200 and out["code"] == 0, out
        B = srv.root / out["folder_rel"]
        trees.append(_tree(B, skip=("batch.json",)))
        shutil.rmtree(B)
    assert trees[0] == trees[1] and any(k.startswith("decks/") and k.endswith(".d12") for k in trees[0])


# ------------------------------------------------------------------ (9) follow-ups stay CRYSTAL's
@pytest.mark.parametrize("filt", ["followup", "failed", "d12"])
def test_another_code_scans_cifs_only(srv, filt):
    from mace.gui import batch
    st, r = _api(srv, "api/batch/scan", {"folder": "cifs", "filter": filt, "code": "qe"})
    assert st == 400 and r["error"] == batch.followup_other(), r
    assert batch.followup_other() == ("Follow-up batches of Quantum ESPRESSO and LAMMPS runs: set up one at a time "
                                      "(Calculation Setup on the run)")


# ------------------------------------------------------------------ the Settings method (M6): as single setup
#: code -> (the key the page sends, also the folder file's [setup] key; the settings value; MACE's default without it)
SETTING = {"qe": ("qe_functional", "PBESOL", "HSE06"), "lammps": ("lammps_force_field", "UFF", "UFF4MOF")}


def _methods(folder):
    """{run record: the method it names} of each run record in ``folder``."""
    return {p.name: json.loads(json.loads(p.read_text(encoding="utf-8"))["run"]["method_json"])["name"]
            for p in sorted(folder.glob("*.mace.json"))}


@pytest.mark.parametrize("code", ["qe", "lammps"])
@pytest.mark.parametrize("set_", [True, False], ids=["set", "unset"])
def test_a_batch_takes_the_pages_settings_method_as_single_setup(srv, code, set_):
    """The page's Settings method (Settings › Calculation defaults, sent with each code request as ``qe_functional``/
    ``lammps_force_field``) is in the batch's options file and is every file's method, each input byte-equal to the
    code pane's Write Input of that CIF from the same page; blank, it is MACE's own default even with the folder
    file's key, as for Write Input (the page's value is the only source, M6)."""
    key, value, default = SETTING[code]
    folder = "m6-%s-%s" % (code, "set" if set_ else "unset")
    names = ("diamond_opt.cif", "hBN.cif")
    _copy_cifs(srv.root / folder, names)
    if not set_:
        (srv.root / folder / "mace-folder.toml").write_text('[setup]\n%s = "%s"\n' % (key, value), encoding="utf-8")
    page = {"qe_functional": "", "lammps_force_field": "", key: value if set_ else ""}
    files = ["%s/%s" % (folder, n) for n in names]
    st, plan = _api(srv, "api/batch/plan", {"folder": folder, "files": files, "calc": "SP", "code": code,
                                            "selection": {}, "values": {}, "representative": files[0], **page})
    assert st == 200 and plan["refused"] == 0, plan
    data = json.loads(plan["template"])
    if code == "qe":
        assert data["method"] is None and data["values"].get("method.functional") == (value if set_ else None), data
    else:
        assert data["method"] == (value if set_ else None) and data["values"] == {}, data
    st, out = _api(srv, "api/batch/write", {"batch_id": plan["batch_id"], "name": "batch_m6"})
    assert st == 200 and out["code"] == 0, out
    B = srv.root / out["folder_rel"]
    want = value if set_ else default
    assert list(_methods(B).values()) == [want, want], _methods(B)
    written = _inputs(B)
    for rel in files:                                        # the pane's Write Input of each CIF, same page
        st, one = _api(srv, "api/setup/code/write", {"selection": {"code": code, "calc_type": "SP"}, "values": {},
                                                     "path": rel, "layout": "own", **page})
        assert st == 200 and one["code"] == 0, one
        own = srv.root / "setup" / rel.split("/")[1][:-len(".cif")]
        alone = _inputs(own)
        assert alone and {k: written.get(k) for k in alone} == alone, rel
        shutil.rmtree(own)
    shutil.rmtree(B)
    shutil.rmtree(srv.root / folder)


# ------------------------------------------------------------------ the page, end to end
@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    tmp = tmp_path_factory.mktemp("batch_codes_e2e")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    a = U.start_app(tmp, width=1400, height=1000, MACE_SITE_CONFIG=str(_site(tmp)), MACE_QE_PSEUDO_ROOT=str(pseudo))
    _copy_cifs(a[2] / "bcifs", ("diamond_opt.cif", "hBN.cif"))
    try:
        for n in ("diamond_opt.cif", "hBN.cif"):
            H.wait(a[0], "return !!window.MACE.fileByPath(arguments[0])", 30, "bcifs/" + n)
        yield a
    finally:
        U.stop_app(a)
        _writable(pseudo)


B = "#batch-host "


@pytest.mark.gui
def test_qe_pane_batch_prepare_preview_write_and_submit(app):
    from mace.gui import batch
    from test_setup_code_switch import code_pane
    drv = app[0]
    U.reset(drv, 1400, 1000)
    code_pane(drv, "bcifs/diamond_opt.cif", calc_type="SP")
    btn = drv.find_element("css selector", "#inspector .su-code-foot [data-cs=batch]")
    assert btn.text == "Batch Prepare + Submit…" and btn.is_enabled()
    texts = drv.execute_script("return [...document.querySelectorAll('#inspector .su-code-acts button')].map((b) => b.textContent)")
    assert texts == ["Preview", "Write Input", "Run on This Node…", "Submit…", "Batch Prepare + Submit…"], texts
    btn.click()
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === 2", 120)
    assert drv.execute_script("return document.querySelector('#doc-tabs .doc-tab.active .t').textContent") == \
        "Batch: bcifs · Quantum ESPRESSO"
    assert drv.execute_script("return window.__mace.doc().code") == "qe"     # the batch document's code (U-054)
    # the follow-up, deck and failed lists are CRYSTAL's: not drawn for another code, the reason stays (U-054)
    assert drv.execute_script(f"return document.querySelectorAll('{B}input[name=bat-filter]').length") == 0
    why = batch.followup_other()
    assert drv.execute_script(f"return document.querySelector('{B}#bat-cifs-only').textContent") == why
    assert drv.execute_script(f"return document.querySelector('{B}[data-b=calc]').value") == "SP"
    drv.find_element("css selector", f'{B}[data-go="settings"]').click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=code-form] .sf-layout')", 180)
    assert drv.execute_script(f"return document.querySelector('{B}[data-part=changed]').textContent") == \
        "No setting changed: every file gets the defaults."
    drv.find_element("css selector", f'{B}[data-go="preview"]').click()
    H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === 2", 300)
    rows = drv.execute_script(f"""return [...document.querySelectorAll('{B}[data-part=plan] tbody tr')].map((r) =>
        [...r.children].slice(0, 3).map((c) => c.textContent.trim()))""")
    assert [r[2] for r in rows] == ["ok", "ok"] and all(r[1].endswith(".pwi") for r in rows), rows
    drv.find_element("css selector", f'{B}[data-go="write"]').click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-act=write]') && !document.querySelector('{B}[data-act=write]').disabled", 30)
    assert drv.find_element("css selector", f"{B}[data-act=write]").text == "Write 2 Inputs"
    drv.find_element("css selector", f"{B}[data-act=write]").click()
    H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 300)
    cmd = drv.execute_script(f"return document.querySelector('{B}[data-part=commands]').textContent")
    assert cmd.startswith("mace convert --code qe --batch --options-file batch_qe_SP_") and "--cif-dir" in cmd, cmd
    folder = cmd.split("--output-dir ")[1].split()[0]
    assert (app[2] / "bcifs" / folder / "options" / "template.json").is_file()
    drv.find_element("css selector", f"{B}[data-act=submit]").click()
    H.wait(drv, "return !!document.querySelector('#submit-dialog[open]')", 15)
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && !d.querySelector('[data-part=previewing]')", 120)
    shown = drv.execute_script("return document.querySelector('#submit-dialog .dlg-body').innerText")
    assert f"bcifs/{folder}" in shown, shown
    drv.execute_script("document.querySelector('#submit-dialog').close()")
    U.no_errors(drv)
    shutil.rmtree(app[2] / "bcifs" / folder)


#: code -> (the page's Settings key, its value)
PAGE_SETTING = {"qe": ("qeFunctional", "PBESOL"), "lammps": ("lammpsForceField", "UFF")}


@pytest.mark.gui
@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_pages_settings_method_is_every_file_s(app, code):
    """Settings › Calculation defaults' Functional (QE) or Force field (LAMMPS) set: Batch Prepare + Submit… from the
    code pane writes every file with it, as the pane's own command does."""
    from test_setup_code_switch import code_pane
    drv = app[0]
    key, value = PAGE_SETTING[code]
    folder = "m6page-" + code
    _copy_cifs(app[2] / folder, ("diamond_opt.cif", "hBN.cif"))
    for n in ("diamond_opt.cif", "hBN.cif"):
        H.wait(drv, "return !!window.MACE.fileByPath(arguments[0])", 30, "%s/%s" % (folder, n))
    U.reset(drv, 1400, 1000)
    drv.execute_script("window.__mace.settings.set(arguments[0], arguments[1])", key, value)
    try:
        code_pane(drv, folder + "/diamond_opt.cif", code, "SP")
        drv.find_element("css selector", "#inspector .su-code-foot [data-cs=batch]").click()
        H.wait(drv, f"return document.querySelectorAll('{B}[data-part=rows] tbody tr').length === 2", 120)
        drv.find_element("css selector", f'{B}[data-go="settings"]').click()
        H.wait(drv, f"return !!document.querySelector('{B}[data-part=code-form] .sf-layout')", 180)
        drv.find_element("css selector", f'{B}[data-go="preview"]').click()
        H.wait(drv, f"return document.querySelectorAll('{B}[data-part=plan] tbody tr').length === 2", 300)
        drv.find_element("css selector", f'{B}[data-go="write"]').click()
        H.wait(drv, f"return !!document.querySelector('{B}[data-act=write]') && !document.querySelector('{B}[data-act=write]').disabled", 30)
        drv.find_element("css selector", f"{B}[data-act=write]").click()
        H.wait(drv, f"return !!document.querySelector('{B}[data-part=commands]')", 300)
        cmd = drv.execute_script(f"return document.querySelector('{B}[data-part=commands]').textContent")
        out = app[2] / folder / cmd.split("--output-dir ")[1].split()[0]
        assert list(_methods(out).values()) == [value, value], _methods(out)
    finally:
        drv.execute_script("window.__mace.settings.set(arguments[0], '')", key)
    U.no_errors(drv)
    shutil.rmtree(app[2] / folder)
