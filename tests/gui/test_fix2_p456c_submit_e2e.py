"""FIX2-P456c rows 6 and 7: GUI Submit and Run on This Node say what a run writes and what the CLI notes.

* RF456-R3-5 (round 207: CRYSTAL and QE may run in place, scratch stays the default): with "No scratch folder"
  ticked, the dialog's "The jobs write" (Submit) and "The run writes" (Run on This Node) lists name the folder the
  in-place run fills beside the input: a CRYSTAL deck's ``crys23/<job>/`` (a .d3's ``crys23/prop/<job>/``), a QE
  input's ``qe/<job>/`` (``local_run.in_place_dir``, ``--no-scratch``'s help: "CRYSTAL and QE: in its crys23/ or
  qe/ subfolder"). Unticked, the lists are as before.
* F456-208: a QE input changed after MACE wrote it gets one line from ``mace run`` and ``mace submit``
  (``mace.codes.qe.foreign.EDIT_LINE``: "<name>: hand-edited (changed after MACE wrote it); stored with the settings
  its text gives"); the dialog shows the same line in one "Notes" row on both routes. An unedited input and a
  CRYSTAL deck show none.

The server cases go through the real ``mace gui`` (``submit_util.Served``: the fake SLURM, HTTP, no browser); the
dialog cases click in the browser ``MACE_GUI_BROWSER`` names (Firefox, or Chromium on the Chromium lane). The QE
inputs are written by ``mace convert --code qe`` (``tests/test_input_hand_edit.convert``) and edited as that file's
``edit_qe`` does; the expected line is that file's ``QE_LINE`` (the text ``mace submit`` prints, asserted there).
"""
import shutil

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

pytestmark = pytest.mark.gui


def _qe(tmp, folder, name, edited):
    """A QE SP input written by ``mace convert`` into ``folder`` (edited after, when ``edited``): its path."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    from test_input_hand_edit import convert, edit_qe
    (tmp / name).mkdir(parents=True, exist_ok=True)
    pwi = convert(tmp / name, "qe", "SP")
    if edited:
        edit_qe(pwi)
    folder.mkdir(parents=True, exist_ok=True)
    for p in pwi.parent.iterdir():
        if p.is_file() and p.name.startswith(pwi.stem + "."):
            shutil.copy2(p, folder / p.name)
    return folder / pwi.name


# ---------------------------------------------------------------- the server (no browser)
def _ok(where, st, prev):
    """The preview answered; on SLURM it ran clean. Run on This Node's preview is ``mace run --dry-run``, which
    refuses on a node without CRYSTAL or pw.x (its refusal is shown; the lists do not depend on it)."""
    assert st == 200 and (where == "local" or prev.get("code") == 0), prev


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("f2c_submit")
    s = SU.Served(tmp)
    s.decks("ip/decks", ["m0", "m1"], SU.SP_D12)
    s.decks("ip/props", ["b0"], SU.BAND_D3, ext=".d3")
    (s.root / "ip" / "props" / "b0.f9").write_text("fort9\n")
    s.qe_edited = _qe(tmp, s.root / "qe_edit", "edited", True)
    s.qe_plain = _qe(tmp, s.root / "qe_plain", "plain", False)
    yield s
    s.stop()


@pytest.mark.parametrize("where, key", [("slurm", "job_writes"), ("local", "run_writes")])
def test_the_lists_name_the_in_place_folders(srv, where, key):
    st, prev = srv.preview(["ip/decks"], where=where, options={"no_scratch": True})
    _ok(where, st, prev)
    assert "--no-scratch" in prev["command"], prev["command"]
    assert {"ip/decks/crys23/m0/", "ip/decks/crys23/m1/"} <= set(prev[key]), prev[key]
    st, plain = srv.preview(["ip/decks"], where=where)
    _ok(where, st, plain)
    assert not [w for w in plain[key] if "/crys23/" in w], plain[key]
    assert [w for w in prev[key] if "/crys23/" not in w] == plain[key]          # the rest as before


@pytest.mark.parametrize("where, key", [("slurm", "job_writes"), ("local", "run_writes")])
def test_a_d3_and_a_qe_input_name_their_own_subfolders(srv, where, key):
    st, prev = srv.preview(["ip/props/b0.d3"], where=where, options={"no_scratch": True})
    _ok(where, st, prev)
    assert "ip/props/crys23/prop/b0/" in prev[key], prev[key]
    rel = srv.qe_plain.relative_to(srv.root).as_posix()
    st, prev = srv.preview([rel], where=where, options={"no_scratch": True})
    _ok(where, st, prev)
    assert f"qe_plain/qe/{srv.qe_plain.stem}/" in prev[key], prev[key]


@pytest.mark.parametrize("where", ["slurm", "local"])
def test_a_hand_edited_input_gets_one_note(srv, where):
    from test_input_hand_edit import QE_LINE
    rel = srv.qe_edited.relative_to(srv.root).as_posix()
    st, prev = srv.preview([rel], where=where)
    assert st == 200, prev
    assert prev["notes"] == [QE_LINE.format(srv.qe_edited.name)], prev.get("notes")
    for other in (srv.qe_plain.relative_to(srv.root).as_posix(), "ip/decks"):
        st, prev = srv.preview([other], where=where)
        assert st == 200 and prev["notes"] == [], (other, prev.get("notes"))


# ---------------------------------------------------------------- the dialog (the browser MACE_GUI_BROWSER names)
@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("selenium.webdriver")
    tmp = tmp_path_factory.mktemp("f2c_dialog")
    root = tmp / "proj"
    d = root / "decks"
    d.mkdir(parents=True)
    for n in ("mat1_sp", "mat2_sp"):
        (d / f"{n}.d12").write_text(SU.SP_D12)
    _qe(tmp, root / "qe_edit", "edited", True)
    fake = SU.FakeSlurm(tmp / "fs", {"sacct": {}})
    env = SU.fake_env(fake, tmp)
    env.pop("XDG_CACHE_HOME")
    env["MACE_VERSION_PROBE"] = "0"
    a = U.start_app(tmp, root=root, **env)
    try:
        yield a, fake
    finally:
        U.stop_app(a)


def _open(drv, paths):
    drv.execute_script("document.getElementById('submit-dialog')?.remove()")
    drv.execute_script("window.__mace.run('calc.submit', {paths: arguments[0]})", paths)
    H.wait(drv, "return !!document.querySelector('#submit-dialog[open]')", 30)
    _settled(drv)


def _settled(drv, timeout=90):
    H.wait(drv, "const d = document.querySelector('#submit-dialog'); return d && d.querySelector('[data-part=command]')"
                " && !d.querySelector('[data-part=previewing]')", timeout)


def _part(drv, name):
    return drv.execute_script("const e = document.querySelector(`#submit-dialog [data-part='${arguments[0]}']`);"
                              " return e ? e.innerText : null", name)


def _where(drv, where):
    drv.execute_script("document.querySelector(`#submit-dialog input[name=sub-where][value=${arguments[0]}]`).click()",
                       where)
    cli = "mace run" if where == "local" else "mace submit"
    H.wait(drv, "return ((document.querySelector('#submit-dialog [data-part=command]') || {}).textContent || '')"
                f".includes('{cli}') && !document.querySelector('#submit-dialog [data-part=previewing]')", 90)


def test_the_dialog_names_the_in_place_folder_when_ticked(app):
    (drv, base, root, *_), fake = app
    U.reset(drv)
    _open(drv, ["decks/mat1_sp.d12"])
    for where, part in (("slurm", "job-writes"), ("local", "run-writes")):
        _where(drv, where)
        assert "crys23" not in _part(drv, part), _part(drv, part)
        drv.find_element("css selector", '#submit-dialog [data-o="no_scratch"]').click()
        H.wait(drv, "return ((document.querySelector('#submit-dialog [data-part=command]') || {}).textContent || '')"
                    ".includes('--no-scratch') && !document.querySelector('#submit-dialog [data-part=previewing]')", 90)
        _settled(drv)
        assert "decks/crys23/mat1_sp/" in _part(drv, part).split("\n"), _part(drv, part)
        drv.find_element("css selector", '#submit-dialog [data-o="no_scratch"]').click()
        H.wait(drv, "return !((document.querySelector('#submit-dialog [data-part=command]') || {}).textContent || '')"
                    ".includes('--no-scratch') && !document.querySelector('#submit-dialog [data-part=previewing]')", 90)
        _settled(drv)
        assert "crys23" not in _part(drv, part), _part(drv, part)
    assert [c for c in fake.calls("sbatch") if "--test-only" not in c["argv"]] == []
    U.no_errors(drv)


def test_the_dialog_shows_the_hand_edited_note_on_both_routes(app):
    from test_input_hand_edit import QE_LINE
    (drv, base, root, *_), fake = app
    U.reset(drv)
    (pwi,) = (root / "qe_edit").glob("*.pwi")
    _open(drv, [f"qe_edit/{pwi.name}"])
    for where in ("slurm", "local"):
        _where(drv, where)
        H.wait(drv, "return !!document.querySelector('#submit-dialog [data-part=notes]')", 30)
        rows = drv.execute_script("return [...document.querySelectorAll('#submit-dialog .sub-row')]"
                                  ".filter((r) => r.querySelector('.sub-k').textContent === 'Notes')"
                                  ".map((r) => r.querySelector('.sub-v').innerText)")
        assert rows == [QE_LINE.format(pwi.name)], rows
    _open(drv, ["decks/mat1_sp.d12"])
    assert _part(drv, "notes") is None
    U.no_errors(drv)
