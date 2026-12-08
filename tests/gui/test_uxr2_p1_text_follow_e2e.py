"""U-193 (G3-08, G3b-19): the text view's liveness chip and Follow (tail) belong to a run's output or log that is not
finished. The text routes say whether a file is a run's output or log (run_output); an input deck, a job script, a
record and a finished output show no chip and are not followed; an unfinished output keeps both. The real `mace gui`
on a copy of examples/gui; MACE_GUI_BROWSER's browser."""
import pytest

import guiharness as H
import p4util as U

pytest.importorskip("selenium.webdriver")


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("follow")
    root = H.examples_copy(tmp)
    (root / "outputs" / "Si_sp.sh").write_text("#!/bin/bash\n#SBATCH --ntasks=4\ncrystal < Si_sp.d12 > Si_sp.out\n")
    (root / "outputs" / "Si_sp.mace.json").write_text('{"record": {"code": "crystal"}}\n')
    a = U.start_app(tmp, root=root)
    try:
        yield a
    finally:
        U.stop_app(a)


@pytest.mark.parametrize("path,run", [("outputs/Si_sp.d12", False), ("outputs/Si_sp.sh", False),
                                      ("outputs/Si_sp.mace.json", False), ("outputs/Si_sp.out", True),
                                      ("outputs/Ag2Br3_opt_unfinished.out", True)])
def test_the_routes_say_whether_it_is_a_run_output(app, path, run):
    base = app[1]
    for route in ("api/text/lines?path=", "api/text?path="):
        st, _, r = U.req(base, route + path)
        assert st == 200 and r.get("run_output") is run, (route, path, st, {k: r.get(k) for k in ("run_output", "finished")})


def _chip(drv, path):
    U.reset(drv)
    drv.execute_async_script("Promise.resolve(window.__mace.openAsText(arguments[0])).then(() => arguments[1](), () => arguments[1]())", path)
    H.wait(drv, "const d = window.__mace.doc(); return d && d.kind === 'text' && (d.srcPath || d.path) === arguments[0] && d.lines !== undefined && d.lines !== null", 30, path)
    return drv.execute_script("const l = document.querySelector('.tv-live'); return {shown: !!l && !l.hidden, chip: l ? l.querySelector('.live-chip').textContent : '',"
                              " follow: !!(window.__mace.textView && window.__mace.textView.follow && window.__mace.textView.follow())}")


@pytest.mark.parametrize("path", ["outputs/Si_sp.d12", "outputs/Si_sp.sh", "outputs/Si_sp.out"])
def test_no_chip_and_no_follow(app, path):
    c = _chip(app[0], path)
    assert not c["shown"] and not c["follow"], (path, c)


def test_an_unfinished_output_is_followed(app):
    c = _chip(app[0], "outputs/Ag2Br3_opt_unfinished.out")
    assert c["shown"] and c["follow"] and c["chip"], c
    U.no_errors(app[0])


def test_the_chip_goes_when_the_run_finishes(app):
    drv, root = app[0], app[2]
    live = root / "outputs" / "live_run.out"
    live.write_bytes((root / "outputs" / "Ag2Br3_opt_unfinished.out").read_bytes())
    U.req(app[1], "api/files")
    drv.execute_script("window.__maceLiveScale = 0.1")
    try:
        c = _chip(drv, "outputs/live_run.out")
        assert c["shown"] and c["follow"], c
        with open(live, "ab") as fh:
            fh.write(b"\n TOTAL CPU TIME =   12.3\n EEEEEEEEEE TERMINATION  DATE 27 11 2026\n")
        H.wait(drv, "return document.querySelector('.tv-live').hidden", 30)
    finally:
        drv.execute_script("window.__maceLiveScale = 1")
    U.no_errors(drv)
