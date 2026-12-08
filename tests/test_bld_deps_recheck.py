"""A Builder kind grayed because a package or program is missing becomes available once it is installed, without
restarting the process (BUILDER BK80-BK82): ``deps.status`` keeps a found component and probes a missing one again;
``require``'s negative after a failed import stays until ``reset()``; ``mace build list`` and the MCP ``builder_list``
read the same status, so one process lists the kind once its package appears; and the GUI's Build menu asks for the
kind manifest again while a kind is grayed for a missing component (once per menu open, never per keystroke), and
not at all when nothing is missing.

Sources of the expected values (V2): the reasons are the module's own templates (``deps.MISSING_PACKAGE``,
``deps.MISSING_PROGRAM``) filled with the probe's fields; the stand-in packages, programs and kinds are written by
the test itself; the probe calls and the manifest requests are counted by the test.
"""
import importlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

from mace.builder import deps
from mace.core.refusal import RefusedError

GUI_DIR = Path(__file__).resolve().parent / "gui"
TITLE = "Stand-in kind"


@pytest.fixture(autouse=True)
def _fresh_probes():
    deps.reset()
    yield
    deps.reset()


def _counting(monkeypatch):
    calls = []
    real = deps._probe
    monkeypatch.setattr(deps, "_probe", lambda p: calls.append(p.name) or real(p))
    return calls


def test_a_missing_package_is_found_once_it_appears(tmp_path, monkeypatch):
    name = "bld_recheck_standin_" + uuid.uuid4().hex[:8]
    probe = deps.Probe("standin", "python", name, dist="standin", hint="pip install standin")
    monkeypatch.setattr(deps, "COMPONENTS", {"standin": probe})
    monkeypatch.syspath_prepend(str(tmp_path))
    calls = _counting(monkeypatch)
    missing = deps.MISSING_PACKAGE.format(kind="{kind}", package="standin", hint="pip install standin")
    assert deps.status("standin") == (False, missing)
    assert deps.status("standin") == (False, missing)
    assert calls == ["standin", "standin"]                       # a negative is probed again
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text("")
    assert deps.status("standin") == (True, "")                  # no reset(): the package that appeared is found
    assert deps.status("standin") == (True, "") and deps.status("standin") == (True, "")
    assert calls == ["standin"] * 3                              # a found component is kept (one probe)
    assert name not in sys.modules                               # found, never imported (BK80)
    assert deps.refusal("standin", TITLE) is None


def test_a_missing_program_is_found_once_it_appears(tmp_path, monkeypatch):
    target = "bld-recheck-standin-" + uuid.uuid4().hex[:8]
    probe = deps.Probe("standinprog", "program", target, hint="put it on PATH")
    monkeypatch.setattr(deps, "COMPONENTS", {"standinprog": probe})
    monkeypatch.setenv("PATH", str(tmp_path))
    calls = _counting(monkeypatch)
    missing = deps.MISSING_PROGRAM.format(kind="{kind}", program=target, hint="put it on PATH")
    assert deps.status("standinprog") == (False, missing)
    assert deps.refusal("standinprog", TITLE).reason == missing.format(kind=TITLE)   # the grayed text is unchanged
    exe = tmp_path / target
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    assert deps.status("standinprog") == (True, "")
    assert deps.status("standinprog") == (True, "")
    assert calls == ["standinprog"] * 3                          # missing twice (status, refusal), found once


def test_a_failed_import_keeps_the_kind_grayed_until_reset(tmp_path, monkeypatch):
    """BK82: an installed but broken package (the probe finds it, the import fails) stays grayed."""
    name = "bld_recheck_broken_" + uuid.uuid4().hex[:8]
    probe = deps.Probe("standin", "python", name, dist="standin", hint="pip install standin")
    monkeypatch.setattr(deps, "COMPONENTS", {"standin": probe})
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text("raise ImportError('a broken stand-in')\n")
    missing = deps.MISSING_PACKAGE.format(kind="{kind}", package="standin", hint="pip install standin")
    assert deps.status("standin") == (True, "")                  # find_spec finds it; nothing is imported
    with pytest.raises(RefusedError) as e:
        with deps.require("standin", TITLE):
            importlib.import_module(name)
    assert e.value.refusals[0].reason == missing.format(kind=TITLE)
    assert "standin" in deps._BROKEN
    calls = _counting(monkeypatch)
    assert deps.status("standin") == (False, missing)            # the stand-in is still there: no re-probe
    assert deps.status("standin") == (False, missing)
    assert calls == []
    deps.reset()
    assert not deps._BROKEN and deps.status("standin") == (True, "")


# ---------------------------------------------------------------- a program's version in the build record (BK33)

def _wheel(tmp_path, name, version):
    """A stand-in distribution ``name`` whose RECORD installs ``bin/<name>`` (the layout of Packmol's wheel)."""
    site, bindir = tmp_path / "site", tmp_path / "bin"
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    bindir.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "RECORD").write_text(f"../bin/{name},,\n{info.name}/METADATA,,\n{info.name}/RECORD,,\n")
    exe = bindir / name
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return site, bindir


def test_a_program_from_a_wheel_records_the_wheels_version(tmp_path, monkeypatch):
    from mace.builder import record
    name = "bldrecheckprog" + uuid.uuid4().hex[:8]
    site, bindir = _wheel(tmp_path, name, "21.2.3")                     # the version is the stand-in's own
    monkeypatch.setattr(deps, "COMPONENTS", {
        "prog": deps.Probe("prog", "program", name, dist=name, hint=f"pip install {name}"),
        "nodist": deps.Probe("nodist", "program", name, hint="build it yourself")})
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PATH", str(bindir))
    assert record.component_version("prog") == "21.2.3"
    assert record.component_version("nodist") == "unknown"            # no distribution to ask
    other = tmp_path / "own"                                             # a user's own build first on PATH
    other.mkdir()
    (other / name).write_text("#!/bin/sh\nexit 0\n")
    (other / name).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(other), str(bindir)]))
    assert record.component_version("prog") == "unknown"
    monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
    assert record.component_version("prog") == "unknown"


def test_packmol_from_its_wheel_reports_its_version():
    """Where Packmol came from its PyPI wheel (the requirements-optional.txt line), the record names its version."""
    from mace.builder import record
    import importlib.metadata as metadata
    import shutil
    try:
        version = metadata.version("packmol")
    except metadata.PackageNotFoundError:
        pytest.skip("the packmol wheel is not installed here")
    exe = shutil.which("packmol")
    if not exe or Path(exe).parent != Path(sys.executable).parent:
        pytest.skip("the packmol on PATH is not this environment's (its wheel puts it beside the interpreter)")
    assert record.component_version("packmol") == version


# ---------------------------------------------------------------- the routes: mace build list and MCP builder_list

KINDS_SRC = '''"""A stand-in kind for tests/test_bld_deps_recheck.py: one kind needing the component {comp!r}."""
from mace.builder.base import Built, BuilderKind, Placement


def build(values, *, ctx, seed=None):
    return Built(structure=None, summary="never run")


KINDS = (BuilderKind(id="test.recheck", title={title!r}, group="molecule", fn={mod!r} + ":build", produces=(0,),
                     components=({comp!r},), pool=True,
                     placement=Placement(category="Build: Molecule", order=900, when="always")),)
'''


def _missing_python_component():
    """A real Builder python component that this interpreter does not have (the stand-in's name), or skip."""
    for name, p in deps.COMPONENTS.items():
        if p.kind == "python" and importlib.util.find_spec(p.target) is None:
            return name, p
    pytest.skip("every Builder python package is installed here; the stand-in needs one that is missing")


def _stand_in(tmp_path):
    comp, probe = _missing_python_component()
    kinds_dir, pkg_dir = tmp_path / "kinds", tmp_path / "site"
    kinds_dir.mkdir()
    pkg_dir.mkdir()
    mod = "bld_recheck_kinds_" + uuid.uuid4().hex[:8]
    (kinds_dir / f"{mod}.py").write_text(KINDS_SRC.format(comp=comp, title=TITLE, mod=mod))
    return comp, probe, mod, kinds_dir, pkg_dir


def _appear(pkg_dir, probe):
    (pkg_dir / probe.target).mkdir()
    (pkg_dir / probe.target / "__init__.py").write_text('"""A stand-in package (tests/test_bld_deps_recheck.py)."""\n')


def _entry(manifest):
    return next(k for k in manifest["kinds"] if k["id"] == "test.recheck")


def test_build_list_and_mcp_list_show_a_package_installed_in_the_same_process(tmp_path, monkeypatch, capsys):
    from mace.builder import cli, mcp
    comp, probe, mod, kinds_dir, pkg_dir = _stand_in(tmp_path)
    monkeypatch.syspath_prepend(str(pkg_dir))
    monkeypatch.syspath_prepend(str(kinds_dir))
    monkeypatch.setenv(cli.TEST_HOOKS_ENV, "1")
    monkeypatch.setenv(cli.TEST_KINDS_ENV, mod)
    want = deps.MISSING_PACKAGE.format(kind=TITLE, package=probe.target, hint=probe.hint)
    before = _entry(mcp.builder_list(full=True))
    assert before["available"] is False and before["refusals"][0]["reason"] == want
    assert before["refusals"][0]["category"] == "build"
    assert cli.main(["list", "--json"]) == 0
    assert _entry(json.loads(capsys.readouterr().out))["available"] is False
    _appear(pkg_dir, probe)
    assert _entry(mcp.builder_list(full=True))["available"] is True              # the same process, no reset()
    assert cli.main(["list", "--json"]) == 0
    assert _entry(json.loads(capsys.readouterr().out))["available"] is True
    assert probe.target not in sys.modules


# ---------------------------------------------------------------- the GUI's Build menu

def _gui():
    pytest.importorskip("selenium.webdriver")
    pytest.importorskip("ase")
    if str(GUI_DIR) not in sys.path:
        sys.path.insert(0, str(GUI_DIR))
    import guiharness as H
    import p4util as U
    return H, U


def _open_build(H, drv):
    drv.execute_script("""const b = [...document.querySelectorAll('.menu-top')].find((x) => x.textContent.trim() === 'Build');
        b.focus(); b.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))""")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Build\"]')", 10)


def _open_sub(H, drv, label):
    _open_build(H, drv)
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"Build\"] .menu-item')].find((b) => b.textContent.trim() === 'Builder').click()")
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"Builder\"]')", 10)
    drv.execute_script("[...document.querySelectorAll('.menu[aria-label=\"Builder\"] .menu-item')].find((b) => b.textContent.trim() === arguments[0]).click()", label)
    H.wait(drv, "return !!document.querySelector('.menu[aria-label=\"' + arguments[0] + '\"]')", 10, label)
    rows = drv.execute_script("""return [...document.querySelectorAll('.menu[aria-label="' + arguments[0] + '"] .menu-item')].map((b) =>
        ({id: b.dataset.cmdId, disabled: b.getAttribute('aria-disabled') === 'true', title: b.title}))""", label)
    return {r["id"]: r for r in rows}


def _keys_in_menu(drv, n=3):
    for _ in range(n):
        drv.execute_script("const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowDown', bubbles: true, cancelable: true}))")


def _close(H, drv):
    for _ in range(3):
        drv.execute_script("const a = document.activeElement || document.body; a.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, cancelable: true}))")
    H.wait(drv, "return !document.querySelector('.menu')", 10)


def _answered(H, drv, manifest, before):
    """Wait until the manifest request an open started has ended: Resource Timing adds an entry when a request
    ends, and an open while a request runs shares it (js/lazy/builder_manifest.js install), so an open made
    before it ends would get the answer of a request made before the package appeared."""
    H.wait(drv, "return performance.getEntriesByType('resource').filter((r) => r.name.includes(arguments[0])).length"
                " > arguments[1]", 30, manifest, before)


def _settle(drv, ms=1500):
    drv.execute_async_script("const done = arguments[arguments.length - 1]; setTimeout(() => done(true), arguments[0])", ms)


def _grayed_for_missing(manifest):
    """As the Build menu reads it: a kind with a menu command that has a "build" refusal (a missing component)."""
    return any(r.get("category") == "build" for k in manifest["kinds"]
               if k["placement"] and not k["action_ids"] for r in k["refusals"])


@pytest.mark.gui
def test_the_build_menu_offers_a_kind_once_its_package_appears(tmp_path):
    H, U = _gui()
    comp, probe, mod, kinds_dir, pkg_dir = _stand_in(tmp_path)
    root, xdg = H.examples_copy(tmp_path), tmp_path / "xdg"
    proc, base, _ = H.start_server(root, xdg, MACE_GUI_TEST_HOOKS="1", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2",
                                   MACE_GUI_TEST_BUILDER_KINDS=mod,
                                   PYTHONPATH=os.pathsep.join([str(kinds_dir), str(pkg_dir), str(GUI_DIR)]))
    drv = None
    cid = "build.test.recheck"
    want = deps.MISSING_PACKAGE.format(kind=TITLE, package=probe.target, hint=probe.hint)
    manifest = "api/builder/manifest"
    try:
        drv = H.firefox()
        H.load(drv, base)
        H.wait(drv, "return window.__mace.commands.some((c) => c.id === arguments[0])", 90, cid)
        assert drv.execute_script("return window.__mace.menuReason(arguments[0])", cid) == ""
        # an open while the kind is grayed for its missing package asks once, whatever keys are pressed in the menu
        t0 = H.now_ms(drv)
        _open_build(H, drv)
        _keys_in_menu(drv)
        _close(H, drv)
        _settle(drv)
        assert len(H.requests_since(drv, t0, manifest)) == 1
        n = len(H.requests_since(drv, 0, manifest))
        rows = _open_sub(H, drv, "Molecule")
        assert not rows[cid]["disabled"] and rows[cid]["title"] == want      # enabled "(needs setup)", the reason in its tooltip, still listed
        _close(H, drv)
        _answered(H, drv, manifest, n)                                       # this open asked again (still grayed)
        _appear(pkg_dir, probe)
        _open_build(H, drv)                                                  # this open asks again
        _close(H, drv)
        H.wait(drv, "return window.__mace.menuReason(arguments[0]) === ''", 30, cid)
        st, _, now = U.req(base, manifest)
        n = len(H.requests_since(drv, 0, manifest))
        rows = _open_sub(H, drv, "Molecule")
        assert not rows[cid]["disabled"], rows[cid]
        _close(H, drv)
        if _grayed_for_missing(now):                  # another kind grayed for a missing component: this open asked
            _answered(H, drv, manifest, n)
        # with nothing grayed for a missing component, a menu open asks nothing
        assert st == 200 and _entry(now)["available"] is True
        t1 = H.now_ms(drv)
        _open_build(H, drv)
        _keys_in_menu(drv)
        _close(H, drv)
        _settle(drv)
        assert len(H.requests_since(drv, t1, manifest)) == (1 if _grayed_for_missing(now) else 0)
        U.no_errors(drv)
    finally:
        if drv is not None:
            drv.quit()
        proc.terminate()
        proc.wait(timeout=15)
