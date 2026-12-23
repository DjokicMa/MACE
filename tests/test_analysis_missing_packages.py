"""``mace analyze``, the GUI's analysis tasks and MCP where ase or scipy is not installed: a sentence that names the
package and how to get it, never a traceback or a server error.

A package is hidden from a child process as ``test_bld_optional_deps`` does it (its ``BLOCKER``), so these tests run with
the packages installed and without them. The sentence is the Builder's (``test_fix_p3f_builder.py`` pins it there).
"""
import json
import pickle
import re
import sys
import time
from pathlib import Path

import pytest

from helpers import REPO_ROOT, mace_env, run_mace
from mace.analysis import cli
from mace.builder import deps
from mace.core import missing
from test_bld_optional_deps import BLOCKER

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))
import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"
NEEDS = "{} needs the Python package {} (pip install {})"
ONE_FILE = {"symmetry": (), "refine": ("--structure", MGO)}      # beside cli.MULTI
#: the tools that read no structure file and need no package beyond MACE's core ones, or that ask for their own
OTHERS = {"peaks", "index", "rcsr", "zeopp", "elastic", "phonopy"}


def says(what, package):
    return NEEDS.format(what, package, package)


def hiding(tmp_path, package):
    folder = tmp_path / "blocker"
    folder.mkdir(exist_ok=True)
    (folder / "sitecustomize.py").write_text(BLOCKER, encoding="utf-8")
    return {"PYTHONPATH": str(folder), "MACE_TEST_HIDE": package}


@pytest.fixture
def pattern(tmp_path):
    path = tmp_path / "pattern.xy"
    path.write_text("".join(f"{5 + 0.05 * i:.2f} {900 if i in (640, 760) else 10}\n" for i in range(1500)))
    return path


def refused(tmp_path, package, tool, *args):
    """``mace analyze TOOL`` ends with status 2 and the sentence as its one line."""
    r = run_mace("analyze", tool, *map(str, args), cwd=tmp_path, env=mace_env(tmp_path, **hiding(tmp_path, package)))
    assert (r.returncode, r.stdout) == (2, ""), r.stdout + r.stderr
    assert r.stderr == says(f"mace analyze {tool}", package) + "\n"


def test_every_tool_is_covered():
    assert set(cli.TOOLS) == set(cli.MULTI) | set(ONE_FILE) | OTHERS


@pytest.mark.parametrize("tool", [*cli.MULTI, *ONE_FILE])
def test_a_tool_that_reads_a_structure_without_ase(tmp_path, pattern, tool):
    refused(tmp_path, "ase", tool, pattern if tool == "refine" else MGO, *ONE_FILE.get(tool, ()))


@pytest.mark.parametrize("tool", [*cli.MULTI, *ONE_FILE])
def test_a_tool_that_reads_a_structure_without_scipy(tmp_path, pattern, tool):
    pytest.importorskip("ase", reason="the structure is read with ASE first")
    refused(tmp_path, "scipy", tool, pattern if tool == "refine" else MGO, *ONE_FILE.get(tool, ()))


@pytest.mark.parametrize("package, tool, more", [("scipy", "peaks", ()), ("scipy", "index", ("--cell", 4, 4, 4, 90, 90, 90)),
                                                 ("ase", "rcsr", None)])
def test_a_tool_that_reads_no_structure(tmp_path, pattern, package, tool, more):
    refused(tmp_path, package, tool, *(("status",) if more is None else (pattern, *more)))


@pytest.mark.parametrize("tool", ["porosity", "bonds"])
def test_several_files(tmp_path, tool):
    r = run_mace("analyze", tool, str(MGO), str(MGO), "--json", cwd=tmp_path, env=mace_env(tmp_path, **hiding(tmp_path, "ase")))
    why = says(f"mace analyze {tool}", "ase")
    assert r.returncode == 1 and [x["error"] for x in json.loads(r.stdout)] == [why, why]
    assert r.stderr == f"{MGO}: error: {why}\n" * 2


# ------------------------------------------------------------------ the GUI and MCP
@pytest.fixture(scope="module", params=["ase", "scipy"])
def gui(request, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("missing")
    (tmp / "root").mkdir()
    (tmp / "root" / "MgO.cif").write_bytes(MGO.read_bytes())
    proc, base, _ = H.start_server(tmp / "root", tmp / "xdg", MACE_GUI_NO_WARMUP="1", **hiding(tmp, request.param))
    yield base, request.param
    proc.terminate()
    proc.wait(timeout=15)


def analyzed(base, tool, **body):
    st, _, r = U.post(base, "api/analysis/run", {"tool": tool, "params": {}, "wait": 30, **body})
    end = time.time() + 60
    while st == 202 and time.time() < end:
        time.sleep(0.2)
        st, _, r = U.req(base, f"api/tasks/{r['task']['id']}/result")
    assert "Traceback" not in json.dumps(r)
    return st, r["error"]


def test_a_gui_analysis_task(gui):
    """What a task needs is said by the task (422), what opening the structure needs by the server (503, as shipped)."""
    base, hidden = gui
    opened = {"source": {"path": "MgO.cif"}}
    if hidden == "scipy":
        pattern = "".join(f"{5 + 0.05 * i:.2f} {900 if i in (640, 760) else 10}\n" for i in range(1500))
        assert analyzed(base, "peaks", pattern_text=pattern) == (422, says("Peak search", "scipy"))
        pytest.importorskip("ase", reason="the structure is read with ASE first")
    st, why = analyzed(base, "porosity", **opened)
    assert (st, why) in ((422, says("Porosity", hidden)),
                         (503, f"this needs the package {hidden} (in MACE's requirements.txt), which is not installed for this "
                               f"Python: pip install {hidden}"))


def test_the_gui_s_list_of_reference_nets(gui):
    base, hidden = gui
    if hidden == "scipy":
        pytest.importorskip("ase", reason="the nets are built with ASE first")
    st, _, r = U.req(base, "api/analysis/info")
    assert st == 200 and r["rcsr"]["error"] == says("The list of reference nets", hidden)


@pytest.mark.parametrize("tool", ["analysis_porosity", "analysis_pxrd", "analysis_topology"])
def test_mcp(tmp_path, tool):
    from test_mcp_server import Client
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "MgO.cif").write_bytes(MGO.read_bytes())
    c = Client(tmp_path / "root", "--transport", "builtin", env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"), **hiding(tmp_path, "ase")})
    try:
        c.initialize()
        r = c.call(tool, {"path": "MgO.cif"})
    finally:
        c.close()
    assert r["isError"] and r["content"][0]["text"] == says("This tool", "ase")


# ------------------------------------------------------------------ what is no missing package
def test_other_import_errors_are_shown_whole():
    assert missing.missing_module(ImportError("broken wheel", name="ase"), "x") is None
    assert missing.missing_module(ModuleNotFoundError("No module named 'mace.nothing'", name="mace.nothing"), "x") is None
    assert missing.missing_module(ModuleNotFoundError("No module named 'numpy.nothing'", name="numpy.nothing"), "x") is None
    assert missing.missing_module(ModuleNotFoundError("no name"), "x") is None and missing.missing_module(KeyError("ase"), "x") is None


@pytest.mark.parametrize("module", missing.PIP_NAMES)
def test_the_sentence_gives_the_name_pip_knows(module):
    package = {"yaml": "pyyaml", "skimage": "scikit-image", "Bio": "biopython", "PIL": "Pillow"}.get(module, module)
    assert missing.missing_module(ModuleNotFoundError(name=module), "This") == says("This", package)


def test_the_pip_names_are_those_of_the_requirements_and_of_the_builder():
    """Every package MACE's requirements files install has its row (packmol is a program), and no name is only MACE's."""
    wanted = {re.split(r"[<>=!~ ;\[]", line)[0].lower() for name in ("requirements.txt", "requirements-optional.txt")
              for line in (REPO_ROOT / name).read_text(encoding="utf-8").splitlines() if line.strip() and line[0] not in "#-"}
    known = {package.lower() for package in missing.PIP_NAMES.values()}
    assert known - {"pillow"} == wanted - {"packmol"}                # Pillow comes with matplotlib
    for probe in deps.COMPONENTS.values():
        if probe.kind == "python":
            assert missing.PIP_NAMES[probe.target].lower() == probe.dist.lower()


@pytest.mark.parametrize("part", ["_sqlite3", "_lzma", "tkinter", "readline"])
def test_a_part_of_python_is_named_without_pip(part):
    assert missing.missing_module(ModuleNotFoundError(name=part), "This") == (
        f"This needs {part}, a part of Python itself that this Python was installed without")


@pytest.mark.parametrize("module", ["calc_detection", "no_such_package"])
def test_an_unknown_module_is_shown_whole_and_mcp_advises_nothing(module):
    from mace.mcp_server.server import _plain
    exc = ModuleNotFoundError(f"No module named '{module}'", name=module)
    assert missing.missing_module(exc, "This") is None
    assert _plain(exc) == f"This tool cannot load a module it needs: No module named '{module}'"


def test_the_sentence_survives_a_worker_process(monkeypatch):
    monkeypatch.setitem(missing.PIP_NAMES, "no_such_package", "no_such_package")
    with pytest.raises(missing.MissingPackage) as e:
        with missing.needs("This"):
            import no_such_package.inside  # noqa: F401
    back = pickle.loads(pickle.dumps(e.value))
    assert (str(back), back.name) == (says("This", "no_such_package"), "no_such_package")
    assert missing.missing_module(back, "another subject") == str(back)
