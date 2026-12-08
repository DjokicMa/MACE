"""The Builder's surfaces agree (BUILDER BK101, BK97-BK99; PB-A6 §2 (B)): for every non-hidden kind, the CLI's kinds
(``mace build list --json``), the manifest's and MCP's (``builder_describe`` answers each, run by ``builder_run`` or
``builder_report``, or by the kind's own ``mcp_tool``, BK12/BK100) are the same; each kind's parameter keys, resolved
defaults and refusal texts are the same on the CLI, the GUI's form and MCP (``mcp.kind_schema``, the settings
``builder_run`` checks; with CODES §10.5's R30 exception: MCP's own type, enum and bound texts).

No kind is named here: the lists come from the registry, so a kind a later WP adds is covered as it lands. The
expected values are the registry's and the schema's own answers in this process (differential), never typed.
"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT, MACE_CLI, mace_env

GUI_TESTS = REPO_ROOT / "tests" / "gui"
MGO = REPO_ROOT / "examples" / "gui" / "structures" / "MgO.cif"


def _env(tmp_path, **extra):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"), **extra)


def _mace(tmp_path, *args):
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(tmp_path),
                       env=_env(tmp_path), capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    return r.stdout


@pytest.fixture(scope="module")
def reg():
    from mace.builder import default_registry
    return default_registry()


@pytest.fixture(scope="module")
def mcp_tools(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldmcp")
    return _mace(tmp, "mcp", "--list-tools", "--root", tmp)


def _dispatcher(root):
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    return Dispatcher(ServerConfig(root=root))


def _sel(kind):
    from mace.core.selection import PartialSelection
    return PartialSelection(extra={"kind": kind.id})


def test_cli_kinds_manifest_kinds_and_mcp_tools_are_one_list(tmp_path, reg, mcp_tools):
    from mace.builder import mcp
    cli_ids = [k["id"] for k in json.loads(_mace(tmp_path, "build", "list", "--json"))["kinds"]]
    assert cli_ids == [k["id"] for k in reg.manifest()["kinds"]] == [k.id for k in reg.kinds()]
    names = [s.name for s in mcp.plugin_specs()]
    assert names == ["builder_describe", "builder_run", "builder_report"]
    for kind in reg.kinds():
        described = mcp.builder_describe(kind.id)
        tool = kind.mcp_tool or described["run_with"]
        assert described["id"] == kind.id and described["run_with"] == tool, kind.id
        assert f"  {tool}" in mcp_tools, (kind.id, tool)
        assert (tool in names) == (kind.mcp_tool is None), kind.id
    for fixed in mcp.FIXED:
        assert f"  {fixed}" in mcp_tools, fixed


def test_parameter_keys_and_resolved_defaults_agree(reg):
    from mace.builder import cli, mcp
    from mace.codes import schema
    forms = {k["id"]: k["form"] for k in reg.manifest()["kinds"]}
    for kind in reg.kinds():
        specs = reg.specs(kind)
        keys = [s.key for s in specs]
        parser = cli._run_parser(kind, specs)
        flags = [a.dest for a in parser._actions if a.dest in keys]
        assert sorted(set(flags)) == sorted(keys), kind.id
        fields = {f["key"]: f for f in forms[kind.id]["fields"]}
        assert sorted(fields) == sorted(keys), kind.id
        resolved, _ = schema.validate_with_origins(specs, {}, _sel(kind))      # the visible specs (run's resolution)
        for spec in specs:
            r = resolved.get(spec.key)
            if r is not None:
                want = None if r.value is None else schema._surface(spec, r.value, "gui")
                assert fields[spec.key]["default"]["value"] == want, (kind.id, spec.key)
        if kind.mcp_tool:
            continue                                   # BK100: the existing tool keeps its own schema
        props = mcp.kind_schema(kind)["properties"]
        assert sorted(props) == sorted(k.replace(".", "_") for k in keys), kind.id
        for spec in specs:                             # the MCP default is the form's (atoms 1-based on both)
            assert props[spec.key.replace(".", "_")].get("default") == fields[spec.key]["default"]["value"], (
                kind.id, spec.key)


def _bad_bound(spec):
    c = spec.constraints
    if spec.type == "int" and c.max is not None:
        return int(c.max) + 1
    if spec.type == "float" and c.max is not None:
        return float(c.max) * 2 + 1
    return None


def test_bound_refusals_agree_on_cli_and_gui_and_mcp_uses_its_own_text(reg):
    """R30: a value out of bounds is refused with the codec's text on the CLI and the GUI; MCP's ``check`` answers
    first with its own text (CODES §10.5's exception)."""
    from mace.builder import cli, mcp
    from mace.codes import schema
    from mace.core.refusal import RefusedError
    from mace.mcp_server.registry import ArgumentError, check
    seen = 0
    for kind in reg.kinds():
        if kind.accepts or kind.enumerates:
            continue
        specs = reg.specs(kind)
        for spec in specs:
            bad = _bad_bound(spec)
            if bad is None:
                continue
            ns = cli._run_parser(kind, specs).parse_args([schema._flag(spec), str(bad)])
            with pytest.raises(ValueError) as cli_exc:
                schema.values_from_namespace(ns, specs)
            with pytest.raises(RefusedError) as gui_exc:
                reg.run(kind, values={spec.key: bad}, surface="gui")
            assert str(cli_exc.value) in [r.reason for r in gui_exc.value.refusals], (kind.id, spec.key)
            if not kind.mcp_tool:
                with pytest.raises(ArgumentError):
                    check(mcp.kind_schema(kind), {spec.key.replace(".", "_"): bad})
            seen += 1
    assert seen


def test_a_check_refusal_is_one_text_on_the_cli_the_gui_and_mcp(tmp_path, reg):
    """A value inside the JSON Schema that the kind's own check refuses: the same text everywhere (BK8). Found from
    the registry: the first visible int spec with a ``check_fn`` whose maximum is refused once each choice is set
    to its second-last value."""
    pytest.importorskip("ase")
    from mace.builder import cli, mcp
    from mace.codes import schema
    from mace.core.refusal import RefusedError
    case = None
    for kind in reg.kinds():
        # a kind with a data component (a fetch kind) is never run here: a source-less build of it is a request
        if kind.accepts or kind.enumerates or kind.mcp_tool or reg.availability(kind) or mcp._data(kind):
            continue
        specs = reg.specs(kind)
        base = {s.key: s.choices[-2] for s in specs if s.type == "choice" and len(s.choices) > 1}
        base.update({s.key: ["Cu"] for s in specs if s.type == "elements" and s.required})
        visible, _ = schema.validate_with_origins(specs, base, _sel(kind))
        for spec in specs:
            if spec.key in visible and spec.check_fn and spec.type == "int" and spec.constraints.max is not None:
                values = {**base, spec.key: int(spec.constraints.max)}
                try:
                    reg.run(kind, values=values, surface="gui")
                except RefusedError as exc:
                    case = (kind, specs, values, exc.refusals[0].reason)
                    break
        if case:
            break
    if case is None:
        pytest.skip("no kind has a check_fn that refuses a value inside its bounds")
    kind, specs, values, text = case
    by_key = {s.key: s for s in specs}
    argv = ["build", "run", kind.id, "--no-input"]
    for k, v in values.items():
        argv += [schema._flag(by_key[k]), *(map(str, v) if isinstance(v, list) else [str(v)])]
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], cwd=str(tmp_path), env=_env(tmp_path),
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and text in r.stderr, (r.stdout, r.stderr)
    out = _dispatcher(tmp_path).call_tool("builder_run", {"kind": kind.id, "settings": {
        k.replace(".", "_"): v for k, v in values.items()}})
    assert out["isError"] and text in out["content"][0]["text"], out


FILE_KINDS = '''
from mace.builder.base import BuilderKind, Placement
from mace.core.options import OptionSpec
_FILE = OptionSpec(key="parfile.input", type="file", default=None, required=True, scope="builder",
                   label="Input file", help="A file in the served folder")
KINDS = (BuilderKind(id="test.parfile", title="Fake build from a file", group="molecule", fn="bld_fake_kinds:molecule",
                     produces=(0,), params=(_FILE,), placement=Placement("Build", order=998)),)
'''


@pytest.fixture
def file_kind(tmp_path, monkeypatch):
    (tmp_path / "bldpar_kinds.py").write_text(FILE_KINDS)
    monkeypatch.syspath_prepend(str(GUI_TESTS))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MACE_BUILDER_TEST_HOOKS", "1")
    monkeypatch.setenv("MACE_BUILDER_TEST_KINDS", "bldpar_kinds")
    yield tmp_path
    sys.modules.pop("bldpar_kinds", None)


def test_the_trampoline_confines_file_values_and_writes_the_sidecar_beside_output(file_kind):
    pytest.importorskip("ase")
    from mace.builder import mcp, record
    root = file_kind / "served"
    root.mkdir()
    (root / "in.txt").write_text("input\n")
    (file_kind / "outside.txt").write_text("outside\n")
    d = _dispatcher(root)
    name = "builder_run"
    assert mcp.builder_describe("test.parfile")["run_with"] == name
    from mace.mcp_server.registry import Registry, load_plugins, plugin
    reg = Registry()
    load_plugins(reg, [s for s in mcp.plugin_specs() if s.name == name])
    d.registry = reg
    out = d.call_tool(name, {"kind": "test.parfile", "settings": {"parfile_input": {"path": "../outside.txt"}},
                             "output": "h2.extxyz"})
    assert out["isError"] and "outside the served folder" in out["content"][0]["text"], out
    assert not (root / "h2.extxyz").exists()
    out = d.call_tool(name, {"kind": "test.parfile", "settings": {"parfile_input": {"path": "in.txt"}},
                             "output": "sub/h2.extxyz"})
    assert not out["isError"], out
    res = out["structuredContent"]
    assert res["written"]["path"] == "sub/h2.extxyz" and res["sidecar"]["path"] == "sub/h2.build.json"
    rec = record.read_sidecar(root / "sub" / "h2.build.json")
    assert rec.to_dict() == res["record"]
    assert rec.recipe_dict()["params"]["parfile.input"]["path"] == "in.txt"      # as sent, never absolute


def test_the_trampoline_runs_a_large_enumeration_only_with_confirm_large(tmp_path, monkeypatch):
    """BK64 on MCP: a large run is refused with the estimate as the reason unless the call carries
    ``confirm_large: true`` (the enumerating fakes of ``tests/bld_jobs_kinds.py`` through the seam)."""
    from mace.builder import cli, jobs, mcp
    from mace.mcp_server import plugins  # noqa: F401 (imported before the seam: its tool list is the real one)
    from mace.mcp_server.registry import Registry, load_plugins
    d = _dispatcher(tmp_path)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))
    monkeypatch.setenv("MACE_BUILDER_TEST_HOOKS", "1")
    monkeypatch.setenv("MACE_BUILDER_TEST_KINDS", "bld_jobs_kinds")
    name = "builder_run"
    specs = [s for s in mcp.plugin_specs() if s.name == name]
    assert len(specs) == 1 and specs[0].schema["properties"]["confirm_large"]["type"] == "boolean"
    assert "confirm_large" in mcp.builder_describe("fakejob.large")["takes"]
    reg = Registry()
    load_plugins(reg, specs)
    d.registry = reg
    kinds = cli.registry()
    text = jobs.LARGE_RUN.format(estimate=jobs.describe(jobs.estimate(kinds.get("fakejob.large"), registry=kinds)))
    out = d.call_tool(name, {"kind": "fakejob.large", "out": "big"})
    assert out["isError"] and out["content"][0]["text"] == text, out
    assert not (tmp_path / "big").exists()
    pytest.importorskip("ase")
    out = d.call_tool(name, {"kind": "fakejob.large", "out": "big", "confirm_large": True})
    assert not out["isError"], out
    assert out["structuredContent"]["count"] == 5 and (tmp_path / "big" / "job.json").is_file()


def test_builder_show_is_display_rows(tmp_path):
    pytest.importorskip("ase")
    from mace.builder import record
    _mace(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "nano_tube.extxyz")
    out = _dispatcher(tmp_path).call_tool("builder_show", {"target": "nano_tube.extxyz"})
    assert not out["isError"], out
    rows = record.display_rows(record.read_sidecar(tmp_path / "nano_tube.build.json"))
    assert out["structuredContent"]["rows"] == [[k, v] for k, v in rows]
    shown = json.loads(_mace(tmp_path, "build", "show", "nano_tube.extxyz", "--json"))
    assert shown == out["structuredContent"]["rows"]


def test_a_failing_plugin_specs_leaves_the_other_tools_and_one_stderr_line(monkeypatch, capsys):
    import mace.builder.mcp as bm
    from mace.mcp_server import plugins
    before = [p.name for p in plugins.PLUGINS]
    builder = {s.name for s in bm.plugin_specs()} | set(bm.FIXED)

    def boom():
        raise RuntimeError("no kinds today")
    monkeypatch.setattr(bm, "plugin_specs", boom)
    try:
        capsys.readouterr()
        importlib.reload(plugins)
        err = capsys.readouterr().err
        names = [p.name for p in plugins.PLUGINS]
        assert names == [n for n in before if n not in builder] and names
        assert len([ln for ln in err.splitlines() if ln.strip()]) == 1 and "no kinds today" in err
    finally:
        monkeypatch.undo()
        importlib.reload(plugins)
    assert [p.name for p in plugins.PLUGINS] == before


# --- the confinement of builder_save and builder_rebuild, rebuild's exit codes, finding 2's refusal (FIX-P1) -------

def _cli(cwd, *args, env_dir=None):
    env_dir = env_dir or cwd
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd),
                          env=_env(env_dir), capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def _ok(r):
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
    return r


M2 = ["--supercell-matrix", "2 0 0 0 2 0 0 0 2"]


def test_builder_save_and_rebuild_never_read_an_input_outside_the_served_folder(tmp_path):
    """REVIEW-P1-A M1's probe: a record whose input is ``../secret/MgO.cif`` or an absolute path outside the served
    folder, and a material input whose saved file is outside it, are refused by builder_save and builder_rebuild
    alike (``ctx.path``'s own text), before anything is read or saved."""
    pytest.importorskip("ase")
    from mace.builder import record
    served, secret = tmp_path / "served", tmp_path / "secret"
    served.mkdir()
    secret.mkdir()
    (secret / "MgO.cif").write_bytes(MGO.read_bytes())
    _ok(_cli(served, "build", "run", "supercell", "--input", "../secret/MgO.cif", *M2, "--no-input", "--out", "rel.cif",
             env_dir=tmp_path))
    _ok(_cli(served, "build", "run", "supercell", "--input", secret / "MgO.cif", *M2, "--no-input", "--out", "abs.cif",
             env_dir=tmp_path))
    assert record.read_sidecar(served / "rel.build.json").recipe_dict()["inputs"][0]["path"] == "../secret/MgO.cif"
    # a material whose saved file is outside the served folder, and a build from it
    _ok(_cli(secret, "build", "run", "supercell", "--input", "MgO.cif", *M2, "--no-input", "--out", "big.cif",
             env_dir=tmp_path))
    _ok(_cli(secret, "build", "save", "big.cif", "--db", served / "materials.db", "--name", "mgo-out",
             env_dir=tmp_path))
    _ok(_cli(served, "build", "run", "supercell", "--material", "mgo-out", "--db", "materials.db", *M2, "--no-input",
             "--out", "mat.cif", env_dir=tmp_path))
    d = _dispatcher(served)
    for name in ("rel.cif", "abs.cif", "mat.cif"):
        out = d.call_tool("builder_save", {"path": name, "name": "x" + name[:3]})
        assert out["isError"] and "outside the served folder" in out["content"][0]["text"], (name, out)
        out = d.call_tool("builder_rebuild", {"target": name.replace(".cif", ".build.json")})
        assert out["isError"] and "outside the served folder" in out["content"][0]["text"], (name, out)
    from mace.builder.store import _ReadOnlyDb
    assert _ReadOnlyDb(served / "materials.db").get_material("xrel") is None


def test_rebuild_exits_1_on_a_different_structure(tmp_path):
    """BK38: ``different`` is exit 1 (``record._EXIT``), compared with another tube."""
    pytest.importorskip("ase")
    from mace.builder import record
    _ok(_cli(tmp_path, "build", "run", "nano.tube", "--no-input", "--out", "t6.extxyz"))
    _ok(_cli(tmp_path, "build", "run", "nano.tube", "--tube-n", "5", "--no-input", "--out", "t5.extxyz"))
    r = _cli(tmp_path, "build", "rebuild", "t6.build.json", "--compare", "t5.extxyz")
    assert r.returncode == record._EXIT["different"] == 1 and r.stdout.startswith("Rebuild: different"), (r.stdout,
                                                                                                         r.stderr)
    out = _dispatcher(tmp_path).call_tool("builder_rebuild", {"target": "t6.build.json", "compare": "t5.extxyz"})
    assert out["structuredContent"]["verdict"] == "different" and out["structuredContent"]["exit"] == 1, out


def test_a_seeded_tolerance_kind_replays_same_or_within_tolerance(tmp_path):
    """A seeded kind whose replay is not ``stored`` (molecule.from_smiles: ETKDG seeded, ``tolerance``, BUILDER
    §4.3) rebuilds from its recorded seed to ``within_tolerance`` (or ``same``) on the CLI and MCP."""
    pytest.importorskip("rdkit")
    pytest.importorskip("ase")
    from mace.builder import default_registry
    if default_registry().availability(default_registry().get("molecule.from_smiles")):
        pytest.skip("molecule.from_smiles is not available here")
    _ok(_cli(tmp_path, "build", "run", "molecule.from_smiles", "--smiles-text", "CCO", "--no-input", "--out",
             "ethanol.extxyz"))
    r = _cli(tmp_path, "build", "rebuild", "ethanol.build.json")
    assert r.returncode == 0 and r.stdout.split()[1] in ("same", "within_tolerance"), (r.stdout, r.stderr)
    out = _dispatcher(tmp_path).call_tool("builder_rebuild", {"target": "ethanol.build.json"})
    assert out["structuredContent"]["verdict"] in ("same", "within_tolerance"), out


def test_a_kind_that_takes_no_structure_has_no_input_flags(tmp_path, reg):
    """REVIEW-P1-A M2: ``--input``/``--material``/``--frame`` only for a kind that accepts a structure (MCP's
    ``path``/``frame`` rule, ``kind.accepts``); argparse refuses them otherwise (exit 2) and nothing is written."""
    from mace.builder import cli
    (tmp_path / "MgO.cif").write_bytes(MGO.read_bytes())
    r = _cli(tmp_path, "build", "run", "nano.tube", "--input", "MgO.cif", "--no-input", "--out", "t1.extxyz")
    assert r.returncode == 2 and "unrecognized arguments: --input" in r.stderr, (r.stdout, r.stderr)
    assert not (tmp_path / "t1.extxyz").exists()
    for kind in reg.kinds():
        dests = {a.dest for a in cli._run_parser(kind, reg.specs(kind))._actions}
        assert ({"input", "material", "frame"} <= dests) == bool(kind.accepts), kind.id
        assert not ({"input", "material", "frame"} & dests) or kind.accepts, kind.id


def test_mcp_writes_only_the_suffix_the_cli_writes_and_names_files_as_the_gui(tmp_path, monkeypatch):
    """REVIEW-P1-A nit 28 and finding 13: an MCP ``output`` with another suffix than the result's (.cif for 3D,
    .extxyz for 0D-2D) is refused as on the CLI; without one, the file is named as the GUI and the CLI name it
    (``cli.default_name``)."""
    pytest.importorskip("ase")
    from mace.builder import cli, mcp
    from mace.gui import history
    monkeypatch.setattr(history, "_root", [None])       # File History follows this test's served folder
    d = _dispatcher(tmp_path)
    tool = "builder_run"
    out = d.call_tool(tool, {"kind": cli.registry().get("nano.tube").id, "output": "x.xyz"})
    assert out["isError"] and ".extxyz" in out["content"][0]["text"], out
    assert not (tmp_path / "x.xyz").exists()
    out = d.call_tool(tool, {"kind": "nano.tube"})
    assert not out["isError"], out
    assert out["structuredContent"]["written"]["path"] == "C24_tube_6-6.extxyz", out["structuredContent"]["written"]
