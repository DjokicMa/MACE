"""Calculation Setup for another code, the server side (PQ-I; QE.md Q18 and :761, QE_PARITY.md §3.3-§3.5,
LAMMPS.md "GUI Setup"): ``setup/form`` with the document's CIF (the structure context of ``options()`` and
``validate``, the code and dimensionality menus, the code's prompt layout), ``setup/code/command`` (the
``mace convert --code`` argv from the generated flags, parsed back by the CLI's own parser) and
``setup/code/write`` (a real ``mace convert`` child, the staged move under the save rules), and the Submit
dialog's selection of a code input (``gui/submit.py``). Expected texts are read from ``options()``,
``prompt_layout`` and the child's own output, never retyped.

The structure is the suite's diamond_opt.cif: 8 C atoms at a = 3.544811 Å; the shortest C-C bond is
a·√3/4 = 3.544811 × 0.4330127 = 1.5349 Å (hand calculation). ASE's plain reader reads it as 16 atoms 1.2533 Å
apart (CRT-W18 M1), so a written input with that cell fails the bond check."""
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

import guiharness as H
import p4util as U
import submit_util as SU

REPO = H.REPO_ROOT
SUITE = REPO / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
HBN = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
CHAIN = SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
LMP_GOLDEN = REPO / "tests" / "data" / "lammps" / "golden_inputs" / "EC-sp"


class St:
    """What the routes read of the server state in-process: the root, resolve, rel."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("outside the served directory")
        return p

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


class Handler:
    def __init__(self, st=None):
        self.state, self.headers, self.out = st, {}, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    for src in (DIAMOND, HBN, CHAIN):
        shutil.copyfile(src, root / src.name)
    return root


def form(root, selection, values=None, path="diamond_opt.cif"):
    from mace.gui import server
    h = Handler(St(root))
    body = {"selection": selection, "values": values or {}}
    if path is not None:
        body["path"] = path
    server._setup_form_route(h, body)
    return h.out


def command(root, selection, values=None, path="diamond_opt.cif"):
    from mace.gui import code_setup
    h = Handler(St(root))
    code_setup.command_route(h, {"selection": selection, "values": values or {}, "path": path})
    return h.out


def _sel(f):
    """The form's own selection (its ``axis:`` keys) as a PartialSelection."""
    from mace.core.selection import AXES, PartialSelection
    raw = {k[5:]: v for k, v in f["selection"].items() if k.startswith("axis:")}
    return PartialSelection(extra={k: v for k, v in raw.items() if k not in AXES},
                            **{k: v for k, v in raw.items() if k in AXES})


def _ctx(root, name, n=None):
    """The context the route builds: the CLI's reader (mace.codes.cli._read_cif), the detected flags."""
    from mace.codes import cli
    from mace.core.selection import OfferContext
    atoms = cli._read_cif(root / name)
    pbc = cli.detected_pbc(atoms)
    return OfferContext(structure=cli._structure(atoms, cli._pbc(pbc, sum(pbc) if n is None else n))), sum(pbc)


# ------------------------------------------------------------------ (1) the structure context, R10 as options() says
def test_r10_on_the_method_menu_equals_options(folder):
    pytest.importorskip("ase", reason="the structure context reads the CIF with ASE")
    from ase import Atoms
    from ase.io import write
    from mace.codes import base
    from mace.core.selection import PartialSelection
    # astatine: PseudoDojo has no At pseudopotential (the family's reason is read from options() below)
    write(str(folder / "At2.cif"), Atoms("At2", positions=[[0, 0, 0], [1.5, 1.5, 1.5]], cell=[3, 3, 3], pbc=True))
    st, f = form(folder, {"code": "qe", "calc_type": "SP", "method": "PBE"}, path="At2.cif")
    assert st == 200, f
    ctx, n = _ctx(folder, "At2.cif")
    sel = PartialSelection(code="qe", calc_type="SP", method="PBE", dimensionality=n).with_("method_class", "dft")
    want = {c.value: (c.offered, c.reason) for c in base.options(sel.without("method_class"), ctx=ctx)["method"]}
    got = {c["value"]: (c["offered"], c["reason"]) for c in f["subject"]["axes"]["method"]}
    assert got == want
    assert not got["PBE"][0] and got["PBE"][1]
    # the family's field: the same reason in the form's refusals (validate with the same context)
    assert got["PBE"][1] in [r["reason"] for r in f["refusals"]]
    # without a CIF on disk: Setup's own note, and no structure context
    st, f = form(folder, {"code": "qe", "calc_type": "SP", "method": "PBE"}, path="no_such.cif")
    assert st == 200 and f["subject"]["note"] == "Save the structure as a CIF first: the command reads a file in the folder"
    # the unknown-version sentence is the Code row's, not the Structure note's (R456-F-8)
    assert f["subject"]["code_note"] == "The installed Quantum ESPRESSO version is unknown; MACE assumes Quantum ESPRESSO 7.4.1, the reference."
    assert got["PBE"][1] not in [r["reason"] for r in f["refusals"]]


# ------------------------------------------------------------------ (2) the code and dimensionality menus
@pytest.mark.parametrize("name, n", [("diamond_opt.cif", 3), ("hBN.cif", 2)])
def test_code_and_dimensionality_menus(folder, name, n):
    pytest.importorskip("ase", reason="the detected dimensionality reads the CIF with ASE")
    from mace.codes import base
    st, f = form(folder, {"code": "qe", "calc_type": "SP"}, path=name)
    assert st == 200, f
    _, detected = _ctx(folder, name)
    assert detected == n and f["subject"]["detected_dimensionality"] == n and _sel(f).dimensionality == n
    axes = f["subject"]["axes"]
    assert "code" in axes and "dimensionality" in axes
    from mace.core.selection import PartialSelection
    ctx, _ = _ctx(folder, name)
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=n)
    for axis in ("code", "dimensionality"):
        want = [(c.value, c.offered, c.reason) for c in base.options(sel, ctx=ctx)[axis]]
        assert [(c["value"], c["offered"], c["reason"]) for c in axes[axis]] == want, axis


# ------------------------------------------------------------------ (3) the layout is prompt_layout's, mapped
def _mapped(code, sel, specs, values, defaults):
    from mace import codes
    lay = codes.get(code).prompt_layout(sel)
    hidden = set(getattr(lay, "hidden_sections", ()))        # G6 (UX-2): neither drawn nor asked
    keys = [s.key for s in specs if (lay.section_of.get(s.key) or "") not in hidden]
    specs = [s for s in specs if s.key in keys]
    merged_keys = {k for q in lay.merged for k in q.keys}
    sections = [{"id": i, "label": label} for i, label in lay.sections if i not in hidden]
    if not lay.sections or any(not lay.section_of.get(k) for k in keys if k not in merged_keys):
        sections.append({"id": "", "label": "Other settings" if lay.sections else ""})
    dim = sel.dimensionality
    from mace.codes import schema

    def merged(q):                  # UX-4b: a layout with G1's options lists them (UX-2), else its plain choices
        if hasattr(schema, "merged_options"):
            opts = schema.merged_options(q, dim, values)
            return [[o.label, dict(o.values)] for o in opts], schema.merged_default(q, dim, values, opts).label
        return [[label, dict(v)] for label, v in q.choices(dim)], q.current(dim, values)
    return {"sections": sections, "key_section": {k: lay.section_of.get(k, "") for k in keys},
            "order": [k for k in lay.order if k in keys] + [k for k in keys if k not in lay.order],
            "advanced": {s.key: bool(lay.advanced.get(s.key, s.advanced)) for s in specs},
            "merged": [{"id": q.id, "label": q.text, "section": q.section, "keys": list(q.keys),
                        "choices": merged(q)[0], "default": merged(q)[1]}
                       for q in lay.merged if any(k in keys for k in q.keys)]}


@pytest.mark.parametrize("code, kind, name", [("qe", "OPT", "diamond_opt.cif"), ("qe", "OPT", "hBN.cif"),
                                              ("qe", "OPT", "polyacetylene.cif"), ("lammps", "SP", "diamond_opt.cif"),
                                              ("lammps", "MD", "diamond_opt.cif"), ("lammps", "OPT", "diamond_opt.cif")])
def test_layout_is_prompt_layouts(folder, code, kind, name):
    pytest.importorskip("ase", reason="the dimensionality reads the CIF with ASE")
    from mace.codes import schema
    st, f = form(folder, {"code": code, "calc_type": kind}, path=name)
    assert st == 200, f
    sel = _sel(f)
    ctx, _ = _ctx(folder, name)
    specs = schema.specs_for(sel, ctx=ctx)
    values = schema.validate(specs, {}, sel, ctx=ctx)[0]
    want = _mapped(code, sel, specs, values, values)
    got = dict(f["layout"])
    got["merged"] = [{**{k: v for k, v in q.items() if k not in ("choices", "initial", "line")},
                      "choices": [[c["label"], c["values"]] for c in q["choices"]]} for q in got["merged"]]
    # the rejoin rows of a CIF with a non-periodic axis are form rows, not specs (FIX-P456g, class G2-LAYOUT): out of
    # the comparison with the prompt layout, and checked on their own: the head of the Structure section, in order,
    # rejoin basic and rejoin_margin advanced; none for a 3D CIF
    from mace.gui import code_setup
    rows = [k for k in got["order"] if k in code_setup.REJOIN_ROWS]
    if sel.dimensionality < 3:
        sid = next(x["id"] for x in got["sections"] if x["label"] == "Structure")
        structure = [k for k in got["order"] if got["key_section"].get(k) == sid]
        assert structure[:2] == list(code_setup.REJOIN_ROWS), structure[:4]
        assert (got["advanced"]["rejoin"], got["advanced"]["rejoin_margin"]) == (False, True)
    else:
        assert rows == [] and not set(code_setup.REJOIN_ROWS) & set(got["key_section"]), rows
    got["order"] = [k for k in got["order"] if k not in code_setup.REJOIN_ROWS]
    for part in ("key_section", "advanced"):
        got[part] = {k: v for k, v in got[part].items() if k not in code_setup.REJOIN_ROWS}
    for key in want:
        assert json.loads(json.dumps(got[key])) == json.loads(json.dumps(want[key])), key
    if code == "qe" and sel.dimensionality in (1, 2):
        # CRYSTAL's Setup of the same CIF puts the rows in the same place: right after Dimensionality (POLYMER), and
        # none for a SLAB deck, whose writer does not read the setting (core.whole is not called for SLAB)
        _crystal_rows_follow_dimensionality(folder, name, {1: "POLYMER", 2: "SLAB"}[sel.dimensionality])
    if code == "lammps":                 # UX-3 §1: CRYSTAL23's sections, every key in one
        assert [s["label"] for s in got["sections"]] == ["Structure", "Method", "Optimization", "Molecular dynamics"]
    if kind == "OPT":
        # UX-2 §1 and UX-3 §1: both codes read "What to optimize" among their merged controls
        assert "What to optimize" in [q["label"] for q in got["merged"]]


def _crystal_rows_follow_dimensionality(folder, name, dim):
    import re
    pytest.importorskip("spglib", reason="the CRYSTAL deck writer checks symmetry with spglib")
    from mace.gui import setup as S
    store = {}
    get, put = (lambda k: store.get(json.dumps(k, default=str)),
                lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v))
    src = folder / name
    r = S.run_setup(S.Request({"answers": {"dimensionality": dim}, "patches": {}, "preview": False,
                               "json_text": None}), "cif2d12", "SP", folder / ("w-" + dim), src, src.name,
                    S.source_key("cif2d12", src), get, put, None, schema_info=S.schema())
    ids = [x["id"] for x in r["form"]]
    if dim == "SLAB":
        assert "rejoin" not in ids and "rejoin_margin" not in ids, ids
        return
    at = ids.index("dimensionality")
    assert ids[at + 1:at + 3] == ["rejoin", "rejoin_margin"], ids[at:at + 4]
    assert {x["section"] for x in r["form"] if x["id"] in ("dimensionality", "rejoin", "rejoin_margin")} == \
        {"Structure"}
    panel = (REPO / "mace" / "gui" / "static" / "js" / "setup" / "panel.js").read_text()
    advanced = re.search(r"const CRYSTAL_ADVANCED = new Set\(\[(.*?)\]\);", panel, re.S).group(1)
    assert '"rejoin_margin"' in advanced and '"rejoin"' not in advanced


# ------------------------------------------------------------------ (4) the command round trip
def o_key():
    """A LOGICAL O row of the pw.x key table that SP takes (read from mace/codes/qe/keys.py, never typed)."""
    from mace.codes.qe import keys
    return "qe." + next(r[0] for r in keys.ROWS if r[7] == "O" and r[2] == "LOGICAL" and "SP" in r[6])


CASES = [
    {},                                                     # the defaults
    {"method.functional": "PBESOL"},                        # a changed functional
    "O",                                                    # a pw.x key (an O row, o_key())
    {"qe.tot_charge": 1},                                   # PQ-CHG's charge, 3D
    {"kmesh.grid": [5, 5, 5]},                              # the last changed value a triple (CRT-W19b M7)
]


@pytest.mark.parametrize("values", CASES, ids=["defaults", "functional", "pw_key", "charge", "triple_last"])
def test_command_round_trip(folder, values):
    pytest.importorskip("ase", reason="the command reads the CIF with ASE")
    if values == "O":
        values = {o_key(): True}
    from mace import codes
    from mace.codes import cli, schema
    sel = {"code": "qe", "calc_type": "SP"}
    st, r = command(folder, sel, values)
    assert st == 200, r
    argv = r["argv"]
    assert argv[:5] == ["convert", "--code", "qe", "--batch", "diamond_opt.cif"]       # the CIF right after --batch
    assert r["command"] == "mace " + " ".join(shlex.quote(a) for a in argv)
    backend = codes.get("qe")
    parser, found, _ = cli._parser("qe", backend, "SP", cli._method_class(backend))
    ns = parser.parse_args(argv[1:])
    assert ns.source == "diamond_opt.cif"
    assert cli._magnetic_word(ns) == "not-set"          # taken off before the codec, as mace convert does
    typed = cli.values(ns, found)
    by = {s.key: s for s in found}
    for k, v in values.items():
        assert typed[k] == schema.coerce(by[k], v, source="gui"), (k, typed)
    if values.get("kmesh.grid"):
        assert argv[-4:] == [schema._flag(by["kmesh.grid"]), "5", "5", "5"]      # the triple is the last flag
    if "qe.tot_charge" in values:
        flag = schema._flag(by["qe.tot_charge"])                            # PQ-CHG's --net-charge
        assert flag in argv and argv[argv.index(flag) + 1] == "1"


def test_command_refuses_what_the_form_refuses(folder):
    pytest.importorskip("ase", reason="the form reads the CIF with ASE")
    # a calculation QE does not run yet (0D is offered since "we should support whatever QE actually supports",
    # Marcus Djokic, 2026-11-14, so the refused selection is FREQ)
    st, f = form(folder, {"code": "qe", "calc_type": "FREQ"})
    assert st == 200
    from mace.codes import base
    from mace.core.selection import PartialSelection
    ctx, _ = _ctx(folder, "diamond_opt.cif")
    found = base.evaluate(PartialSelection(code="qe", calc_type="FREQ", dimensionality=3), ctx)[0]
    st, r = command(folder, {"code": "qe", "calc_type": "FREQ"})
    assert st == 400 and r["error"] == found[0][1].reason
    st, r = command(folder, {"code": "qe", "calc_type": "SP"}, path=None)
    assert st == 400 and r["error"] == "Save the structure as a CIF first: the command reads a file in the folder"


def _raised(fn):
    try:
        fn()
    except Exception as exc:            # the error the registry or schema raises, for its text
        return exc
    raise AssertionError("nothing raised")


def test_command_and_write_answer_the_registry_s_errors_with_400(folder, monkeypatch):
    """REV-W19 finding 8: setup/code/command and setup/code/write answer a selection of the default code's own
    Setup, an unknown code and a code that does not load as setup/form does (400 with the reason), never an
    unanswered request or a 404. The reasons are the ones the schema and the registry raise."""
    from mace import codes
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    from mace.gui import code_setup
    legacy = _raised(lambda: schema.specs_for(PartialSelection(code=codes.code_or_default(None), calc_type="SP")))
    unknown = _raised(lambda: schema.specs_for(PartialSelection(code="no_such_code", calc_type="SP")))
    assert isinstance(legacy, schema.LegacySchemaError) and isinstance(unknown, codes.UnknownCode)
    real_get = codes.get
    down = "QE is not available in this installation (a test's reason)"

    def get(name):
        if name == "qe":
            raise codes.CodeUnavailable(down)
        return real_get(name)
    cases = [({"code": codes.code_or_default(None), "calc_type": "SP"}, str(legacy), None),
             ({"code": "no_such_code", "calc_type": "SP"}, str(unknown), None),
             ({"code": "qe", "calc_type": "SP"}, down, get)]
    for route in (code_setup.command_route, code_setup.write_route):
        for sel, reason, patch in cases:
            with monkeypatch.context() as m:
                if patch is not None:
                    m.setattr(codes, "get", patch)
                h = Handler(St(folder))
                route(h, {"selection": sel, "values": {}, "path": "diamond_opt.cif"})
            assert h.out == (400, {"error": reason}), (route.__name__, sel, h.out)


def _child(root, *argv, env=None):
    e = {**os.environ, **(env or {}), "MACE_NO_BANNER": "1"}
    e.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(root),
                          capture_output=True, text=True, env=e, timeout=300)


# ------------------------------------------------------------------ (5)-(8) through a real mace gui
@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("code_setup")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    for src in (DIAMOND, HBN):
        shutil.copyfile(src, s.root / src.name)
    try:
        yield s
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _write(srv, values=None, **extra):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": values or {}, "path": "diamond_opt.cif",
            "wait": 120, **extra}
    return srv.task_result(srv.req("api/setup/code/write", body), timeout=300)


def _cell(pwi):
    """(atoms, shortest distance) of a written pw.x input, through ASE's espresso-in reader (minimum image)."""
    import ase.io
    atoms = ase.io.read(str(pwi), format="espresso-in")
    d = atoms.get_all_distances(mic=True)
    return len(atoms), min(d[i][j] for i in range(len(atoms)) for j in range(len(atoms)) if i != j)


def test_write_input_through_mace_convert(served):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    srv = served
    st, r = _write(srv, layout="own")                   # setup/diamond_opt/: this test's own folder
    assert st == 200 and r["code"] == 0, r
    assert r["input"] and r["input"].startswith("setup/diamond_opt/") and r["input"].endswith(".pwi")
    assert r["input"] in r["written"]
    assert {Path(p).suffix for p in r["written"]} >= {".pwi", ".json", ".sha256"}
    n, short = _cell(srv.root / r["input"])
    assert n in (2, 8) and abs(short - 1.5349) < 0.01, (n, short)       # never 16 atoms 1.2533 Å apart
    assert not [p for p in (srv.root / "setup" / "diamond_opt").iterdir() if p.name.startswith(".mace-input-")]
    before = (srv.root / r["input"]).read_bytes()
    st, again = _write(srv, layout="own")
    assert st != 200 and "already exists (tick overwrite to replace it)" in json.dumps(again), again
    assert (srv.root / r["input"]).read_bytes() == before
    st, ow = _write(srv, overwrite=True, layout="own")
    assert st == 200 and ow["code"] == 0 and ow["backups"], ow
    assert all((srv.root / b).is_file() for b in ow["backups"])


def test_the_pane_s_default_method_is_the_one_mace_convert_writes(served, tmp_path):
    """REV-W19 finding 1: setup/form's subject.default_method is the method mace convert --code qe writes with no
    method flag (the CLI's own resolver), so the pane's first pick writes the same input: no method flag in the
    command, and the written input's name equal to the CLI child's (HSE06-D3, never the menu's first, PBE)."""
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    from mace import codes
    from mace.codes import cli
    srv = served
    st, _, f = srv.req("api/setup/form", {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                          "host": "setup", "path": "diamond_opt.cif"})
    assert st == 200, f
    backend = codes.get("qe")
    want = cli._resolve_run(backend, "qe", "SP", cli._method_class(backend), 3, {}, None, None)[-1]
    method = f["subject"]["default_method"]
    assert method == want.name
    offered = [x["value"] for x in f["subject"]["axes"]["method"] if x["offered"]]
    assert method in offered and offered[0] != method          # the menu's first is another functional
    # the child's own input for the same CIF with no method flag (the CLI's default)
    twin = tmp_path / "twin"
    twin.mkdir()
    shutil.copyfile(DIAMOND, twin / "diamond_opt.cif")
    child = _child(twin, "convert", "--code", "qe", "--batch", "diamond_opt.cif", "--calc-type", "SP", env=srv.env)
    assert child.returncode == 0, child.stdout + child.stderr
    cli_name = next(p.name for p in twin.iterdir() if p.suffix == ".pwi")
    assert "_" + want.name + "-" in cli_name, cli_name                  # e.g. diamond_dft_qe_sp_HSE06-D3_…
    # the pane's selection after its first pick: the CLI's default method, so the command carries no method flag
    sel = {"code": "qe", "calc_type": "SP", "method": method}
    st, _, cmd = srv.req("api/setup/code/command", {"selection": sel, "values": {}, "path": "diamond_opt.cif"})
    assert st == 200, cmd
    flag = next(x["cli_flag"] for x in f["fields"] if x["key"] == "method.functional")
    assert flag and flag not in cmd["argv"], cmd["argv"]
    st, r = srv.task_result(srv.req("api/setup/code/write", {"selection": sel, "values": {}, "path": "diamond_opt.cif",
                                                              "overwrite": True, "wait": 120}),
                            timeout=300)
    assert st == 200 and r["code"] == 0, r
    assert Path(r["input"]).name == cli_name, (r["input"], cli_name)


def test_run_here_on_a_folder_of_inputs_runs_its_files(served):
    """REV-W19 finding 7: Run on This Node on a folder of QE inputs passes the folder's inputs, as mace run takes
    them (mace run <folder> refuses: "no decks to run"); the child's dry run accepts the command."""
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    from mace.gui import submit
    srv = served
    st, r = _write(srv, overwrite=True)
    assert st == 200 and r["code"] == 0, r
    d = srv.root / "run_inputs"
    d.mkdir(exist_ok=True)
    for n in ("a", "b"):
        for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
            shutil.copyfile((srv.root / r["input"]).with_suffix(suffix), d / (n + suffix))
    sel = submit.selection(srv.root, [d])
    assert sel.folder and sel.code == "qe"
    cmd = submit.build_commands(srv.root, "local", sel, {"cores": 1})[0]
    assert cmd.argv == ["run", "-n", "1", "run_inputs/a.pwi", "run_inputs/b.pwi"], cmd.argv
    folder = _child(sel.cwd, "run", "-n", "1", "--dry-run", "run_inputs", env=srv.env)
    assert folder.returncode == 2, folder.stdout + folder.stderr          # the folder itself: refused by mace run
    dry = submit.build_commands(srv.root, "local", sel, {"cores": 1}, dry_run=True)[0]
    child = _child(sel.cwd, *dry.argv, env=srv.env)
    assert child.returncode == 0, child.stdout + child.stderr


def test_write_triple_last_writes_its_input(served):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    st, r = _write(served, {"kmesh.grid": [5, 5, 5]}, overwrite=True)
    assert st == 200 and r["code"] == 0, r
    text = (served.root / r["input"]).read_text()
    assert "5 5 5" in text.split("K_POINTS")[1].splitlines()[1]


def test_a_refused_write_moves_nothing_and_says_convert_s_reason(served, tmp_path):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    srv = served
    before = sorted(p.name for p in srv.root.iterdir())
    sel = {"code": "qe", "calc_type": "SP", "dimensionality": 2}
    st, r = srv.task_result(srv.req("api/setup/code/write", {"selection": sel, "values": {"qe.tot_charge": 1},
                                                              "path": "hBN.cif", "wait": 120}), timeout=300)
    assert sorted(p.name for p in srv.root.iterdir()) == before
    # the child's own text for the same command (a charged 2D cell gets R8_2D; a charged molecule is written, "4 a",
    # Marcus Djokic, 2026-11-14)
    twin = tmp_path / "twin"
    twin.mkdir()
    shutil.copyfile(HBN, twin / "hBN.cif")
    env = {**os.environ, **srv.env, "MACE_NO_BANNER": "1"}
    env.pop("PYTHONPATH", None)
    child = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "convert", "--code", "qe",
                            "--batch", "hBN.cif", "--calc-type", "SP", "--dimensionality", "2",
                            "--net-charge", "1"], cwd=str(twin), capture_output=True, text=True, env=env, timeout=300)
    assert child.returncode == 2, child.stdout + child.stderr
    from mace.codes.qe import capabilities as caps
    assert caps.R8_2D in child.stderr, child.stderr
    assert st == 200 and r["code"] == 2 and r["written"] == [], r
    assert r["refused"] and r["refused"] == child.stderr.strip(), (r["refused"], child.stderr)


def test_routes_refuse_a_path_outside_and_a_linked_folder(served, tmp_path):
    srv = served
    for route in ("api/setup/code/command", "api/setup/code/write"):
        st, _, r = srv.req(route, {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                   "path": "../outside.cif"})
        assert st in (400, 403, 404), (route, st, r)
    pytest.importorskip("ase", reason="the route reads the CIF (with ASE) before it checks the output folder")
    out = tmp_path / "elsewhere"
    out.mkdir()
    (srv.root / "setup").mkdir(exist_ok=True)
    link = srv.root / "setup" / "hBN"
    link.symlink_to(out, target_is_directory=True)
    st, _, r = srv.req("api/setup/code/write", {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                                "path": "hBN.cif", "layout": "own"})
    assert st == 403, (st, r)
    assert list(out.iterdir()) == []
    link.unlink()


# ------------------------------------------------------------------ (6) the Submit dialog takes a code input
def test_submit_selection_takes_a_claimed_input(served):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    from mace.gui import submit
    srv = served
    st, r = _write(srv, overwrite=True)
    assert st == 200 and r["code"] == 0, r
    pwi = srv.root / r["input"]
    sel = submit.selection(srv.root, [pwi])
    assert sel.targets == [pwi.name] and sel.decks == [pwi] and not sel.folder
    # gui/submit.py's builders (:257 and :332 at the W19 base): mace run -n <cores> <file>, mace submit <flags> <file>
    local = submit.build_commands(srv.root, "local", sel, {"cores": 2})
    assert local[0].argv == ["run", "-n", "2", pwi.name]
    slurm = submit.build_commands(srv.root, "slurm", sel, {"walltime": "0:30:00"})
    assert slurm[0].argv == ["submit", "--walltime", "0:30:00", pwi.name]
    # the preview: mace submit in the staged copy with the recording shim writes <name>.sh from submitqe.sh
    # (PQ-B's golden diamond_sp input, as tests/test_submit_code_inputs.py submits it: its pseudopotential is
    # the run record's own, so the login environment's pseudopotential root does not matter)
    g = srv.root / "golden"
    g.mkdir(exist_ok=True)
    for f in (REPO / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp").iterdir():
        shutil.copyfile(f, g / f.name)
    st, prev = srv.preview(["golden/job.pwi"], options={"walltime": "0:30:00"})
    assert st == 200 and prev["code"] == 0, prev
    script = prev["scripts"]["golden/job.sh"]
    # submitqe.sh's own lines (mace/submission/submitqe.sh: the job name, the input it stages)
    assert "#SBATCH -J job" in script and "$JOB.pwi" in script and "#SBATCH -t 0:30:00" in script, script
    # --array is CRYSTAL's: the CLI's own text for a QE input comes back (mace_cli submit_other_code)
    st, prev = srv.preview(["golden/job.pwi"], options={"array": True})
    text = json.dumps(prev)
    assert "is not available for QE inputs yet: submit each input with mace submit <file>" in text, prev


def test_submit_selection_of_a_folder_of_inputs(served):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    from mace.gui import submit
    srv = served
    st, r = _write(srv, overwrite=True)
    assert st == 200, r
    d = srv.root / "two_inputs"
    d.mkdir(exist_ok=True)
    for n in ("a", "b"):
        for suffix in (".pwi", ".mace.json", ".pseudo.sha256"):
            shutil.copyfile((srv.root / r["input"]).with_suffix(suffix), d / (n + suffix))
    sel = submit.selection(srv.root, [d])
    assert sel.folder and sel.targets == ["two_inputs"] and [p.name for p in sel.decks] == ["a.pwi", "b.pwi"]
    # a deck beside an input: the folder is CRYSTAL's (the deck route unchanged), the input is left to the CLI
    shutil.copyfile(srv.root / "diamond_opt.cif", d / "x.cif")
    (d / "c.d12").write_text(SU.SP_D12)
    sel = submit.selection(srv.root, [d])
    assert [p.name for p in sel.decks] == ["c.d12"]


def test_submit_selection_rules_for_lammps_inputs(tmp_path):
    """A .lmp with its run record is a target; without one the dialog's preview (mace run --dry-run, the argv
    gui/submit.py builds, run as the dialog runs it) answers RF1, contracts/LAMMPS.md LK38, read from the child."""
    from mace.codes.lammps import capabilities
    from mace.gui import submit
    root = tmp_path / "proj"
    root.mkdir()
    for name in ("job.lmp", "job.data", "job.mace.json"):
        shutil.copyfile(LMP_GOLDEN / name, root / name)
    sel = submit.selection(root, [root / "job.lmp"])
    assert submit.build_commands(root, "local", sel, {"cores": 1})[0].argv == ["run", "-n", "1", "job.lmp"]
    (root / "job.mace.json").unlink()
    sel = submit.selection(root, [root / "job.lmp"])
    dry = submit.build_commands(root, "local", sel, {"cores": 1}, dry_run=True)[0]
    env = {**os.environ, "MACE_SITE_CONFIG": "none", "MACE_NO_BANNER": "1"}
    env.pop("PYTHONPATH", None)
    r = subprocess.run(submit.mace_argv(*dry.argv), cwd=str(sel.cwd), capture_output=True, text=True, env=env,
                       timeout=300)
    assert r.returncode == 2 and capabilities.rf1("job") in r.stdout + r.stderr, r.stdout + r.stderr
    # a .pwi without its sidecar is a target (QC13: QE writes it at submission)
    shutil.copyfile(REPO / "tests" / "data" / "qe" / "F03_diamond_pbe_scf" / "F03_diamond_pbe_scf.pwi", root / "f.pwi")
    assert submit.selection(root, [root / "f.pwi"]).targets == ["f.pwi"]


def test_a_deck_s_commands_are_unchanged(tmp_path):
    """gui/submit.py:257 (mace run) and :332 (mace submit), lines at the W19 base, for a .d12, as before this change."""
    from mace.gui import submit
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.d12").write_text(SU.SP_D12)
    sel = submit.selection(root, [root / "a.d12"])
    assert submit.build_commands(root, "local", sel, {"cores": 3})[0].argv == ["run", "-n", "3", "a.d12"]
    assert submit.build_commands(root, "slurm", sel, {"walltime": "1:00:00", "managed": True})[0].argv == \
        ["submit", "--track", "--walltime", "1:00:00", "a.d12"]


# ------------------------------------------------------------------ (8) CRYSTAL's Write Input keeps its rules
def _task(base, r):
    """A task route's result, through submit_util's poll of api/tasks/<id>/result (SU.Served.task_result)."""
    return SU.Served.task_result(types.SimpleNamespace(req=lambda path, **kw: U.req(base, path, **kw)), r)


def test_write_decks_keeps_a_bak_and_never_moves_through_a_link(tmp_path):
    pytest.importorskip("ase", reason="cif2d12 reads the CIF with ASE")
    root = tmp_path / "proj"
    shutil.copytree(H.EXAMPLES / "structures", root / "structures")
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
    try:
        st, _, r = U.post(base, "api/setup/run", {"source": {"path": "structures/NaCl.cif"}, "calc_type": "OPT", "wait": 120})
        assert st == 200, r
        body = {"source": {"path": "structures/NaCl.cif"}, "calc_type": "OPT", "overwrite": True,
                "json_text": r["json_text"], "write_decks": True}
        for k in range(2):
            st, w = _task(base, U.post(base, "api/setup/save", body))
            assert st == 200 and w["written"] == [f"setup/NaCl/{r['deck_name']}"], w
        assert w["backups"] and (root / w["backups"][0]).is_file()            # server._write_decks: a replaced deck
        # a link in place of the output folder: refused, nothing written (server._write_decks, out_dir.is_symlink)
        out = tmp_path / "elsewhere"
        out.mkdir()
        shutil.rmtree(root / "setup" / "NaCl")
        (root / "setup" / "NaCl").symlink_to(out, target_is_directory=True)
        st, w = _task(base, U.post(base, "api/setup/save", body))
        assert st != 200 and list(out.iterdir()) == []
    finally:
        proc.terminate()
        proc.wait(timeout=15)


# ------------------------------------------------------------------ UX-4b §1.4: Preview through setup/code/write
def _listing(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_preview_answers_the_input_and_moves_nothing(served):
    """``{"preview": true}``: the same command in a private folder, the written input's text, nothing moved (the
    listing is unchanged, "Own folder" is not made); the text equals what Write Input then writes."""
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    srv = served
    before = _listing(srv.root)
    st, r = _write(srv, layout="own", preview=True)
    assert st == 200 and r["code"] == 0 and r["written"] == [] and r["backups"] == [], r
    assert isinstance(r["preview"], str) and "&CONTROL" in r["preview"].upper() and r["preview_name"].endswith(".pwi"), r
    assert _listing(srv.root) == before
    st, w = _write(srv, layout="beside", overwrite=True)
    assert st == 200 and w["code"] == 0 and w["argv"] == r["argv"], w
    assert (srv.root / w["input"]).read_text(encoding="utf-8") == r["preview"]


def test_a_refused_preview_answers_the_refusal_and_no_text(served):
    pytest.importorskip("ase", reason="mace convert reads the CIF with ASE")
    srv = served
    before = _listing(srv.root)
    # a charged 2D cell (refused; a charged molecule is written, "4 a", Marcus Djokic, 2026-11-14)
    sel = {"code": "qe", "calc_type": "SP", "dimensionality": 2}
    st, r = srv.task_result(srv.req("api/setup/code/write", {"selection": sel, "values": {"qe.tot_charge": 1},
                                                              "path": "hBN.cif", "preview": True, "wait": 120}),
                            timeout=300)
    assert st == 200 and r["code"] == 2 and r["preview"] is None and r["refused"], r
    assert _listing(srv.root) == before
