"""Options files, folder presets and Settings defaults of ``mace convert --code qe|lammps`` (AUD-UNIFY U14, U15,
U21; decision 58: "Every default is adjustable … the CLI flag, the generated TUI prompt …, the GUI Setup field and a
workflow-plan override").

(1) ``--save-options`` (either spelling) writes the answers to ``--options-file FILE``, else ``<code>_options.json``
in the working folder, without the interactive question, and the file reads back to the same input.
(2) A folder's ``mace-folder.toml`` ``[setup] qe_options``/``lammps_options`` is the options file of ``mace convert
--code <code> --batch`` when none is named; CRYSTAL's ``mace convert --batch`` is unchanged by the new keys.
(3)/(4) ``MACE_SETUP_QE_FUNCTIONAL``/``MACE_SETUP_LAMMPS_FORCE_FIELD`` (and the folder keys ``setup.qe_functional``/
``setup.lammps_force_field``) set the method of an input written from a CIF, and the run says where it came from; a
follow-up keeps its parent's method (the repository's follow-up rule: follow-up decks default to the parent's values).
The GUI's Setup pane gets the same default from the page's Settings in each request body (the server never reads the
variables): the form shows exactly the method its command writes, as an explicit flag; CRYSTAL's ``setup_env`` and
``setup_defaults`` are unchanged.
(6) ``setup/code/options``: ``view`` is the file ``--save-options`` writes for the same form (byte for byte),
``save`` writes it in the CIF's folder, ``load`` reads it back as the form's values with the CLI's refusals; a name
or a path that leaves the folder is refused.

Every CLI case runs ``mace_cli`` as a subprocess with ``cwd=`` set, an isolated home and site file, and the test's
pseudopotential root (``tests/conftest.py``)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import route_parity as R
from helpers import REPO_ROOT, mace_env

CLI = REPO_ROOT / "mace_cli"
DIAMOND_CIF = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
#: a CRYSTAL options file (the fake-code end-to-end tests' cif2d12 answers)
CRYSTAL_OPTIONS = REPO_ROOT / "tests" / "data" / "fake_code" / "cif2d12_options.json"
#: the variables and the folder file the cases set themselves (never inherited from the machine)
OWN_VARS = ("MACE_FOLDER_SETTINGS", "MACE_SETUP_QE_FUNCTIONAL", "MACE_SETUP_LAMMPS_FORCE_FIELD",
            "MACE_SETUP_FUNCTIONAL", "MACE_SETUP_BASIS_SET", "MACE_DEV_FAKE_CODES", "PYTHONPATH")
OPTIONS_SCHEMA = "mace.convert-options/1"


def _ase():
    return pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


def _env(tmp, **extra):
    env = mace_env(tmp, USER="tester")
    for var in OWN_VARS:
        env.pop(var, None)
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ["MACE_QE_PSEUDO_ROOT"]
    env.update(extra)
    return env


def _mace(env, *args, cwd, stdin=""):
    return subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(cwd), env=env, input=stdin,
                          capture_output=True, text=True, timeout=300)


def _work(tmp, name="w"):
    work = tmp / name
    work.mkdir(parents=True)
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    return work


def _inputs(folder):
    """{name: bytes} of the input files a run wrote, and {name: run.options} of its run record (the record's notes
    name a pseudopotential table unpacked on first use, so the record is compared by its options); the CIF, the
    options files and the folder file left out."""
    out = {}
    for p in sorted(Path(folder).iterdir()):
        if p.name.endswith(".mace.json"):
            out[p.name] = json.loads(p.read_text(encoding="utf-8"))["run"]["options"]
        elif p.is_file() and p.suffix not in (".cif", ".json", ".toml"):
            out[p.name] = p.read_bytes()
    return out


def _method_of(folder):
    (side,) = [p for p in Path(folder).iterdir() if p.name.endswith(".mace.json")]
    record = json.loads(side.read_text(encoding="utf-8"))
    return json.loads(record["run"]["method_json"])["name"]


def _clear(folder):
    for p in list(Path(folder).iterdir()):
        if p.name.endswith(".mace.json") or (p.is_file() and p.suffix not in (".cif", ".json", ".toml")):
            p.unlink()


# --- (1) --save-options ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("spelling", ["--save-options", "--save_options"])
def test_save_options_writes_the_typed_answers_qe(tmp_path, spelling):
    _ase()
    env = _env(tmp_path)
    work = _work(tmp_path)
    p = _mace(env, "convert", "--code", "qe", "--batch", "diamond.cif", "--calc-type", "SP", "--method-functional",
              "PBE", "--qe-ecutwfc", "61", spelling, cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    data = json.loads((work / "qe_options.json").read_text(encoding="utf-8"))
    # the literal keys of qe/schema.py's specs, as typed (61 Ry, the canonical float)
    assert data == {"schema": OPTIONS_SCHEMA, "code": "qe", "calc_type": "SP", "dimensionality": None, "method": None,
                    "values": {"method.functional": "PBE", "qe.ecutwfc": 61.0}}
    assert "save these options" not in p.stdout
    assert "Saved the options to qe_options.json" in p.stdout
    first = _inputs(work)
    _clear(work)
    again = _mace(env, "convert", "--code", "qe", "--batch", "--options-file", "qe_options.json", "diamond.cif",
                  cwd=work)
    assert again.returncode == 0, again.stderr[-3000:]
    assert _inputs(work) == first


def test_save_options_writes_the_named_file_lammps(tmp_path):
    """``--options-file FILE`` with ``--save-options`` names the file written (it need not exist yet)."""
    _ase()
    env = _env(tmp_path)
    work = _work(tmp_path)
    p = _mace(env, "convert", "--code", "lammps", "--batch", "diamond.cif", "--calc-type", "SP",
              "--method-forcefield", "UFF", "--save-options", "--options-file", "mine.json", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert not (work / "lammps_options.json").exists()
    data = json.loads((work / "mine.json").read_text(encoding="utf-8"))
    assert data == {"schema": OPTIONS_SCHEMA, "code": "lammps", "calc_type": "SP", "dimensionality": None,
                    "method": "UFF", "values": {}}
    first = _inputs(work)
    _clear(work)
    again = _mace(env, "convert", "--code", "lammps", "--batch", "--options_file", "mine.json", "diamond.cif",
                  cwd=work)
    assert again.returncode == 0, again.stderr[-3000:]
    assert _inputs(work) == first


# --- (2) the folder preset ---------------------------------------------------------------------------------------------

def _preset_folder(tmp, code, values, method=None):
    work = _work(tmp, "proj")
    (work / "presets").mkdir()
    data = {"schema": OPTIONS_SCHEMA, "code": code, "calc_type": "SP", "dimensionality": 3, "method": method,
            "values": values}
    (work / "presets" / ("%s.json" % code)).write_text(json.dumps(data), encoding="utf-8")
    (work / "mace-folder.toml").write_text('[setup]\n%s_options = "presets/%s.json"\n' % (code, code),
                                           encoding="utf-8")
    return work


@pytest.mark.parametrize("code, values, method", [("qe", {"method.functional": "PBE", "qe.ecutwfc": 61.0}, None),
                                                  ("lammps", {}, "UFF")])
def test_a_folder_preset_is_the_options_file(tmp_path, code, values, method):
    _ase()
    env = _env(tmp_path)
    work = _preset_folder(tmp_path, code, values, method)
    p = _mace(env, "convert", "--code", code, "--batch", "diamond.cif", cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "setup.%s_options" % code in p.stderr and "presets/%s.json" % code in p.stderr, p.stderr
    assert "Loaded options from" in p.stdout
    preset = _inputs(work)
    # the same file named on the command line, in a folder without a folder file, writes the same input
    other = _work(tmp_path, "plain")
    shutil.copyfile(work / "presets" / ("%s.json" % code), other / "named.json")
    q = _mace(env, "convert", "--code", code, "--batch", "--options-file", "named.json", "diamond.cif", cwd=other)
    assert q.returncode == 0, q.stderr[-3000:]
    assert _inputs(other) == preset
    # a file named on the command line wins: the preset is not used
    (work / "other.json").write_text(json.dumps({"schema": OPTIONS_SCHEMA, "code": code, "values": {}}),
                                     encoding="utf-8")
    _clear(work)
    r = _mace(env, "convert", "--code", code, "--batch", "--options-file", "other.json", "diamond.cif", cwd=work)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "setup.%s_options" % code not in r.stderr and "Loaded options from other.json" in r.stdout


def test_crystal_convert_ignores_the_code_keys(tmp_path):
    """CRYSTAL's ``mace convert --batch`` writes the same deck with the new [setup] keys as without them."""
    _ase()
    env = _env(tmp_path)
    work = _preset_folder(tmp_path, "qe", {"qe.ecutwfc": 61.0})
    with open(work / "mace-folder.toml", "a", encoding="utf-8") as fh:
        fh.write('lammps_options = "presets/qe.json"\nqe_functional = "PBESOL"\nlammps_force_field = "UFF"\n')
    plain = _work(tmp_path, "plain")
    for folder in (work, plain):                  # --batch reads cif2d12_options.json from the folder
        shutil.copyfile(CRYSTAL_OPTIONS, folder / "cif2d12_options.json")
    a = _mace(env, "convert", "--batch", cwd=work)          # every CIF of the folder
    b = _mace(env, "convert", "--batch", cwd=plain)
    assert a.returncode == 0 and b.returncode == 0, a.stderr[-3000:] + b.stderr[-3000:]
    assert _inputs(work) == _inputs(plain) and _inputs(plain)
    assert a.stdout == b.stdout
    assert "not a folder setting" not in a.stderr and "qe_functional" not in a.stderr


# --- (3), (4) the Settings default of the method ----------------------------------------------------------------------

#: code -> (variable, folder key, the method flag, the settings value, the default without it)
SETTING = {"qe": ("MACE_SETUP_QE_FUNCTIONAL", "qe_functional", "--method-functional", "PBESOL", "HSE06"),
           "lammps": ("MACE_SETUP_LAMMPS_FORCE_FIELD", "lammps_force_field", "--method-forcefield", "UFF",
                      "UFF4MOF")}


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_settings_default_sets_the_method_of_a_cif_input(tmp_path, code):
    _ase()
    var, key, flag, value, default = SETTING[code]
    plain = _work(tmp_path, "plain")
    p = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--calc-type", "SP", "diamond.cif", cwd=plain)
    assert p.returncode == 0, p.stderr[-3000:]
    assert _method_of(plain) == default                  # nothing set: MACE's default, unchanged
    by_var = _work(tmp_path, "var")
    v = _mace(_env(tmp_path, **{var: value}), "convert", "--code", code, "--batch", "--calc-type", "SP",
              "diamond.cif", cwd=by_var)
    assert v.returncode == 0, v.stderr[-3000:]
    assert _method_of(by_var) == value
    assert var in v.stderr and "your settings" in v.stderr, v.stderr
    # the same input as the method typed
    typed = _work(tmp_path, "typed")
    t = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--calc-type", "SP", flag, value, "diamond.cif",
              cwd=typed)
    assert t.returncode == 0, t.stderr[-3000:]
    assert _inputs(by_var) == _inputs(typed)
    # the folder key, named in the note
    folder = _work(tmp_path, "folder")
    (folder / "mace-folder.toml").write_text('[setup]\n%s = "%s"\n' % (key, value), encoding="utf-8")
    f = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--calc-type", "SP", "diamond.cif", cwd=folder)
    assert f.returncode == 0, f.stderr[-3000:]
    assert _method_of(folder) == value and "setup.%s" % key in f.stderr, f.stderr
    # the variable set, even empty, replaces the folder file (as MACE_SETUP_FUNCTIONAL does for CRYSTAL)
    _clear(folder)
    e = _mace(_env(tmp_path, **{var: ""}), "convert", "--code", code, "--batch", "--calc-type", "SP", "diamond.cif",
              cwd=folder)
    assert e.returncode == 0, e.stderr[-3000:]
    assert _method_of(folder) == default
    # a typed method wins over the setting
    _clear(by_var)
    w = _mace(_env(tmp_path, **{var: value}), "convert", "--code", code, "--batch", "--calc-type", "SP", flag, default,
              "diamond.cif", cwd=by_var)
    assert w.returncode == 0, w.stderr[-3000:]
    assert _method_of(by_var) == default and var not in w.stderr


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_setting_the_code_does_not_offer_is_not_used(tmp_path, code):
    _ase()
    var, _, _, _, default = SETTING[code]
    work = _work(tmp_path)
    p = _mace(_env(tmp_path, **{var: "NO-SUCH-METHOD"}), "convert", "--code", code, "--batch", "--calc-type", "SP",
              "diamond.cif", cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    assert _method_of(work) == default
    assert "NO-SUCH-METHOD" in p.stderr and "using the built-in default" in p.stderr, p.stderr


@pytest.mark.parametrize("code, role", [("qe", "set"), ("lammps", "default")])
def test_a_follow_up_keeps_its_parents_method(tmp_path, code, role):
    """A follow-up of a finished run keeps the parent's method with the setting set (QE's parent: pw.x's PBE)."""
    _ase()
    var, _, _, value, _ = SETTING[code]
    parent = R.parent_run(code, role, "OPT", 3, tmp_path / "parent")
    parents = json.loads(parent.record["run"]["method_json"])["name"]
    assert parents != value
    child = tmp_path / "child"
    child.mkdir()
    p = _mace(_env(tmp_path, **{var: value}), "convert", "--code", code, "--batch", "--calc-type", "OPT",
              str(parent.out), cwd=child)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert _method_of(child) == parents
    assert var not in p.stderr


# --- (3), (4) the GUI half: the page's Settings in each request, never the server's variables (M6) ------------------

class _St:
    """What the routes read of the server state in-process (as tests/gui/test_code_setup_api.py): the served root,
    resolve (a path that leaves the root is refused, links resolved), rel, rel_new, check_write."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def resolve(self, rel, must_exist=True):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise PermissionError("outside the served directory")
        if must_exist and not p.exists():
            raise FileNotFoundError(rel)
        return p

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()

    def rel_new(self, p):
        return Path(os.path.relpath(Path(p), self.root)).as_posix()

    def check_write(self, target, allow=()):
        self.resolve(self.rel_new(target), must_exist=False)


class _Handler:
    def __init__(self, root):
        self.state, self.headers, self.out = _St(root), {}, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


def _route(root, name, body):
    from mace.gui import code_setup, server
    h = _Handler(root)
    if name == "form":
        server._setup_form_route(h, body)
    else:
        getattr(code_setup, name + "_route")(h, body)
    return h.out


def _body(code, settings=None, values=None, **extra):
    """A request of the code pane: the SP form of diamond.cif, and the page's Settings values (both codes' keys, as
    the page sends them) when given."""
    body = {"selection": {"code": code, "calc_type": "SP"}, "values": values or {}, "path": "diamond.cif",
            "host": "setup", **extra}
    if settings is not None:
        body.update({"qe_functional": "", "lammps_force_field": "", SETTING[code][1]: settings})
    return body


def _flag_of(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


@pytest.mark.parametrize("code", ["qe", "lammps"])
@pytest.mark.parametrize("set_", [True, False], ids=["set", "unset"])
def test_the_form_shows_the_method_its_command_writes(tmp_path, code, set_):
    """With the setting set, the form's method is the setting's, with its origin line, and the command writes it
    as an explicit flag; blank, the form shows MACE's default and the command writes no method flag. The command
    run outside the GUI writes what the same setting writes on the CLI."""
    _ase()
    _, _, flag, value, default = SETTING[code]
    root = _work(tmp_path)
    body = _body(code, value if set_ else "")
    st, form = _route(root, "form", body)
    assert st == 200, form
    # the pane's method row: QE's functional field, LAMMPS's model row (the pane's pick, else subject.default_method)
    assert form["selection"].get("axis:method") is None          # the pane's own selection stays as posted
    shown = form["values"].get("method.functional") if code == "qe" else form["subject"]["default_method"]
    st, cmd = _route(root, "command", {**body, "selection": form["selection"]})
    assert st == 200, cmd
    written = _flag_of(cmd["argv"], flag)
    if set_:
        assert shown == value and written == value, (shown, cmd["argv"])
        label = "Functional" if code == "qe" else "Force field"
        assert form["layout"]["setting"]["label"] == label, form["layout"]["setting"]
    else:
        assert shown == default and written is None, (shown, cmd["argv"])
        assert "setting" not in form["layout"]
    out = tmp_path / "outside"
    out.mkdir()
    shutil.copyfile(root / "diamond.cif", out / "diamond.cif")
    p = _mace(_env(tmp_path), *cmd["argv"], cwd=out)
    assert p.returncode == 0, p.stderr[-3000:]
    by_var = _work(tmp_path, "by_var")
    q = _mace(_env(tmp_path, **({SETTING[code][0]: value} if set_ else {})), "convert", "--code", code, "--batch",
              "--calc-type", "SP", "diamond.cif", cwd=by_var)
    assert q.returncode == 0, q.stderr[-3000:]
    assert _inputs(out) == _inputs(by_var)


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_server_never_reads_the_variables(tmp_path, monkeypatch, code):
    """The variable set in the server's own environment changes nothing: the page's body is the only source."""
    _ase()
    _, _, flag, value, default = SETTING[code]
    monkeypatch.setenv(SETTING[code][0], value)
    root = _work(tmp_path)
    st, cmd = _route(root, "command", _body(code))
    assert st == 200 and _flag_of(cmd["argv"], flag) is None, cmd
    from mace.gui import code_setup
    from mace.core.selection import PartialSelection
    assert code_setup.default_method(PartialSelection(code=code, calc_type="SP")) == default


def test_crystal_setup_env_and_defaults_are_unchanged(tmp_path):
    """CRYSTAL's path (gui/setup.py setup_env, folder_settings.setup_defaults) with the new variables set equals its
    result without them."""
    from mace.gui import setup as gui_setup
    from mace.utils import folder_settings as F
    page = {"functional": "PBE0", "basis_set": "POB-TZVP-REV2"}
    assert gui_setup.setup_env(page) == {F.ENV: "none", "MACE_SETUP_FUNCTIONAL": "PBE0",
                                         "MACE_SETUP_BASIS_SET": "POB-TZVP-REV2"}
    both = {"MACE_SETUP_FUNCTIONAL": "PBE0", "MACE_SETUP_QE_FUNCTIONAL": "PBESOL",
            "MACE_SETUP_LAMMPS_FORCE_FIELD": "UFF", F.ENV: "none"}
    plain = {k: v for k, v in both.items() if "QE" not in k and "LAMMPS" not in k}
    assert F.setup_defaults(env=both, start=tmp_path) == F.setup_defaults(env=plain, start=tmp_path)
    assert F.setup_defaults(env={"MACE_SETUP_QE_FUNCTIONAL": "PBESOL", F.ENV: "none"}, start=tmp_path) == {}


def test_settings_lists_are_the_method_axis_default_first():
    from mace.gui import code_setup
    qe = code_setup.method_list("qe")
    assert qe["default"] == "HSE06" and qe["choices"][0]["value"] == "HSE06"
    assert {"PBESOL", "PBE"} <= {c["value"] for c in qe["choices"]}
    lmp = code_setup.method_list("lammps")
    assert lmp["default"] == "UFF4MOF" and [c["value"] for c in lmp["choices"]] == ["UFF4MOF", "UFF"]
    assert code_setup.method_list("crystal") == {"code": "crystal", "default": None, "choices": []}


# --- (6) setup/code/options --------------------------------------------------------------------------------------------

#: code -> the form's values the cases post (canonical)
FORM_VALUES = {"qe": {"qe.ecutwfc": 61.0, "method.functional": "PBE"}, "lammps": {}}


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_view_save_and_load_are_the_clis_file(tmp_path, code):
    _ase()
    root = _work(tmp_path)
    body = _body(code, "UFF" if code == "lammps" else "", FORM_VALUES[code])
    st, view = _route(root, "options", {**body, "action": "view"})
    assert st == 200, view
    assert view["name"] == "%s_options.json" % code
    st, cmd = _route(root, "command", body)
    assert st == 200, cmd
    # --save-options for the same form, outside the GUI: the same bytes
    out = _work(tmp_path, "cli")
    p = _mace(_env(tmp_path), *cmd["argv"], "--save-options", cwd=out)
    assert p.returncode == 0, p.stderr[-3000:]
    assert (out / ("%s_options.json" % code)).read_text(encoding="utf-8") == view["text"]
    # save; a second save without overwrite is refused, with it the file is replaced
    st, saved = _route(root, "options", {**body, "action": "save", "name": "mine.json"})
    assert st == 200 and saved["written"] == "mine.json", saved
    assert (root / "mine.json").read_text(encoding="utf-8") == view["text"]
    st, again = _route(root, "options", {**body, "action": "save", "name": "mine.json"})
    assert st == 409 and "mine.json exists" in again["error"], again
    st, _ = _route(root, "options", {**body, "action": "save", "name": "mine.json", "overwrite": True})
    assert st == 200
    # load gives the form's values back; the CLI reads the saved file to the input the form's command writes
    st, loaded = _route(root, "options", {**_body(code), "action": "load", "name": "mine.json"})
    assert st == 200, loaded
    assert loaded["values"] == FORM_VALUES[code], loaded
    assert loaded["selection"]["calc_type"] == "SP" and loaded["name"] == "mine.json"
    if code == "lammps":
        assert loaded["selection"]["method"] == "UFF"
    assert all(r["label"] and r["display"] for r in loaded["rows"]), loaded["rows"]
    by_file = _work(tmp_path, "by_file")
    shutil.copyfile(root / "mine.json", by_file / "mine.json")
    q = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--options-file", "mine.json", "diamond.cif",
              cwd=by_file)
    assert q.returncode == 0, q.stderr[-3000:]
    assert _inputs(by_file) == _inputs(out)


def test_load_refuses_with_the_clis_text(tmp_path):
    _ase()
    root = _work(tmp_path)
    (root / "bad.json").write_text(json.dumps({"schema": OPTIONS_SCHEMA, "code": "qe", "values": {"qe.nope": 1}}),
                                   encoding="utf-8")
    st, r = _route(root, "options", {**_body("qe"), "action": "load", "name": "bad.json"})
    assert st == 400 and r["error"] == "bad.json: unknown setting qe.nope", r
    (root / "torn.json").write_text("{", encoding="utf-8")
    st, r = _route(root, "options", {**_body("qe"), "action": "load", "name": "torn.json"})
    assert st == 400 and r["error"].startswith("torn.json cannot be read"), r


def test_options_stay_in_the_folder(tmp_path):
    """A source outside the served folder, a name with a folder in it and a link that leads out are refused, and
    nothing outside is read or written."""
    _ase()
    root = _work(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.json").write_text(json.dumps({"schema": OPTIONS_SCHEMA, "code": "qe", "values": {}}),
                                    encoding="utf-8")
    shutil.copyfile(root / "diamond.cif", outside / "outside.cif")
    for action in ("view", "save", "load"):
        with pytest.raises(PermissionError):
            _route(root, "options", {**_body("qe"), "path": "../outside/outside.cif", "action": action})
    for name in ("../outside/x.json", "sub/x.json"):
        with pytest.raises(ValueError):
            _route(root, "options", {**_body("qe"), "action": "save", "name": name})
    (root / "link.json").symlink_to(outside / "x.json")
    for action in ("save", "load"):
        with pytest.raises(PermissionError):
            _route(root, "options", {**_body("qe"), "action": action, "name": "link.json", "overwrite": True})
    assert sorted(p.name for p in outside.iterdir()) == ["outside.cif", "x.json"]
    assert json.loads((outside / "x.json").read_text(encoding="utf-8"))["values"] == {}
