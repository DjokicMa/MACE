"""A setting the code does not use here, on Setup's code routes (U6-EH-4, U6-V1-2; CODES §11 "grayed"). LAMMPS's
Magnetic order is a grayed spec: the form sends it with its reason as ``grayed`` and the drawing shows that reason.
A value the page posts for it anyway never reaches the printed command, the written input, the preview or the
options file: ``setup/code/command``, ``setup/code/write`` (also as a preview) and ``setup/code/options`` answer 400
with the row's own reason. Before, the command carried ``--magnetic-order``, which ``mace convert --code lammps``
refuses as an unrecognized argument.

Expected values: the reason is read from the spec (``OptionSpec.grayed_reason``) and from the form's field, never
retyped; the structure is the suite's diamond_opt.cif."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

pytest.importorskip("ase", reason="the routes read the CIF with ASE")

REPO = H.REPO_ROOT
DIAMOND = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
KEY = "magnetic.order"
VALUE = "antiferromagnetic"
CALCS = ("SP", "MD")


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
    def __init__(self, st):
        self.state, self.headers, self.out = st, {}, None

    def _json(self, obj, status=200, timing=""):
        self.out = (status, json.loads(json.dumps(obj)))

    def _error(self, status, message):
        self.out = (status, {"error": message})


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copyfile(DIAMOND, root / DIAMOND.name)
    return root


def _body(calc, values=None, **extra):
    return {"selection": {"code": "lammps", "calc_type": calc}, "values": values or {}, "path": DIAMOND.name, **extra}


def _reason(calc):
    """The grayed spec's reason (the one source) and the form's field for it."""
    from mace.codes import schema
    from mace.core.selection import PartialSelection
    spec = next(s for s in schema.specs_for(PartialSelection(code="lammps", calc_type=calc, dimensionality=3))
                if s.key == KEY)
    return spec.grayed_reason


@pytest.mark.parametrize("calc", CALCS)
def test_the_form_and_the_command_route_give_the_rows_own_reason(folder, calc):
    from mace.gui import code_setup, server
    reason = _reason(calc)
    assert reason, "LAMMPS's Magnetic order is a grayed spec"
    h = Handler(St(folder))
    server._setup_form_route(h, _body(calc))
    assert h.out[0] == 200, h.out
    field = next(f for f in h.out[1]["fields"] if f["key"] == KEY)
    assert field["grayed"] == reason, field
    # nothing posted for it: the command as before, without the flag
    h = Handler(St(folder))
    code_setup.command_route(h, _body(calc))
    assert h.out[0] == 200 and not any(a.startswith("--magnetic") for a in h.out[1]["argv"]), h.out
    # a value posted anyway: refused with the row's reason, no command
    h = Handler(St(folder))
    code_setup.command_route(h, _body(calc, {KEY: VALUE}))
    assert h.out == (400, {"error": reason}), h.out


@pytest.mark.parametrize("calc", CALCS)
def test_the_command_never_carries_a_grayed_settings_value(folder, calc):
    """``command`` is also called by routes that run a refused form (Write Input, the preview, MCP): the value of a
    grayed spec is never one of its flags."""
    from mace.gui import code_setup
    st = St(folder)
    ans = code_setup.resolve(st, _body(calc, {KEY: VALUE}))
    argv = code_setup.command(st, ans)["argv"]
    assert not any(a.startswith("--magnetic") for a in argv) and VALUE not in argv, argv
    assert _reason(calc) in [r.reason for r in ans.refused], ans.refused


def _child(root, argv):
    e = {**os.environ, "MACE_NO_BANNER": "1"}
    e.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", *argv], cwd=str(root),
                          capture_output=True, text=True, env=e, timeout=300)


def test_the_printed_command_without_the_value_is_one_mace_convert_takes(folder):
    """The command the route prints for the form (nothing posted for the grayed row) runs through ``mace_cli``."""
    from mace.gui import code_setup
    h = Handler(St(folder))
    code_setup.command_route(h, _body("SP"))
    assert h.out[0] == 200, h.out
    r = _child(folder, h.out[1]["argv"])
    assert r.returncode == 0 and "unrecognized arguments" not in r.stderr, (r.returncode, r.stderr[-800:])


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fix6b_grayed")
    site = tmp / "site.toml"
    site.write_text("")
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site))
    shutil.copyfile(DIAMOND, s.root / DIAMOND.name)
    try:
        yield s
    finally:
        s.stop()


def _listing(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _answer(srv, route, body):
    r = srv.req(route, body)
    if r[0] == 202:
        return srv.task_result(r, timeout=300)
    return r[0], r[2]


@pytest.mark.parametrize("extra", [{"preview": True}, {"layout": "own"}, {"layout": "beside"}],
                         ids=["preview", "own", "beside"])
def test_write_input_and_preview_refuse_it_and_write_nothing(served, extra):
    srv = served
    reason = _reason("SP")
    before = _listing(srv.root)
    st, r = _answer(srv, "api/setup/code/write", _body("SP", {KEY: VALUE}, wait=120, **extra))
    assert (st, r.get("error") if isinstance(r, dict) else r) == (400, reason), (st, r)
    assert _listing(srv.root) == before


@pytest.mark.parametrize("action", ["view", "save"])
def test_the_options_file_refuses_it_and_writes_nothing(served, action):
    srv = served
    reason = _reason("SP")
    before = _listing(srv.root)
    st, r = _answer(srv, "api/setup/code/options", _body("SP", {KEY: VALUE}, action=action))
    assert (st, r.get("error") if isinstance(r, dict) else r) == (400, reason), (st, r)
    assert _listing(srv.root) == before
