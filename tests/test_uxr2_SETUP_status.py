"""Settings > Install and set up's one status function (``mace.setup.status.rows``) and ``mace setup list``, through
the real ``mace_cli`` in a subprocess wherever the command line is the subject.

Every child runs in a home of its own (``setup_env``: HOME and the XDG folders under tmp_path, and none of the
machine's keys, tokens or MACE_* program paths), so no record of the machine is read and nothing is written outside
the test's folder. A package is hidden with no seam in MACE: a ``sitecustomize.py`` on the child's PYTHONPATH puts a
finder first in ``sys.meta_path`` that raises ModuleNotFoundError for the names in MACE_TEST_HIDE (the form of
tests/test_bld_optional_deps.py).

Sources of the expected values: the five pages are typed once (``PAGES``, the Settings group's order); a Builder
row's command is ``deps.how``'s for that component's own refusal; the 16 Python rows are the lines of
requirements-optional.txt that requirements.txt does not have, read here with their own parser; the code rows are
``mace.codes.listing.rows()``; the academic-only models are ``registry.load(include_academic=True)``'s with
``academic`` set; Zeo++'s words are ``zeopp.INSTALL_HINT``. Typed sentences: the not-checked code row and the
academic count line.
"""
import ast
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

PAGES = ["mlip", "builder", "python", "programs", "access"]
NOT_CHECKED = "not checked yet: Check runs mace site check"
SENTINELS = ("mpk-SENTINEL-7f3a91", "hf_SENTINEL_c41d02", "mpfile-SENTINEL-2b8e55")
#: the variables of the machine a child never inherits (keys, tokens, MACE's program and data paths)
DROP = ("MP_API_KEY", "HF_TOKEN", "HF_HOME", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "MACE_CONFIG_DIR",
        "MACE_MLIP_DIR", "MACE_MLIP_PYTHON", "MACE_QE_PSEUDO_ROOT", "MACE_ZEOPP", "MACE_FFMPEG", "MACE_DFTB",
        "MACE_DFTB_SKF", "DFTB_PREFIX", "MACE_XTB", "X3DNA", "MACE_TEST_HIDE", "MACE_TEST_BREAK")

BLOCKER = '''"""Test-only: MACE_TEST_HIDE hides packages (each name's find_spec raises ModuleNotFoundError)."""
import importlib.machinery
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_HIDE = frozenset(n for n in os.environ.get("MACE_TEST_HIDE", "").split(",") if n)


class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in _HIDE:
            raise ModuleNotFoundError("No module named %r" % fullname, name=fullname)
        return None


sys.meta_path.insert(0, _Blocker())
_rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec is not None and _spec.loader is not None:
    _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
'''


def setup_env(tmp_path, **extra):
    """A child's environment with a home of its own and the blocker on its PYTHONPATH."""
    tmp = Path(tmp_path)
    env = {k: v for k, v in mace_env(tmp).items() if k not in DROP and not k.startswith("MACE_MLIP_PYTHON")}
    blocker = tmp / "blocker"
    blocker.mkdir(exist_ok=True)
    (blocker / "sitecustomize.py").write_text(BLOCKER)
    env.update(XDG_DATA_HOME=str(tmp / "data"), PYTHONPATH=str(blocker), MACE_SITE_CONFIG="none")
    env.update(extra)
    return env


def mace(tmp_path, *args, env=None, timeout=600):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(tmp_path),
                          env=env if env is not None else setup_env(tmp_path), text=True, capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=timeout)


def listed(tmp_path, *args, env=None):
    r = mace(tmp_path, "setup", "list", "--json", *args, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def by_id(data, page):
    return {r["id"]: r for r in data["rows"] if r["page"] == page}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """This process with the same home of its own (for the in-process cases)."""
    env = setup_env(tmp_path)
    for k in DROP:
        monkeypatch.delenv(k, raising=False)
    for k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "MACE_SITE_CONFIG"):
        monkeypatch.setenv(k, env[k])
    from mace.builder import deps
    deps.reset()
    yield tmp_path
    deps.reset()


def _optional_only():
    """requirements-optional.txt's package lines that requirements.txt does not have, normalized, in file order."""
    def names(path):
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line and not line.startswith("-"):
                out.append(re.sub(r"[-_.]+", "-", re.split(r"[\s;\[=<>~!]", line)[0]).lower())
        return out
    required = set(names(REPO_ROOT / "requirements.txt"))
    return [n for n in names(REPO_ROOT / "requirements-optional.txt") if n not in required]


# --- the listing -------------------------------------------------------------------------------------------------
def test_list_json_holds_the_five_pages(tmp_path):
    data = listed(tmp_path)
    assert [p["id"] for p in data["pages"]] == PAGES
    assert {r["page"] for r in data["rows"]} == set(PAGES)
    keys = {"page", "group", "id", "label", "used_by", "state", "version", "where", "license", "verdict", "academic",
            "reason", "action", "since"}
    for r in data["rows"]:
        assert set(r) == keys, r
        assert r["state"] in ("found", "missing", "installing", "failed", "not_here", "needs_ack"), r
        assert set(r["action"]) == {"kind", "label", "command", "where", "link", "tool"}, r
    text = mace(tmp_path, "setup", "list")
    assert text.returncode == 0, text.stderr
    for label in ("ML potentials", "Builder tools", "Python packages", "Programs and codes", "Data access and licenses"):
        assert label in text.stdout.splitlines(), label


def test_a_package_made_present_is_found_without_a_restart(home, monkeypatch):
    """propka hidden, then a stand-in propka on sys.path: the next rows() finds it in the same process, on both
    pages."""
    from mace.setup import status

    class Hide:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] == "propka":
                raise ModuleNotFoundError(fullname, name=fullname)
            return None
    hide = Hide()
    monkeypatch.setattr(sys, "meta_path", [hide] + sys.meta_path)
    before = {(r["page"], r["id"]): r["state"] for r in status.rows(["builder", "python"])}
    assert before[("builder", "propka")] != "found" and before[("python", "propka")] != "found", before
    fake = home / "fake"
    (fake / "propka").mkdir(parents=True)
    (fake / "propka" / "__init__.py").write_text("")
    sys.meta_path.remove(hide)
    monkeypatch.syspath_prepend(str(fake))
    after = {(r["page"], r["id"]): r for r in status.rows(["builder", "python"])}
    assert after[("builder", "propka")]["state"] == after[("python", "propka")]["state"] == "found"


def test_recheck_finds_a_package_put_in_place(tmp_path):
    hidden = by_id(listed(tmp_path, "--page", "python", env=setup_env(tmp_path, MACE_TEST_HIDE="propka")), "python")
    assert hidden["propka"]["state"] != "found", hidden["propka"]
    fake = tmp_path / "fake"
    (fake / "propka").mkdir(parents=True)
    (fake / "propka" / "__init__.py").write_text("")
    env = setup_env(tmp_path)
    env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + str(fake)
    shown = by_id(listed(tmp_path, "--page", "python", "--recheck", env=env), "python")
    assert shown["propka"]["state"] == "found", shown["propka"]


def test_a_builder_package_has_one_state_on_both_pages(tmp_path):
    data = listed(tmp_path, "--page", "builder", "--page", "python",
                  env=setup_env(tmp_path, MACE_TEST_HIDE="pymatgen,bsym,icet"))
    builder, python = by_id(data, "builder"), by_id(data, "python")
    shared = [i for i in python if i in builder]
    assert len(shared) == 12, shared
    for item in shared:
        assert builder[item]["state"] == python[item]["state"], (item, builder[item], python[item])
    assert python["pymatgen"]["state"] != "found" and builder["pymatgen"]["state"] != "found"


def test_every_row_not_found_says_why_and_what_to_do(tmp_path):
    data = listed(tmp_path, "--academic")
    for r in data["rows"]:
        if r["state"] == "found":
            continue
        assert r["reason"].strip(), r
        a = r["action"]
        assert a["command"].strip() or a["where"].strip() or a["link"].strip(), r


def test_builder_rows_take_their_command_from_deps_how(home):
    from mace.builder import deps
    from mace.core.refusal import Refusal
    from mace.setup import status
    rows = [r for r in status.rows(["builder"]) if r["group"] != "access" and r["state"] != "found"]
    assert rows
    for r in rows:
        if r["action"]["kind"] in ("acknowledge", "acksetup"):
            ref = Refusal("x", axis="component", value=r["action"]["tool"], category="license", fix="acknowledge")
        else:
            ref = deps.refusal(r["id"], "A kind")
        assert ref is not None, r
        assert r["action"]["command"] == deps.how([ref])[0]["command"], r


# --- Python packages ---------------------------------------------------------------------------------------------
def test_the_python_rows_are_the_optional_only_requirement_lines(tmp_path):
    want = _optional_only()
    assert len(want) == 16, want
    rows = [r for r in listed(tmp_path, "--page", "python")["rows"]]
    assert [r["id"] for r in rows] == want
    assert all(r["group"] for r in rows), [r for r in rows if not r["group"]]
    assert all(r["verdict"] == "default" for r in rows), rows


def test_a_requirement_line_with_no_group_is_seen():
    from mace.setup import status
    items = status.python_items()
    assert [i["id"] for i in items] == _optional_only()
    assert all(i["group"] for i in items), [i for i in items if not i["group"]]
    text = (REPO_ROOT / "requirements-optional.txt").read_text(encoding="utf-8")
    head, sep, tail = text.partition("# The Builder")
    added = status.python_items(head + "# A new optional feature (MIT).\nnewpkg<2\n" + sep + tail)
    assert [i for i in added if i["group"] is None] == [
        {"id": "newpkg", "dist": "newpkg", "spec": "<2", "license": "MIT", "group": None}]


# --- academic-only models ----------------------------------------------------------------------------------------
def _academic_ids():
    from mace.preopt import registry
    return [m["id"] for m in registry.load(scope=None, include_academic=True) if m.get("academic")]


def test_academic_models_are_listed_only_when_asked(tmp_path):
    ids = _academic_ids()
    assert ids
    plain = listed(tmp_path)
    blob = json.dumps(plain)
    assert not [i for i in ids if i in blob], ids
    assert plain["academic_not_listed"] == len(ids)
    text = mace(tmp_path, "setup", "list", "--page", "mlip").stdout
    assert f"{len(ids)} academic-only models are not listed (opt-in): mace setup list --academic lists them." in text
    assert not [i for i in ids if i in text]
    asked = listed(tmp_path, "--academic")
    assert set(ids) <= set(by_id(asked, "mlip")), ids
    assert asked["academic_not_listed"] == 0 and asked["notes"] == []


def test_an_acknowledged_academic_model_is_always_listed(tmp_path):
    from mace.preopt import registry
    model = registry.get(_academic_ids()[0], scope=None)
    folder = tmp_path / "data" / "mace-tool" / "mlip" / model["id"]
    folder.mkdir(parents=True)
    (folder / "ACADEMIC.json").write_text(json.dumps({"id": model["id"], "license": "ASL", "how": "typed",
                                                     "acknowledged_utc": "2026-11-30T10:00:00Z", "statement": "x"}))
    access = by_id(listed(tmp_path), "access")
    row = access[model["id"]]
    assert row["state"] == "found" and row["since"] == "2026-11-30" and row["action"]["kind"] == "withdraw", row


# --- programs and codes ------------------------------------------------------------------------------------------
def test_a_code_never_checked_reads_not_checked_yet(tmp_path):
    from mace.codes import listing
    codes = [r for r in listed(tmp_path, "--page", "programs")["rows"] if r["group"] == "codes"]
    assert [r["id"] for r in codes] == [r["name"] for r in listing.rows()]
    for r in codes:
        assert r["state"] == "missing" and r["reason"] == NOT_CHECKED, r
        assert r["action"]["command"] == "mace site check", r
    assert all(r["group"] != "codes" for r in listed(tmp_path)["rows"] if r["page"] != "programs")


def _site_record(tmp_path, tag, record):
    """A site.toml path with ``record`` as the site_detected.json beside it (where versions.record_path looks)."""
    folder = tmp_path / tag
    folder.mkdir()
    (folder / "site_detected.json").write_text(json.dumps(record))
    return str(folder / "site.toml")


def test_a_code_found_by_mace_site_check_shows_the_day_of_the_check(tmp_path):
    """The day is the record's own: versions.store writes detected_at in UTC, so a record written a second before
    midnight UTC reads that day under any local time zone. A pinned version and a code not found carry no day; an
    older record without detected_at reads as before."""
    from mace.codes import listing
    names = [r["name"] for r in listing.rows()]
    found, pinned, rest = names[0], names[1], names[2:]
    record = {"schema": "mace.site_detected/1", "detected_at": "2026-12-03T23:59:59+00:00", "host": "h",
              "codes": {found: {"version": "1.0.1", "source": "module", "module": "CODE/1", "build": None}},
              "pinned": {pinned: "7.4.1"}}
    site = _site_record(tmp_path, "rec", record)
    for tz in ("Pacific/Kiritimati", "America/Detroit"):
        rows = by_id(listed(tmp_path, "--page", "programs", env=setup_env(tmp_path, MACE_SITE_CONFIG=site, TZ=tz)),
                     "programs")
        assert rows[found]["state"] == "found" and rows[found]["since"] == "2026-12-03", (tz, rows[found])
        assert rows[found]["where"] == "module CODE/1; checked 2026-12-03 (mace site check)", (tz, rows[found])
        assert rows[pinned]["state"] == "found" and rows[pinned]["since"] is None, rows[pinned]
        assert "checked" not in rows[pinned]["where"], rows[pinned]
        for name in rest:
            assert rows[name]["state"] == "missing" and rows[name]["since"] is None, rows[name]
            assert "checked" not in rows[name]["where"], rows[name]
    old = _site_record(tmp_path, "old", {k: v for k, v in record.items() if k != "detected_at"})
    rows = by_id(listed(tmp_path, "--page", "programs", env=setup_env(tmp_path, MACE_SITE_CONFIG=old)), "programs")
    assert rows[found]["since"] is None and rows[found]["where"] == "module CODE/1", rows[found]


def _exe(path, text=""):
    path.write_text("#!/bin/sh\n" + (f"echo '{text}'\n" if text else "") + "exit 0\n")
    path.chmod(0o755)
    return path


def test_zeopp_and_ffmpeg_rows_follow_their_finders(tmp_path):
    from mace.analysis import zeopp
    empty = tmp_path / "empty"
    empty.mkdir()
    gone = by_id(listed(tmp_path, "--page", "programs", env=setup_env(tmp_path, PATH=str(empty))), "programs")
    assert gone["zeopp"]["state"] == "missing" and gone["zeopp"]["reason"] == zeopp.INSTALL_HINT, gone["zeopp"]
    assert gone["ffmpeg"]["state"] == "missing", gone["ffmpeg"]
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    net = _exe(bin_ / "network", "invocation syntax")
    ff = _exe(bin_ / "ffmpeg")
    found = by_id(listed(tmp_path, "--page", "programs", env=setup_env(tmp_path, PATH=str(empty), MACE_ZEOPP=str(net),
                                                                       MACE_FFMPEG=str(ff))), "programs")
    assert found["zeopp"]["state"] == "found" and found["zeopp"]["where"] == str(net), found["zeopp"]
    assert found["ffmpeg"]["state"] == "found" and found["ffmpeg"]["where"] == str(ff), found["ffmpeg"]


def test_dated_acceptances_are_listed_read_only(tmp_path):
    from mace.codes.qe import pseudo
    from mace.preopt import registry
    gated = next(m for m in registry.load(scope=None) if m.get("gated"))
    folder = tmp_path / "data" / "mace-tool" / "mlip" / gated["id"]
    folder.mkdir(parents=True)
    (folder / "ACCEPTED.json").write_text(json.dumps({"id": gated["id"], "license": gated["weights"]["license"],
                                                     "how": "typed", "accepted_utc": "2026-11-29T08:00:00Z"}))
    root = tmp_path / "pseudo"
    family = pseudo.DEFAULTS["PBE"]
    pseudo.ensure_unpacked(family, root=root)
    access = by_id(listed(tmp_path, env=setup_env(tmp_path, MACE_QE_PSEUDO_ROOT=str(root))), "access")
    weights, fam = access[f"accepted-{gated['id']}"], access[f"accepted-{family}"]
    assert weights["since"] == "2026-11-29" and weights["where"].startswith("accepted 2026-11-29 ("), weights
    assert fam["state"] == "found" and fam["where"].startswith("accepted "), fam
    assert weights["action"]["kind"] == fam["action"]["kind"] == "none"


def test_an_opt_in_component_no_kind_names_is_not_listed(tmp_path):
    access = by_id(listed(tmp_path), "access")
    assert "dssr" not in access
    assert access["epinet"]["state"] == "needs_ack" and access["epinet"]["action"]["kind"] == "link", access["epinet"]


def test_a_dead_install_is_failed_and_a_live_one_installing(tmp_path):
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(done.stdout)
    folder = tmp_path / "xdg" / "mace" / "setup"
    folder.mkdir(parents=True)
    host = socket.gethostname()
    rec = {"state": "installing", "utc": "2026-12-01T09:00:00Z", "reason": "", "host": host, "log": ""}
    (folder / "attempts.json").write_text(json.dumps({"bsym": {**rec, "pid": dead}, "icet": {**rec, "pid": os.getpid()},
                                                      "phonopy": {**rec, "state": "failed", "pid": dead,
                                                                  "reason": "pip said no", "log": "/x/log.txt"}}))
    rows = by_id(listed(tmp_path, "--page", "python", env=setup_env(tmp_path, MACE_TEST_HIDE="bsym,icet,phonopy")),
                 "python")
    assert rows["bsym"]["state"] == "failed" and "stopped before it ended" in rows["bsym"]["reason"], rows["bsym"]
    assert rows["icet"]["state"] == "installing", rows["icet"]
    assert rows["phonopy"]["state"] == "failed" and rows["phonopy"]["reason"] == "pip said no", rows["phonopy"]


# --- the laws ----------------------------------------------------------------------------------------------------
def test_no_key_value_reaches_any_output(tmp_path):
    (tmp_path / "home" / ".config" / "mace").mkdir(parents=True)
    (tmp_path / "home" / ".config" / "mace" / "mp_api_key.env").write_text(f"MP_API_KEY={SENTINELS[2]}\n")
    env = setup_env(tmp_path, MP_API_KEY=SENTINELS[0], HF_TOKEN=SENTINELS[1])
    outs = [mace(tmp_path, *a, env=env) for a in (("setup", "list"), ("setup", "list", "--json"),
                                                  ("setup", "list", "--academic", "--recheck"))]
    for r in outs:
        assert r.returncode == 0, r.stderr
        for s in SENTINELS:
            assert s not in r.stdout + r.stderr
    access = by_id(json.loads(outs[1].stdout), "access")
    assert access["materials-project-key"]["state"] == "found" and access["hugging-face"]["state"] == "found"
    unset = by_id(listed(tmp_path, "--page", "access"), "access")
    assert unset["materials-project-key"]["state"] == "missing", unset["materials-project-key"]
    assert unset["hugging-face"]["state"] == "missing", unset["hugging-face"]
    (tmp_path / "cache" / "huggingface").mkdir(parents=True)
    (tmp_path / "cache" / "huggingface" / "token").write_text(SENTINELS[1])
    r = mace(tmp_path, "setup", "list", "--page", "access", "--json")
    assert by_id(json.loads(r.stdout), "access")["hugging-face"]["state"] == "found" and SENTINELS[1] not in r.stdout


def test_rows_open_no_socket(home, monkeypatch):
    from mace.setup import status

    def refuse(*a, **k):
        raise AssertionError("rows() opened a network connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    assert status.rows(academic=True)


HIDDEN = "rdkit,pymatgen,mcp,phonopy,huggingface_hub"


def test_mace_starts_with_the_optional_packages_hidden(tmp_path):
    env = setup_env(tmp_path, MACE_TEST_HIDE=HIDDEN)
    for args in (("--help",), ("setup", "--help"), ("setup", "list")):
        r = mace(tmp_path, *args, env=env)
        assert r.returncode == 0, (args, r.stderr[-2000:])
    python = by_id(listed(tmp_path, "--page", "python", env=env), "python")
    assert python["rdkit"]["state"] != "found" and python["phonopy"]["state"] != "found"


def test_setup_help_imports_no_owner(tmp_path):
    r = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", "setup", "--help"],
                       cwd=str(tmp_path), env=setup_env(tmp_path), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    names = [ln.rsplit("|", 1)[-1].strip() for ln in r.stderr.splitlines() if ln.startswith("import time:")]
    assert names
    bad = [n for n in names if n.startswith(("mace.builder", "mace.preopt.registry", "mace.calculators"))]
    assert bad == [], bad


def test_the_setup_modules_import_only_the_standard_library(tmp_path):
    code = ("import json, sys\nbefore = set(sys.modules)\nimport mace.setup.status, mace.setup.cli\n"
            "print(json.dumps(sorted(set(sys.modules) - before)))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=setup_env(tmp_path),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    new = json.loads(r.stdout)
    ours = [m for m in new if m.split(".")[0] == "mace"]
    assert sorted(ours) == ["mace", "mace.setup", "mace.setup.cli", "mace.setup.status"], ours
    other = [m for m in new if m.split(".")[0] not in sys.stdlib_module_names and m.split(".")[0] != "mace"
             and not m.startswith("_")]
    assert other == [], other


def test_rows_import_none_of_the_optional_packages(tmp_path):
    from mace.builder import deps
    from mace.setup import status
    tops = {p.target.split(".")[0] for p in deps.COMPONENTS.values() if p.kind == "python"} - {"ase", "spglib"}
    tops |= {status.PY_IMPORT.get(i["id"], i["id"]) for i in status.python_items()
             if i["group"] != "builder"}
    code = ("import json, sys\nfrom mace.setup import status\nbefore = set(sys.modules)\nstatus.rows()\n"
            "print(json.dumps(sorted({m.split('.')[0] for m in set(sys.modules) - before})))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=setup_env(tmp_path),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    loaded = set(json.loads(r.stdout.strip().splitlines()[-1]))
    assert len(tops) == 15 and not (loaded & tops), sorted(loaded & tops)


# --- "code" means an engine --------------------------------------------------------------------------------------
TERMS = (("xtb",), ("dftb",), ("uff",), ("ml", "potential"), ("mlip",), ("model",))


def _code_near_a_method(text):
    """The places where "code" stands within five words of xTB, DFTB+, UFF, an ML potential or a model ("code
    license" is a model's license, not a name), and every ``--code`` naming one of them."""
    hits = re.findall(r"--code[ =](?:xtb|mlip|dftb|uff)\b", text, re.I)
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9+]*", text)]
    for i, w in enumerate(words):
        if w not in ("code", "codes") or words[i + 1:i + 2] == ["license"]:
            continue
        near = words[max(0, i - 5):i + 6]
        for t in TERMS:
            for j in range(len(near) - len(t) + 1):
                if all(near[j + k].startswith(t[k]) for k in range(len(t))):
                    hits.append(" ".join(near))
    return hits


def _strings(path):
    """Every string of a Python file but its docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docs]


def test_no_method_is_called_a_code(tmp_path):
    files = sorted((REPO_ROOT / "mace" / "setup").glob("*.py"))
    files += [p for p in (REPO_ROOT / "mace" / "mcp_server" / "tools" / "install.py",
                          REPO_ROOT / "mace" / "gui" / "install_routes.py") if p.exists()]
    bad = [(p.name, s) for p in files for s in _strings(p) if _code_near_a_method(s)]
    for js in sorted((REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy").glob("install_*.js")):
        bad += [(js.name, s) for s in re.findall(r"([\"'`])((?:(?!\1).)*)\1", js.read_text(encoding="utf-8"))
                if _code_near_a_method(s[1])]
    assert bad == [], bad
    text = mace(tmp_path, "setup", "list", "--academic").stdout
    heads = "\n".join(ln for ln in text.splitlines() if len(ln) - len(ln.lstrip()) <= 4)
    assert _code_near_a_method(heads) == [], _code_near_a_method(heads)
    data = listed(tmp_path, "--academic")
    assert [r["label"] for r in data["rows"] if _code_near_a_method(r["label"])] == []
    assert [r["id"] for r in data["rows"] if r["group"] == "codes"] == [r["id"] for r in data["rows"]
                                                                         if r["page"] == "programs"
                                                                         and r["group"] == "codes"]
