"""A dated academic acknowledgment listed and withdrawn: ``mace setup acknowledgments [--withdraw ID]`` through the
real ``mace_cli``, and ``license_ack.withdraw`` underneath.

Withdrawing renames the record to ``<stem>.withdrawn.json`` with ``withdrawn_utc`` added (the history stays), so the
gate refuses the component again at once; what was downloaded stays on disk and results already made keep their tag.
Every child and this process run in a home of their own (``setup_env``); the records are written with MACE's own
writers (``licenses.acknowledge``, ``license_ack.record``).
"""
import json
import subprocess
import sys
import types

import pytest

from test_uxr2_SETUP_status import DROP, SENTINELS, by_id, listed, mace, setup_env


@pytest.fixture
def home(tmp_path, monkeypatch):
    env = setup_env(tmp_path)
    for k in DROP:
        monkeypatch.delenv(k, raising=False)
    for k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "MACE_SITE_CONFIG"):
        monkeypatch.setenv(k, env[k])
    return tmp_path


def _epinet_download(tmp_path):
    folder = tmp_path / "data" / "mace-tool" / "builder" / "epinet"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text("{}")
    (folder / "nets.bin").write_bytes(b"\x00" * 4096)
    return folder


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_an_acknowledgment_is_listed_with_its_date_and_how(home):
    from mace.builder import licenses
    licenses.acknowledge("epinet", "flag")
    r = mace(home, "setup", "acknowledgments")
    assert r.returncode == 0, r.stderr
    rec = licenses.acknowledgment("epinet")
    assert f"acknowledged {rec['acknowledged_utc'][:10]} (flag)" in r.stdout
    assert "mace setup acknowledgments --withdraw epinet" in r.stdout
    rows = json.loads(mace(home, "setup", "acknowledgments", "--json").stdout)["rows"]
    row = next(x for x in rows if x["id"] == "epinet")
    assert row["state"] == "found" and row["since"] == rec["acknowledged_utc"][:10], row


def test_withdrawing_renames_the_record_and_the_gate_refuses_again(home):
    from mace.builder import licenses
    from mace.utils import license_ack
    licenses.acknowledge("epinet", "flag")
    kind = types.SimpleNamespace(components=("epinet",), title="Identify topology against EPINET")
    assert licenses.gate(kind) == []
    pairs = licenses.result_pairs(kind)
    made = home / "made.build.json"
    made.write_text(json.dumps({"provenance": pairs}))
    before = made.read_bytes()
    download = _epinet_download(home)
    files = _files(download)
    r = mace(home, "setup", "acknowledgments", "--withdraw", "epinet", "--yes")
    assert r.returncode == 0, r.stderr
    assert "Withdrawn. EPINET needs your acknowledgment again." in r.stdout
    assert f"What is downloaded stays in {download}" in r.stdout and "MACE deletes nothing" in r.stdout
    kept = license_ack.ack_dir() / "epinet.withdrawn.json"
    assert not (license_ack.ack_dir() / "epinet.json").exists()
    old = json.loads(kept.read_text())
    assert old["id"] == "epinet" and old["how"] == "flag" and old["acknowledged_utc"] and old["withdrawn_utc"], old
    assert licenses.acknowledgment("epinet") is None
    refused = licenses.gate(kind)
    assert [x.value for x in refused] == ["epinet"] and refused[0].fix == "acknowledge", refused
    assert ("license_tag", "(non-commercial)") in pairs and made.read_bytes() == before
    assert _files(download) == files
    access = by_id(listed(home, "--page", "access"), "access")
    assert access["epinet"]["state"] == "needs_ack", access["epinet"]


def test_an_academic_model_is_withdrawn_the_same_way(home):
    from mace.preopt import detect, registry
    from mace.utils import license_ack
    model = next(m for m in registry.load(scope=None, include_academic=True) if m.get("academic"))
    folder = detect.record_dir(model)
    license_ack.record(model["id"], "typed", license=model["weights"]["license"], statement="s", directory=folder)
    (folder / "weights.model").write_bytes(b"\x01" * 2048)
    assert detect.academic_ack(model) is not None
    r = mace(home, "setup", "acknowledgments", "--withdraw", model["id"], "--yes")
    assert r.returncode == 0, r.stderr
    assert detect.academic_ack(model) is None
    assert json.loads((folder / "ACADEMIC.withdrawn.json").read_text())["withdrawn_utc"]
    assert (folder / "weights.model").read_bytes() == b"\x01" * 2048
    assert detect.mlip_status(model)["status"] == "needs_ack"


def test_no_terminal_and_no_yes_changes_nothing(home):
    from mace.builder import licenses
    licenses.acknowledge("epinet", "flag")
    rec = licenses.acknowledgment("epinet")
    r = mace(home, "setup", "acknowledgments", "--withdraw", "epinet")
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "mace setup: stdin is not a terminal: pass --yes to go ahead." in r.stderr
    assert licenses.acknowledgment("epinet") == rec


def test_acceptances_and_unknown_ids_have_no_withdrawal(home):
    from mace.preopt import detect, registry
    gated = next(m for m in registry.load(scope=None) if m.get("gated"))
    folder = detect.record_dir(gated)
    folder.mkdir(parents=True)
    (folder / "ACCEPTED.json").write_text(json.dumps({"id": gated["id"], "license": "x",
                                                     "accepted_utc": "2026-11-29T08:00:00Z"}))
    row = by_id(listed(home, "--page", "access"), "access")[f"accepted-{gated['id']}"]
    assert row["action"]["kind"] == "none" and row["action"]["command"] == "", row
    for item in (f"accepted-{gated['id']}", "dssr", "notathing"):
        r = mace(home, "setup", "acknowledgments", "--withdraw", item, "--yes")
        assert r.returncode == 2 and r.stderr.startswith("mace setup: "), (item, r.stderr)
    assert (folder / "ACCEPTED.json").exists()


def test_license_ack_withdraw_keeps_the_history(tmp_path):
    from mace.utils import license_ack
    assert license_ack.withdraw("x", directory=tmp_path) is None
    license_ack.record("x", "gui", license="L", statement="s", directory=tmp_path, filename="x.json")
    path = license_ack.withdraw("x", directory=tmp_path, filename="x.json")
    assert path == tmp_path / "x.withdrawn.json" and not (tmp_path / "x.json").exists()
    assert license_ack.read("x", directory=tmp_path, filename="x.json") is None
    assert json.loads(path.read_text())["how"] == "gui"
    assert "withdraw" in license_ack.__all__
    r = subprocess.run([sys.executable, "-c", "import mace.utils.license_ack"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_no_key_value_in_the_acknowledgments(home):
    from mace.builder import licenses
    licenses.acknowledge("epinet", "flag")
    (home / "home" / ".config" / "mace").mkdir(parents=True, exist_ok=True)
    (home / "home" / ".config" / "mace" / "mp_api_key.env").write_text(f"MP_API_KEY={SENTINELS[2]}\n")
    env = setup_env(home, MP_API_KEY=SENTINELS[0], HF_TOKEN=SENTINELS[1])
    for args in (("setup", "acknowledgments"), ("setup", "acknowledgments", "--json")):
        r = mace(home, *args, env=env)
        assert r.returncode == 0, r.stderr
        assert not [s for s in SENTINELS if s in r.stdout + r.stderr]
