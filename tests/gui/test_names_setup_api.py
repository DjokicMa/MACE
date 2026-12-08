"""Setup's own folder is not shared by two structures of one name (PLAN-NAMES section 3.4, C2N-207 to C2N-209; S-69).

1. ``A/NiO.cif`` written to its own folder, then a different ``B/NiO.cif``: the second goes to ``setup/NiO_B/``
   (every file on that name), the first folder is untouched, one line says so, and the "own folder" Setup shows
   for B before anything is written is ``setup/NiO_B/``. 1.1.6 refused the second ("setup/NiO/NiO.cif already
   exists (tick overwrite to replace it)") and with the tick replaced the first's files.
2. The same source edited and set up again keeps that rule: refused, and replaced with the tick.
3. A ``setup/NiO/`` with no record of what wrote it, and one source: the rule of 1.1.6, then recorded.
4. Quantum ESPRESSO's own folder (``setup/code/write``) follows the same record.
5. Write decks into the own folder: nothing MACE stages carries a record of names; the folder's record holds only
   its own entries.

Through a real ``mace gui`` (``setup/run``, ``setup/save``, ``setup/code/write``) and the CLI children it runs.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
NACL = H.EXAMPLES / "structures" / "NaCl.cif"
LIF = H.EXAMPLES / "structures" / "LiF.cif"
RECORD = ".mace_names.json"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("names_setup")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    try:
        yield s
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):        # the unpacked families are read-only (tests/conftest.py)
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _two(srv, top):
    """``<top>/A/NiO.cif`` (NaCl's structure) and ``<top>/B/NiO.cif`` (LiF's): two structures of one name."""
    for sub, src in (("A", NACL), ("B", LIF)):
        (srv.root / top / sub).mkdir(parents=True)
        shutil.copy2(src, srv.root / top / sub / "NiO.cif")


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def _run(srv, path):
    st, _, r = srv.req("api/setup/run", {"source": {"path": path}, "calc_type": "OPT", "wait": 300})
    assert st == 200, r
    return r


def _save(srv, path, **extra):
    r = _run(srv, path)
    st, _, s = srv.req("api/setup/save", {"source": {"path": path}, "calc_type": "OPT", "json_text": r["json_text"],
                                          "layout": "own", **extra})
    if st == 202:
        st, s = srv.task_result((st, None, s))
    return st, s, r


def test_a_second_structure_of_the_same_name_gets_a_folder_of_its_own(srv):
    _two(srv, "p1")
    st, a, _ = _save(srv, "p1/A/NiO.cif")
    assert st == 200 and a["saved"] == ["setup/NiO/NiO.cif", "setup/NiO/NiO_options.json"], a
    assert "line" not in a
    first = _digest(srv.root / "setup" / "NiO")
    rb = _run(srv, "p1/B/NiO.cif")
    assert rb["own_folder"] == "setup/NiO_B/"
    st, b, _ = _save(srv, "p1/B/NiO.cif")
    assert st == 200, b
    assert b["saved"] == ["setup/NiO_B/NiO_B.cif", "setup/NiO_B/NiO_B_options.json"], b
    assert b["line"] == "setup/NiO/ was written from p1/A/NiO.cif; p1/B/NiO.cif is written as setup/NiO_B/"
    assert "--cif_dir setup/NiO_B --output_dir setup/NiO_B" in b["command"], b["command"]
    assert (srv.root / "setup" / "NiO_B" / "NiO_B.cif").read_bytes() == LIF.read_bytes()
    assert _digest(srv.root / "setup" / "NiO") == first                 # the first folder untouched
    # B again: its own folder, under the rule of an existing file
    st, again, _ = _save(srv, "p1/B/NiO.cif")
    assert st == 400 and again["error"] == "setup/NiO_B/NiO_B_options.json already exists (tick overwrite to replace it)"
    ra = _run(srv, "p1/A/NiO.cif")
    assert "own_folder" not in ra


def test_the_same_source_edited_keeps_the_refusal_and_the_tick(srv):
    _two(srv, "p2")
    (srv.root / "p2" / "B").rename(srv.root / "p2" / "C")              # one source here: p2/A/NiO.cif
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, a, _ = _save(srv, "p2/A/NiO.cif")
    assert st == 200, a
    cif = srv.root / "p2" / "A" / "NiO.cif"
    cif.write_text(cif.read_text() + "\n# edited\n")
    st, again, _ = _save(srv, "p2/A/NiO.cif")
    assert st == 400 and again["error"] == "setup/NiO/NiO.cif already exists (tick overwrite to replace it)", again
    st, tick, _ = _save(srv, "p2/A/NiO.cif", overwrite=True)
    assert st == 200 and tick["saved"][0] == "setup/NiO/NiO.cif" and "line" not in tick
    assert (srv.root / "setup" / "NiO" / "NiO.cif").read_bytes() == cif.read_bytes()


def test_an_own_folder_without_a_record_and_one_source_keeps_the_rule_of_1_1_6(srv):
    _two(srv, "p3")
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    old = srv.root / "setup" / "NiO"
    old.mkdir(parents=True)
    shutil.copy2(NACL, old / "NiO.cif")                                 # an earlier MACE's folder: no record
    (old / "NiO.cif").write_text(NACL.read_text() + "\n# an older copy\n")
    st, b, _ = _save(srv, "p3/B/NiO.cif")
    assert st == 400 and b["error"] == "setup/NiO/NiO.cif already exists (tick overwrite to replace it)", b
    st, b, _ = _save(srv, "p3/B/NiO.cif", overwrite=True)
    assert st == 200 and b["saved"][0] == "setup/NiO/NiO.cif" and "line" not in b, b
    rec = json.loads((old / RECORD).read_text())
    assert rec["names"]["NiO.cif"]["source"] == "../../p3/B/NiO.cif"
    # from now on setup/NiO/ is B's: A goes to a folder of its own
    st, a, _ = _save(srv, "p3/A/NiO.cif")
    assert st == 200 and a["saved"][0] == "setup/NiO_A/NiO_A.cif", a


def _code_write(srv, path, **extra):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": {}, "path": path, "layout": "own", "wait": 120,
            **extra}
    return srv.task_result(srv.req("api/setup/code/write", body), timeout=300)


def test_quantum_espresso_s_own_folder_follows_the_record(srv):
    _two(srv, "p4")
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, a = _code_write(srv, "p4/A/NiO.cif")
    assert st == 200 and a["code"] == 0, a
    assert a["input"].startswith("setup/NiO/") and "line" not in a
    first = _digest(srv.root / "setup" / "NiO")
    st, _, cmd = srv.req("api/setup/code/command", {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                                    "path": "p4/B/NiO.cif", "layout": "own"})
    assert st == 200 and " setup/NiO_B " in cmd["command"] + " ", cmd
    st, b = _code_write(srv, "p4/B/NiO.cif")
    assert st == 200 and b["code"] == 0, b
    assert b["input"].startswith("setup/NiO_B/"), b
    assert b["line"] == "setup/NiO/ was written from p4/A/NiO.cif; p4/B/NiO.cif is written as setup/NiO_B/"
    assert _digest(srv.root / "setup" / "NiO") == first


def test_write_decks_moves_no_record_of_names(srv):
    _two(srv, "p5")
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, a, _ = _save(srv, "p5/A/NiO.cif", write_decks=True)
    assert st == 200 and a["code"] == 0, a
    st, b, _ = _save(srv, "p5/B/NiO.cif", write_decks=True)
    assert st == 200 and b["code"] == 0, b
    assert [Path(w).parent.as_posix() for w in b["written"]] == ["setup/NiO_B"] and b["written"][0].endswith(".d12")
    for folder, source in (("NiO", "../../p5/A/NiO.cif"), ("NiO_B", "../../p5/B/NiO.cif")):
        d = srv.root / "setup" / folder
        assert not [p for p in d.iterdir() if p.name.startswith(".mace-")]
        rec = json.loads((d / RECORD).read_text())
        cif = "NiO.cif" if folder == "NiO" else "NiO_B.cif"
        assert rec["names"] == {cif: {"source": source, "sha256": rec["names"][cif]["sha256"]}}, rec


def test_the_command_answer_names_the_own_folder_of_a_second_structure(srv):
    """setup/code/command (the other codes' 3 Save) names the folder "Own folder" writes when it is not
    setup/<stem>/; for the CIF that wrote setup/NiO/ it adds nothing (the answer as before)."""
    _two(srv, "p6")
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, a, _ = _save(srv, "p6/A/NiO.cif")
    assert st == 200, a
    sel = {"code": "qe", "calc_type": "SP"}
    st, _, cb = srv.req("api/setup/code/command", {"selection": sel, "values": {}, "path": "p6/B/NiO.cif"})
    assert st == 200 and cb["own_folder"] == "setup/NiO_B/", cb
    st, _, ca = srv.req("api/setup/code/command", {"selection": sel, "values": {}, "path": "p6/A/NiO.cif"})
    assert st == 200 and "own_folder" not in ca, ca
