"""The Builder's GUI routes agree with the CLI on the values, the reference and the record (FIX-P1; BUILDER §4.3,
§12.1, BK34a, BK35, BK37) through the real `mace gui` child process and its pool workers, no browser: the
estimate reads the validated (0-based) atoms, Rebuild compares with the document (or a material's saved file),
a reopened file answers its sidecar's record, a build from a material rebuilds from it, and a build from an
unsaved document says what Rebuild needs.

Sources of the expected values (V2): CH4 is written here (C at the origin, four H at 1.089 Å along the cube
diagonals); removing its C cuts its four C-H bonds, each capped with H (Remove and Cap's rule, BUILDER §15.6):
4 H + 4 caps = 8 atoms, a hand count; the "float noise" note and its tolerance are ``record.rebuild``'s own
(``record.EXACT_TOL``, BUILDER §4.3); the record a file answers is its sidecar (``record.read_sidecar``); the
refusal for a build from an unsaved document is the routes' own new text (provisional).
"""
import dataclasses
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import guiharness as H
import p4util as U

pytest.importorskip("ase")
pytestmark = pytest.mark.gui

CH4 = "5\nCH4\nC 0.0 0.0 0.0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n"
NEEDS_SOURCE = "rebuild needs the structure it was built from (open it, then Rebuild)"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bldfix")
    root = H.examples_copy(tmp)
    (root / "ch4.xyz").write_text(CH4)
    extra = dict(MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2", XDG_DATA_HOME=str(tmp / "xdgdata"),
                 MACE_GUI_TEST_HOOKS="1", MACE_CONFIG_DIR=str(tmp / "cfg"), MACE_SITE_CONFIG=str(tmp / "site.toml"))
    proc, base, _ = H.start_server(root, tmp / "xdg", **extra)
    yield {"base": base, "root": root, "tmp": tmp}
    proc.terminate()
    proc.wait(timeout=15)


def _post(base, route, body):
    return U.post(base, "api/" + route, body)


def _done(base, st, r, timeout=120):
    if st == 200:
        return r
    assert st == 202, (st, r)
    tid = r["task"]["id"]

    def look():
        st2, _, r2 = U.req(base, f"api/tasks/{tid}/result")
        if st2 == 409:                                  # the task is running
            return None
        return r2 if st2 == 200 else {"_failed": st2, **(r2 if isinstance(r2, dict) else {})}
    out = H._poll(look, timeout)
    assert out, tid
    return out


def _mace(root, *args):
    from helpers import MACE_CLI, mace_env
    tmp = Path(root).parent
    env = mace_env(tmp, MACE_SITE_CONFIG=str(tmp / "site.toml"), MACE_CONFIG_DIR=str(tmp / "cfg"),
                   XDG_DATA_HOME=str(tmp / "xdgd"))
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(root), env=env,
                       capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    return r


def _rebuild(base, body):
    st, _, r = _post(base, "builder/rebuild", {**body, "wait": 0})
    return _done(base, st, r)


def test_the_estimate_reads_the_atoms_as_the_build_does(served):
    """FC4 #1: Remove and Cap's estimate takes the validated atoms (the dialog's 1-based [1] is the C), so it says the
    8 atoms the build makes (the hand count in the docstring), not the count of removing an H."""
    base = served["base"]
    body = {"source": {"path": "ch4.xyz"}, "params": {"remove.atoms": [1], "remove.cap": "H"}}
    st, _, r = _post(base, "builder/run/fragment.remove", {**body, "preview": True})
    r = _done(base, st, r)
    assert r["n"] == 8, r
    assert r["estimate"]["n_atoms"] == 8, r["estimate"]


def _tube_file(root, name):
    """A (4, 4) tube written as the Builder writes a 0D-2D file (extxyz in the GUI's box) with a sidecar whose record
    fingerprint is the tube's moved by 1e-8 Å: a record made on a machine whose floats differ in the last digits."""
    import mace.builder as B
    from mace.builder import record, store
    from mace.core.identity import structure_fingerprint
    from mace.core.structure import Structure
    built = B.run(B.get("nano.tube"), values={"tube.n": 4})
    s = built.structure
    moved = Structure.from_cell(list(s.numbers), [[p[0] + 1e-8, p[1], p[2]] for p in s.positions], list(s.lattice),
                                pbc=s.pbc)
    rec = built.info["record"]
    prov = tuple((k, structure_fingerprint(moved) if k == "fingerprint" else v) for k, v in rec.provenance)
    rec = dataclasses.replace(rec, provenance=prov)
    data, ext, _ = store._structure_bytes(s)
    target = Path(root) / (name + ext)
    target.write_bytes(data)
    record.write_sidecar(target, rec)
    return target, rec


def test_rebuild_of_a_reopened_file_reads_its_sidecar_and_compares_with_the_document(served):
    """FC4 #5 and #6: the file's record is its sidecar's (as the CLI reads it), and Rebuild compares the rebuilt tube
    with the document (BUILDER §4.3: "the saved file, or --compare"), so float noise of 1e-8 Å is ``same`` with
    ``record.rebuild``'s note instead of ``different``."""
    from mace.builder import record
    base, root = served["base"], served["root"]
    target, rec = _tube_file(root, "noisy_tube")
    st, _, r = _post(base, "builder/record", {"source": {"path": target.name}})
    assert st == 200, r
    assert [list(x) for x in r["rows"]] == [list(x) for x in record.display_rows(rec)]
    out = _rebuild(base, {"source": {"path": target.name}})
    assert out["verdict"] == "same", out
    assert out["notes"] == [f"same (float noise ≤ {record.EXACT_TOL:g} Å)"], out


def test_a_saved_material_rebuilds_against_its_saved_file(served):
    """FC4 #5 for a material: the reference is the material's saved file (``record.source_path``)."""
    base, root = served["base"], served["root"]
    _mace(root, "build", "run", "nano.tube", "--tube-n", "5", "--no-input", "--save", "--db", "materials.db", "--name",
          "tube-five")
    out = _rebuild(base, {"db": "materials.db", "material_id": "tube-five"})
    assert out.get("verdict") == "same" and out["exit"] == 0, out


def test_a_build_from_a_material_rebuilds_from_it(served):
    """FC4 #8: the record's input is a material: Rebuild loads it from the database (as ``mace build rebuild``)."""
    base, root = served["base"], served["root"]
    _mace(root, "build", "run", "supercell", "--input", "structures/MgO.cif", "--supercell-matrix", "1 0 0 0 1 0 0 0 1",
          "--no-input", "--save", "--db", "materials.db", "--name", "mgo-one")
    _mace(root, "build", "run", "supercell", "--material", "mgo-one", "--db", "materials.db", "--supercell-matrix",
          "2 0 0 0 1 0 0 0 1", "--no-input", "--out", "from_material.cif")
    out = _rebuild(base, {"source": {"path": "from_material.cif"}, "db": "materials.db"})
    assert out["verdict"] == "same", out


def test_a_build_from_an_unsaved_document_says_what_rebuild_needs(served):
    """FC4 #8: a record whose input is only a fingerprint (a document never saved) cannot be rebuilt without that
    structure; the refusal says so instead of the kind's "needs an open structure"."""
    base = served["base"]
    st, _, r = _post(base, "builder/run/nano.tube", {"params": {"tube.n": 4}})
    s1 = _done(base, st, r)["session"]
    st, _, r = _post(base, "builder/run/fragment.remove", {"source": {"session": s1["session"]},
                                                           "params": {"remove.atoms": [1]}})
    s2 = _done(base, st, r)["session"]
    rec = s2["doc_meta"]["provenance"]["build"]
    import json
    assert set(json.loads(rec["recipe"])["inputs"][0]) == {"fingerprint"}
    out = _rebuild(base, {"source": {"session": s2["session"]}})
    assert out["verdict"] == "refused" and out["refusals"] == [NEEDS_SOURCE], out


def test_a_reopened_built_file_carries_its_record_and_saves_unless_edited(served):
    """FC4 #6 through the GUI's own path: a file the Builder wrote opens with its sidecar's record in its document
    meta (the Build tab shows a record only from there), and saving it is not refused as edited: this server's
    build never opened it, so the record's rebuild decides (``mace build save``'s rule (ii)). A copy with one atom
    moved 0.25 Å still is refused as edited (BUILDER §6.1, PB-A5b's EDITED text)."""
    import json
    from mace.builder import record
    from mace.gui import builder_routes as BR
    base, root = served["base"], served["root"]
    _mace(root, "build", "run", "nano.tube", "--tube-n", "3", "--no-input", "--out", "reopened.extxyz")
    rec = record.read_sidecar(root / "reopened.build.json")
    st, _, data = U.req(base, "api/structure?path=reopened.extxyz")
    assert st == 200, data
    assert data["doc_meta"]["provenance"]["build"] == rec.to_dict(), data.get("doc_meta")
    st, _, r = _post(base, "builder/save", {"source": {"path": "reopened.extxyz"}, "db": "materials.db",
                                            "name": "reopened-tube"})
    assert st == 200 and r["material_id"] == "reopened-tube", r
    lines = (root / "reopened.extxyz").read_text().splitlines()
    parts = lines[2].split()
    parts[1] = f"{float(parts[1]) + 0.25:.8f}"
    lines[2] = " ".join(parts)
    (root / "moved.extxyz").write_text("\n".join(lines) + "\n")
    (root / "moved.build.json").write_bytes((root / "reopened.build.json").read_bytes())
    st, _, r = _post(base, "builder/save", {"source": {"path": "moved.extxyz"}, "db": "materials.db", "name": "moved-tube"})
    assert st == 400 and r["error"] == BR.EDITED, r
    json.dumps(r)


def test_the_file_meta_finds_the_sidecar_by_the_one_rule(tmp_path, monkeypatch):
    """A file's document meta reads its build record where ``builder.record.sidecar_path`` says it is (BK35), the
    rule the routes and the CLI use: a changed rule moves every reader, so none spells the name by hand."""
    from mace.builder import record as R
    from mace.gui import server
    _mace(tmp_path, "build", "run", "nano.tube", "--tube-n", "4", "--no-input", "--out", "t.extxyz")
    rec = R.read_sidecar(tmp_path / "t.build.json")
    (tmp_path / "t.build.json").unlink()
    # another rule, which (like the real one) leaves a sidecar's own name as it is
    monkeypatch.setattr(R, "sidecar_path", lambda p: Path(p) if Path(p).name.endswith(".record.json")
                        else Path(p).with_name(Path(p).name + ".record.json"))
    R.write_sidecar(tmp_path / "t.extxyz", rec)
    assert (tmp_path / "t.extxyz.record.json").is_file()
    meta = server._file_meta(tmp_path / "t.extxyz")
    assert ((meta or {}).get("provenance") or {}).get("build") == rec.to_dict(), meta
