"""Chain and residue names on GUI documents (BK110's carrier, BUILDER §15.9): the protein mmCIF and PDB readers of the
GUI, the payload's ``residues`` key, the names a Builder result keeps as a session or a held view-only structure, a
document used as a bio source, the editor's ops and Save As, and the two Atom colors values of the settings.

Sources of the expected values (VERIFY_RULES V2):
- the fixtures' own records, read here with regular expressions (never with the code under test): PDB entry 1P9I
  (tests/data/builder_fetch/rcsb/1P9I.cif, wwPDB, CC0 1.0), the AlphaFold DB model of crambin AF-P01542-F1 v6
  (tests/data/builder_fetch/afdb/, CC-BY-4.0) and tests/data/builder_bio/1P9I.pdb (written from the mmCIF by that
  folder's write_pdb.py): groups ``"<chain>:<resName>:<resSeq><iCode>"`` (BK110), model 1, the first alternate
  location of each atom (``label_alt_id`` "." or "A"), waters (``HOH``) kept, as the viewer shows them;
- the carrier's form (contracts/BUILDER.md BK110 and the P4-B fixed API): the ASE per-atom string arrays ``labels`` and
  ``groups``, ``""`` for an unnamed atom in memory and ``"."`` on disk; the payload key ``residues`` =
  ``{"groups": [the unique groups in file order], "of": [per atom, its index there, -1 unnamed], "labels": [...]}``;
- R-bio-1 and WRONG_INPUT are the kinds' own texts (contracts/BUILDER.md §15.9, ``mace.builder.deps``);
- the editor's limit ``editor.MAX_ATOMS`` (5000, BK85a) is lowered for the held case, so a small fixture stands for a
  big protein (the rule is the comparison, not the number);
- a payload of a file without names is compared with the reader the GUI used before (``read_cif`` for a CIF, ASE's
  ``proteindatabank`` reader for a PDB): equal, with no ``residues`` key.
The network is never used: ``fetch._open`` answers the recorded RCSB entry.
"""
import json
import re
import types
from pathlib import Path

import pytest

from helpers import REPO_ROOT

pytest.importorskip("ase", reason="the GUI's sessions are ASE structures")

DATA = REPO_ROOT / "tests" / "data"
CIF_1P9I = DATA / "builder_fetch" / "rcsb" / "1P9I.cif"
CIF_AF = DATA / "builder_fetch" / "afdb" / "AF-P01542-F1-model_v6.cif"
PDB_1P9I = DATA / "builder_bio" / "1P9I.pdb"
DIAMOND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
R_BIO_1 = ("{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a "
           "PDB/mmCIF file as the input")
TRIM = "Trim to a cluster model"


# --- the fixtures' own records --------------------------------------------------------------------------------------

def cif_atoms(path):
    """(group, atom name) per atom of model 1: the first alternate location of each atom, waters kept."""
    text = Path(path).read_text()
    m = re.search(r"loop_\s*\n((?:_atom_site\.\S+\s*\n)+)((?:(?:ATOM|HETATM)[^\n]*\n)+)", text)
    tags = [t.split(".", 1)[1] for t in m.group(1).split()]
    out, seen = [], set()
    for r in (dict(zip(tags, line.split())) for line in m.group(2).splitlines()):
        if r["pdbx_PDB_model_num"] != "1":
            continue
        ins = "" if r["pdbx_PDB_ins_code"] in ("?", ".") else r["pdbx_PDB_ins_code"]
        key = (f"{r['auth_asym_id']}:{r['label_comp_id']}:{r['auth_seq_id']}{ins}", r["label_atom_id"])
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def pdb_records(text):
    """(group, atom name, alternate location, x, y, z) per ATOM/HETATM record, by the PDB 3.3 columns."""
    out = []
    for line in text.splitlines():
        if line[:6] in ("ATOM  ", "HETATM"):
            line = line.ljust(80)
            group = f"{line[21].strip()}:{line[17:20].strip()}:{line[22:26].strip()}{line[26].strip()}"
            out.append((group, line[12:16].strip(), line[16].strip(),
                        float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return out


def unique(seq):
    return list(dict.fromkeys(seq))


def names_of(payload):
    """(groups, labels) per atom from a payload's ``residues`` key."""
    r = payload["residues"]
    assert len(r["of"]) == len(payload["numbers"]) == len(r["labels"])
    return [r["groups"][k] if k >= 0 else "" for k in r["of"]], list(r["labels"])


# --- an in-process stand-in for the server's state ----------------------------------------------------------------

class _St:
    """What the readers, builder_routes and server._finish_build use of the server's state."""
    test_hooks = False

    def __init__(self, root):
        from mace.gui import cache as gui_cache, editor
        self.root = Path(root).resolve()
        self.parse_cache = gui_cache.ParseCache()
        self.ledger = types.SimpleNamespace(enforce=lambda: None)
        self.sessions = editor.SessionStore()
        self.held = gui_cache.HeldStore(lambda: 1 << 30)

    def resolve(self, rel, must_exist=True):
        p = (self.root / str(rel)).resolve()
        if must_exist and not p.exists():
            raise FileNotFoundError(rel)
        return p

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()

    rel_new = rel


class _Handler:
    headers = {}

    def __init__(self, st, route):
        self.state, self.path, self.answers = st, f"/s/stub/api/{route}", []

    def _json(self, obj, status=200, timing=None):
        self.answers.append((status, obj))
        return obj


@pytest.fixture
def env(tmp_path, monkeypatch):
    for var, sub in (("HOME", "home"), ("XDG_CONFIG_HOME", "xdg-config"), ("MACE_CONFIG_DIR", "mace-config"),
                     ("XDG_DATA_HOME", "xdg-data"), ("XDG_CACHE_HOME", "xdg-cache")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(var, str(tmp_path / sub))
    (tmp_path / "served").mkdir()
    return _St(tmp_path / "served")


class _Answer:
    def __init__(self, url, body):
        self.url, self.body = url, body

    def geturl(self):
        return self.url

    def read(self, n=-1):
        return self.body if n is None or n < 0 else self.body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def recorded(monkeypatch):
    """``fetch._open`` answers the recorded 1P9I entry and nothing else (no network)."""
    from mace.builder import fetch
    url = fetch.url_for("rcsb", "entry", id="1P9I")

    def open_(request, timeout):
        assert request.full_url == url, request.full_url
        return _Answer(url, CIF_1P9I.read_bytes())
    monkeypatch.setattr(fetch, "_open", open_)
    return url


def build(st, kind_id, values, source=None, src=None):
    """A Builder run as the GUI's run route makes it: ``_execute`` (the pool worker's half) then ``_finish``."""
    from mace.builder.base import NOCTX
    from mace.gui import builder_routes
    reg = builder_routes.registry()
    kind = reg.get(kind_id)
    raw = json.loads(json.dumps(builder_routes._execute(reg, kind, source, None, values, NOCTX)))
    return raw, builder_routes._finish(st, kind, raw, src, values, {}, None, None)


def trim(st, source, residue="A:LEU:8"):
    from mace.gui import builder_routes
    h = _Handler(st, "builder/run/bio.trim")
    out = builder_routes.handle(h, "POST", "builder/run/bio.trim",
                                {"source": source, "params": {"trim.residue": residue}, "preview": True})
    return h.answers[-1][0], out


def session_payload(st, sid):
    sess = st.sessions.get(sid)
    with sess.lock:
        return sess.payload("")


# --- (A) 1, (B): the readers ------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", [CIF_1P9I, CIF_AF], ids=["1P9I", "crambin"])
def test_a_protein_mmcif_opens_with_its_chain_and_residue_names(path):
    from mace.gui import structures
    want = cif_atoms(path)
    p = structures.read_structure(path)
    assert p["pbc"] == [False, False, False] and len(p["numbers"]) == len(want)
    groups, labels = names_of(p)
    assert list(zip(groups, labels)) == want
    assert p["residues"]["groups"] == unique(g for g, _ in want)
    assert {g.split(":")[0] for g in groups} == {g.split(":")[0] for g, _ in want}
    assert sum(g.split(":")[1] == "HOH" for g in groups) == sum(g.split(":")[1] == "HOH" for g, _ in want)


def test_1p9i_has_waters_and_alternate_locations_the_reader_handles():
    """The fixture's facts the cases above rely on, from its own rows: one chain, waters, and alternate locations."""
    text = CIF_1P9I.read_text()
    waters = re.findall(r"^HETATM\s+\d+\s+O\s+O\s+[.A]\s+HOH\s", text, re.M)
    assert len(waters) == sum(g.split(":")[1] == "HOH" for g, _ in cif_atoms(CIF_1P9I)) > 0
    assert re.search(r"^ATOM\s+\d+\s+\S+\s+\S+\s+B\s", text, re.M)


def _pdb_without_altlocs(tmp_path):
    keep = [line for line in PDB_1P9I.read_text().splitlines() if not (line[:6] in ("ATOM  ", "HETATM")
                                                                         and line[16] not in (" ", "A"))]
    p = tmp_path / "1P9I_a.pdb"
    p.write_text("\n".join(keep) + "\n")
    return p


def test_a_pdb_keeps_ases_geometry_and_adds_the_names(tmp_path):
    """B2: a .pdb opens with the cell, pbc and positions ASE reads (1.1.6's), its records only add ``residues``; an
    atom ASE reads that the residue reader leaves out (a later alternate location) is unnamed."""
    import warnings
    import ase.io
    from mace.gui import structures
    for path in (_pdb_without_altlocs(tmp_path), PDB_1P9I):
        recs = pdb_records(path.read_text())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = ase.io.read(str(path), format="proteindatabank")
        p = structures.read_structure(path)
        assert p["pbc"] == [True, True, True]
        assert sum(p["cell"], []) == pytest.approx(atoms.cell.array.ravel().tolist())
        assert sum(p["cart"], []) == pytest.approx(atoms.positions.ravel().tolist())
        groups, labels = names_of(p)
        first = {}
        for k, (g, name, alt, *_xyz) in enumerate(recs):
            first.setdefault((g, name), k)
        want = [(g, name) if first[(g, name)] == k else ("", "") for k, (g, name, *_r) in enumerate(recs)]
        assert list(zip(groups, labels)) == want
        named = [g for g in groups if g]
        assert unique(named) == unique(g for g, _ in cif_atoms(CIF_1P9I))


def test_a_pdb_with_another_model_drops_the_names(tmp_path):
    """ASE reads the last MODEL, the residue reader model 1: an atom of model 1 is not among ASE's, so no names are
    attached."""
    from mace.gui import structures
    lines = [x for x in PDB_1P9I.read_text().splitlines() if x[:6] in ("ATOM  ", "HETATM")]
    moved = [lines[0][:30] + f"{float(lines[0][30:38]) + 1.0:8.3f}" + lines[0][38:]] + lines[1:]   # one atom moved
    path = tmp_path / "two.pdb"
    cryst = next(x for x in PDB_1P9I.read_text().splitlines() if x.startswith("CRYST1"))
    path.write_text("\n".join([cryst, "MODEL        1", *lines, "ENDMDL", "MODEL        2", *moved, "ENDMDL"]) + "\n")
    p = structures.read_structure(path)
    assert "residues" not in p


def test_a_file_without_names_reads_as_before(tmp_path):
    """(B) 1: payloads of a crystal CIF, a plain PDB and an extended XYZ equal the readers the GUI used before."""
    import warnings
    from mace.gui import structures
    assert structures.read_structure(DIAMOND) == structures.read_cif(DIAMOND)
    pdb = tmp_path / "w.pdb"
    pdb.write_text("CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1\n"
                   "HETATM    1  O   HOH A   1       1.000   1.000   1.000  1.00  0.00           O\n"
                   "HETATM    2  H1  HOH A   1       1.957   1.000   1.000  1.00  0.00           H\n"
                   "END\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = structures._read_any(pdb, "pdb", box=False)
    got = structures.read_structure(pdb)
    assert {k: v for k, v in got.items() if k != "residues"} == plain
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\nLattice=\"8 0 0 0 8 0 0 0 8\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"\nO 0 0 0\nH 0.96 0 0\n")
    assert "residues" not in structures.read_structure(xyz)
    assert "residues" not in structures.read_cif(DIAMOND)


# --- (A) 2-4: Builder results as documents, documents as bio sources -------------------------------------------------

def test_a_fetched_protein_opens_as_a_named_session_and_trim_runs_on_it(env, recorded):
    raw, out = build(env, "fetch.rcsb", {"rcsb.id": "1P9I"})
    want = [x for x in cif_atoms(CIF_1P9I) if x[0].split(":")[1] != "HOH"]
    assert list(zip(raw["groups"], raw["labels"])) == want
    payload = out["session"]
    assert list(zip(*names_of(payload))) == want
    sess = env.sessions.get(payload["session"])
    assert sorted(k for k in sess.atoms.arrays if k not in ("numbers", "positions")) == ["groups", "labels"]
    status, res = trim(env, {"session": payload["session"]})
    assert status == 200, res
    assert res["n"] > 0 and "summary" in res


def test_a_fetched_unit_cell_is_read_as_its_molecule_by_a_bio_kind(env, recorded):
    pytest.importorskip("ase.spacegroup")
    raw, out = build(env, "fetch.rcsb", {"rcsb.id": "1P9I", "rcsb.crystal": True})
    assert raw["pbc"] == [True, True, True] and raw["groups"]
    status, res = trim(env, {"session": out["session"]["session"]})
    assert status == 200, res


def test_a_result_over_the_editor_limit_is_held_with_its_names(env, recorded, monkeypatch):
    from mace.gui import editor
    monkeypatch.setattr(editor, "MAX_ATOMS", 100)
    raw, out = build(env, "fetch.rcsb", {"rcsb.id": "1P9I"})
    assert out["view_only"] and "session" not in out
    assert out["structure"]["residues"]["groups"] == unique(raw["groups"])
    status, res = trim(env, {"held": out["held"]})
    assert status == 200, res


def test_an_opened_mmcif_document_is_a_bio_source(env):
    import shutil
    shutil.copyfile(CIF_1P9I, env.root / "1P9I.cif")
    status, res = trim(env, {"path": "1P9I.cif"})
    assert status == 200, res


def test_a_structure_without_names_still_refuses_r_bio_1(env):
    (env.root / "w.xyz").write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    status, res = trim(env, {"path": "w.xyz"})
    assert status == 400 and any(R_BIO_1.format(kind=TRIM) in r["reason"] for r in res["refusals"]), res


def test_repair_then_trim_chained_on_sessions(env, recorded):
    pytest.importorskip("pdbfixer", reason="pdbfixer is not installed (the bio venv runs this case)")
    pytest.importorskip("openmm", reason="openmm is not installed (the bio venv runs this case)")
    from mace.core.structure import Structure
    _, fetched = build(env, "fetch.rcsb", {"rcsb.id": "1P9I"})
    sess = env.sessions.get(fetched["session"]["session"])
    source = Structure.from_ase(sess.atoms, pbc=(False, False, False))
    src = types.SimpleNamespace(atoms=sess.atoms, name=sess.name, label=sess.name, kind="session", payload=None,
                                meta={})
    raw, repaired = build(env, "bio.repair", {}, source=source, src=src)
    groups, labels = names_of(repaired["session"])
    assert all(groups) and all(labels) and set(groups) >= {g for g, _ in cif_atoms(CIF_1P9I) if "HOH" not in g}
    status, res = trim(env, {"session": repaired["session"]["session"]})
    assert status == 200, res


# --- (A) 5-7: the editor and Save As ---------------------------------------------------------------------------------

def _opened(env, path=CIF_1P9I):
    """A session of an opened file, as the first edit opens it (server._open_session's two lines)."""
    from mace.gui import editor, server, structures
    sess = env.sessions.add(server._session(editor.atoms_from_payload(structures.read_structure(path)), "p", {},
                                            "Opened"))
    return sess


def test_an_opened_file_session_keeps_the_names_through_an_edit_and_undo(env):
    sess = _opened(env)
    with sess.lock:
        before = sess.payload("")
        groups0, labels0 = names_of(before)
        assert list(zip(groups0, labels0)) == cif_atoms(CIF_1P9I)
        after = sess.apply("add", {"element": "Na", "cart": [40.0, 40.0, 40.0]})
    groups, labels = names_of(after)
    assert groups[:-1] == groups0 and labels[:-1] == labels0 and groups[-1] == "" and labels[-1] == ""
    assert after["residues"]["of"][-1] == -1
    with sess.lock:
        undone = sess.apply("undo", {})
    assert names_of(undone) == (groups0, labels0)


def test_save_as_extxyz_and_reopen_keeps_every_name(env, tmp_path):
    from mace.gui import saving, structures
    sess = _opened(env)
    with sess.lock:
        sess.apply("add", {"element": "Na", "cart": [40.0, 40.0, 40.0]})
        want = names_of(sess.payload(""))
        data = saving.render(sess, "extxyz")
    text = data.decode()
    assert "groups:S:1" in text.splitlines()[1] and "labels:S:1" in text.splitlines()[1]
    assert text.splitlines()[-1].split()[-2:] == [".", "."]          # an unnamed atom is "." on disk
    path = tmp_path / "saved.extxyz"
    path.write_bytes(data)
    got = structures.read_structure(path)
    assert names_of(got) == want
    xyz = tmp_path / "saved.xyz"
    with env.sessions.get(sess.id).lock:
        xyz.write_bytes(saving.render(sess, "xyz"))
    assert names_of(structures.read_structure(xyz)) == want


def test_remove_and_cap_in_place_and_in_a_new_tab_give_the_same_names(env):
    from mace.core.structure import Structure
    sess = _opened(env, CIF_AF)
    with sess.lock:
        p0 = sess.payload("")
    groups0, _ = names_of(p0)
    gone = [i for i, g in enumerate(groups0) if g == groups0[-1]]          # the last residue
    source = Structure.from_ase(sess.atoms, pbc=(False, False, False))
    src = types.SimpleNamespace(atoms=sess.atoms, name=sess.name, label=sess.name, kind="session", payload=None,
                                meta={})
    # a surface's atoms field holds atom numbers from 1, as the dialog sends them
    raw, tab = build(env, "fragment.remove", {"remove.atoms": [i + 1 for i in gone], "remove.cap": "H"}, source=source,
                     src=src)
    kept = [i for i in range(len(groups0)) if i not in set(gone)]
    with sess.lock:
        here = sess.apply("set_atoms", {"numbers": raw["numbers"], "positions": _cart(raw), "kept": kept})
    assert names_of(here) == names_of(tab["session"])
    groups, labels = names_of(here)
    assert set(groups) == set(groups0) - {groups0[-1]} | {""} and labels[-1] == "H"


def _cart(raw):
    import numpy as np
    return (np.asarray(raw["frac"], float) @ np.asarray(raw["cell"], float)).tolist()


def test_builder_save_then_reopen_then_trim(env, recorded):
    from mace.database.materials import MaterialDatabase
    from mace.gui import builder_routes, structures
    _, out = build(env, "fetch.rcsb", {"rcsb.id": "1P9I"})
    (env.root / "lib").mkdir()
    MaterialDatabase(str(env.root / "materials.db"), ase_db_path=str(env.root / "structures.db"))
    h = _Handler(env, "builder/save")
    res = builder_routes.handle(h, "POST", "builder/save", {"source": {"session": out["session"]["session"]},
                                                           "db": "materials.db", "folder": "lib"})
    assert h.answers[-1][0] == 200, res
    assert "residues" in structures.read_structure(env.root / res["path"])
    status, r = trim(env, {"path": res["path"]})
    assert status == 200, r


# --- (A) 8: the Atom colors setting -----------------------------------------------------------------------------

def test_atom_colors_accepts_chain_and_residue(env):
    from mace.gui import settings
    for v in ("chain", "residue"):
        assert settings.check("atomColor", v) is None
        settings.save({"atomColor": v})
        assert settings.load()["atomColor"] == v
    msg = settings.check("atomColor", "rainbow")
    assert msg and msg.startswith("must be one of ") and "chain" in msg and "residue" in msg
