"""QE's pseudopotential library (``mace.codes.qe.pseudo``; PQ-D §2, QE.md Q16, QC16): the bundled PseudoDojo
tables, their first-use unpacking, the family derivation, the run record and QE's model policy.

Every test points MACE at a site file in ``tmp_path`` (``MACE_SITE_CONFIG``, or ``none``) and unpacks into
``MACE_QE_PSEUDO_ROOT`` (``tests/conftest.py``'s session root, or a fresh folder in ``tmp_path``), never into the
developer's home. ``socket.socket`` raises for the whole module: no default path touches the network. The
synthetic tarball under ``tests/data/qe/pseudo_tarball/`` holds synthetic UPF text, never a real table file.
"""
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

from mace.codes.base import LicenseRecord, ModelChoice, lint_reason
from mace.codes.qe import pseudo, pseudo_files
from mace.core.refusal import RefusedError
from mace.core.selection import OfferContext, PartialSelection
from mace.utils import license_ack

import qe_cells as cells

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "mace" / "codes" / "qe" / "data"
TARBALL = Path(__file__).resolve().parent / "data" / "qe" / "pseudo_tarball"
TEST_FAMILY = "testdojo-nc-sr-pbe-9.9"
PBE, PBESOL, PBE05 = "pseudodojo-nc-sr-pbe-0.4", "pseudodojo-nc-sr-pbesol-0.4", "pseudodojo-nc-sr-pbe-0.5"
DOIS = ("10.1016/j.cpc.2018.01.012", "10.1103/PhysRevB.88.085117")      # PSEUDODOJO_LICENSE.md:22
UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

#: PQ_H0_REPORT.md:81-89 (an independent fetch of the same commits on dev-amd20, 2026-10-30): element ->
#: (PBE v0.4.1 sha256, PBEsol v0.4.1 sha256, z_valence, hints low/normal/high in Ha)
H0 = {
    "B": ("0684ccd9b6b3fded340d7b690c90745f075018366eb4e6c876736eb56111f799",
          "e855d992431f35557680533a85cb99cd384fc5e3e42913c86dafab061b7aed73", 3.0, (34, 38, 44)),
    "C": ("f828e50a154e3cad756d748c0b6d5320f920bbcd36d07f2cde696fd68f0fc188",
          "9b59ddbef78ede4cf5022eb74b5c9f828cc843c71de017f48639acf21b5d49c4", 4.0, (37, 41, 45)),
    "N": ("287a8723d1e8959fdab0c143bb4673be4fa0f82dfc4bff6497417d2e1a6c6079",
          "9d173b6ca975d23fd3e9db8b00e894541d377ddd78d8675c0073fea98c192a1f", 5.0, (36, 42, 48)),
    "O": ("2a543889f6522e2a1f94e2c2ff1477e61cb89f25c67b27c54940e8263ec6fb11",
          "d91e3e76b237bb20c22fd32187fa3ed08250014cd11e74d0e13f305ccd73996f", 6.0, (36, 42, 48)),
    "Si": ("39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282",
           "11cdc54d3adee0a7c251920431b2b68864bedb3fd4a2dabde642dc7f6185ec18", 4.0, (14, 18, 24)),
    "Fe": ("79848bdb660ac0fe3f93ac0967cba01fe200f5cc2cf37e7f01e6ac051f107105",
           "178cd82f299f13a621d839bcfe67f6f81c7dbec2596dda23426082f6899ea6c6", 16.0, (41, 45, 53)),
    "Ni": ("f83c9ee8062152d26e736c0ff9c0af7c86936f0642f3ab66ffb2eda42bd46a64",
           "1ad091a605156ed0f24a09feac95111aeb32b335b99bdeee5b7294bb765f87a4", 18.0, (45, 49, 55)),
}
#: the 11 standard files v0.5 PBE changed against v0.4 (PSEUDODOJO_LICENSE.md:13, the 2025 psp8 capture compared
#: with the v0.4 GitHub psp8)
V05_CHANGED = {"Ba", "Bi", "I", "Pb", "Po", "Rb", "Rn", "S", "Te", "Tl", "Xe"}


@pytest.fixture(scope="module", autouse=True)
def no_network():
    class NoNetwork(socket.socket):           # a subclass, so a later "import ssl" still subclasses it
        def __init__(self, *args, **kwargs):
            raise OSError("no network in tests/test_codes_qe_pseudo.py")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "socket", NoNetwork)
        yield


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Write ``tmp_path/site.toml`` with the given ``[qe]`` lines and point MACE at it."""
    def make(**qe):
        path = tmp_path / "site.toml"
        lines = ["[qe]"] + ['%s = "%s"' % (k, v) for k, v in qe.items()] if qe else []
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        monkeypatch.setenv("MACE_SITE_CONFIG", str(path))
        return path
    make()
    return make


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A fresh pseudopotential root for this test, made writable after it (a plain rm -rf removes it)."""
    r = tmp_path / "root"
    monkeypatch.setenv(pseudo.ROOT_ENV, str(r))
    yield r
    for folder, _, names in os.walk(r):
        os.chmod(folder, 0o755)
        for name in names:
            os.chmod(os.path.join(folder, name), 0o644)


def generator():
    spec = importlib.util.spec_from_file_location("qe_pseudo_bundle", REPO / "tests" / "tools" / "qe_pseudo_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest(family):
    return json.loads((DATA / ("%s.json" % family)).read_text(encoding="utf-8"))


def members(family):
    """((name, bytes) of every member of the committed archive, the members' TarInfo)."""
    import lzma
    man = manifest(family)
    stream = lzma.decompress((DATA / man["tarball"]["file"]).read_bytes())
    with tarfile.open(fileobj=io.BytesIO(stream), mode="r:") as tar:
        infos = tar.getmembers()
        return [(i.name, tar.extractfile(i).read()) for i in infos], infos


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


def writable(path):
    return bool(os.stat(path).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def upf(element, z, pseudo_type="NC"):
    return ('<UPF version="2.0.1">\n<PP_INFO>synthetic test data for MACE</PP_INFO>\n<PP_HEADER\n   element="%s"\n'
            '   pseudo_type="%s"\n   functional="PBE"\n   z_valence="%8.2f"\n/>\n</UPF>\n' % (element, pseudo_type, z))


# --- (1) bundle integrity, (2) reproducible --------------------------------------------------------------------

@pytest.mark.parametrize("family", pseudo.BUNDLED)
def test_bundle_integrity(family):
    man = manifest(family)
    archive = (DATA / man["tarball"]["file"]).read_bytes()
    assert hashlib.sha256(archive).hexdigest() == man["tarball"]["sha256"]
    assert len(archive) == man["tarball"]["size"]
    # PQ_H0_REPORT.md:97-100: 3,337,668 B and 3,320,900 B at xz -9 for the v0.4.1 tables
    assert len(archive) < 3_500_000
    got, _ = members(family)
    files = {e["file"] for e in man["elements"].values()}
    # PQ_H0_REPORT.md:91: "The repository's element set equals the djson's for both families (72 = 72)"; v0.5:
    # 72 members (PSEUDODOJO_LICENSE.md row 7: 72 files in the v0.5 standard psp8 tarball)
    assert len(man["elements"]) == 72 and sorted(n for n, _ in got) == sorted(files)
    for name, data in got:
        el = next(el for el, e in man["elements"].items() if e["file"] == name)
        assert hashlib.sha256(data).hexdigest() == man["elements"][el]["sha256"]
        attrs = pseudo_files.header_attributes(data)
        assert attrs["element"].strip() == el and float(attrs["z_valence"]) == man["elements"][el]["z_valence"]
    assert man["license"] == "CC-BY-4.0" and tuple(man["citation"]) == DOIS
    assert man["notice"] == "pseudo/NOTICE.txt" and (DATA / man["notice"]).is_file()


def test_bundle_matches_the_pq_h0_fetch():
    pbe, pbesol, v05 = manifest(PBE), manifest(PBESOL), manifest(PBE05)
    assert (pbe["version"], pbesol["version"], v05["version"]) == ("0.4.1", "0.4.1", "0.5")
    # the commits of PQ_H0_REPORT.md:73-74
    assert pbe["source"]["commit"] == "823b18f7701b6303e0e69114eaa645173f706600"
    assert pbesol["source"]["commit"] == "a548e87ee70237ee42caa602abef395edead1d8b"
    for el, (sha_pbe, sha_pbesol, z, hints) in H0.items():
        for man, sha in ((pbe, sha_pbe), (pbesol, sha_pbesol)):
            entry = man["elements"][el]
            assert entry["file"] == "%s_std.upf" % el            # PQ_H0_REPORT.md:92: never the djson basename
            assert (entry["sha256"], entry["z_valence"]) == (sha, z)
            assert tuple(entry["hints"][k] for k in ("low", "normal", "high")) == hints
    # v0.5 differs from v0.4.1 PBE in exactly 11 of the 72 files (PSEUDODOJO_LICENSE.md:13)
    changed = {el for el, e in v05["elements"].items() if e["sha256"] != pbe["elements"][el]["sha256"]}
    assert changed == V05_CHANGED
    assert {el for el, e in v05["elements"].items() if e["hints"] is None} == V05_CHANGED


@pytest.mark.parametrize("family", pseudo.BUNDLED)
def test_bundle_is_reproducible(family):
    """Re-packing the members gives the manifest's tar_sha256 (the uncompressed stream: liblzma builds differ)."""
    got, infos = members(family)
    for info in infos:
        assert (info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname) == (0, 0o444, 0, 0, "", "")
    assert hashlib.sha256(generator().tar_stream(got)).hexdigest() == manifest(family)["tar_sha256"]


# --- (3) first use, (4) a mismatch keeps nothing, (5) concurrent first use ---------------------------------

def test_first_use_unpacks_read_only_with_the_notice(site, root):
    files, refs, record, notes = pseudo.resolve(None, family=None, functional="PBE", elements=["C", "Si"])
    assert not refs and record["family"] == PBE and record["source"] == "manifest"
    folder = root / "pseudodojo-nc-sr-pbe" / "0.4.1"
    assert record["folder"] == str(folder) and files["C"].path == folder / "C_std.upf"
    assert len(notes) == 1 and "doi:" + DOIS[0] in notes[0] and "CC-BY-4.0" in notes[0]
    assert not writable(folder) and not any(writable(p) for p in folder.iterdir())
    assert (folder / "LICENSE.txt").read_bytes() == (DATA / "pseudo" / "NOTICE.txt").read_bytes()
    ack = license_ack.read(PBE, directory=folder, filename="ACCEPTED.json")
    assert ack["license"] == "CC-BY-4.0" and ack["how"] == "first_use" and UTC.match(ack["acknowledged_utc"])
    assert ack["statement"] == pseudo.statement()
    mtimes = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    again = pseudo.resolve(None, family=None, functional="PBE", elements=["C"])
    assert again[3] == [] and {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == mtimes
    assert pseudo.ensure_unpacked(PBE) == (folder, None)
    out = []
    assert pseudo.ensure_unpacked(PBESOL, how="unpack", out=out.append)[1] == out[0] == pseudo.notice()
    assert license_ack.read(PBESOL, directory=root / "pseudodojo-nc-sr-pbesol" / "0.4.1",
                            filename="ACCEPTED.json")["how"] == "unpack"


def _copied_data(tmp_path, monkeypatch, family, change):
    data = tmp_path / "data"
    (data / "pseudo").mkdir(parents=True)
    shutil.copy(DATA / "pseudo" / "NOTICE.txt", data / "pseudo" / "NOTICE.txt")
    man = manifest(family)
    archive = bytearray((DATA / man["tarball"]["file"]).read_bytes())
    change(man, archive)
    (data / man["tarball"]["file"]).write_bytes(bytes(archive))
    (data / ("%s.json" % family)).write_text(json.dumps(man), encoding="utf-8")
    monkeypatch.setattr(pseudo, "DATA", data)
    monkeypatch.setattr(pseudo, "NOTICE_FILE", data / "pseudo" / "NOTICE.txt")


def _flip(man, archive):
    archive[len(archive) // 2] ^= 0xFF


def _member(man, archive):
    man["elements"]["C"]["sha256"] = "0" * 64


@pytest.mark.parametrize("change", [_flip, _member], ids=["archive", "member"])
def test_a_mismatch_keeps_nothing(site, root, tmp_path, monkeypatch, change):
    _copied_data(tmp_path, monkeypatch, PBE, change)
    with pytest.raises(RefusedError) as exc:
        pseudo.ensure_unpacked(PBE)
    assert [r.reason for r in exc.value.refusals] == [pseudo_files.R10]
    assert tree(root) == []
    files, refs, record, _ = pseudo.resolve(None, family=None, functional="PBE", elements=["C"])
    assert [r.reason for r in refs] == [pseudo_files.R10] and files == {} and record == {}
    assert tree(root) == []


def test_install_mismatch_keeps_nothing(site, root, tmp_path):
    for case in ("archive", "member"):
        work = tmp_path / case
        work.mkdir()
        man = json.loads((TARBALL / ("%s.json" % TEST_FAMILY)).read_text())
        archive = bytearray((TARBALL / man["tarball"]["file"]).read_bytes())
        if case == "archive":
            archive[-10] ^= 0xFF
        else:
            man["elements"]["Si"]["sha256"] = "f" * 64
        (work / man["tarball"]["file"]).write_bytes(bytes(archive))
        (work / ("%s.json" % TEST_FAMILY)).write_text(json.dumps(man))
        with pytest.raises(RefusedError) as exc:
            pseudo.install_from_tarball(TEST_FAMILY, work / man["tarball"]["file"])
        assert [r.reason for r in exc.value.refusals] == [pseudo.R_INSTALL.format(
            name=man["tarball"]["file"], family=TEST_FAMILY)]
        assert not [p for p in tree(root) if "testdojo" in p]


def test_concurrent_first_use(site, root):
    code = ("import sys; sys.path.insert(0, %r)\nfrom mace.codes.qe import pseudo\n"
            "print(pseudo.ensure_unpacked(%r)[0])" % (str(REPO), PBE))
    env = {**os.environ, pseudo.ROOT_ENV: str(root), "MACE_SITE_CONFIG": "none"}
    procs = [subprocess.Popen([sys.executable, "-I", "-c", code], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    folder = root / "pseudodojo-nc-sr-pbe" / "0.4.1"
    assert {o.strip() for o, _ in outs} == {str(folder)}
    assert tree(root / "pseudodojo-nc-sr-pbe") == ["0.4.1"] + sorted(
        "0.4.1/" + p.name for p in folder.iterdir())


def test_a_concurrent_unpack_that_wins_is_used(site, root, monkeypatch):
    """The race branch, made deterministic: another unpack (with its own mkdtemp part folder, as another process
    has) places the folder just before ours is moved in."""
    real = os.replace

    def replace(src, dst):
        monkeypatch.setattr(pseudo.os, "replace", real)
        pseudo.ensure_unpacked(PBE)
        return real(src, dst)
    monkeypatch.setattr(pseudo.os, "replace", replace)
    folder, text = pseudo.ensure_unpacked(PBE)
    assert folder == root / "pseudodojo-nc-sr-pbe" / "0.4.1" and text is None
    assert tree(root / "pseudodojo-nc-sr-pbe") == ["0.4.1"] + sorted("0.4.1/" + p.name for p in folder.iterdir())


# --- (6) derivation ------------------------------------------------------------------------------------------

def test_derivation_table(site, tmp_path, monkeypatch):
    # Q16 "Derivation": PBESOL, PBESOL0, HSEsol -> PBEsol; every other -> PBE (a pure table by name)
    for name in ("PBE", "PBE0", "HSE06", "B3LYP", "SCAN", None):
        assert pseudo.default_family(name) == PBE
    for name in ("PBESOL", "PBEsol", "PBESOL0", "HSEsol"):
        assert pseudo.default_family(name) == PBESOL
    assert pseudo.derive(None, "HSEsol") == (PBESOL, "functional")
    user = tmp_path / "mine"
    user.mkdir()
    site(pseudo_dir=str(user))                     # a user folder is never chosen over an intact bundled default
    assert pseudo.derive(None, "PBE") == (PBE, "functional")
    site(pseudo_dir=str(user), default_pseudo_family=PBE05)
    assert pseudo.derive(None, "PBEsol") == (PBE05, "site")
    assert pseudo.derive(PBE, "PBEsol") == (PBE, "run")
    site(default_pseudo_family="user", pseudo_dir=str(user))
    assert pseudo.derive(None, "PBE") == ("user", "site")
    site(pseudo_dir=str(user))
    monkeypatch.setattr(pseudo, "DATA", tmp_path / "no-bundle")      # no intact bundled family
    assert pseudo.derive(None, "PBE") == ("user", "user folder")
    site()
    with pytest.raises(RefusedError) as exc:
        pseudo.derive(None, "PBE")
    assert [r.reason for r in exc.value.refusals] == [pseudo_files.R10]


def test_a_family_that_is_not_bundled_refuses(site, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(pseudo, "BUNDLED", (PBE, PBESOL))
        files, refs, _, _ = pseudo.resolve(None, family=PBE05, functional="PBE", elements=["C"])
    # the text of PQ-D §1.5
    want = ("PseudoDojo NC SR PBE v0.5 is not bundled with this MACE: install it from a downloaded tarball "
            "(mace qe pseudo install --from-tarball)")
    assert [r.reason for r in refs] == [want] and files == {}
    _, refs, _, _ = pseudo.resolve(None, family="nosuch-1.0", functional="PBE", elements=["C"])
    assert [r.reason for r in refs] == [pseudo.R_UNKNOWN.format(family="nosuch-1.0")]
    # the bundled v0.5 family resolves (selectable, not the default)
    files, refs, record, _ = pseudo.resolve(None, family=PBE05, functional="PBE", elements=["Pb"])
    assert not refs and record["version"] == "0.5" and files["Pb"].file == "Pb.upf"


def test_reasons_pass_r1():
    for text in (pseudo.R_NOT_BUNDLED.format(label="PseudoDojo NC SR PBE v0.5"), pseudo.R_UNKNOWN.format(family="x"),
                 pseudo.R_NO_LZMA, pseudo.R_SITE, pseudo.R_INSTALL.format(name="a.tar.xz", family="x"),
                 pseudo.R_INSTALL_MANIFEST.format(name="a.tar.xz", family="x"),
                 pseudo.R_INSTALLED.format(label="x", folder="/a/b"), pseudo.R_ROOT.format(root="rel"),
                 pseudo.NOTE_DUAL_US_PAW, pseudo.statement(),
                 # REV-W17 findings 5, 18, 19, with the default root's folder of the bundled PBE table
                 pseudo.R_USER_NO_FOLDER,
                 pseudo.R_UNPACKED.format(label="PseudoDojo NC SR PBE v0.4.1",
                                          folder="/home/user/.local/share/mace/pseudo/pseudodojo-nc-sr-pbe/0.4.1"),
                 pseudo.R_INSTALLED_CHANGED.format(label="synthetic test family v9.9",
                                                   folder="/home/user/.local/share/mace/pseudo/testdojo-nc-sr-pbe/9.9"),
                 pseudo.R_ROOT_WRITE.format(root="/home/user/.local/share/mace/pseudo", error="Permission denied"),
                 pseudo.R_INSTALL_LICENSE.format(family=TEST_FAMILY)):
        assert lint_reason(text) == [], (text, lint_reason(text))


# --- (7) R11 in one pass, presence only ------------------------------------------------------------------------

def test_r11_names_every_missing_element_without_hashing(site, monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise AssertionError("refusals() hashed a file")
    monkeypatch.setattr(hashlib, "sha256", boom)
    # U and Np are in no table: each table's 72 elements are H to Bi without Ce-Yb, plus Po and Rn (the member
    # list of nc-sr-05_pbe_standard_upf.tgz, read 2026-11-05; 72 = 72 for v0.4.1, PQ_H0_REPORT.md:91)
    structure = cells.from_fractions([6, 92, 93], [(0, 0, 0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)],
                                     cells.cell_from_parameters(5.0, 5.0, 5.0))
    policy = pseudo.Policy()
    reasons = [r.reason for r in policy.refusals(structure, None)]
    assert reasons == [pseudo_files.R11.format(label="PseudoDojo NC SR PBE v0.4.1", element=el) for el in ("U", "Np")]
    assert all(r.category == "model" and r.code == "qe" for r in policy.refusals(structure, None))
    user = tmp_path / "mine"
    user.mkdir()
    (user / "C.upf").write_text(upf("C", 4), encoding="utf-8")
    site(pseudo_dir=str(user), default_pseudo_family="user")
    assert [r.reason for r in policy.refusals(structure, None)] == [
        pseudo_files.R11.format(label=pseudo_files.USER_LABEL, element=el) for el in ("U", "Np")]


# --- (8) install from a tarball, (9) the user folder ---------------------------------------------------------

def test_install_from_tarball(site, root):
    path = TARBALL / ("%s.tar.gz" % TEST_FAMILY)
    out = []
    folder, text = pseudo.install_from_tarball(TEST_FAMILY, path, out=out.append)
    assert folder == root / "testdojo-nc-sr-pbe" / "9.9" and out == [text]
    assert sorted(p.name for p in folder.iterdir()) == ["ACCEPTED.json", "C_test.upf", "LICENSE.txt",
                                                        "MANIFEST.json", "Si_test.upf"]
    assert not writable(folder) and not any(writable(p) for p in folder.iterdir())
    assert license_ack.read(TEST_FAMILY, directory=folder, filename="ACCEPTED.json")["how"] == "tarball"
    listed = {d["family"]: d for d in pseudo.list_families()}
    assert listed[TEST_FAMILY]["state"] == "installed" and listed[TEST_FAMILY]["folder"] == str(folder)
    choices = pseudo.Policy().choices(PartialSelection(code="qe"), OfferContext())
    assert any(c.value == TEST_FAMILY and c.offered for c in choices)
    files, refs, record, _ = pseudo.resolve(None, family=TEST_FAMILY, functional="PBE", elements=["C", "Si"])
    assert not refs and record["version"] == "9.9" and files["Si"].source == TEST_FAMILY
    with pytest.raises(RefusedError):
        pseudo.install_from_tarball(TEST_FAMILY, path)               # installed already
    with pytest.raises(RefusedError):
        pseudo.install_from_tarball("nosuch-1.0", path)               # no manifest


def test_user_folder_listed_as_path_and_count(site, tmp_path):
    user = tmp_path / "mine"
    user.mkdir()
    for el in ("C", "Si"):
        (user / ("%s_mine.upf" % el)).write_text(upf(el, 4), encoding="utf-8")
    site(pseudo_dir=str(user))
    entry = next(d for d in pseudo.list_families() if d["family"] == "user")
    assert entry["folder"] == str(user) and entry["files"] == 2 and "_mine" not in json.dumps(entry)
    files, refs, record, _ = pseudo.resolve(None, family="user", functional="PBE", elements=["C"],
                                            user_folder=pseudo.user_folder())
    assert not refs and record == {"source": "user", "files": {"C": {
        "file": "C_mine.upf", "sha256": files["C"].sha256, "z_valence": 4.0, "pseudo_type": "NC"}}}
    assert pseudo.name_token(record) is None
    # a user folder holding the bundled files is recognized (Q16 row user)
    folder, _ = pseudo.ensure_unpacked(PBE)
    shutil.copyfile(folder / "C_std.upf", user / "C_mine.upf")
    files, _, record, _ = pseudo.resolve(None, family="user", functional="PBE", elements=["C"], user_folder=user)
    assert pseudo.name_token(record) == "pdnc04"
    assert pseudo.name_token({"source": "manifest", "version": "0.5"}) == "pdnc05"
    assert pseudo.name_token({"source": "manifest", "version": "0.4.1"}) == "pdnc04"


# --- (10) records, licenses, choices ----------------------------------------------------------------------------

def test_licenses_and_choices(site):
    policy = pseudo.Policy()
    records = {r.component: r for r in policy.licenses()}
    assert set(pseudo.BUNDLED) <= set(records)
    for fam in pseudo.BUNDLED:
        r = records[fam]
        assert r == LicenseRecord(component=fam, license="CC-BY-4.0",
                                  url="https://creativecommons.org/licenses/by/4.0/legalcode", commercial=True,
                                  ack_required=False, statement=pseudo.statement(), source="bundled",
                                  citation=DOIS)
    mcs = {m.id: m for m in policy.model_choices()}
    assert {k for k, m in mcs.items() if m.default} == {PBE, PBESOL}
    assert all(m.license.commercial is True for m in mcs.values() if m.default)
    assert mcs["user"].license.commercial is None and mcs["user"].license.source == "user"
    with pytest.raises(ValueError):
        ModelChoice("x", "x", LicenseRecord(component="x", license="?"), default=True)      # M2
    choices = policy.choices(PartialSelection(code="qe"), OfferContext())
    assert [c.value for c in choices] == list(mcs) and all(c.offered for c in choices)
    d = policy.describe(None)
    assert d["family"] == PBE and d["version"] == "0.4.1" and d["license"] == "CC-BY-4.0"
    assert tuple(d["citation"]) == DOIS and d["source"] == "manifest"


def _write(kind, structure, values, folder, name="PBE"):
    from test_codes_qe_write import make_calc
    from mace import codes
    from mace.codes.qe import write
    return write.write_input(codes.get("qe"), make_calc(kind, values, name=name), folder, structure=structure,
                             parent=None, job_name="job")


def test_bundled_write_records_the_family(site, root, tmp_path):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    paths = _write("SP", cells.diamond_primitive(), {}, tmp_path / "w")
    run = json.loads(paths[1].read_text())["run"]
    rec = run["pseudo"]
    assert (rec["source"], rec["family"], rec["version"]) == ("manifest", PBE, "0.4.1")
    assert rec["label"] == "PseudoDojo NC SR PBE v0.4.1" and rec["license"] == "CC-BY-4.0"
    assert tuple(rec["citation"]) == DOIS and rec["folder"] == str(root / "pseudodojo-nc-sr-pbe" / "0.4.1")
    assert rec["files"]["C"]["sha256"] == H0["C"][0] and rec["files"]["C"]["z_valence"] == 4.0
    assert rec["hints"] == {"C": {"low": 37.0, "normal": 41.0, "high": 45.0}} and rec["hint_level"] == "normal"
    # 2 × the normal C hint 41 Ha (Ha -> Ry, QE.md D21) = 82 Ry, the F03 diamond PBE cutoff (PQ-H0)
    assert run["options"]["qe.ecutwfc"]["value"] == 82.0
    assert run["options"]["qe.pseudo_family"]["origin"] == "none"
    assert any("unpacked on first use" in n for n in run["qe"]["notes"])
    assert paths[2].read_text() == "%s  C_std.upf\n" % H0["C"][0]
    again = json.loads(_write("SP", cells.diamond_primitive(), {}, tmp_path / "w2")[1].read_text())["run"]
    assert not any("unpacked on first use" in n for n in again["qe"]["notes"])


def test_user_folder_write_is_byte_identical_to_the_golden(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from test_codes_qe_write import GOLDEN, use_user_folder, without_inputs, write_upfs
    use_user_folder(monkeypatch, tmp_path / "site.toml", write_upfs(tmp_path / "pseudo"))
    paths = _write("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0}, tmp_path / "w")
    for path in paths:
        assert (without_inputs(path, {"job.pwi": "main"}) if path.name.endswith(".mace.json") else path.read_bytes()) \
            == (GOLDEN / "diamond_sp" / path.name).read_bytes(), path.name    # run.inputs by rule (work order D6)


# --- (11) citation and notice, (12) the US/PAW dual -------------------------------------------------------------

def test_cite_and_notice(site):
    c = pseudo.cite()
    assert tuple(c["citation"]) == DOIS and c["license"] == "CC-BY-4.0"
    text = (DATA / "pseudo" / "NOTICE.txt").read_text(encoding="utf-8")
    assert c["notice"] == text and "https://creativecommons.org/licenses/by/4.0/legalcode" in text
    assert "PseudoDojo project (pseudo-dojo.org)" in text and "contents unchanged" in text
    assert all("doi:" + d in text for d in DOIS)
    assert tuple(pseudo.cite(PBE05)["citation"]) == DOIS


@pytest.mark.parametrize("pseudo_type,dual", [("US", 8.0), ("PAW", 8.0), ("NC", 4.0)])
def test_us_paw_dual(tmp_path, monkeypatch, pseudo_type, dual):
    """QE_PARITY E8-E9 (INPUT_PW ecutrho: default 4 × ecutwfc; NC "stick to the default"; US "8 to 12 times")."""
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from test_codes_qe_write import use_user_folder
    user = tmp_path / "pseudo"
    user.mkdir()
    (user / "C.upf").write_text(upf("C", 4, pseudo_type), encoding="utf-8")
    use_user_folder(monkeypatch, tmp_path / "site.toml", user)
    paths = _write("SP", cells.diamond_primitive(), {"qe.ecutwfc": 40.0}, tmp_path / "w")
    assert "  ecutrho = %g" % (dual * 40.0) in paths[0].read_text()
    run = json.loads(paths[1].read_text())["run"]
    has_note = pseudo.NOTE_DUAL_US_PAW in run["qe"]["notes"]
    assert has_note == (dual == 8.0)
    if dual == 8.0:
        # 8 × the user's 40 Ry ecutwfc = 320 Ry
        assert run["options"]["qe.ecutrho"] == {"value": 320.0, "origin": "policy", "note": pseudo.NOTE_DUAL_US_PAW}


# --- (13) no lzma, (14) import budget, (15) the root ------------------------------------------------------------

def _child(code, tmp_path, block_lzma=False):
    pre = "import sys\nsys.path.insert(0, %r)\n" % str(REPO)
    if block_lzma:
        pre += "sys.modules['lzma'] = None\n"
    env = {**os.environ, pseudo.ROOT_ENV: str(tmp_path / "child-root"), "MACE_SITE_CONFIG": "none"}
    return subprocess.run([sys.executable, "-I", "-c", pre + code], env=env, capture_output=True, text=True,
                          timeout=120)


def test_without_lzma_a_bundled_family_refuses(tmp_path):
    p = _child("from mace.codes.qe import pseudo\n"
               "files, refs, record, notes = pseudo.resolve(None, family=None, functional='PBE', elements=['C'])\n"
               "print(refs[0].reason)\n", tmp_path, block_lzma=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == pseudo.R_NO_LZMA
    assert not (tmp_path / "child-root").exists()


def test_import_budget(tmp_path):
    p = _child("import mace.codes.qe.backend\n"
               "print(sorted(m for m in ('mace.codes.qe.pseudo', 'lzma', 'tarfile') if m in sys.modules))\n",
               tmp_path)
    assert p.returncode == 0 and p.stdout.strip() == "[]", p.stderr
    # the presence check reads JSON only: no tarfile, and it works without lzma (Python's shutil, which the site
    # loader imports, loads lzma itself when it can, so lzma is blocked here rather than looked for)
    code = ("from mace import codes\nimport qe_cells as cells\n"
            "s = cells.from_fractions([6, 92], [(0, 0, 0), (0.5, 0.5, 0.5)], cells.cell_from_parameters(5, 5, 5))\n"
            "print([r.reason for r in codes.get('qe').model.refusals(s, None)])\n"
            "print('tarfile' in sys.modules)\n")
    p = _child("sys.path.insert(0, %r)\n" % str(REPO / "tests") + code, tmp_path, block_lzma=True)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines == [repr([pseudo_files.R11.format(label="PseudoDojo NC SR PBE v0.4.1", element="U")]), "False"]
    assert not (tmp_path / "child-root").exists()


def test_pseudo_root_precedence(site, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)      # the default without it (the next test: with it)
    monkeypatch.setenv(pseudo.ROOT_ENV, str(tmp_path / "env"))
    site(pseudo_root="~/site-root")
    assert pseudo.pseudo_root() == tmp_path / "env"
    monkeypatch.delenv(pseudo.ROOT_ENV)
    assert pseudo.pseudo_root() == tmp_path / "home" / "site-root"
    site()
    assert pseudo.pseudo_root() == tmp_path / "home" / ".local" / "share" / "mace" / "pseudo"


def test_pseudo_root_default_follows_xdg_data_home(site, tmp_path, monkeypatch):
    """F456-165: the default is $XDG_DATA_HOME/mace/pseudo when it is set (the XDG base directory rule MACE's other
    data folders follow: mace/builder/deps.py, mace/analysis/epinet.py), else ~/.local/share/mace/pseudo; a relative
    XDG_DATA_HOME is ignored, as that rule says; the variable and the site key still come first."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(pseudo.ROOT_ENV, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    site()
    assert pseudo.pseudo_root() == tmp_path / "xdg" / "mace" / "pseudo"
    from mace.codes.qe import runtime
    from mace.submission import site as site_mod
    assert runtime.site_values(site_mod.load())["pseudo_root"] == str(tmp_path / "xdg" / "mace" / "pseudo")
    monkeypatch.setenv("XDG_DATA_HOME", "relative/xdg")
    assert pseudo.pseudo_root() == tmp_path / "home" / ".local" / "share" / "mace" / "pseudo"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    site(pseudo_root="~/site-root")
    assert pseudo.pseudo_root() == tmp_path / "home" / "site-root"
    monkeypatch.setenv(pseudo.ROOT_ENV, str(tmp_path / "env"))
    assert pseudo.pseudo_root() == tmp_path / "env"


# --- (16) REV-W17: R10's two wrong cases, the threaded first use, an installed family's own license ------------

def test_user_family_without_pseudo_dir_says_so(site):
    """REV-W17 finding 5 (a): qe.pseudo_family = user (run or site) and no [qe] pseudo_dir is not a checksum
    failure of the bundled families."""
    files, refs, record, _ = pseudo.resolve(None, family="user", functional="PBE", elements=["C"])
    assert [r.reason for r in refs] == [pseudo.R_USER_NO_FOLDER] and files == {} and record == {}
    site(default_pseudo_family="user")
    structure = cells.from_fractions([6], [(0, 0, 0)], cells.cell_from_parameters(5.0, 5.0, 5.0))
    assert [r.reason for r in pseudo.Policy().refusals(structure, None)] == [pseudo.R_USER_NO_FOLDER]


def test_a_changed_or_missing_file_in_an_unpacked_folder_says_so(site, root):
    """REV-W17 finding 5 (b): ensure_unpacked returns an existing folder as it is, so a reinstall of MACE does not
    repair a changed or deleted file there; the refusal names the folder."""
    folder, _ = pseudo.ensure_unpacked(PBE)
    want = [pseudo.R_UNPACKED.format(label="PseudoDojo NC SR PBE v0.4.1", folder=folder)]
    os.chmod(folder, 0o755)
    os.chmod(folder / "C_std.upf", 0o644)
    (folder / "C_std.upf").write_text("changed", encoding="utf-8")
    files, refs, record, _ = pseudo.resolve(None, family=None, functional="PBE", elements=["C", "Si"])
    assert [r.reason for r in refs] == want and files == {} and record == {}
    (folder / "C_std.upf").unlink()
    (folder / "Si_std.upf").unlink()
    _, refs, _, _ = pseudo.resolve(None, family=None, functional="PBE", elements=["C", "Si", "U"])
    # one refusal for the folder (where the first R10 was: C), the missing element's R11 as it is
    assert [r.reason for r in refs] == want + [pseudo_files.R11.format(label="PseudoDojo NC SR PBE v0.4.1",
                                                                       element="U")]


def test_threaded_first_use(site, root):
    """REV-W17 finding 18: threads of one process (the GUI server) unpacking the same family on first use; each
    trial a fresh root. Every thread gets the folder, exactly one the notice, and no part folder is left."""
    for trial in range(4):
        base = root / ("t%d" % trial)
        results, errors = [], []
        start = threading.Barrier(3)

        def first_use():
            try:
                start.wait(timeout=60)
                results.append(pseudo.ensure_unpacked(PBE, root=base))
            except Exception as exc:          # recorded, asserted below
                errors.append(repr(exc))
        threads = [threading.Thread(target=first_use) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=300)
        folder = base / "pseudodojo-nc-sr-pbe" / "0.4.1"
        assert errors == [] and len(results) == 3, errors
        assert {f for f, _ in results} == {folder}
        assert [text for _, text in results if text is not None] == [pseudo.notice()]
        assert tree(base / "pseudodojo-nc-sr-pbe") == ["0.4.1"] + sorted("0.4.1/" + p.name for p in folder.iterdir())


def test_an_unwritable_root_is_a_refusal(site, tmp_path, monkeypatch):
    """REV-W17 finding 18: a root MACE cannot write gives a refusal naming it, not an OSError past resolve."""
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(locked, 0o555)
    monkeypatch.setenv(pseudo.ROOT_ENV, str(locked))
    try:
        if os.access(str(locked), os.W_OK):
            pytest.skip("this user can write a 0o555 folder (root)")
        files, refs, record, _ = pseudo.resolve(None, family=None, functional="PBE", elements=["C"])
    finally:
        os.chmod(locked, 0o755)
    assert len(refs) == 1 and files == {} and record == {}
    reason = refs[0].reason
    assert reason.startswith("MACE cannot write into the pseudopotential root %s (" % locked)
    assert pseudo.ROOT_ENV in reason and list(locked.iterdir()) == []


def test_an_installed_family_keeps_its_own_license(site, root, tmp_path):
    """REV-W17 finding 19: a family installed from a tarball records the license, statement and notice of its own
    manifest, never the bundled PseudoDojo notice; a manifest without a license is refused."""
    path = TARBALL / ("%s.tar.gz" % TEST_FAMILY)
    man = json.loads((TARBALL / ("%s.json" % TEST_FAMILY)).read_text())
    folder, text = pseudo.install_from_tarball(TEST_FAMILY, path)
    assert text == pseudo.family_notice(man) == (folder / "LICENSE.txt").read_text(encoding="utf-8")
    assert "PseudoDojo" not in text and text != pseudo.notice()
    # the manifest's label and license (tests/data/qe/pseudo_tarball/testdojo-nc-sr-pbe-9.9.json)
    statement = "synthetic test family v9.9 is licensed under CC-BY-4.0 (%s)" % pseudo.LICENSE_URL
    assert pseudo.family_statement(man) == statement and text.splitlines()[0] == statement
    ack = license_ack.read(TEST_FAMILY, directory=folder, filename="ACCEPTED.json")
    assert ack["license"] == "CC-BY-4.0" and ack["statement"] == statement and ack["how"] == "tarball"
    record = next(r for r in pseudo.Policy().licenses() if r.component == TEST_FAMILY)
    assert record.statement == statement and record.source == "upstream"
    assert pseudo.cite(TEST_FAMILY)["notice"] == text
    # a changed file in the installed folder names that folder and the tarball, not a MACE reinstall (finding 5)
    os.chmod(folder, 0o755)
    os.chmod(folder / "C_test.upf", 0o644)
    (folder / "C_test.upf").write_text("changed", encoding="utf-8")
    _, refs, _, _ = pseudo.resolve(None, family=TEST_FAMILY, functional="PBE", elements=["C"])
    assert [r.reason for r in refs] == [pseudo.R_INSTALLED_CHANGED.format(label=man["label"], folder=folder)]
    # a manifest of its own statement keeps it
    assert pseudo.family_statement(dict(man, statement="Own words")) == "Own words"
    # no license: refused, nothing installed
    work = tmp_path / "nolicense"
    work.mkdir()
    shutil.copy(path, work / path.name)
    bare = {k: v for k, v in man.items() if k != "license"}
    bare["family"] = bare["family"].replace("9.9", "9.8")
    bare["version"] = "9.8"
    (work / ("%s.json" % bare["family"])).write_text(json.dumps(bare), encoding="utf-8")
    with pytest.raises(RefusedError) as exc:
        pseudo.install_from_tarball(bare["family"], work / path.name)
    assert [r.reason for r in exc.value.refusals] == [pseudo.R_INSTALL_LICENSE.format(family=bare["family"])]
    assert not (root / "testdojo-nc-sr-pbe" / "9.8").exists()
