"""The molecule sketcher (BUILDER §15.2, PB-S2): ``molecule.sketch`` (``mace.builder.ketcher.from_sketch``) and
``mace build setup ketcher`` (``mace.builder.ketcher.setup``, BK25), with the kind's declaration (BK11, K1b-C6).

Sources of the expected values (VERIFY_RULES V2):
- the pin: Ketcher's GitHub release v3.18.0 asset ``ketcher-standalone-3.18.0.zip`` of 35,057,618 bytes, the
  size the release lists and one download measured (2026-11-16); the license, Apache-2.0 with Indigo inside,
  from the same release (Ketcher's LICENSE and its third-party notes);
- formulas and atom counts: counted in the test with RDKit (``AddHs`` and ``CalcMolFormula``) from the molfile
  the test wrote, never through ``mace.builder.ketcher``;
- the attachment-point labels: ``molecule.from_smiles`` on the equivalent SMILES (a differential test);
- refusal texts: read from the modules (``molecule.R_MOL_1``, ``ketcher.R_SKETCH_EMPTY``) and from the run
  route's own answer; R-1 with ``mace.codes.base.lint_reason``;
- the setup's hashes: ``hashlib.sha256`` of the files the test wrote; EMBED_TOL is a design constant (round 17),
  read from the kinds module.
The RDKit cases skip without RDKit; the setup and declaration cases need neither RDKit nor ASE.
"""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError

from helpers import MACE_CLI, REPO_ROOT, mace_env

BENZENE = """
  test          2D

  6  6  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
M  END
"""
# phenyl with one R-group atom (R#) numbered by M  RGP: R1 on atom 7
PHENYL_R = """
  test          2D

  7  7  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    2.8000    0.0000 R#  0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
  1  7  1  0
M  RGP  1   7   {n}
M  END
"""
EMPTY = "\n  test\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"


def _rdkit():
    return pytest.importorskip("rdkit.Chem")


def _builder():
    from mace import builder
    return builder


def run(source=None, **values):
    b = _builder()
    return b.run(b.get("molecule.sketch"), source=source, values={k.replace("__", "."): v for k, v in values.items()})


def refusal(**values):
    with pytest.raises(RefusedError) as exc:
        run(**values)
    return exc.value.refusals[0]


def expected(text):
    """(formula, atoms with explicit hydrogens) of a molfile, counted with RDKit alone."""
    Chem = _rdkit()
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.AddHs(Chem.MolFromMolBlock(text))
    return rdMolDescriptors.CalcMolFormula(mol), mol.GetNumAtoms()


def aspirin_molfile():
    """Aspirin as a flat molfile, as a sketcher writes one (2D coordinates, explicit bond orders)."""
    Chem = _rdkit()
    from rdkit.Chem import rdDepictor
    mol = Chem.MolFromSmiles(ASPIRIN_SMILES)
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToMolBlock(mol, kekulize=True)


# --- (1) building ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["benzene", "aspirin"])
def test_a_flat_molfile_builds_a_0d_molecule_in_3d(which):
    _rdkit()
    text = BENZENE if which == "benzene" else aspirin_molfile()
    formula, n = expected(text)
    r = run(sketch__molfile=text, seed=3)
    s = r.structure
    assert s.lattice == (None, None, None) and not any(s.pbc), (s.lattice, s.pbc)
    assert s.n_sites == n
    assert r.summary.startswith(f"{formula}, {n} atoms; ETKDG v3 seed 3; MMFF94"), r.summary
    zs = [p[2] for p in s.positions]
    if which == "aspirin":
        assert max(zs) - min(zs) > 0.5                      # embedded in 3D, not the sketch's flat z = 0
    heavy = run(sketch__molfile=text, sketch__hydrogens=False, sketch__forcefield="uff", seed=3)
    assert heavy.structure.n_sites == n - formula_h(formula)
    assert "UFF" in heavy.summary


def formula_h(formula):
    import re
    m = re.search(r"H(\d*)", formula)
    return int(m.group(1) or 1) if m else 0


@pytest.mark.parametrize("ff,word", [("mmff", "MMFF94"), ("uff", "UFF"), ("none", "no force field")])
def test_the_force_field_choices(ff, word):
    _rdkit()
    assert word in run(sketch__molfile=BENZENE, sketch__forcefield=ff, seed=1).summary


def test_the_seed_reproduces_within_embed_tol():
    _rdkit()
    from mace.builder.kinds.sketch import EMBED_TOL
    a = run(sketch__molfile=aspirin_molfile(), seed=11).structure
    b = run(sketch__molfile=aspirin_molfile(), seed=11).structure
    worst = max(sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5 for p, q in zip(a.positions, b.positions))
    assert worst <= EMBED_TOL / 2, worst
    assert a.numbers == b.numbers


def test_one_line_is_read_as_smiles_like_molecule_from_smiles():
    _rdkit()
    b = _builder()
    sk = run(sketch__molfile=ASPIRIN_SMILES, seed=5)
    sm = b.run(b.get("molecule.from_smiles"), source=None, values={"smiles.text": ASPIRIN_SMILES, "seed": 5})
    assert sk.structure.numbers == sm.structure.numbers
    assert sk.summary == sm.summary


def test_run_records_the_seed_and_mace_clean():
    _rdkit()
    r = run(sketch__molfile=BENZENE, sketch__clean=True, seed=2)
    assert "MACE Clean" in r.summary


# --- (2) attachment points --------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2])
def test_an_r_group_atom_becomes_the_h_placeholder_from_smiles_makes(n):
    _rdkit()
    from mace.builder.molecule import placeholders_of
    b = _builder()
    sk = run(sketch__molfile=PHENYL_R.format(n=n), seed=4).structure
    sm = b.run(b.get("molecule.from_smiles"), source=None, values={"smiles.text": f"[*:{n}]c1ccccc1", "seed": 4}).structure
    assert sorted(placeholders_of(sk).values()) == sorted(placeholders_of(sm).values()) == [n]
    assert sorted(sk.labels) == sorted(sm.labels)
    assert f"*{n}" in sk.labels
    i = sk.labels.index(f"*{n}")
    assert sk.numbers[i] == 1


# --- (3) refusals -----------------------------------------------------------------------------------------------

def test_an_unreadable_molfile_is_r_mol_1_on_the_field():
    _rdkit()
    from mace.builder import molecule
    from mace.codes.base import lint_reason
    r = refusal(sketch__molfile="not\na\nmolfile\nat all\n")
    head = molecule.R_MOL_1.format(syntax="molfile", message="")
    assert r.reason.startswith(head), r.reason
    assert r.axis == "sketch.molfile"
    assert lint_reason(r.reason) == []


def test_an_empty_sketch_and_an_empty_text_are_refused():
    from mace.builder import ketcher
    from mace.codes.base import lint_reason
    assert lint_reason(ketcher.R_SKETCH_EMPTY) == []
    b = _builder()
    with pytest.raises(RefusedError) as exc:
        b.run(b.get("molecule.sketch"), source=None, values={})
    assert any(x.axis == "sketch.molfile" and x.category == "setting" for x in exc.value.refusals), exc.value.refusals
    _rdkit()
    for text in (EMPTY, "   \n  "):
        r = refusal(sketch__molfile=text)
        assert r.reason == ketcher.R_SKETCH_EMPTY and r.axis == "sketch.molfile", r


def test_a_text_over_max_length_is_refused_by_the_spec():
    from mace.builder.kinds.sketch import MAX_TEXT
    b = _builder()
    with pytest.raises(RefusedError) as exc:
        b.run(b.get("molecule.sketch"), source=None, values={"sketch.molfile": "C" * (MAX_TEXT + 1)})
    assert any(x.axis == "sketch.molfile" and str(MAX_TEXT) in x.reason for x in exc.value.refusals), exc.value.refusals


# --- (4) the setup ----------------------------------------------------------------------------------------------

def _zip(path, members, links=()):
    """A zip of {name: bytes}, plus symbolic-link members (name, target); a name may be anything (the setup's
    member checks are under test)."""
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        for name, target in links:
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o120777 << 16
            zf.writestr(info, target)
    return path


GOOD = {
    "asset-manifest.json": json.dumps({"entrypoints": ["static/css/main.1.css", "static/js/main.1.js"]}).encode(),
    "static/js/main.1.js": b"window.ketcher = null;\n",
    "static/css/main.1.css": b"body { margin: 0; }\n",
    "static/js/114.a.chunk.js": b"// a chunk\n",
    "index.html": b"<!doctype html><title>Ketcher</title>\n",
    "manifest.json": b'{"short_name": "Ketcher"}\n',               # the archive's web-app manifest: left out
    "popup.html": b"<!doctype html>\n",                            # another demo page: left out
    "static/js/popup.0a.js": b"// the popup demo\n",
}


@pytest.fixture
def seam(tmp_path, monkeypatch):
    """The setup against a local archive: XDG_DATA_HOME in tmp_path, the URL seam under the test hooks, and the
    pin's size and hash set to the archive's."""
    from mace.builder import deps, ketcher
    data = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    monkeypatch.setenv("MACE_BUILDER_TEST_HOOKS", "1")
    deps.reset()

    def use(members, links=()):
        z = _zip(tmp_path / "k.zip", members, links)
        blob = z.read_bytes()
        monkeypatch.setenv(ketcher.URL_ENV, z.as_uri())
        monkeypatch.setattr(ketcher, "BYTES", len(blob))
        monkeypatch.setattr(ketcher, "SHA256", hashlib.sha256(blob).hexdigest())
        return z
    yield {"data": data, "use": use, "dest": data / "mace-tool" / "builder" / "ketcher"}
    deps.reset()


def _setup(**kw):
    from mace.builder import ketcher
    lines = []
    rc = ketcher.setup(out=lines.append, **{"yes": True, **kw})
    return rc, "".join(lines)


def test_setup_installs_a_checked_bundle_with_its_host_files(seam):
    from mace.builder import deps, ketcher
    seam["use"](GOOD)
    assert deps.status("ketcher")[0] is False
    rc, out = _setup()
    assert rc == 0, out
    assert ketcher.LICENSE_LINE in out and "Apache License 2.0" in out and "Indigo" in out
    dest = seam["dest"]
    man = json.loads((dest / "manifest.json").read_text())
    from mace.gui.builder_routes import ASSET_SCHEMA
    assert man["schema"] == ASSET_SCHEMA and man["tool"] == "ketcher" and man["version"] == ketcher.VERSION
    kept = {"asset-manifest.json", "static/js/main.1.js", "static/css/main.1.css", "static/js/114.a.chunk.js",
            "index.html", ketcher.HOST_PAGE, ketcher.HOST_SCRIPT}
    assert set(man["files"]) == kept
    for rel, digest in man["files"].items():
        assert hashlib.sha256((dest / rel).read_bytes()).hexdigest() == digest, rel
    assert json.loads((dest / "manifest.json").read_text())["files"]           # MACE's, not the archive's
    page = (dest / ketcher.HOST_PAGE).read_text()
    assert page.index('src="mace_host.js"') < page.index('src="static/js/main.1.js"')
    assert '<link rel="stylesheet" href="static/css/main.1.css">' in page
    assert (dest / ketcher.HOST_SCRIPT).read_text() == ketcher.HOST_SCRIPT_TEXT
    deps.reset()
    assert deps.status("ketcher")[0] is True
    assert sorted(p.name for p in dest.parent.iterdir()) == ["ketcher"]        # no temporary sibling left


def test_a_second_setup_says_so_and_fetches_nothing(seam, monkeypatch):
    from mace.builder import ketcher
    seam["use"](GOOD)
    assert _setup()[0] == 0
    monkeypatch.setattr(ketcher, "_open", lambda *a, **k: pytest.fail("a request was made"))
    rc, out = _setup(yes=False)
    assert rc == 0 and f"Ketcher {ketcher.VERSION} is already set up in {seam['dest']}" in out, out


def test_a_changed_file_is_set_up_again(seam):
    from mace.builder import ketcher
    seam["use"](GOOD)
    assert _setup()[0] == 0
    with open(seam["dest"] / "static/js/main.1.js", "ab") as fh:
        fh.write(b"// changed\n")
    rc, out = _setup()
    assert rc == 0 and "does not match the bundle manifest (1 file): Ketcher is set up again" in out, out
    assert (seam["dest"] / "static/js/main.1.js").read_bytes() == GOOD["static/js/main.1.js"]
    assert ketcher._changed_files(seam["dest"]) == []


def test_a_wrong_hash_names_both_values_and_leaves_nothing(seam, monkeypatch):
    from mace.builder import ketcher
    z = seam["use"](GOOD)
    monkeypatch.setattr(ketcher, "SHA256", "0" * 64)
    rc, out = _setup()
    assert rc == 1, out
    assert "0" * 64 in out and hashlib.sha256(z.read_bytes()).hexdigest() in out
    assert not seam["dest"].exists()
    assert not any(seam["dest"].parent.iterdir())


@pytest.mark.parametrize("bad", ["../x.js", "/abs/x.js", "static\\x.js"])
def test_a_member_outside_the_folder_is_refused_before_anything_is_written(seam, bad):
    seam["use"]({**GOOD, bad: b"// outside\n"})
    rc, out = _setup()
    assert rc == 1 and "outside its folder" in out, out
    assert not seam["dest"].exists()
    assert not any(seam["dest"].parent.iterdir())
    assert not (seam["data"] / "mace-tool" / "x.js").exists() and not Path("/abs/x.js").exists()


def test_a_link_member_is_refused(seam):
    seam["use"](GOOD, links=[("static/js/link.js", "../../../../etc/passwd")])
    rc, out = _setup()
    assert rc == 1 and "a link" in out, out
    assert not seam["dest"].exists()
    assert not any(seam["dest"].parent.iterdir())


def test_without_a_terminal_and_without_yes_nothing_is_fetched(seam, monkeypatch):
    from mace.builder import ketcher
    seam["use"](GOOD)
    calls = []
    monkeypatch.setattr(ketcher, "_open", lambda *a, **k: calls.append(a) or pytest.fail("a request was made"))
    rc, out = _setup(yes=False, tty=False, ask=None)
    assert rc == 2 and "--yes" in out and calls == [], out
    rc, out = _setup(yes=False, tty=True, ask=lambda q: "n")
    assert rc == 2 and ketcher.SETUP_DECLINED in out and calls == []
    assert not seam["dest"].exists()


def test_yes_on_a_terminal_downloads(seam):
    from mace.builder import ketcher
    seam["use"](GOOD)
    asked = []
    rc, out = _setup(yes=False, tty=True, ask=lambda q: asked.append(q) or "y")
    assert rc == 0 and asked == [ketcher.SETUP_ASK], out


def test_an_interrupted_unpack_leaves_no_manifest(seam, monkeypatch):
    from mace.builder import deps, ketcher
    seam["use"](GOOD)

    def broken(where, version=ketcher.VERSION):
        raise OSError("the disk is full")
    monkeypatch.setattr(ketcher, "finish_bundle", broken)
    rc, out = _setup()
    assert rc == 1 and "the disk is full" in out and "Nothing was installed" in out, out
    assert not seam["dest"].exists()
    assert not any(seam["dest"].parent.iterdir())
    deps.reset()
    assert deps.status("ketcher")[0] is False


def test_a_download_larger_than_the_pin_is_cut(seam, monkeypatch):
    from mace.builder import ketcher
    z = seam["use"](GOOD)
    monkeypatch.setattr(ketcher, "BYTES", z.stat().st_size // 2)
    rc, out = _setup()
    assert rc == 1 and "more than Ketcher" in out, out
    assert not seam["dest"].exists()


def test_the_request_carries_only_a_generic_user_agent(monkeypatch):
    from mace.builder import ketcher
    seen = []

    def fake(req, timeout):
        seen.append((req.full_url, sorted(req.header_items()), timeout))
        raise OSError("offline")
    monkeypatch.setattr(ketcher.urllib.request, "urlopen", fake)
    with pytest.raises(OSError):
        ketcher._open(ketcher.URL, 5.0)
    assert seen == [(ketcher.URL, [("User-agent", "mace-tool-builder-setup")], 5.0)]


def test_the_url_seam_needs_the_test_hooks(monkeypatch):
    from mace.builder import ketcher
    monkeypatch.setenv(ketcher.URL_ENV, "file:///nowhere.zip")
    monkeypatch.delenv("MACE_BUILDER_TEST_HOOKS", raising=False)
    assert ketcher._url() == ketcher.URL
    monkeypatch.setenv("MACE_BUILDER_TEST_HOOKS", "1")
    assert ketcher._url() == "file:///nowhere.zip"


def test_the_pin():
    from mace.builder import ketcher
    assert (ketcher.VERSION, ketcher.ARCHIVE, ketcher.BYTES) == ("3.18.0", "ketcher-standalone-3.18.0.zip", 35_057_618)
    assert ketcher.URL == "https://github.com/epam/ketcher/releases/download/v3.18.0/ketcher-standalone-3.18.0.zip"
    assert len(ketcher.SHA256) == 64 and int(ketcher.SHA256, 16) >= 0
    assert ketcher.LICENSE_LINE == ("Ketcher 3.18.0, Apache License 2.0 (github.com/epam/ketcher); it contains Indigo "
                                    "(Apache License 2.0), compiled to WebAssembly")


# --- (5) the real invocation path ----------------------------------------------------------------------------------

def _env(tmp_path, **extra):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"), **extra)


def mace(tmp_path, *args, env=None):
    cmd = [sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]]
    return subprocess.run(cmd, cwd=str(tmp_path), env=env or _env(tmp_path), text=True, capture_output=True,
                          timeout=600, stdin=subprocess.DEVNULL)


def test_cli_setup_without_yes_and_without_a_terminal_fetches_nothing(tmp_path):
    r = mace(tmp_path, "build", "setup", "ketcher")
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert "Apache License 2.0" in r.stdout and "--yes" in r.stdout, r.stdout
    assert not (tmp_path / "xdgd" / "mace-tool" / "builder" / "ketcher").exists()


def test_cli_setup_refuses_an_archive_that_is_not_the_pinned_one(tmp_path):
    z = _zip(tmp_path / "other.zip", GOOD)
    r = mace(tmp_path, "build", "setup", "ketcher", "--yes",
             env=_env(tmp_path, MACE_BUILDER_TEST_HOOKS="1", MACE_KETCHER_URL=z.as_uri()))
    assert r.returncode == 1, (r.stdout, r.stderr)
    assert hashlib.sha256(z.read_bytes()).hexdigest() in r.stdout and "35,057,618 bytes" in r.stdout, r.stdout
    assert not (tmp_path / "xdgd" / "mace-tool" / "builder" / "ketcher").exists()


def test_cli_setup_of_a_set_up_bundle_says_so(tmp_path):
    from mace.builder import ketcher
    d = tmp_path / "xdgd" / "mace-tool" / "builder" / "ketcher"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"schema": ketcher.ASSET_SCHEMA, "tool": "ketcher",
                                                 "version": ketcher.VERSION, "files": {}}))
    r = mace(tmp_path, "build", "setup", "ketcher")
    assert r.returncode == 0 and "is already set up" in r.stdout, (r.stdout, r.stderr)


def test_cli_run_writes_a_readable_0d_file(tmp_path):
    _rdkit()
    ase_io = pytest.importorskip("ase.io")
    formula, n = expected(BENZENE)
    r = mace(tmp_path, "build", "run", "molecule.sketch", "--sketch-molfile", BENZENE, "--seed", "1",
             "--out", "benzene.extxyz", "--no-input")
    assert r.returncode == 0, (r.stdout, r.stderr)
    atoms = ase_io.read(tmp_path / "benzene.extxyz")
    assert len(atoms) == n and not any(atoms.pbc)
    assert atoms.get_chemical_formula(mode="hill") == formula
    from mace.builder import record
    recipe = json.loads(record.read_sidecar(tmp_path / "benzene.extxyz").recipe)
    assert recipe["kind"] == "molecule.sketch" and recipe["params"]["sketch.molfile"] == BENZENE and recipe["seed"] == 1


# --- (6) the declaration -------------------------------------------------------------------------------------------

def test_the_kind_is_declared_as_the_contract_says():
    b = _builder()
    from mace.builder import licenses
    from mace.builder.kinds import sketch
    k = b.get("molecule.sketch")
    assert k.title == "Sketch a molecule" and k.fn == "mace.builder.ketcher:from_sketch" and k.group == "molecule"
    assert k.accepts == () and k.produces == (0,) and k.pool and k.seeded
    assert k.replay == "tolerance" and k.replay_tol == sketch.EMBED_TOL == 0.1
    assert k.components == ("rdkit", "ase") and "ketcher" not in k.components            # K1b-C6
    assert k.panel == "builder_sketch"
    assert (REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" / "builder_sketch.js").is_file()      # BK11
    p = k.placement
    assert (p.category, p.order, p.when, p.menu_title) == ("Build: Molecule", 60, "always", "Sketch Molecule…")
    keys = [s.key for s in k.params]
    assert keys == ["sketch.molfile", "sketch.hydrogens", "sketch.forcefield", "sketch.clean"]
    spec = k.params[0]
    assert spec.type == "text" and spec.required and spec.constraints.syntax == "molfile"
    assert spec.constraints.max_length == sketch.MAX_TEXT
    from mace.builder import ketcher
    assert sketch.MAX_TEXT == ketcher.MAX_TEXT
    assert b.setup_hooks()["ketcher"] == "mace.builder.ketcher:setup" == sketch.SETUP["ketcher"]
    assert licenses.COMPONENTS["ketcher"].license == "Apache-2.0" and licenses.COMPONENTS["ketcher"].verdict == "default"


def test_the_kind_is_listed_without_the_bundle(tmp_path, monkeypatch):
    import importlib.util
    from mace.builder import deps
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    deps.reset()
    b = _builder()
    m = b.default_registry().manifest(include_hidden=False, ctx=None)
    e = next(x for x in m["kinds"] if x["id"] == "molecule.sketch")
    assert e["panel"] == "builder_sketch"
    has = importlib.util.find_spec("rdkit") is not None
    assert e["available"] is has, e.get("refusals")
    assert all(r.get("value") != "ketcher" for r in e.get("refusals") or [])
    deps.reset()


def test_the_bundle_schema_is_the_asset_routes():
    from mace.builder import ketcher
    from mace.gui import builder_routes
    assert ketcher.ASSET_SCHEMA == builder_routes.ASSET_SCHEMA


# --- (7) BK75 ------------------------------------------------------------------------------------------------------

def test_bk75_the_sketcher_names_no_excluded_component():
    import importlib.util as iu
    spec = iu.spec_from_file_location("_bk75", REPO_ROOT / "tests" / "test_bld_licenses.py")
    mod = iu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "mace/builder/ketcher.py" in mod.ALLOW_FILES
    for rel in ("mace/builder/kinds/sketch.py", "tests/gui/data/ketcher_stub/ketcher_stub_kinds.py"):
        assert mod.scan_python((REPO_ROOT / rel).read_text(encoding="utf-8"), rel) == [], rel
    from mace.builder import ketcher
    assert "github.com/epam/indigo" not in ketcher.URL.lower()
    texts = [(REPO_ROOT / "mace/gui/static/js/lazy/builder_sketch.js").read_text()]
    texts += [p.read_text() for p in (REPO_ROOT / "tests/gui/data/ketcher_stub").rglob("*") if p.is_file()
              and p.suffix in (".js", ".json", ".css", "")]
    for t in texts:
        assert not any(frag.lower() in t.lower() for frag in mod.EXCLUDED_URLS), t[:200]
