"""CRY-SET1b: CRYSTAL's Calculation Setup pane, in process (mace/gui/setup.py run_setup, as POST /api/setup/run asks
it for the pane: host "setup"), and the follow-up route of direct SCF off (NODIRECT).

Display only, so the decks stay byte for byte the decks GUI Setup wrote at 50ac057f4 (Enter-through on diamond, hBN,
polyacetylene and EC, a new deck and a follow-up; tests/data/cry_set1/base/ and tests/data/cry_set1b/base/, recorded
with these walks at 50ac057f4; round 69: "default behavior in crystal23 should be identifical to their current
behavior"). The pane's controls: your own basis folder (Q5 (a), "5a"), the k-point mesh as a numbered list, Target
pressure grayed outside 3D, an empty Fixed atoms row, each default line's real source.
"""
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

MACE_CLI = REPO_ROOT / "mace_cli"
DRIVER = REPO_ROOT / "mace" / "gui" / "answer_driver.py"
TESTS = Path(__file__).parent
BASE_A = TESTS / "data" / "cry_set1" / "base"
BASE_B = TESTS / "data" / "cry_set1b" / "base"
PARENT = TESTS / "data" / "existing_calcs"
SUITE = REPO_ROOT / "examples" / "suite"
CIFS = {"hBN": "3-slab-2d/hBN/structure/hBN.cif", "polyacetylene": "4-polymer-1d/polyacetylene/structure/polyacetylene.cif",
        "EC": "5-molecule-0d/EC/OPT/EC_opt.cif"}
OPTS = {"hBN": "3-slab-2d/hBN/OPT/hBN_opt", "polyacetylene": "4-polymer-1d/polyacetylene/OPT/polyacetylene_opt",
        "EC": "5-molecule-0d/EC/OPT/EC_opt"}


def stage(d):
    """The served folder: the demo set (examples/gui), the committed diamond OPT, the suite's hBN, polyacetylene and EC
    CIFs and their OPT runs (each .out beside its .d12)."""
    for sub in ("structures", "outputs"):
        shutil.copytree(REPO_ROOT / "examples" / "gui" / sub, d / sub)
    for f in ("dia_opt.out", "dia_opt.d12"):
        shutil.copy(PARENT / f, d / "outputs")
    (d / "suite").mkdir()
    for rel in CIFS.values():
        shutil.copy(SUITE / rel, d / "suite")
    (d / "runs").mkdir()
    for rel in OPTS.values():
        stem = Path(rel).name
        shutil.copy(SUITE / f"{rel}.d12", d / "runs" / f"{stem}.d12")
        (d / "runs" / f"{stem}.out").write_bytes(lzma.decompress((SUITE / f"{rel}.out.xz").read_bytes()))


def setup_run(tmp_path, mode, calc, src, answers=None, host="setup"):
    """One Setup run (the preview's deck), the form by row id."""
    from mace.gui import setup as S
    d = tmp_path / "src"
    if not d.exists():
        stage(d)
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    body = {"answers": answers or {}, "patches": {}, "preview": True, "json_text": None}
    if host:
        body["host"] = host
    work = tmp_path / f"w-{mode}-{calc}-{len(list(tmp_path.iterdir()))}"
    r = S.run_setup(S.Request(body), mode, calc, work, d / src, src, S.source_key(mode, d / src), get, put, None,
                    schema_info=S.schema())
    return r, {f["id"]: f for f in r["form"]}


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM")}
    env.update(MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_FOLDER_SETTINGS="none", NO_COLOR="1", MPLBACKEND="Agg")
    return env


def _drive(cwd, tmp_path, args, rules):
    """mace_cli ARGS in CWD answered by RULES (the first match wins), Enter for any other question."""
    spec, transcript = tmp_path / "rules.json", tmp_path / "transcript.json"
    spec.write_text(json.dumps({"rules": rules, "known": [r"[\s\S]"]}))
    run = subprocess.run([sys.executable, str(DRIVER), str(spec), str(transcript), str(MACE_CLI), *args], cwd=cwd,
                         env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    record = json.loads(transcript.read_text()) if transcript.exists() else {}
    assert run.returncode == 0 and not record.get("error"), (record.get("error"), (run.stdout + run.stderr)[-3000:])
    return record.get("questions") or [], run.stdout + run.stderr


def _shrink(deck):
    """The deck's mesh: SHRINK's IS ISP line, or with IS 0 the per-axis line after it (manual p. 124)."""
    lines = deck.splitlines()
    i = lines.index("SHRINK")
    first = lines[i + 1].split()
    return lines[i + 2].strip() if first[0] == "0" else " ".join(first)


# ---------------------------------------------------------------- 1: Enter-through decks (green before and after)
ENTER = {
    "cif2d12-diamond": ("cif2d12", "OPT", "structures/diamond.cif", {}, BASE_A / "gui_cif2d12_dia_opt.txt"),
    "cif2d12-hBN": ("cif2d12", "OPT", "suite/hBN.cif", {"dimensionality": "SLAB", "symmetry": "P1"},
                    BASE_A / "gui_cif2d12_hbn_opt.txt"),
    "cif2d12-polyacetylene": ("cif2d12", "OPT", "suite/polyacetylene.cif", {"dimensionality": "POLYMER"},
                              BASE_A / "gui_cif2d12_pa_opt.txt"),
    "cif2d12-EC": ("cif2d12", "OPT", "suite/EC_opt.cif", {"dimensionality": "MOLECULE"}, BASE_A / "gui_cif2d12_ec_opt.txt"),
    "opt2d12-diamond": ("opt2d12", "SP", "outputs/dia_opt.out", {}, BASE_A / "gui_opt2d12_dia_sp.txt"),
    "opt2d12-hBN": ("opt2d12", "SP", "runs/hBN_opt.out", {}, BASE_B / "gui_opt2d12_hbn_sp.txt"),
    "opt2d12-polyacetylene": ("opt2d12", "SP", "runs/polyacetylene_opt.out", {}, BASE_B / "gui_opt2d12_pa_sp.txt"),
    "opt2d12-EC": ("opt2d12", "SP", "runs/EC_opt.out", {}, BASE_B / "gui_opt2d12_ec_sp.txt"),
}


@pytest.mark.parametrize("name", sorted(ENTER))
def test_enter_through_decks_are_the_same(tmp_path, name):
    mode, calc, src, answers, want = ENTER[name]
    if mode == "cif2d12":
        pytest.importorskip("ase")
    r, _ = setup_run(tmp_path, mode, calc, src, answers)
    assert r["deck"] == want.read_text()


# ---------------------------------------------------------------- 2: your own basis folder (Q5 (a))
def _basis_folder(tmp_path):
    """A basis folder of the served folder: carbon's record of the bundled TZVP-REV2 library as the numbered file the
    CLI reads ("6"), the form a folder of your own has (d12_constants.read_basis_file)."""
    from mace.codes.crystal.d12 import basis_library as BL
    lib = tmp_path / "src" / "mybasis"
    lib.mkdir(parents=True)
    (lib / "6").write_text(BL.read_record("full.basis.triplezeta", 6))
    return lib


def test_custom_basis_folder_from_the_gui(tmp_path):
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    stage(tmp_path / "src")
    lib = _basis_folder(tmp_path)
    r0, f0 = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif")
    # option 3 of the CLI's external menu ("3: Custom path - Specify your own basis set directory"), in its place
    ext = [(o["num"], o["head"]) for o in f0["basis_set"]["options"] if o.get("group", "").startswith("External")]
    assert ext == [("1", "DZVP-REV2"), ("2", "TZVP-REV2"), ("3", "Your own basis folder…"), ("4", "TZVP-REV2 (2022 update)")]
    assert "asked in the CLI only" not in f0["basis_set"]["hint"]
    # the picker's folders: the served folder's folders with a numbered file, nothing outside it
    assert r0["basis_folders"] == ["mybasis/"]
    r, f = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", {"basis_set": "mybasis/"})
    row = f["basis_set"]
    assert row["value"] == "mybasis/" and row["changed"] and row["hint"].startswith("a folder inside the served folder")
    assert [o["head"] for o in row["options"] if o.get("custom")] == ["mybasis/"]
    assert json.loads(r["json_text"])["basis_set"] == lib.resolve().as_posix() + "/"
    # the deck mace convert writes with the same folder typed at its custom-path question
    cli = tmp_path / "cli"
    (cli / "cif").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif", cli / "cif")
    _drive(cli, tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
           [{"match": r"Select basis set type", "choose": "EXTERNAL"},
            {"match": r"Select external basis set", "choose": "Custom path"},
            {"match": r"Basis set directory path", "answer": str(lib.resolve()) + "/"}])
    decks = sorted((cli / "out").glob("*.d12"))
    assert len(decks) == 1 and r["deck"] == decks[0].read_text()


def test_a_folder_outside_the_served_folder_is_refused(tmp_path):
    pytest.importorskip("ase")
    from mace.gui import setup as S
    stage(tmp_path / "src")
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "6").write_text("6 1\n")
    for bad in ("../outside/", "nofolder/", str(tmp_path / "outside") + "/"):
        with pytest.raises(S.SetupError, match="a folder inside the served folder; elsewhere: copy it here or use mace convert"):
            setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", {"basis_set": bad})


def test_other_hosts_have_no_folder_picker(tmp_path):
    """Batch Setup and the workflow builder ask without host "setup": no option 3 to pick and no folder list."""
    pytest.importorskip("ase")
    r, f = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", host=None)
    assert "basis_folders" not in r and not [o for o in f["basis_set"]["options"] if o.get("custom")]
    assert [x["id"] for x in r["form"] if x["section"] == "k-points and SCF"][0] != "k_mesh"     # the CLI's order


# ---------------------------------------------------------------- 3: the k-point mesh as a numbered list
@pytest.mark.parametrize("name, src, answers", [("diamond", "structures/diamond.cif", {}),
                                                ("hBN", "suite/hBN.cif", {"dimensionality": "SLAB", "symmetry": "P1"})])
def test_k_mesh_list(tmp_path, name, src, answers):
    pytest.importorskip("ase")
    r, f = setup_run(tmp_path, "cif2d12", "OPT", src, answers)
    row = f["k_mesh"]
    # the mesh the CLI computes for auto: the SHRINK line of the deck mace convert writes with these answers (the
    # base decks above, recorded at 50ac057f4: diamond "SHRINK" then "12 24", hBN's)
    want = _shrink(ENTER[f"cif2d12-{name}"][4].read_text())
    assert [(c["num"], c["label"]) for c in row["choices"]] == [("1", f"From the structure ({want})"), ("2", "Custom…")]
    assert row["value"] == "auto" and row["shown"] == "1 - From the structure" and row["source"] == "MACE"
    # first in its section (round 49, as QE's pane)
    assert [x["id"] for x in r["form"] if x["section"] == "k-points and SCF"][0] == "k_mesh"
    # a typed mesh: the posted value is the field's, the deck's SHRINK the CLI's for it; the list still names the
    # mesh from the structure
    r2, f2 = setup_run(tmp_path, "cif2d12", "OPT", src, {**answers, "k_mesh": "6 6 6"})
    assert f2["k_mesh"]["value"] == "6 6 6" and f2["k_mesh"]["changed"] and f2["k_mesh"]["auto_mesh"] == want
    assert json.loads(r2["json_text"])["k_points_for_all_files"] == "6 6 6"


# ---------------------------------------------------------------- 4: Target pressure outside 3D, Fixed atoms
# CRYSTAL23 refuses EXTPRESS on a slab: "ERROR **** EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS"
# (tests/data/cry_kw1/crystal23/hbn_opt_extpress.excerpt.txt, line 1)
@pytest.mark.parametrize("name, dim", [("hBN", "SLAB"), ("polyacetylene", "POLYMER"), ("EC", "MOLECULE")])
def test_target_pressure_grayed_outside_3d(tmp_path, name, dim):
    pytest.importorskip("ase")
    excerpt = (TESTS / "data" / "cry_kw1" / "crystal23" / "hbn_opt_extpress.excerpt.txt").read_text()
    assert "EXTPRESS **** ONLY POSSIBLE IN 3 DIMENSIONS" in excerpt
    src = {"hBN": "suite/hBN.cif", "polyacetylene": "suite/polyacetylene.cif", "EC": "suite/EC_opt.cif"}[name]
    answers = {"dimensionality": dim, **({"symmetry": "P1"} if name == "hBN" else {})}
    r, f = setup_run(tmp_path, "cif2d12", "OPT", src, answers)
    # the file starts at its detected kind, so the 3D-only question is never asked: no row
    assert "target_pressure" not in f
    assert "EXTPRESS" not in r["deck"].splitlines()
    # 3D: the row as before, the unit after the field (Q-U2's CRYSTAL half: GPa, the label without it)
    _, f3 = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif")
    assert not f3["target_pressure"].get("disabled") and f3["target_pressure"]["unit"] == "GPa"
    assert f3["target_pressure"]["label"] == "Target pressure"


def test_fixed_atoms_not_set_line(tmp_path):
    pytest.importorskip("ase")
    _, f = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif")
    row = f["fixed_atoms"]
    # QE's text for its unset Fixed atoms (qe/defaults.py: "every atom moves")
    assert (row["value"], row["default"], row["unset"]) == (None, "", "every atom moves")
    _, f2 = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", {"fixed_atoms": "1"})
    assert f2["fixed_atoms"]["value"] == "1" and f2["fixed_atoms"]["changed"]


# ---------------------------------------------------------------- 5: each default line names its real source
def test_default_sources_name_their_source(tmp_path):
    pytest.importorskip("ase")
    stage(tmp_path / "src")
    # a follow-up of the diamond OPT (its .d12 beside it): its settings rows are the parent deck's; GUESSP (the
    # parent's .f9 is there) is CRYSTAL's own start from the atoms, No (d12_interactive: "Restart from parent
    # density (GUESSP)?", default "no")
    (tmp_path / "src" / "outputs" / "dia_opt.f9").write_bytes(b"\0" * 64)
    r, f = setup_run(tmp_path, "opt2d12", "SP", "outputs/dia_opt.out")
    assert r["parent_source"] == "parent deck"
    for rid in ("method", "functional", "basis_set", "spin", "dft_grid", "tolerance", "maxcycle", "fmixing", "scf_direct"):
        assert f[rid]["source"] == "parent deck", rid
    assert (f["guessp_restart"]["default"], f["guessp_restart"]["source"]) == ("No", "CRYSTAL default")
    assert f["k_points_for_all_files"]["unset"] == "the parent's mesh"
    # the .out alone (no .d12 beside it): the parent output
    (tmp_path / "src" / "lone").mkdir()
    shutil.copy(tmp_path / "src" / "outputs" / "dia_opt.out", tmp_path / "src" / "lone")
    r2, f2 = setup_run(tmp_path, "opt2d12", "SP", "lone/dia_opt.out")
    assert r2["parent_source"] == "parent output" and f2["functional"]["source"] == "parent output"
    # Hartree-Fock: the Functional row's default is the Hartree-Fock method the CLI takes (UHF with spin on, RHF with
    # it off; d12_interactive's rule), never the DFT default HSE06
    _, h = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", {"method": "Hartree-Fock (HF)"})
    assert (h["functional"]["default"], h["functional"]["value"]) == ("UHF", "UHF")
    _, h2 = setup_run(tmp_path, "cif2d12", "OPT", "structures/diamond.cif", {"method": "Hartree-Fock (HF)", "spin": False})
    assert (h2["functional"]["default"], h2["functional"]["value"]) == ("RHF", "RHF")
    # a new deck's Direct SCF: CRYSTAL's own default (SCFDIR "is activated by default from Crystal14", CRYSTAL23 manual
    # p. 123), as the DFT grid's and gCP's lines name theirs
    _, n = setup_run(tmp_path, "cif2d12", "SP", "structures/diamond.cif")
    assert (n["scf_direct"]["default"], n["scf_direct"]["source"]) == ("Yes", "CRYSTAL default")
    # the Method type's default line names the type by its short name (one line)
    assert {o["head"]: o.get("short") for o in h["method"]["options"]} == {
        "Hartree-Fock (HF)": "HF", "Density Functional Theory (DFT)": "DFT", "Post-HF": "Post-HF"}
    # hBN as a slab: no "Other questions" row (the CLI no longer asks about the reduced structure, U-339)
    _, b = setup_run(tmp_path, "cif2d12", "OPT", "suite/hBN.cif", {"dimensionality": "SLAB"})
    other = [x for x in b.values() if x["section"] == "Other questions"]
    assert other == []


def test_the_pane_reads_the_sources():
    """model.js badge: a follow-up row's default line is "Default <value> · <its source>" (no "from parent .out")."""
    js = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "setup" / "model.js").read_text()
    body = js[js.index("export function badge"):js.index("export function parentKind")]
    assert "Not set: ${field.unset}" in body and "Default ${v}" in body


# ---------------------------------------------------------------- the follow-up route of direct SCF off (NODIRECT)
def _nodirect(text):
    """A deck with direct SCF off: SCFDIR as NODIRECT (CRYSTAL23 manual p. 123: "It can be deactivated by inserting
    the NODIRECT keyword")."""
    return "\n".join("NODIRECT" if ln.strip() == "SCFDIR" else ln for ln in text.splitlines()) + "\n"


def test_the_parser_reads_nodirect(tmp_path):
    from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
    f = tmp_path / "dia_nd.d12"
    f.write_text(_nodirect((PARENT / "dia_opt.d12").read_text()))
    data = CrystalInputParser(str(f)).parse()
    assert data["scf_settings"]["scf_direct"] is False and data["scf_direct"] is False
    # SCFDIR (CRYSTAL23's default) stays unread in the SCF block: the writer's default
    g = tmp_path / "dia.d12"
    shutil.copy(PARENT / "dia_opt.d12", g)
    assert "scf_direct" not in CrystalInputParser(str(g)).parse()["scf_settings"]


def test_a_follow_up_keeps_the_parents_nodirect(tmp_path):
    """mace opt2d12 --d12-file on a NODIRECT deck with its exact settings: the child deck has NODIRECT (follow-ups
    preserve the parent)."""
    (tmp_path / "dia_nd.d12").write_text(_nodirect((PARENT / "dia_opt.d12").read_text()))
    _drive(tmp_path, tmp_path, ["opt2d12", "--d12-file", "dia_nd.d12", "--calc-type", "SP"],
           [{"match": r"use these exact settings for the new calculation", "answer": "y"}])
    new = [p for p in tmp_path.rglob("*.d12") if p.name != "dia_nd.d12"]
    assert len(new) == 1
    lines = new[0].read_text().splitlines()
    assert "NODIRECT" in lines and "SCFDIR" not in lines


def test_the_guessp_chain_takes_a_nodirect_deck():
    from mace.workflow import guessp_chain as G
    deck = (PARENT / "dia_opt.d12").read_text()
    nd = _nodirect(deck)
    assert G.refusal(deck, nd) is None and G.refusal(nd, nd) is None
    lines = G.add_guessp(nd).splitlines()
    assert lines[lines.index("NODIRECT") - 1] == "GUESSP"
    # a deck with neither record still has nowhere to put GUESSP
    bare = "\n".join(ln for ln in deck.splitlines() if ln.strip() != "SCFDIR") + "\n"
    assert G.refusal(deck, bare) == "no SCFDIR or NODIRECT record to place GUESSP before"


# ---------------------------------------------------------------- the Calculation Setup source checks
D12_FOLDER = "mace/codes/crystal/d12/"
D12_BLOBS = TESTS / "gui" / "frozen" / "cry_set1b_d12_blobs.json"


def _ls_tree(commit):
    """{path: blob id} of every file under D12_FOLDER at commit, from `git ls-tree -r`."""
    out = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-tree", "-r", commit, "--", D12_FOLDER],
                         capture_output=True, text=True, check=True)
    return {path: meta.split()[2] for meta, path in (ln.split("\t", 1) for ln in out.stdout.splitlines())}


def _has_commit(commit):
    return shutil.which("git") is not None and subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", commit + "^{commit}"], capture_output=True).returncode == 0


def test_no_d12_writer_line_changed():
    """Display only: the decks' writers are not in this change (the decks above stay the same). The change is the
    range from its first to its last commit (the two commits of tests/gui/frozen/cry_set1b_d12_blobs.json); later
    merges (FIX-P1's accepted d12 lines among them) are not. With the history, the case checks the range against the
    repository; without it (CI's depth-1 clone), it checks the frozen record's own claim, which the history check
    keeps true."""
    record = json.loads(D12_BLOBS.read_text(encoding="utf-8"))
    assert record["folder"] == D12_FOLDER
    first, last = record["first"]["blobs"], record["last"]["blobs"]
    assert first and last and all(p.startswith(D12_FOLDER) for p in {*first, *last})
    changed = {p for p in {*first, *last} if first.get(p) != last.get(p)}
    assert changed <= {"mace/codes/crystal/d12/d12_input_parser.py"}
    if all(_has_commit(record[end]["commit"]) for end in ("first", "last")):
        for end in ("first", "last"):
            assert _ls_tree(record[end]["commit"]) == record[end]["blobs"], end
