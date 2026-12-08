"""The secondary structure of a protein (``bio.secondary``, mace.builder.bio_ss): helices and strands from the
backbone's hydrogen bonds, on the CLI, MCP and in process, and its bounds.

Sources of the expected values (VERIFY_RULES V2):
- the reference states are the fixtures' own records, read here with regular expressions, never MACE's readers:
  crambin, AlphaFold DB model AF-P01542-F1 v6 (tests/data/builder_fetch/afdb/, CC-BY-4.0), whose ``_struct_conf``
  rows were written by DSSP (``_struct_conf_type.criteria DSSP``): HELX_* -> helix, STRN -> strand, the rest (TURN,
  BEND) coil; PDB entry 1P9I (tests/data/builder_fetch/rcsb/1P9I.cif, wwPDB, CC0 1.0), one author helix HELX_P1 from
  GLN 3 to GLY 30 and no strand record;
- residue numbers and one-letter sequences from the same files' ``_atom_site`` and ``_entity_poly`` rows;
- the method's constants (q1 q2 f = -332 × 0.42 × 0.20 kcal/mol Å, the -0.5 kcal/mol bond threshold, the 9 Å Cα
  cut): Kabsch and Sander, Biopolymers 22, 2577 (1983), with mkdssp's values (github.com/PDB-REDO/dssp,
  libdssp/src/dssp.cpp, read 2026-11-16), typed here;
- the 85 % per-residue agreement is a stated design threshold (two programs differ by a residue or two at segment
  ends); the 200 MB and 120 s bounds at 20,000 residues are stated design bounds;
- R-bio-1: contracts/BUILDER.md §15.9, typed here.
"""
import json
import re
import shutil
import subprocess
import sys
import time
import tracemalloc

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

CRAMBIN = REPO_ROOT / "tests" / "data" / "builder_fetch" / "afdb" / "AF-P01542-F1-model_v6.cif"
CIF_1P9I = REPO_ROOT / "tests" / "data" / "builder_fetch" / "rcsb" / "1P9I.cif"
PDB_1P9I = REPO_ROOT / "tests" / "data" / "builder_bio" / "1P9I.pdb"
DNA = REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"
#: contracts/BUILDER.md §15.9, verbatim
R_BIO_1 = ("{kind} needs residue and atom names; fetch the structure from the PDB or AlphaFold DB, or give a "
           "PDB/mmCIF file as the input")
TITLE = "Secondary structure"


# --- the references, read with this file's own expressions ------------------------------------------------------

def atom_rows(path):
    text = path.read_text()
    m = re.search(r"loop_\s*\n((?:_atom_site\.\S+\s*\n)+)((?:(?:ATOM|HETATM)[^\n]*\n)+)", text)
    tags = [t.split(".", 1)[1] for t in m.group(1).split()]
    return [dict(zip(tags, line.split())) for line in m.group(2).splitlines()]


def residue_numbers(path):
    """The polymer residues' author numbers in file order (model 1)."""
    seen = []
    for r in atom_rows(path):
        if r["pdbx_PDB_model_num"] == "1" and r["label_comp_id"] != "HOH" and r["group_PDB"] == "ATOM":
            n = int(r["auth_seq_id"])
            if n not in seen:
                seen.append(n)
    return seen


def records(path):
    """{author residue number: h/s/c} from the file's ``_struct_conf`` loop (crambin's)."""
    text = path.read_text()
    m = re.search(r"loop_\s*\n((?:_struct_conf\.\S+\s*\n)+)((?:[^#_\n][^\n]*\n)+)", text)
    tags = [t.split(".", 1)[1] for t in m.group(1).split()]
    out = {}
    for line in m.group(2).splitlines():
        r = dict(zip(tags, line.split()))
        state = "h" if r["conf_type_id"].startswith("HELX") else "s" if r["conf_type_id"].startswith("STRN") else "c"
        for k in range(int(r["beg_auth_seq_id"]), int(r["end_auth_seq_id"]) + 1):
            out[k] = state
    return out


def segments(states):
    """[(state, first, last)] of the runs of h and of s (positions in the string)."""
    out, k = [], 0
    while k < len(states):
        m = k
        while m + 1 < len(states) and states[m + 1] == states[k]:
            m += 1
        if states[k] in "hs":
            out.append((states[k], k, m))
        k = m + 1
    return out


def shortest(states, min_helix, min_strand):
    """The drawing rule, written here: runs shorter than the minimum become coil."""
    out = list(states)
    for state, a, b in segments(states):
        if b - a + 1 < (min_helix if state == "h" else min_strand):
            out[a:b + 1] = ["c"] * (b - a + 1)
    return "".join(out)


NUMS = residue_numbers(CRAMBIN)
REF = records(CRAMBIN)
REF_SS = "".join(REF.get(n, "c") for n in NUMS)


def assign(structure, **kw):
    from mace.builder import bio_ss
    return bio_ss.assign(structure, **kw)


def read(path):
    from mace.builder import bio
    return bio.read_residues(path)


def raw(path_or_structure):
    s = read(path_or_structure) if not hasattr(path_or_structure, "groups") else path_or_structure
    return assign(s, min_helix=1, min_strand=1)


def _env(tmp_path):
    return mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                    XDG_DATA_HOME=str(tmp_path / "xdgd"))


def mace(tmp_path, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *[str(a) for a in args]], cwd=str(tmp_path),
                          env=_env(tmp_path), text=True, capture_output=True, timeout=600, stdin=subprocess.DEVNULL)


def report_of(stdout):
    return json.loads(stdout[stdout.index("{"):])["report"]


# --- (0) the declaration ---------------------------------------------------------------------------------------

def test_the_kind_is_a_report_of_the_biomolecules_group():
    import mace.builder as B
    k = B.default_registry().get("bio.secondary")
    assert (k.title, k.group, k.accepts, k.produces, k.pool, k.replay, k.components) == (
        TITLE, "bio", (0, 3), (), False, "exact", ())
    assert (k.placement.category, k.placement.when, k.placement.menu_title) == (
        "Build: Biomolecules", "structure", "Secondary Structure…")
    specs = {s.key: s for s in k.params}
    assert set(specs) == {"secondary.min_helix", "secondary.min_strand"}
    for key, default in (("secondary.min_helix", 3), ("secondary.min_strand", 2)):
        s = specs[key]
        assert (s.type, s.default, s.constraints.min, s.constraints.max, s.advanced) == ("int", default, 1, 10, True)


def test_the_constants_are_the_methods():
    from mace.builder import bio_ss
    assert bio_ss.COUPLING == pytest.approx(-332 * 0.42 * 0.20, abs=1e-9)
    assert (bio_ss.HBOND_MAX, bio_ss.HBOND_MIN, bio_ss.MIN_DISTANCE, bio_ss.CA_CUTOFF, bio_ss.PEPTIDE_MAX) == (
        -0.5, -9.9, 0.5, 9.0, 2.5)


# --- (1) crambin against its DSSP records ----------------------------------------------------------------------

def test_crambin_agrees_with_its_records():
    got = raw(CRAMBIN)
    assert [c["chain"] for c in got["chains"]] == ["A"]
    ss = got["chains"][0]["ss"]
    assert len(ss) == len(NUMS) == 46
    same = sum(a == b for a, b in zip(ss, REF_SS))
    table = "\n".join(f"{n} {a} {b}" for n, a, b in zip(NUMS, REF_SS, ss) if a != b)
    assert same / len(ss) >= 0.85, table
    # every helix and strand of the records is found: at least half of its residues in the same state
    for state, a, b in segments(REF_SS):
        assert sum(ss[k] == state for k in range(a, b + 1)) * 2 >= b - a + 1, (state, NUMS[a], NUMS[b], table)
    assert [s for s, _, _ in segments(ss)] == [s for s, _, _ in segments(REF_SS)], (ss, REF_SS)


def test_crambins_sequence_is_its_entity_poly():
    got = assign(read(CRAMBIN))
    one = re.search(r"_entity_poly\.pdbx_seq_one_letter_code_can\s+(\S+)", CRAMBIN.read_text()).group(1)
    text = got["chains"][0]
    assert len(text["residues"]) == len(one)
    from mace.builder import bio_ss
    rep = bio_ss.secondary(read(CRAMBIN), {}).report
    assert one[:10] in rep["text"].replace(" ", "")


# --- (2) 1P9I: one helix --------------------------------------------------------------------------------------

def test_1p9i_is_one_helix_over_its_record():
    nums = residue_numbers(CIF_1P9I)
    text = CIF_1P9I.read_text()
    beg = int(re.search(r"_struct_conf\.beg_auth_seq_id\s+(\d+)", text).group(1))
    end = int(re.search(r"_struct_conf\.end_auth_seq_id\s+(\d+)", text).group(1))
    assert (beg, end) == (3, 30) and "_struct_sheet_range" not in text
    ss = assign(read(CIF_1P9I))["chains"][0]["ss"]
    segs = segments(ss)
    assert [s for s, _, _ in segs] == ["h"], ss
    _, a, b = segs[0]
    assert abs(nums[a] - beg) <= 2 and abs(nums[b] - end) <= 2, (nums[a], nums[b])
    assert assign(read(PDB_1P9I)) == assign(read(CIF_1P9I))


# --- (3) hydrogens do not change it ---------------------------------------------------------------------------

def _with_hydrogens(s):
    """``s`` with an amide H on each backbone N (1.01 Å along the bisector of C(i-1)-N and CA-N, the paper's
    placement) and an H on each CA, named as PDB files name them."""
    import numpy as np
    from mace.core.structure import Structure
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    at = {}
    for i, (lab, g) in enumerate(zip(s.labels, s.groups)):
        at.setdefault(g, {})[lab] = i
    order = list(dict.fromkeys(s.groups))
    numbers, positions, labels, groups = list(s.numbers), [tuple(p) for p in pos], list(s.labels), list(s.groups)
    for k, g in enumerate(order):
        a = at[g]
        n, ca = pos[a["N"]], pos[a["CA"]]
        u = (n - ca) / np.linalg.norm(n - ca)
        if k:
            c = pos[at[order[k - 1]]["C"]]
            u = u + (n - c) / np.linalg.norm(n - c)
            u /= np.linalg.norm(u)
        for name, p in (("H", n + 1.01 * u), ("HA", ca + 1.09 * (ca - n) / np.linalg.norm(ca - n))):
            numbers.append(1)
            positions.append(tuple(p))
            labels.append(name)
            groups.append(g)
    return Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=tuple(groups))


def test_hydrogens_give_the_same_states():
    s = read(CRAMBIN)
    assert assign(_with_hydrogens(s)) == assign(s)


# --- (4) what is not protein -----------------------------------------------------------------------------------

def _combined(tmp_path):
    """Crambin, then a water, a sodium ion, a cap hydrogen on THR 1 and the B-DNA duplex (chains B and C)."""
    import numpy as np
    from mace.core.structure import Structure
    prot, dna = read(CRAMBIN), read(DNA)
    n0 = np.asarray(prot.positions, float).reshape(-1, 3)
    extra = [(8, (40.0, 0, 0), "O", "W:HOH:1"), (11, (44.0, 0, 0), "NA", "W:NA:2"),
             (1, tuple(n0[0] + (0.0, 0.0, 1.0)), "HCAP", prot.groups[0])]
    d = np.asarray(dna.positions, float).reshape(-1, 3) + (0.0, 60.0, 0.0)
    groups = [g.replace("A:", "B:", 1) if g.startswith("A:") else g.replace("B:", "C:", 1) for g in dna.groups]
    numbers = list(prot.numbers) + [z for z, _, _, _ in extra] + list(dna.numbers)
    positions = [tuple(p) for p in n0] + [p for _, p, _, _ in extra] + [tuple(p) for p in d]
    labels = list(prot.labels) + [x for _, _, x, _ in extra] + list(dna.labels)
    allg = list(prot.groups) + [g for _, _, _, g in extra] + groups
    return Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                               groups=tuple(allg))


def test_nucleotides_are_coil_and_water_ions_and_caps_are_not_residues(tmp_path):
    got = assign(_combined(tmp_path))
    by = {c["chain"]: c for c in got["chains"]}
    assert by["A"]["ss"] == assign(read(CRAMBIN))["chains"][0]["ss"]        # the cap changes nothing
    assert "W" not in by                                                    # water and ion: no residue
    for ch in ("B", "C"):
        assert by[ch]["ss"] and set(by[ch]["ss"]) == {"c"}, by[ch]
        assert all(g.split(":")[1] in ("DA", "DC", "DG", "DT") for g in by[ch]["residues"])


def test_a_missing_residue_ends_the_helix():
    from mace.core.structure import Structure
    s = read(CRAMBIN)
    keep = [i for i, g in enumerate(s.groups) if g != "A:ASN:12"]
    cut = Structure.from_cell([s.numbers[i] for i in keep], [s.positions[i] for i in keep], None,
                              pbc=(False, False, False), labels=tuple(s.labels[i] for i in keep),
                              groups=tuple(s.groups[i] for i in keep))
    whole, broken = raw(s)["chains"][0], raw(cut)["chains"][0]
    at = lambda c, n: c["ss"][c["residues"].index(n)]  # noqa: E731
    assert at(whole, "A:PHE:13") == "h"
    # an alpha helix needs two consecutive 4-turns inside one unbroken stretch: the residue after the gap is not one
    assert at(broken, "A:PHE:13") != "h", broken["ss"]


# --- (5) a source without names --------------------------------------------------------------------------------

def test_a_structure_without_names_is_refused_with_r_bio_1(tmp_path):
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    from mace.builder import bio_ss
    s = read(CRAMBIN)
    plain = Structure.from_cell(list(s.numbers), list(s.positions), None, pbc=(False, False, False))
    with pytest.raises(RefusedError) as e:
        bio_ss.secondary(plain, {})
    assert [r.reason for r in e.value.refusals] == [R_BIO_1.format(kind=TITLE)]
    pytest.importorskip("ase", reason="an XYZ file is read with ASE")
    (tmp_path / "water.xyz").write_text("3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    r = mace(tmp_path, "build", "run", "bio.secondary", "--input", "water.xyz", "--no-input")
    assert r.returncode != 0 and R_BIO_1.format(kind=TITLE) in r.stdout + r.stderr, (r.stdout, r.stderr)


def test_named_atoms_without_a_polymer_are_refused():
    from mace.core.refusal import RefusedError
    from mace.core.structure import Structure
    from mace.builder import bio_ss
    s = Structure.from_cell([8, 11], [(0, 0, 0), (4, 0, 0)], None, pbc=(False, False, False), labels=("O", "NA"),
                            groups=("W:HOH:1", "W:NA:2"))
    with pytest.raises(RefusedError) as e:
        bio_ss.secondary(s, {})
    assert e.value.refusals[0].reason == bio_ss.NO_POLYMER.format(kind=TITLE)
    assert len(bio_ss.NO_POLYMER.format(kind=TITLE)) <= 200 and not bio_ss.NO_POLYMER.endswith(".")


# --- (6) the CLI and MCP ---------------------------------------------------------------------------------------

def test_mace_build_run_prints_the_report(tmp_path):
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    r = mace(tmp_path, "build", "run", "bio.secondary", "--input", "1P9I.pdb", "--no-input")
    assert r.returncode == 0, (r.stdout, r.stderr)
    rep = report_of(r.stdout)
    assert rep["chains"] == assign(read(PDB_1P9I))["chains"]
    assert rep["method"] == "hydrogen-bond pattern (Kabsch and Sander 1983), MACE"
    n, h = len(rep["chains"][0]["ss"]), rep["chains"][0]["ss"].count("h")
    assert rep["summary"] == f"{n} residues: {round(100 * h / n)} % helix, 0 % strand"
    listing = mace(tmp_path, "build", "list")
    assert listing.returncode == 0
    block = listing.stdout.split("Biomolecules", 1)[1].split("\n\n", 1)[0]
    assert "bio.secondary" in block and "Secondary structure" in block


def test_the_cli_flags_set_the_shortest_segments(tmp_path):
    shutil.copyfile(CRAMBIN, tmp_path / "crambin.cif")
    r = mace(tmp_path, "build", "run", "bio.secondary", "--input", "crambin.cif", "--secondary-min-helix", "4",
             "--secondary-min-strand", "1", "--no-input")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert report_of(r.stdout)["chains"][0]["ss"] == shortest(raw(CRAMBIN)["chains"][0]["ss"], 4, 1)


def test_the_report_rebuilds_the_same(tmp_path):
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    r = mace(tmp_path, "build", "run", "bio.secondary", "--input", "1P9I.pdb", "--no-input", "--out", "ss.json")
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert json.loads((tmp_path / "ss.json").read_text()) == report_of(mace(tmp_path, "build", "run", "bio.secondary",
                                                                            "--input", "1P9I.pdb", "--no-input").stdout)
    again = mace(tmp_path, "build", "rebuild", "ss.build.json", "--compare", "ss.json")
    assert again.stdout.startswith("Rebuild: same"), (again.stdout, again.stderr)


def test_mcp_runs_the_kind_on_a_pdb_file(tmp_path):
    import mace.builder as B
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    shutil.copyfile(PDB_1P9I, tmp_path / "1P9I.pdb")
    d = Dispatcher(ServerConfig(root=tmp_path))
    assert mcp.builder_describe(B.default_registry().get("bio.secondary").id)["run_with"] == "builder_report"
    out = d.call_tool("builder_run", {"kind": "bio.secondary", "path": "1P9I.pdb"})
    assert not out.get("isError"), out
    assert json.dumps(assign(read(PDB_1P9I))["chains"][0]["ss"]) in json.dumps(out)


# --- (7) bounds ------------------------------------------------------------------------------------------------

def test_twenty_thousand_residues_in_bounded_memory_and_time():
    import numpy as np
    from mace.core.structure import Structure
    s = read(CRAMBIN)
    pos = np.asarray(s.positions, float).reshape(-1, 3)
    copies = 435                                         # 435 × 46 = 20,010 residues, 40 Å apart on a grid
    numbers, positions, labels, groups = [], [], [], []
    for c in range(copies):
        shift = np.array([c % 20, (c // 20) % 22, c // 440], float) * 40.0
        chain = f"C{c}"
        numbers += list(s.numbers)
        positions += [tuple(p) for p in pos + shift]
        labels += list(s.labels)
        groups += [chain + g[1:] for g in s.groups]
    big = Structure.from_cell(numbers, positions, None, pbc=(False, False, False), labels=tuple(labels),
                              groups=tuple(groups))
    one = assign(s)["chains"][0]["ss"]
    tracemalloc.start()
    t0 = time.perf_counter()
    got = assign(big)
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert sum(len(c["ss"]) for c in got["chains"]) == 20010
    assert all(c["ss"] == one for c in got["chains"])
    assert peak < 200e6, peak
    assert dt < 120, dt


# --- (8) the shortest helix and strand -------------------------------------------------------------------------

def test_the_shortest_segments_follow_the_drawing_rule():
    s = read(CRAMBIN)
    base = raw(s)["chains"][0]["ss"]
    assert assign(s)["chains"][0]["ss"] == shortest(base, 3, 2)
    assert assign(s)["chains"][0]["ss"] != base                               # ALA 45's one-residue bridge
    for mh, ms in ((4, 1), (1, 3), (10, 10)):
        assert assign(s, min_helix=mh, min_strand=ms)["chains"][0]["ss"] == shortest(base, mh, ms)


# --- the B-factor carrier of the GUI's payload (residues.b) ------------------------------------------------------

def test_the_payload_carries_the_files_b_factors():
    pytest.importorskip("ase", reason="the GUI reads a PDB file's geometry with ASE")
    from mace.gui import structures
    rows = [r for r in atom_rows(CIF_1P9I) if r["pdbx_PDB_model_num"] == "1"]
    seen, want = set(), []
    for r in rows:
        key = (r["auth_asym_id"], r["label_comp_id"], r["auth_seq_id"], r["label_atom_id"])
        if key not in seen:
            seen.add(key)
            want.append(round(float(r["B_iso_or_equiv"]), 2))
    res = structures.read_structure(CIF_1P9I)["residues"]
    assert res["b"] == want and res["b_name"] == "B-factor"
    pdb = structures.read_structure(PDB_1P9I)["residues"]
    named = [b for b, k in zip(pdb["b"], pdb["of"]) if k >= 0]
    assert named == want
    af = structures.read_structure(CRAMBIN)["residues"]
    assert af["b_name"] == "pLDDT" and len(af["b"]) == len(af["of"])
    assert "residues" not in structures.read_structure(REPO_ROOT / "examples" / "gui" / "structures" / "diamond.cif")
