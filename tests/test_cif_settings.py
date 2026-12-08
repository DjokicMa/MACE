"""CRYSTAL decks of CIFs in a non-standard setting, of larger cells and of standard cells, through
``mace convert`` as a subprocess.

CRYSTAL reads a space-group number as the group's standard setting (measured: the recorded TESTGEOM
outputs in ``tests/data/sym_settings/crystal/``). A deck must therefore hold the CIF's structure in that
setting: a CIF in another setting is moved rigidly and the log says so; a cell larger than the
conventional one keeps its cell and lists one atom per orbit of the deck's operators; a CIF in the
standard setting gets the deck it always got.

Sources of the expected values: S1, S5 and S6 as ``tests/test_cif_setting_reader.py`` describes them
(its helpers are used here), and S3: what CRYSTAL23 printed for a deck (``crystal/*.testgeom``).
"""
import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
pytest.importorskip("spglib", reason="the setting of a space group is read with spglib")

from helpers import REPO_ROOT, mace_env, run_mace  # noqa: E402
from test_cif_setting_reader import (DATA, EXPECTED, ITA, expand, fingerprint, near, read_cif_text,  # noqa: E402
                                     same_atoms, truth)

CONFIG = REPO_ROOT / "mace" / "codes" / "crystal" / "d12" / "example_configs" / "3c_composite.json"
SUFFIX = "_CRYSTAL_OPT_symm_PBEH3C_def2-mSVP.d12"
SYMBOLS = {20: "Ca", 22: "Ti", 8: "O", 14: "Si", 6: "C", 12: "Mg", 13: "Al", 29: "Cu"}
CONVERTED = sorted(n for n, e in EXPECTED.items() if "kind" in e or e["verdict"] == "read")
SAID_MOVED = sorted(n for n in CONVERTED if EXPECTED[n]["verdict"] == "moved")
MOVED = sorted(n for n, e in EXPECTED.items() if e["verdict"] == "moved")
WRITTEN = sorted(n for n, e in EXPECTED.items() if e["verdict"] in ("written", "read"))
#: the hand-listed set (S5) of the setting a deck's number means, where one was copied
DECK_SET = {62: "P n m a", 14: "P 1 21/c 1", 15: "C 1 2/c 1", 2: "P -1", 123: "P 4/m m m"}
NOTICE_PBNM = ("Setting: this CIF is in P b n m; CRYSTAL reads No. 62 as P n m a. Deck written in P n m a: "
               "a' = b, b' = c, c' = a. Miller indices, k-point labels and tensor axes follow the new cell.")


def env(tmp):
    """The environment rule: nothing is written outside ``tmp``."""
    return mace_env(tmp, XDG_DATA_HOME=str(tmp / "data"), MACE_QE_PSEUDO_ROOT=str(tmp / "pseudo"),
                    MACE_CONFIG_DIR=str(tmp / "config"))


def options(folder, **changes):
    data = json.loads(CONFIG.read_text())
    data["configuration"].update(changes)
    path = Path(folder) / "options.json"
    path.write_text(json.dumps(data))
    return path


def convert(tmp, names, extra=(), **changes):
    """Convert the named data CIFs in one folder; (process, folder)."""
    folder = tmp / "work"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy(DATA / f"{name}.cif", folder)
    proc = run_mace("convert", "--batch", "--options-file", options(folder, **changes), *extra,
                    cwd=folder, env=env(tmp), stdin=None)
    return proc, folder


def read_deck(path):
    """(flags, number, cell numbers, [(element, (x, y, z))]) of a 3D deck's geometry block."""
    lines = Path(path).read_text().splitlines()
    assert lines[1].strip() == "CRYSTAL", lines[1]
    count = int(lines[5])
    records = []
    for line in lines[6:6 + count]:
        w = line.split()
        records.append((SYMBOLS[int(w[0]) % 100], tuple(float(v) for v in w[1:4])))
    return lines[2].strip(), int(lines[3]), [float(v) for v in lines[4].split()], records


def cellpar(number, flags, cell):
    """The six cell parameters a deck's minimal set means (manual p. 22, note 4)."""
    if number <= 2:
        return cell
    if number <= 15:
        return [cell[0], cell[1], cell[2], 90.0, cell[3], 90.0]
    if number <= 74:
        return cell + [90.0, 90.0, 90.0]
    if number <= 142:
        return [cell[0], cell[0], cell[1], 90.0, 90.0, 90.0]
    if number <= 194:
        if flags.split()[1] == "1":
            return [cell[0]] * 3 + [cell[1]] * 3
        return [cell[0], cell[0], cell[1], 90.0, 90.0, 120.0]
    return [cell[0]] * 3 + [90.0] * 3


def sections(proc):
    """The log of a batch, split per CIF: {name: its part of the standard output, then its error line}."""
    out = {}
    for part in re.split(r"(?m)^Processing ", proc.stdout)[1:]:
        name = Path(part.split("...", 1)[0].strip()).stem
        out[name] = part
    for line in proc.stderr.splitlines():
        m = re.search(r"Error processing (\S+): (.*)", line)
        if m:
            out[Path(m.group(1)).stem] += "\n" + m.group(2)
    return out


THREE_D = ("--dimensionality", "3")


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    """Every data CIF that reads, converted in one batch with the default options (n5_noise apart, at
    the tolerance its case names)."""
    tmp = tmp_path_factory.mktemp("sym")
    names = [n for n in CONVERTED if "symmetry_tolerance" not in EXPECTED[n]]
    # every data CIF is a 3D crystal; p2m_export's made-up atoms leave 7.5 A of empty space along c, which
    # S-39 detects as a slab, so the dimensionality is given (its deck is then the base's, byte for byte)
    proc, folder = convert(tmp, names, extra=THREE_D)
    logs = sections(proc)
    for name in (n for n in CONVERTED if "symmetry_tolerance" in EXPECTED[n]):
        sub = tmp / name
        sub.mkdir()
        p2, f2 = convert(sub, [name], extra=THREE_D, symmetry_tolerance=EXPECTED[name]["symmetry_tolerance"])
        logs.update(sections(p2))
        for deck in f2.glob("*.d12"):
            shutil.copy(deck, folder)
    return proc, folder, logs


# ------------------------------------------------------------------ 6. every case
@pytest.mark.parametrize("name", CONVERTED)
def test_the_deck_is_the_cif_s_structure(batch, name):
    proc, folder, logs = batch
    want = EXPECTED[name]
    deck = folder / f"{name}{SUFFIX}"
    log = logs[name]
    if want["verdict"] == "refused":
        assert not deck.exists()
        assert want["refusal"] in log
        return
    flags, number, cell, records = read_deck(deck)
    assert number == want["group"]
    assert len(records) == want["records"] if "records" in want else True
    cp = cellpar(number, flags, cell)
    source = want.get("truth") or name
    if EXPECTED.get(source, {}).get("truth") or (DATA / f"{source}.cif").read_text().count("_symmetry_equiv") \
            and name != "n5_noise":
        source_cell, source_atoms = truth(source)
    else:                                # no operator loop to apply: the twin's, or ase's reading of the file
        from mace.utils import cif_symbols
        atoms = cif_symbols.read_cif(DATA / f"{name}.cif")
        source_cell = list(atoms.cell.cellpar())
        source_atoms = [(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())]
    if "atoms" in want:
        assert len(source_atoms) == want["atoms"], want["count_source"]
    if number in DECK_SET:
        # S5: the deck's records under the hand-listed operators of the setting its number means
        built = expand(ITA["sets"][DECK_SET[number]]["operators"], records, 1e-3 if name == "n5_noise" else 1e-4)
        assert len(built) == want["atoms"], want["count_source"]
        if name != "n5_noise":           # the noisy cell: its deck is compared with the base's, byte for byte
            assert fingerprint(cp, built) == fingerprint(source_cell, source_atoms), \
                "the deck is not the CIF's structure"
    else:
        # no hand-listed set for this group: its count through spglib's table (a consistency check; the
        # recorded CRYSTAL outputs of test_against_crystal are the source for these groups)
        from mace.utils import setting
        origin = 1 if flags.split()[2] == "1" else 2
        hall = setting.deck_hall(number, origin, flags.split()[1] == "1")
        built = expand([setting.xyz_text(r, t) for r, t in setting.operators(hall)], records)
        assert len(built) == want["atoms"], want["count_source"]
        assert fingerprint(cp, built) == fingerprint(source_cell, source_atoms)
    moved = want["verdict"] == "moved"
    assert ("Setting: this CIF is " in log) == moved
    if moved:
        assert log.index("Setting: this CIF is ") < log.index("Space group verification successful!")
        assert "Miller indices, k-point labels and tensor axes follow the new cell." in log
    else:
        assert "Space group verification successful!" in log
    if want["verdict"] == "kept as given":
        assert f"The cell is {want['times']} times the conventional cell of " in log


@pytest.mark.parametrize("name", WRITTEN)
def test_a_standard_cif_gets_the_deck_it_always_got(batch, name):
    """Byte-equal to the deck the base wrote (``base/``, made before the first product edit)."""
    _proc, folder, logs = batch
    assert (folder / f"{name}{SUFFIX}").read_bytes() == (DATA / "base" / f"{name}.d12").read_bytes()
    assert "Space group verification successful!" in logs[name]
    assert "Setting:" not in logs[name] and "times the conventional cell" not in logs[name]


def test_the_notice_in_full_and_the_batch_summary(batch):
    """The axes of the notice, by hand from the two symbols: the mirror m is perpendicular to c in
    P b n m and to b in P n m a, so b' = c; the n glide is perpendicular to b in P b n m and to a in
    P n m a, so a' = b; hence c' = a."""
    proc, _folder, logs = batch
    for name in ("pbnm_ops", "pbnm_noops", "pbnm_identity_last", "pbnm_hall_tag"):
        assert NOTICE_PBNM in logs[name]
    assert ("Setting: this CIF is in C 1 2/n 1; CRYSTAL reads No. 15 as C 2/c. Deck written in C 2/c: origin "
            "moved by (1/4, 3/4, 0). Miller indices, k-point labels and tensor axes follow the new cell.") \
        in logs["c2c_mb2"]
    moved = SAID_MOVED
    total = len([n for n in CONVERTED if "symmetry_tolerance" not in EXPECTED[n]])
    summary = f"{len(moved)} of {total} CIFs were written in the standard setting: "
    assert summary + ", ".join(sorted(f"{n}.cif" for n in moved)) in proc.stdout


# ------------------------------------------------------------------ 7. order
@pytest.mark.parametrize("name", MOVED)
def test_record_k_of_the_deck_is_record_k_of_the_cif(batch, name):
    """One deck record per CIF record, in the CIF's order, with its element."""
    _proc, folder, _logs = batch
    _cell, _ops, recs = read_cif_text(DATA / f"{name}.cif")
    records = read_deck(folder / f"{name}{SUFFIX}")[3]
    assert [s for s, _ in records] == [s for s, _ in recs]


@pytest.mark.parametrize("name", ["pbnm_ops", "pbnm_noops", "pbnm_identity_last"])
def test_the_pbnm_records_are_carried_not_rounded(batch, name):
    """By hand: (x, y, z) in P b n m is (y, z, x) in P n m a (a' = b, b' = c, c' = a). The deck holds
    the CIF's own numbers (to 1e-9), also when the CIF's loop ends with x,y,z instead of starting with it."""
    _proc, folder, _logs = batch
    _cell, _ops, recs = read_cif_text(DATA / f"{name}.cif")
    flags, number, cell, records = read_deck(folder / f"{name}{SUFFIX}")
    assert (flags, number) == ("0 0 0", 62)
    assert cell == [5.4405, 7.6436, 5.3812]          # b, c, a of the CIF's 5.3812, 5.4405, 7.6436
    for (s, (x, y, z)), (s2, got) in zip(recs, records):
        assert s == s2 and near((y, z, x), got, 1e-9)


@pytest.mark.parametrize("change, what", [
    ({"site_states": [{"atom": 1, "shell_charges": [2, 8, 8, 2]}], "net_charge": 0}, "Site states"),
    ({"optimization_settings": {"fixed_atoms": [1]}}, "Fixed atoms"),
])
def test_options_numbered_on_atoms_refuse_a_move(tmp_path, change, what):
    proc, folder = convert(tmp_path, ["pbnm_ops"], **change)
    assert proc.returncode == 1 and not list(folder.glob("*.d12"))
    assert (f"{what} are numbered on the deck's atoms, and this CIF must be rewritten in the standard setting "
            "first: transform it (Build › Transform Cell…, or `mace build run cell.standardize`), then set "
            "them") in proc.stdout + proc.stderr


def test_starting_spins_get_the_standard_cell_from_their_own_route(tmp_path):
    """The starting-spin route writes its own cell in the standard setting (handoff_in.spin_cell), so the
    deck step has nothing to move and the ATOMSPIN numbers stay those of the deck: the P b n m CIF gives
    the P n m a cell with spins on atoms 5-8 (CRYSTAL lists the 4 Ca first, then the 4 Ti)."""
    proc, folder = convert(tmp_path, ["pbnm_ops"], extra=("--atomspin", "Ti=1"), spin_polarized=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    deck = next(folder.glob("*.d12"))
    flags, number, cell, records = read_deck(deck)
    assert (flags, number, cell) == ("0 0 0", 62, [5.4405, 7.6436, 5.3812])
    built = expand(ITA["sets"]["P n m a"]["operators"], records)
    assert fingerprint(cellpar(number, flags, cell), built) == fingerprint(*truth("pbnm_ops"))
    lines = deck.read_text().splitlines()
    assert lines[lines.index("ATOMSPIN") + 1:lines.index("ATOMSPIN") + 3] == ["4", "5 1 6 1 7 1 8 1"]


# ------------------------------------------------------------------ 8. larger cells, the unreduced routes, REFUSE, the guard
def test_larger_cells_are_kept_whole(batch):
    """N3: the 1 x 1 x 2 cell of a P 4/m m m structure, the 16 standard operators listed: 4 atoms
    (S1: 1 + 1 + 2), 3 records, the cell 4, 10 kept. N2: the same group in the a.sqrt(2) centered cell
    ("C 4/m m m"): 4 atoms, 3 records, a = 3 x sqrt(2) = 4.24264069 kept."""
    _proc, folder, logs = batch
    flags, number, cell, records = read_deck(folder / f"n3_supercell{SUFFIX}")
    assert (flags, number, cell) == ("0 0 0", 123, [4.0, 10.0])
    assert records == [("Cu", (0.0, 0.0, 0.0)), ("Cu", (0.0, 0.0, 0.5)), ("O", (0.5, 0.5, 0.25))]
    assert "The cell is 2 times the conventional cell of P 4/m m m (No. 123); kept as given, 3 unique atoms." \
        in logs["n3_supercell"]
    flags, number, cell, records = read_deck(folder / f"n2_c4mmm{SUFFIX}")
    assert (number, cell) == (123, [4.24264069, 4.0]) and len(records) == 3
    assert len(expand(ITA["sets"]["P 4/m m m"]["operators"], records)) == 4
    assert "this cell is 3 times the conventional cell and in a non-standard setting; transform it first or " \
           "write P1" in logs["pbnm_x3"]


@pytest.mark.parametrize("change", [
    {"symmetry_handling": "CIF", "write_only_unique": False},
    {"symmetry_handling": "SPGLIB", "reduce_to_asymmetric": False},
])
def test_every_atom_under_the_group_is_written_in_the_moved_cell(tmp_path, change):
    """The routes that write all atoms under the CIF's group: 20 atoms (S1) in 5.4405, 7.6436, 5.3812,
    each the CIF atom (x, y, z) at (y, z, x)."""
    proc, folder = convert(tmp_path, ["pbnm_ops"], **change)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert NOTICE_PBNM in proc.stdout
    flags, number, cell, records = read_deck(next(folder.glob("*.d12")))
    assert (flags, number, cell) == ("0 0 0", 62, [5.4405, 7.6436, 5.3812])
    _cell, atoms = truth("pbnm_ops")
    assert len(records) == 20
    assert same_atoms(records, [(s, (y, z, x)) for s, (x, y, z) in atoms])


def test_p1_handling_writes_the_cif_s_own_cell(tmp_path):
    proc, folder = convert(tmp_path, ["pbnm_ops"], symmetry_handling="P1")
    assert proc.returncode == 0 and "Setting:" not in proc.stdout
    lines = next(folder.glob("*.d12")).read_text().splitlines()
    assert lines[3].strip() == "1" and int(lines[5]) == 20
    assert [float(v) for v in lines[4].split()][:3] == [5.3812, 5.4405, 7.6436]


@pytest.mark.parametrize("how", ["options file", "flag"])
def test_nonstandard_setting_refuse(tmp_path, how):
    change = {"nonstandard_setting": "REFUSE"} if how == "options file" else {}
    extra = () if how == "options file" else ("--nonstandard-setting", "refuse")
    proc, folder = convert(tmp_path, ["pbnm_ops"], extra=extra, **change)
    assert proc.returncode == 1 and not list(folder.glob("*.d12"))
    assert ("this CIF is in P b n m; CRYSTAL reads No. 62 as P n m a, and nonstandard_setting is REFUSE: "
            "transform it first (Build › Transform Cell…, or `mace build run cell.standardize`), or set "
            "nonstandard_setting to STANDARDIZE") in proc.stdout + proc.stderr
    ok, folder2 = convert(tmp_path / "std", ["pnma_std_ops"], extra=extra, **change)
    assert ok.returncode == 0 and len(list(folder2.glob("*.d12"))) == 1


def test_the_kept_group_guard_refuses_and_writes_no_deck(tmp_path):
    """pbnm_ideal: P b n m's operators over the ideal perovskite, whose atoms have a higher group than
    No. 62, so the converter keeps the CIF's group and records. Under "62" CRYSTAL would apply P n m a's
    operators to them: refused, with the remedy, as a refusal (exit status 1, no deck)."""
    proc, folder = convert(tmp_path, ["pbnm_ideal"])
    out = proc.stdout + proc.stderr
    assert proc.returncode == 1 and not list(folder.glob("*.d12")), out
    assert "Space group mismatch" in out
    assert ("this CIF's symmetry operators are not those of P n m a, the setting CRYSTAL reads No. 62 in, and "
            "its atoms have another group at this tolerance, so the deck would not be its structure: raise "
            "`symmetry_tolerance`, or write P1") in out


def test_a_reader_refusal_is_this_file_s_error(tmp_path):
    """The reader's refusal reaches the user as the file's error; the file is not parsed by hand and no
    deck is written; the batch goes on."""
    proc, folder = convert(tmp_path, ["pbnm_nosymbol", "pnma_std_ops"])
    out = proc.stdout + proc.stderr
    assert "these coordinates fit P b n m and P n a m, not P n m a" in out
    assert "Falling back to manual parsing" not in out
    assert [p.name for p in folder.glob("*.d12")] == [f"pnma_std_ops{SUFFIX}"]


# ------------------------------------------------------------------ the four files with an identity-only loop
@pytest.mark.parametrize("name", ["W", "CsPbI3", "HgTe", "Bi"])
def test_an_identity_only_loop_keeps_the_deck_1_1_6_wrote(tmp_path, name):
    """tests/data/hpcc_116/soc: the deck beside each CIF is what 1.1.6 wrote and HPCC ran. The same group
    number, cell and atom records now (the fixtures carry ECP numbers: 283 is Bi, 274 W)."""
    soc = REPO_ROOT / "tests" / "data" / "hpcc_116" / "soc"
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(soc / "cif" / f"{name}.cif", folder)
    data = json.loads((CONFIG.parent / "high_accuracy_sp.json").read_text())
    (folder / "options.json").write_text(json.dumps(data))
    proc = run_mace("convert", "--batch", "--options-file", "options.json", cwd=folder, env=env(tmp_path),
                    stdin=None)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    def geometry(path):
        lines = Path(path).read_text().splitlines()
        count = int(lines[5])
        rows = [(int(w[0]) % 100, [float(v) for v in w[1:4]]) for w in (ln.split() for ln in lines[6:6 + count])]
        return lines[2].split(), int(lines[3]), [float(v) for v in lines[4].split()], rows

    assert geometry(next(folder.glob("*.d12"))) == geometry(soc / f"{name}_soc.d12")
    assert "Space group verification successful!" in proc.stdout


# ------------------------------------------------------------------ 9. against CRYSTAL
RUNS = json.loads((DATA / "crystal" / "runs.json").read_text())


def crystal_tables(path):
    """{"unit": count of the line ATOMS IN THE UNIT CELL, "cell": the atoms of the unit-cell table,
    "conventional": the atoms of the table COORDINATES IN THE CRYSTALLOGRAPHIC CELL when printed (the
    primitive cell's atoms in the conventional axes)} of a recorded TESTGEOM output."""
    lines = Path(path).read_text().splitlines()
    out = {}
    for i, line in enumerate(lines):
        m = re.search(r"ATOMS IN THE ASYMMETRIC UNIT\s+\d+ - ATOMS IN THE UNIT CELL:\s+(\d+)", line)
        key = "cell" if m else "conventional" if "COORDINATES IN THE CRYSTALLOGRAPHIC CELL" in line else None
        if m:
            out["unit"] = int(m.group(1))
        if key and key not in out:
            rows, j = [], i + 3
            while j < len(lines) and re.match(r"\s+\d+ [TF]\s+\d+", lines[j]):
                w = lines[j].split()
                rows.append((SYMBOLS[int(w[2])], tuple(float(v) for v in w[4:7])))
                j += 1
            out[key] = rows
    return out


def on_distinct_atoms(rows, atoms):
    """Every row on one atom of the list, no two rows on the same."""
    used = set()
    for s, p in rows:
        hit = [k for k, (s2, q) in enumerate(atoms) if s == s2 and near(p, q)]
        if len(hit) != 1 or hit[0] in used:
            return False
        used.add(hit[0])
    return True


#: run: (ATOMS IN THE UNIT CELL, lattice points per conventional cell)
CRYSTAL_COUNTS = {"ra1_pnma": (20, 1), "ra2_p21c": (12, 1), "ra3_c2c": (12, 2), "ra4_calcite_hex": (10, 3),
                  "ra5_calcite_rho": (10, 1), "ra6_spinel_o1": (14, 4), "ra7_spinel_o2": (14, 4),
                  "rb_pbnm_fix": (20, 1), "rd1_p21n_fix": (12, 1), "rd3_calrev_fix": (10, 3),
                  "rf1_n3_fix": (4, 1), "rf3_n2_fix": (4, 1)}


@pytest.mark.parametrize("run", sorted(CRYSTAL_COUNTS))
def test_against_crystal(batch, run):
    """S3. CRYSTAL23 (TESTGEOM, recorded) built the CIF's atoms from the deck that was run, and this
    head writes that deck's geometry for the CIF (numbers compared: the recorded by-hand decks were typed
    without trailing zeros and without the comment columns).

    The primitive cell holds the CIF's atom count divided by the lattice points of the conventional cell
    (S1 counts in expected.json: 20, 12, 24 / 2, 30 / 3, 10, 56 / 4, 56 / 4; the P b n m, P 2_1/n and
    reverse-calcite decks 20, 12, 30 / 3; the larger cells 4 and 4). CRYSTAL's table of a centered cell
    lists the primitive cell's atoms in the conventional axes; each is one of the CIF's atoms (S6),
    carried by the recorded change of cell where the deck is a moved one."""
    _proc, folder, _logs = batch
    info = RUNS[run]
    unit, points = CRYSTAL_COUNTS[run]
    tables = crystal_tables(DATA / "crystal" / f"{run}.testgeom")
    assert tables["unit"] == unit
    _cell, atoms = truth(info["cif"])
    assert len(atoms) == EXPECTED[info["cif"]]["atoms"] == unit * points
    if "matrix" in info:
        P, p = info["matrix"], info["shift"]
        atoms = [(s, tuple((sum(P[i][j] * x[j] for j in range(3)) + p[i]) % 1.0 for i in range(3)))
                 for s, x in atoms]
    rows = tables["cell"] if run == "ra5_calcite_rho" else tables.get("conventional", tables["cell"])
    assert len(rows) == unit and on_distinct_atoms(rows, atoms)
    ran = read_deck(DATA / "crystal" / f"{run}.deck")
    mine = read_deck(folder / f"{info['cif']}{SUFFIX}")
    assert ran[:2] == mine[:2]
    assert all(abs(a - b) < 2e-5 for a, b in zip(ran[2], mine[2])) and len(ran[2]) == len(mine[2])
    assert same_atoms(ran[3], mine[3], 1e-9)


@pytest.mark.parametrize("run, unit, why", [
    ("rc_pbnm_116", 28, "No. 62 with the P b n m cell and records: 28 atoms for the CIF's 20"),
    ("rf2_n3_116", 3, "two records for the 1 x 1 x 2 cell: 3 atoms for the CIF's 4"),
    ("rd2_p21n_116", 12, "No. 14 with the P 2_1/n cell and records: 12 atoms, not the CIF's"),
    ("rd4_calrev_116", 10, "No. 167 with the reverse-setting records: 10 atoms, not the CIF's"),
])
def test_what_crystal_built_from_the_1_1_6_decks(run, unit, why):
    """As recorded: the decks 1.1.6 wrote are not the CIFs' structures."""
    tables = crystal_tables(DATA / "crystal" / f"{run}.testgeom")
    assert tables["unit"] == unit, why
    _cell, atoms = truth(RUNS[run]["cif"])
    rows = tables.get("conventional", tables["cell"])
    assert not on_distinct_atoms(rows, atoms) or len(rows) * (3 if "calrev" in run else 1) != len(atoms)


# ------------------------------------------------------------------ what the user sees on the other routes
def test_the_gui_shows_a_refused_file_as_a_readable_error(tmp_path):
    """The file opened through the ``mace gui`` server on a loopback port: the reader's sentence in the
    error, no traceback; a file in a named setting opens with its 20 atoms (S1)."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "gui"))
    import guiharness as H
    import p4util as U
    root = tmp_path / "root"
    root.mkdir()
    for name in ("pbnm_nosymbol", "pbnm_noops"):
        shutil.copy(DATA / f"{name}.cif", root)
    proc, base, _ = H.start_server(root, tmp_path / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        status, _headers, doc = U.req(base, "api/structure?path=pbnm_nosymbol.cif")
        text = json.dumps(doc) if not isinstance(doc, str) else doc
        assert status != 200 and status < 500, (status, text)
        assert "these coordinates fit P b n m and P n a m, not P n m a" in text
        assert "Traceback" not in text
        status, _headers, doc = U.req(base, "api/structure?path=pbnm_noops.cif")
        assert status == 200 and len(doc["numbers"]) == 20
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_preopt_shows_a_refused_file_as_a_readable_error(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DATA / "pbnm_nosymbol.cif", folder)
    proc = run_mace("preopt", "pbnm_nosymbol.cif", cwd=folder, env=env(tmp_path), stdin=None)
    out = proc.stdout + proc.stderr
    assert "cannot read pbnm_nosymbol.cif: these coordinates fit P b n m and P n a m, not P n m a" in out
    assert "Traceback" not in out and proc.returncode != 0


@pytest.mark.parametrize("code, pattern", [("qe", "*.pwi"), ("lammps", "*.data")])
def test_the_listed_atoms_and_nothing_else_reach_the_other_codes(tmp_path, code, pattern):
    """identity_neither names P n m a, lists only x,y,z and fits neither reading: the input holds the
    four listed atoms (ase alone made 7 of them with -x,-y,-z copies), and the line is printed."""
    import re
    folder = tmp_path / "work"
    folder.mkdir()
    shutil.copy(DATA / "identity_neither.cif", folder)
    proc = run_mace("convert", "--code", code, "--batch", "identity_neither.cif", cwd=folder, env=env(tmp_path),
                    stdin=None)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert ("this file names P n m a (No. 62) but lists only the identity operator and its atoms have No. 1: "
            "read as the complete cell (4 atoms)") in out
    text = next(folder.glob(pattern)).read_text()
    if code == "qe":
        assert int(re.search(r"nat\s*=\s*(\d+)", text).group(1)) == 4
    else:
        atoms = int(re.search(r"(\d+) atoms", text).group(1))
        cells = re.search(r"supercell (\d+) (\d+) (\d+)", text)
        copies = 1
        for n in (cells.groups() if cells else ()):
            copies *= int(n)
        assert atoms == 4 * copies


def test_setup_shows_the_converter_s_setting_lines():
    """Setup lists what the converter did with the CIF's setting, and how the reader read the file, among
    its messages (the Problems panel), as information."""
    from mace.gui import setup
    log = "\n".join(["Processing ./pbnm_noops.cif...", NOTICE_PBNM, "[OK] Space group verification successful!",
                     "MACE: no symmetry operators in the file: read as P b n m (from its symbol 'P b n m')",
                     "The cell is 2 times the conventional cell of P 4/m m m (No. 123); kept as given, 3 unique atoms."])
    assert setup.problems_from(log) == [
        {"severity": "info", "source": "Setup", "message": NOTICE_PBNM},
        {"severity": "info", "source": "Setup",
         "message": "no symmetry operators in the file: read as P b n m (from its symbol 'P b n m')"},
        {"severity": "info", "source": "Setup",
         "message": "The cell is 2 times the conventional cell of P 4/m m m (No. 123); kept as given, 3 unique atoms."}]
    assert setup.problems_from("[OK] Space group verification successful!\nCreated x.d12") == []


def test_the_mcp_write_tool_returns_the_notice(tmp_path):
    """``setup_d12_write`` through the MCP server: the deck of the P b n m CIF comes back with the
    ``Setting:`` line in ``notes``; a CIF in the standard setting has no note."""
    from test_mcp_server import TRANSPORT, Client
    root = tmp_path / "root"
    root.mkdir()
    for name in ("pbnm_ops", "pnma_std_ops"):
        shutil.copy(DATA / f"{name}.cif", root)
    client = Client(root, "--transport", TRANSPORT)
    client.initialize()
    try:
        moved = client.call("setup_d12_write", {"structure": "pbnm_ops.cif", "template": "high_accuracy_sp",
                                                "output_dir": "moved"})
        assert not moved["isError"], moved["content"][0]["text"]
        assert moved["structuredContent"]["notes"] == [NOTICE_PBNM]
        assert moved["structuredContent"]["decks"][0]["text"].splitlines()[4].split() == \
            ["5.44050000", "7.64360000", "5.38120000"]
        plain = client.call("setup_d12_write", {"structure": "pnma_std_ops.cif", "template": "high_accuracy_sp",
                                                "output_dir": "plain"})
        assert not plain["isError"], plain["content"][0]["text"]
        assert plain["structuredContent"]["notes"] == []
    finally:
        assert client.close() == 0
