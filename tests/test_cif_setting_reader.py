"""The shared CIF reader and the setting of a space group (mace.utils.setting, mace.utils.cif_symbols).

A CIF may hold its space group in another setting than the one its number means (P b n m for No. 62,
P 2_1/n for No. 14, rhombohedral axes, a moved origin). With its operators listed, a file is expanded
by them; without, by the setting it names, and it is refused when that cannot be told.

Where the expected numbers come from (each test repeats its own):
* S1: Wyckoff multiplicities of the International Tables for Crystallography, Vol. A (``expected.json``
  holds the arithmetic of every case).
* S5: operator sets copied by hand from the International Tables ("Positions", general position) into
  ``tests/data/sym_settings/ita_operators.json``. CRYSTAL23's own atoms for P n m a, P 2_1/c and C 2/c
  agree with them (``tests/data/sym_settings/crystal/ra{1,2,3}_*.testgeom``).
* S6: a CIF's own listed operators applied to its own records by :func:`expand` below (no MACE, ase or
  spglib code).
spglib's Hall table is what the code under test reads, so a comparison with it is a consistency check
and is marked as one.
"""
import json
import math
import re
from fractions import Fraction
from pathlib import Path

import pytest

pytest.importorskip("ase", reason="CIF reading needs ase")
spglib = pytest.importorskip("spglib", reason="the setting of a space group is read with spglib")

DATA = Path(__file__).parent / "data" / "sym_settings"
EXPECTED = json.loads((DATA / "expected.json").read_text())
ITA = json.loads((DATA / "ita_operators.json").read_text())


# ------------------------------------------------------------------ S6: independent helpers
def parse_op(text):
    """("-x+1/2,y,z+1/2") -> (3x3 integer rows, 3 translations)."""
    rows, shift = [], []
    for part in text.replace(" ", "").lower().split(","):
        r, t = [0, 0, 0], Fraction(0)
        for sign, num, den, var in re.findall(r"([+-]?)(?:(\d+(?:\.\d+)?)(?:/(\d+))?)?([xyz]?)", part):
            if not num and not var:
                continue
            s = -1 if sign == "-" else 1
            if var:
                r["xyz".index(var)] += s * (int(num) if num else 1)
            else:
                t += s * Fraction(num) / (int(den) if den else 1)
        rows.append(r)
        shift.append(float(t))
    return rows, shift


def read_cif_text(path):
    """(cell parameters, operator strings, [(element, (x, y, z))]) of one of the data CIFs."""
    lines = [line.strip() for line in Path(path).read_text().splitlines()]
    cell, ops, recs, i = {}, [], [], 0
    for line in lines:
        m = re.match(r"_cell_(?:length|angle)_(\w+)\s+([-\d.]+)", line)
        if m:
            cell[m.group(1)] = float(m.group(2))
    while i < len(lines):
        if lines[i].lower() != "loop_":
            i += 1
            continue
        j, tags, rows = i + 1, [], []
        while j < len(lines) and lines[j].startswith("_"):
            tags.append(lines[j].split()[0].lower())
            j += 1
        while j < len(lines) and lines[j] and not lines[j].startswith(("_", "loop_", "data_", "#")):
            rows.append(lines[j])
            j += 1
        if "_symmetry_equiv_pos_as_xyz" in tags:
            ops += [row.strip("'\"") for row in rows]
        if "_atom_site_fract_x" in tags:
            ix, isym = tags.index("_atom_site_fract_x"), tags.index("_atom_site_type_symbol")
            for row in rows:
                w = row.split()
                recs.append((w[isym], tuple(float(v) for v in w[ix:ix + 3])))
        i = j
    return [cell[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")], ops, recs


def near(p, q, tol=1e-4):
    return all(abs((a - b + 0.5) % 1.0 - 0.5) < tol for a, b in zip(p, q))


def expand(ops, recs, tol=1e-4):
    """Every atom the operators make from the records, each once: [(element, (x, y, z))]."""
    out = []
    for symbol, p in recs:
        for op in ops:
            r, t = parse_op(op) if isinstance(op, str) else op
            q = tuple((sum(r[i][j] * p[j] for j in range(3)) + t[i]) % 1.0 for i in range(3))
            if not any(symbol == s2 and near(q, q2, tol) for s2, q2 in out):
                out.append((symbol, q))
    return out


def same_atoms(a, b, tol=1e-4):
    """Two atom lists hold the same atoms: each atom of one on exactly one of the other."""
    if len(a) != len(b):
        return False
    left = list(b)
    for symbol, p in a:
        hit = [k for k, (s2, q) in enumerate(left) if symbol == s2 and near(p, q, tol)]
        if len(hit) != 1:
            return False
        left.pop(hit[0])
    return True


def cell_rows(cellpar):
    a, b, c, al, be, ga = cellpar
    al, be, ga = (math.radians(v) for v in (al, be, ga))
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    return [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0],
            [cx, cy, math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]]


def shortest_distance(cellpar, atoms):
    rows = cell_rows(cellpar)
    best = 1e9
    for i, (_s, p) in enumerate(atoms):
        for _s2, q in atoms[i + 1:]:
            for n in ((u, v, w) for u in (-1, 0, 1) for v in (-1, 0, 1) for w in (-1, 0, 1)):
                d = [(p[k] - q[k] + 0.5) % 1.0 - 0.5 + n[k] for k in range(3)]
                cart = [sum(d[k] * rows[k][x] for k in range(3)) for x in range(3)]
                best = min(best, math.sqrt(sum(v * v for v in cart)))
    return best


def fingerprint(cellpar, atoms, cutoff=3.2):
    """A structure without its frame: per atom its element and its sorted distances under ``cutoff``
    (rounded to 1e-3 Angstrom), the atoms sorted. Equal for one structure in two settings."""
    rows = cell_rows(cellpar)
    reach = range(-2, 3)
    out = []
    for i, (s, p) in enumerate(atoms):
        near_by = []
        for j, (_s2, q) in enumerate(atoms):
            for n in ((u, v, w) for u in reach for v in reach for w in reach):
                if i == j and n == (0, 0, 0):
                    continue
                d = [q[k] % 1.0 - p[k] % 1.0 + n[k] for k in range(3)]
                cart = [sum(d[k] * rows[k][x] for k in range(3)) for x in range(3)]
                dist = math.sqrt(sum(v * v for v in cart))
                if dist < cutoff:
                    near_by.append(round(dist, 3))
        out.append((s, tuple(sorted(near_by))))
    return sorted(out)


def truth(name):
    """(cell parameters, atoms) of a data CIF by its own operators (S6)."""
    cellpar, ops, recs = read_cif_text(DATA / f"{name}.cif")
    assert ops, f"{name}.cif lists no operators"
    return cellpar, expand(ops, recs)


def ase_atoms(atoms):
    return [(s, tuple(float(v) for v in p)) for s, p in zip(atoms.get_chemical_symbols(),
                                                            atoms.get_scaled_positions())]


def read(name, **kw):
    from mace.utils import cif_symbols
    cif_symbols.notes()
    atoms = cif_symbols.read_cif(DATA / f"{name}.cif", **kw)
    return atoms, cif_symbols.notes()


def hall_text(hall):
    from mace.utils import setting
    return sorted(setting.xyz_text(r, t) for r, t in setting.operators(hall))


def op_set(texts):
    """Operators as a set, translations modulo 1 in 24ths."""
    out = set()
    for text in texts:
        r, t = parse_op(text)
        out.add((tuple(v for row in r for v in row), tuple(int(round(v * 24)) % 24 for v in t)))
    return out


# ------------------------------------------------------------------ 1. symbols -> settings
@pytest.mark.parametrize("key", sorted(ITA["sets"]))
def test_symbol_names_the_hand_listed_operators(key):
    """A block without operators that names one of the five hand-listed settings (S5) is expanded by
    exactly those operators."""
    from mace.utils import setting
    row = ITA["sets"][key]
    if not row.get("cell"):
        pytest.skip("no reader case for this set (used by the deck tests)")
    tags = {"_symmetry_int_tables_number": str(row["number"]), "_symmetry_space_group_name_h-m": row["symbol"]}
    reading = setting.block_setting(tags, row["cell"], ([], []))
    hall = reading.hall if reading.hall is not None else setting.hall_settings(row["number"])[0][0]
    assert op_set(hall_text(hall)) == op_set(row["operators"])


def test_every_setting_s_full_symbol_names_itself():
    """Consistency only (spglib's table against itself): each of the 530 entries' full symbol, on a cell
    its operators fit, resolves to its own operators. Groups with two origins are left to the origin
    logic (hall None) unless the setting is not on the standard axes."""
    from mace.utils import setting
    checked = 0
    for number in range(2, 231):
        entries = setting._entries(number)
        two = {"1", "2"} <= {e[1] for e in entries}
        for hall, choice, own, _hs, full in entries:
            if two or choice in ("H", "R") or [e[4] for e in entries].count(full) > 1:
                continue                      # the e-glide groups: one full symbol for two entries
            cell = [5.1, 6.2, 7.3, 90, 90, 90]
            if number <= 2:
                cell = [5.1, 6.2, 7.3, 80, 85, 95]
            elif number <= 15:
                axis = "b" if "b" in choice else "c" if "c" in choice else "a"
                cell = [5.1, 6.2, 7.3] + [98 if k == axis else 90 for k in "abc"]
            elif number > 74:
                cell = [5.1, 5.1, 7.3, 90, 90, 90] if number <= 142 else \
                    [5.1, 5.1, 7.3, 90, 90, 120] if number <= 194 else [5.1, 5.1, 5.1, 90, 90, 90]
            tags = {"_symmetry_int_tables_number": str(number), "_symmetry_space_group_name_h-m": full}
            reading = setting.block_setting(tags, cell, ([], []))
            got = reading.hall if reading.hall is not None else entries[0][0]
            assert setting._op_key(got) == setting._op_key(hall), (number, choice, full)
            checked += 1
    assert checked > 300


def test_the_type_symbol_names_the_standard_setting_only():
    """spglib prints "C m m e" for the standard entry of No. 67 and for its ba-c entry (two different
    operator sets). A file that names the type's own symbol ("Cmme", or the older "Cmma") is read in
    the standard setting, as it always was."""
    from mace.utils import setting
    names = [e[2] for e in setting._entries(67)[:2]]
    assert names == ["C m m e", "C m m e"]
    for symbol in ("Cmme", "C m m a"):
        tags = {"_space_group_it_number": "67", "_space_group_name_h-m_alt": symbol}
        cell = [6.432326, 4.951807, 4.944589, 90, 90, 90]
        records = (["Cu", "Cl"], [[0.25, 0.25, 0.0], [0.0, 0.25, -0.293874]])
        assert setting.block_setting(tags, cell, records).hall is None


# ------------------------------------------------------------------ 2. files without operators that are read
READ = sorted(n for n, e in EXPECTED.items() if n.endswith("_noops") or e.get("verdict") == "read")


@pytest.mark.parametrize("name", [n for n in READ if EXPECTED[n].get("truth")
                                  and not n.startswith("spinel")])
def test_a_file_without_operators_is_read_in_the_setting_it_names(name):
    """The atom count is expected.json's (S1) and the atoms are those of the twin file that lists its
    operators, expanded by them (S6)."""
    atoms, _notes = read(name)
    want = EXPECTED[name]
    assert len(atoms) == want["atoms"], want["count_source"]
    _cell, by_ops = truth(want["truth"])
    assert same_atoms(ase_atoms(atoms), by_ops)


def test_pbnm_and_p21n_equal_the_hand_listed_expansion():
    """S5: P b n m and P 1 2_1/n 1 by the hand-copied operators."""
    for name, key in (("pbnm_noops", "P b n m"), ("p21n_noops", "P 1 21/n 1")):
        atoms, notes = read(name)
        _cell, _ops, recs = read_cif_text(DATA / f"{name}.cif")
        assert same_atoms(ase_atoms(atoms), expand(ITA["sets"][key]["operators"], recs))
        assert notes and notes[0].startswith("no symmetry operators in the file: read as ")


def test_the_standard_operators_on_the_pbnm_records_are_a_wrong_structure():
    """The negative control, by S5 alone: P n m a's operators on the P b n m records give 28 atoms with
    two of them 0.43 Angstrom apart (8 + 8 + 4 + 8: Ca and the first O leave their mirror plane), where
    P b n m's give 20 (S1: 4 + 4 + 4 + 8)."""
    cellpar, _ops, recs = read_cif_text(DATA / "pbnm_noops.cif")
    wrong = expand(ITA["sets"]["P n m a"]["operators"], recs)
    assert len(wrong) == 28
    assert abs(shortest_distance(cellpar, wrong) - 0.43) < 0.01
    right = expand(ITA["sets"]["P b n m"]["operators"], recs)
    assert len(right) == 20 and shortest_distance(cellpar, right) > 1.9


# ------------------------------------------------------------------ 3. unchanged
@pytest.mark.parametrize("name", sorted(n for n, e in EXPECTED.items()
                                        if (n.endswith("_ops") or e.get("truth") == n)
                                        and n not in ("pm1_quarter", "calcite_R_shift")))
def test_a_file_with_operators_reads_as_ase_reads_it(name):
    """Read live: the same atoms as plain ase.io.read, and they are the file's own expansion (S6)."""
    import warnings
    import ase.io
    atoms, notes = read(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ase.io.read(DATA / f"{name}.cif", format="cif")
    assert len(atoms) == len(plain) == EXPECTED[name]["atoms"]
    assert same_atoms(ase_atoms(atoms), ase_atoms(plain), 1e-9)
    assert same_atoms(ase_atoms(atoms), truth(name)[1])
    assert notes == []


@pytest.mark.parametrize("name", ["pnma_std_noops", "p21c_std_noops", "calcite_H_noops", "spinel_o1_noops",
                                  "spinel_o2_noops", "spinel_icsd_S", "spinel_icsd_Z", "calcite_icsd_H"])
def test_a_standard_file_without_operators_is_the_same_block(name):
    """Nothing to change: the reader hands ase the block it parsed (the same object)."""
    from ase.io.cif import parse_cif
    from mace.utils import cif_symbols
    for block in parse_cif(str(DATA / f"{name}.cif")):
        assert cif_symbols.normalize_block(block) is block
    assert cif_symbols.notes() == []


def test_a_magnetic_cif_block_is_never_touched():
    from ase.io.cif import parse_cif
    from mace.utils import cif_symbols
    files = sorted((Path(__file__).parent / "data" / "mcif").glob("*.mcif"))
    assert files
    for path in files:
        for block in parse_cif(str(path)):
            assert cif_symbols._with_setting(block) is block


# ------------------------------------------------------------------ 4. refusals and readings
REFUSED = sorted(n for n, e in EXPECTED.items() if e["verdict"] == "refused" and "kind" not in e)


@pytest.mark.parametrize("name", REFUSED)
def test_a_file_whose_setting_cannot_be_told_is_refused(name):
    from mace.utils import setting
    with pytest.raises(setting.SettingUnclear) as err:
        read(name)
    text = str(err.value)
    assert EXPECTED[name]["refusal"] in text
    assert text.endswith(setting.REMEDY) and len(text) <= 200 and "\n" not in text


def test_the_refusal_names_the_settings_that_fit():
    """The P b n m records with no symbol, and with the standard symbol: P b n m and P n a m both give
    20 atoms 1.95 Angstrom apart, P n m a gives two atoms 0.43 Angstrom apart (the control above)."""
    from mace.utils import setting
    for name in ("pbnm_nosymbol", "pbnm_stdsymbol"):
        with pytest.raises(setting.SettingUnclear) as err:
            read(name)
        assert str(err.value) == ("these coordinates fit P b n m and P n a m, not P n m a (two atoms 0.43 A "
                                  "apart); " + setting.REMEDY)


def test_icsd_and_ccdc_spellings_and_the_hall_symbol():
    """"R -3 c R" on a rhombohedral cell: 10 atoms (S1: a third of the hexagonal cell's 30); the Hall
    symbol "-P 2c 2ab" names P b n m outright: 20 atoms, the twin file's."""
    atoms, notes = read("calcite_icsd_R")
    assert len(atoms) == 10 and same_atoms(ase_atoms(atoms), truth("calcite_R_ops")[1])
    assert notes == ["no symmetry operators in the file: read as R -3 c on rhombohedral axes "
                     "(from its symbol 'R -3 c R')"]
    atoms, notes = read("pbnm_hall_tag")
    assert len(atoms) == 20 and same_atoms(ase_atoms(atoms), truth("pbnm_ops")[1])
    assert notes == ["no symmetry operators in the file: read as P b n m (from its Hall symbol '-P 2c 2ab')"]


def test_split_sites_are_read_as_before_with_a_warning():
    """Two half-occupied sites 0.3 Angstrom apart are too close in every setting of No. 62, so the test
    cannot tell: the file is read as it always was (28 atoms: 20 and the second 8d site), with a line."""
    import warnings
    import ase.io
    atoms, notes = read("split_sites")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = ase.io.read(DATA / "split_sites.cif", format="cif")
    assert len(atoms) == len(plain) == 28
    assert notes == ["no symmetry operators in the file and atoms closer than 0.5 A in every setting of "
                     "No. 62: read as P n m a, the setting was not checked"]


def test_three_right_angles_with_the_standard_symbol_read_as_b_unique():
    """A monoclinic cell with three right angles (within 0.01 degree) and the type's own short symbol,
    as MACE's exported CIF of a CRYSTAL-optimized cell has it ("P 2/m", beta = 90.004467, no operator
    loop): read in the standard setting, b unique, as 1.1.6 read it, with one line. A short symbol that
    names another cell choice ("P 21/n") does not say which axis is unique: refused."""
    import warnings
    import ase.io
    from mace.utils import setting
    for name, symbol in (("p21c_90", "P 1 21/c 1"), ("p2m_export", "P 1 2/m 1")):
        atoms, notes = read(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = ase.io.read(DATA / f"{name}.cif", format="cif")
        assert same_atoms(ase_atoms(atoms), ase_atoms(plain), 1e-9)
        assert notes == [f"the cell has three right angles: read as {symbol}, b unique"]
    # p2m_export: P 1 2/m 1 general position 4o (x,y,z; -x,y,-z; -x,-y,-z; x,-y,z), 2 records: 8 atoms
    assert len(read("p2m_export")[0]) == 8
    with pytest.raises(setting.SettingUnclear) as err:
        read("p21n_90")
    assert str(err.value).startswith("the cell has three right angles, so nothing tells which axis of "
                                     "'P 21/n' (No. 14) is the unique one; ")


# ------------------------------------------------------------------ a named (forced) setting
def test_a_forced_setting_is_used_and_checked_by_the_atoms():
    """The P b n m records with no symbol: forced to ``cab`` they are P b n m's 20 atoms (S1); forced
    to ``standard`` they are refused with the 0.43 Angstrom of the control above; with nothing forced
    the file is refused as before."""
    from mace.utils import setting
    atoms, _notes = read("pbnm_nosymbol", setting="cab")
    assert len(atoms) == 20 and same_atoms(ase_atoms(atoms), truth("pbnm_ops")[1])
    with pytest.raises(setting.SettingUnclear) as err:
        read("pbnm_nosymbol", setting="standard")
    assert "0.43 A apart" in str(err.value)
    with pytest.raises(setting.SettingUnclear):
        read("pbnm_nosymbol")
    with pytest.raises(setting.SettingUnclear) as err:
        read("pbnm_ops", setting="cab")
    assert str(err.value) == setting.LISTS_OPERATORS
    with pytest.raises(setting.SettingUnclear) as err:
        read("pbnm_nosymbol", setting="xyz")
    assert "'xyz' is not a setting of No. 62: standard, ba-c, cab, -cba, bca, a-cb" in str(err.value)


# ------------------------------------------------------------------ operators with the inversion center off the origin
def test_listed_operators_with_the_center_off_the_origin_are_the_whole_group():
    """ase keeps its table's inversion at the origin when a file lists operators, so it applies every
    listed operator again with -x,-y,-z. By the files' own operators (S6):
    * pm1_quarter: x,y,z and -x+1/2,-y+1/2,-z+1/2 on one atom at (0.35, 0.45, 0.55): 2 atoms, the
      second at (0.15, 0.05, 0.95). (Plain ase: 4.)
    * calcite_R_shift: calcite on rhombohedral axes with the origin moved by (0.1, 0.1, 0.1); 12
      operators on Ca, C (each on the threefold axis and a center or a twofold axis: 2 atoms) and O
      (on a twofold axis: 6 atoms): 2 + 2 + 6 = 10. (Plain ase: 30.)"""
    atoms, _notes = read("pm1_quarter")
    assert len(atoms) == 2
    assert same_atoms(ase_atoms(atoms), [("Si", (0.35, 0.45, 0.55)), ("Si", (0.15, 0.05, 0.95))])
    atoms, _notes = read("calcite_R_shift")
    assert len(atoms) == 10 and same_atoms(ase_atoms(atoms), truth("calcite_R_shift")[1])


def test_the_center_rule_leaves_other_files_as_they_were():
    """A centrosymmetric file with its center on the origin, and a two-origin group in each choice, go
    to ase as the block that was parsed."""
    from ase.io.cif import parse_cif
    from mace.utils import cif_symbols
    for name in ("pnma_std_ops", "pbnm_ops", "p21n_ops", "c2c_mb2", "calcite_H_ops", "spinel_o1_ops",
                 "spinel_o2_ops"):
        for block in parse_cif(str(DATA / f"{name}.cif")):
            assert cif_symbols.normalize_block(block) is block, name


# ------------------------------------------------------------------ a loop that holds only x,y,z
SOC = Path(__file__).parent / "data" / "hpcc_116" / "soc" / "cif"


@pytest.mark.parametrize("name, number, count, symbol, why", [
    # W.cif: I m -3 m, W at 2a: 2 atoms; the listed atom alone is a simple cubic cell (No. 221)
    ("W", 229, 2, "I m -3 m", "S1: site 2a"),
    # CsPbI3.cif: P m -3 m, Pb 1a, I 3d, Cs 1b: 5 atoms; the three listed atoms have No. 123
    ("CsPbI3", 221, 5, "P m -3 m", "S1: 1a + 3d + 1b"),
    # HgTe.cif: F -4 3 m, Hg 4a, Te 4c: 8 atoms; the two listed atoms have No. 160
    ("HgTe", 216, 8, "F -4 3 m", "S1: 4a + 4c"),
    # Bi.cif: R -3 m on hexagonal axes, Bi 6c: 6 atoms; the listed atom alone has No. 191
    ("Bi", 166, 6, "R -3 m", "S1: 6c"),
])
def test_a_named_group_with_an_identity_only_loop_is_read_by_what_the_atoms_fit(name, number, count, symbol, why):
    """The file names a group and lists only x,y,z. As the asymmetric unit the atoms have the named
    group; as the complete cell they do not: they are read as the asymmetric unit, with one line. The
    1.1.6 converter wrote these decks so (tests/data/hpcc_116/soc/*_soc.d12, run on HPCC)."""
    from mace.utils import cif_symbols
    cif_symbols.notes()
    atoms = cif_symbols.read_cif(SOC / f"{name}.cif")
    assert len(atoms) == count, why
    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    assert spglib.get_symmetry_dataset(cell, symprec=1e-5).number == number
    assert cif_symbols.notes() == [f"this file names {symbol} but lists only the identity operator: the atoms "
                                   f"are read as the asymmetric unit ({count} atoms in the cell)"]


def test_an_identity_only_loop_over_the_complete_cell_is_left_alone():
    """n5_noise lists all 20 atoms of the P n m a cell (with 2e-4 noise) under x,y,z: the complete cell
    has the group and the expansion adds no atom: the block goes to ase unchanged, silently. So does a
    slab file that names P 6 m m while its atoms, all in one plane, have the higher P 6/m m m."""
    from ase.io.cif import CIFBlock, parse_cif
    from mace.utils import cif_symbols
    cif_symbols.notes()
    for block in parse_cif(str(DATA / "n5_noise.cif")):
        assert cif_symbols.normalize_block(block) is block
    layer = CIFBlock("layer", {"_cell_length_a": 2.5, "_cell_length_b": 2.5, "_cell_length_c": 20.0,
                               "_cell_angle_alpha": 90.0, "_cell_angle_beta": 90.0, "_cell_angle_gamma": 120.0,
                               "_symmetry_int_tables_number": 183, "_symmetry_space_group_name_h-m": "P 6 m m",
                               "_symmetry_equiv_pos_as_xyz": ["x,y,z"],
                               "_atom_site_type_symbol": ["C", "C"], "_atom_site_fract_x": [1 / 3, 2 / 3],
                               "_atom_site_fract_y": [2 / 3, 1 / 3], "_atom_site_fract_z": [0.5, 0.5]})
    assert cif_symbols.normalize_block(layer) is layer
    assert cif_symbols.notes() == []


def test_an_identity_only_loop_that_fits_neither_reading_is_read_as_before():
    """identity_neither: the P b n m records under "P n m a" and x,y,z. As the asymmetric unit of
    P n m a two atoms are 0.43 Angstrom apart; as the cell the four atoms have no symmetry. The loop is
    what the file says: the four listed atoms and nothing else (ase alone added -x,-y,-z copies, as its
    table for No. 62 has the inversion at the origin: 7 atoms), with a line that names their group."""
    atoms, notes = read("identity_neither")
    assert len(atoms) == 4
    assert notes == ["this file names P n m a (No. 62) but lists only the identity operator and its atoms have "
                     "No. 1: read as the complete cell (4 atoms)"]


# ------------------------------------------------------------------ 5. one reader, three routes
ROUTE_FILES = ["pbnm_noops", "p21n_noops", "i2a_noops", "calcite_R_noops"]


@pytest.mark.parametrize("name", ROUTE_FILES)
def test_the_gui_the_code_converters_and_preopt_read_the_same_atoms(name):
    from mace.codes import cli
    from mace.gui import structures
    from mace.preopt import cli as preopt
    path = DATA / f"{name}.cif"
    want = truth(EXPECTED[name]["truth"])[1]
    payload = structures.read_cif(path)
    assert len(payload["numbers"]) == len(want)
    assert same_atoms(ase_atoms(cli._read_cif(path)), want)
    assert same_atoms(ase_atoms(preopt.read_input(path)[0]), want)


@pytest.mark.parametrize("name", ["pbnm_nosymbol", "p21n_90", "c4mmm_noops"])
def test_the_three_routes_raise_the_reader_s_sentence(name):
    from mace.codes import cli
    from mace.gui import structures
    from mace.preopt import cli as preopt
    path = DATA / f"{name}.cif"
    for call in (structures.read_cif, cli._read_cif, preopt.read_input):
        with pytest.raises((ValueError, cli._Refused)) as err:      # the code converters' own refusal type
            call(path)
        assert EXPECTED[name]["refusal"] in str(err.value)


def test_the_line_is_said_once_on_stderr(capsys):
    from mace.utils import cif_symbols, folder_settings
    folder_settings._said.discard("no symmetry operators in the file: read as P b n m (from its symbol 'P b n m')")
    read("pbnm_noops")
    cif_symbols.read_cif(DATA / "pbnm_noops.cif")
    err = capsys.readouterr().err
    assert err.count("MACE: no symmetry operators in the file: read as P b n m (from its symbol 'P b n m')") == 1


def test_without_spglib_nothing_is_checked_and_the_symbol_is_named(monkeypatch):
    """spglib hidden: today's atoms (the standard expansion: 28 for the P b n m records) and one line
    when the symbol is not the standard one of its number."""
    import builtins
    import sys
    from mace.utils import cif_symbols
    real = builtins.__import__

    def hidden(name, *args, **kwargs):
        if name == "spglib" or name.startswith("spglib."):
            raise ImportError("spglib is hidden for this test")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", hidden)
    monkeypatch.delitem(sys.modules, "spglib", raising=False)
    cif_symbols.notes()
    assert len(cif_symbols.read_cif(DATA / "pbnm_noops.cif")) == 28
    assert cif_symbols.notes() == ["P b n m: the setting was not checked (spglib is missing)"]
    assert len(cif_symbols.read_cif(DATA / "pnma_std_noops.cif")) == 20
    assert cif_symbols.notes() == []


# ------------------------------------------------------------------ the space-group table read by two threads at once
_TWO_THREADS = """
import json, threading
import spglib
from mace.utils import setting
first, release = threading.Event(), threading.Event()
real = spglib.get_spacegroup_type
holder = []

def held(hall):                           # the first thread stops after its first entries
    if threading.current_thread() is holder[0] and hall == 2:
        first.set()
        release.wait(60)
    return real(hall)

spglib.get_spacegroup_type = held
got = {}
a = threading.Thread(target=lambda: got.__setitem__("a", setting.hall_settings(225)))
holder.append(a)
a.start()
first.wait(60)
got["b"] = setting.hall_settings(225)     # a second thread (a request of the GUI server) reads meanwhile
release.set()
a.join(60)
print(json.dumps(got))
"""


def test_a_second_thread_never_reads_a_part_of_the_space_group_table():
    """Two CIFs read at once (the GUI server's request threads) build the space-group table at the same time: the
    second never sees the first one's part of it (Fm-3m had no entry: IndexError, the route's 500)."""
    import subprocess
    import sys
    from helpers import REPO_ROOT, minimal_env
    p = subprocess.run([sys.executable, "-c", _TWO_THREADS], cwd=str(REPO_ROOT), env=minimal_env(),
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    # No. 225's standard setting: F m -3 m, Hall symbol -F 4 2 3 (International Tables A; Hall 1981)
    assert got["b"] and got["b"] == got["a"] and got["a"][0][2:] == ["F m -3 m", "-F 4 2 3"], got
