"""mace.core.names: run names for inputs that share a name.

Every input of a request runs under a name of its own; a name only one input has is unchanged; the part
added to a shared name reads back through every file name a route builds on it (FORMS); copies are noted,
never folded; a folder the rule writes keeps a record of which input wrote each file.
"""
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from mace.core import names as N
from mace.core import naming

REPO = Path(__file__).resolve().parents[1]


def _plan(root, rels, **kw):
    return N.plan([str(root / r) for r in rels], **kw)


def _runs(plan, root):
    return {os.path.relpath(r.path, root): r.run_name for r in plan.rows}


def _touch(root, rel, data=None):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if data is not None else ("data of " + rel).encode())
    return p


@pytest.fixture
def plain_tmp(tmp_path, monkeypatch):
    """tmp_path as a folder the user named: the temporary folder is elsewhere and no stage is set."""
    other = tmp_path / "systmp"
    other.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(other))
    monkeypatch.delenv(N.STAGE_ENV, raising=False)
    work = tmp_path / "work"
    work.mkdir()
    return work


# --- row 1: the key and the groups -------------------------------------------------------------------

def test_a_name_of_its_own_is_unchanged(tmp_path):
    plan = _plan(tmp_path, ["x/NiO.cif"])
    assert _runs(plan, tmp_path) == {"x/NiO.cif": "NiO"}
    assert plan.acted is False
    assert plan.rows[0].why == ""


def test_two_folders_of_one_name_each_get_their_folder(tmp_path):
    plan = _plan(tmp_path, ["rocksalt/NiO.cif", "highP/NiO.cif", "MgO.cif"])
    assert _runs(plan, tmp_path) == {"rocksalt/NiO.cif": "NiO_rocksalt", "highP/NiO.cif": "NiO_highP",
                                     "MgO.cif": "MgO"}
    assert plan.acted is True


def test_names_that_differ_only_in_case_are_one_name(tmp_path):
    plan = _plan(tmp_path, ["a/nio.cif", "b/NiO.cif"])
    assert _runs(plan, tmp_path) == {"a/nio.cif": "nio_a", "b/NiO.cif": "NiO_b"}


def test_a_file_target_keys_by_the_stem_and_does_not_act(tmp_path):
    plan = _plan(tmp_path, ["NiO_opt.out", "NiO_sp.out"], key=N.stem)
    assert plan.acted is False
    assert _runs(plan, tmp_path) == {"NiO_opt.out": "NiO_opt", "NiO_sp.out": "NiO_sp"}


def test_a_material_target_puts_the_same_two_in_one_group(tmp_path):
    plan = _plan(tmp_path, ["NiO_opt.out", "NiO_sp.out"])
    assert plan.acted is True
    assert {r.key for r in plan.rows} == {"nio"}


def test_fold_takes_one_unicode_form_and_no_case():
    decomposed, composed = "NíO", "NíO"
    assert decomposed != composed
    assert N.fold(decomposed) == N.fold(composed) == N.fold("NÍO")


def test_two_unicode_forms_of_one_name_are_one_group(tmp_path):
    plan = _plan(tmp_path, ["a/NíO.cif", "b/NíO.cif"])
    assert plan.acted is True
    assert len({r.run_name for r in plan.rows}) == 2


@pytest.mark.parametrize("rels", [
    ["rocksalt/NiO.cif", "highP/NiO.cif", "MgO.cif"],
    ["a/nio.cif", "b/NiO.cif", "c/NIO.cif"],
    ["A/x/NiO.cif", "A/y/NiO.cif", "B/x/NiO.cif", "NiO_A.cif"],
    ["d/NiO_bulk.cif", "d/NiO_slab.cif", "e/NiO.cif"],
])
def test_every_order_of_the_inputs_gives_the_same_names(tmp_path, rels):
    want = _runs(_plan(tmp_path, rels), tmp_path)
    for order in itertools.permutations(rels):
        assert _runs(_plan(tmp_path, list(order)), tmp_path) == want


# --- row 2: the part that tells a member apart --------------------------------------------------------

def test_the_nearest_folder_that_differs(tmp_path):
    assert _runs(_plan(tmp_path, ["A/x/NiO.cif", "B/x/NiO.cif"]), tmp_path) == {
        "A/x/NiO.cif": "NiO_A", "B/x/NiO.cif": "NiO_B"}


def test_a_member_in_the_common_folder_takes_that_folder_name(tmp_path):
    assert _runs(_plan(tmp_path, ["proj/NiO.cif", "proj/sub/NiO.cif"]), tmp_path) == {
        "proj/NiO.cif": "NiO_proj", "proj/sub/NiO.cif": "NiO_sub"}


def test_the_next_folder_up_is_added_for_the_whole_group(tmp_path):
    assert _runs(_plan(tmp_path, ["A/x/NiO.cif", "A/y/NiO.cif", "B/x/NiO.cif"]), tmp_path) == {
        "A/x/NiO.cif": "NiO_A-x", "A/y/NiO.cif": "NiO_A-y", "B/x/NiO.cif": "NiO_B-x"}


HASH = re.compile(r"NiO_s[0-9a-f]{6}")


def test_folders_that_clean_to_one_part_take_the_hash_form(tmp_path):
    runs = _runs(_plan(tmp_path, ["my run/NiO.cif", "my-run/NiO.cif"]), tmp_path)
    assert len(set(runs.values())) == 2 and all(HASH.fullmatch(v) for v in runs.values())


def test_two_non_ascii_folders_get_two_names(tmp_path):
    runs = _runs(_plan(tmp_path, ["Ä/NiO.cif", "Ö/NiO.cif"]), tmp_path)
    assert len(set(runs.values())) == 2


def test_a_hidden_folder_gives_no_part_that_starts_with_a_hyphen(tmp_path):
    runs = _runs(_plan(tmp_path, [".hidden/NiO.cif", "open/NiO.cif"]), tmp_path)
    assert runs == {".hidden/NiO.cif": "NiO_hidden", "open/NiO.cif": "NiO_open"}


def test_a_long_folder_gives_a_part_of_at_most_32_characters(tmp_path):
    runs = _runs(_plan(tmp_path, ["f" * 60 + "/NiO.cif", "g/NiO.cif"]), tmp_path)
    assert len(runs["f" * 60 + "/NiO.cif"]) - len("NiO_") <= 32


def test_two_stems_in_one_folder_differ_by_the_rest_of_the_file_name(tmp_path):
    assert _runs(_plan(tmp_path, ["d/NiO_bulk.cif", "d/NiO_slab.cif"]), tmp_path) == {
        "d/NiO_bulk.cif": "NiO-bulk", "d/NiO_slab.cif": "NiO-slab"}


def test_two_long_deck_names_differ_by_the_tokens_that_differ(tmp_path):
    a = "d/NiO_BULK_OPTGEOM_symm_PBE-D3_POB-TZVP.d12"
    b = "d/NiO_BULK_OPTGEOM_symm_HSE06-D3_POB-TZVP.d12"
    assert _runs(_plan(tmp_path, [a, b]), tmp_path) == {a: "NiO-PBE-D3", b: "NiO-HSE06-D3"}


def test_one_stem_with_two_suffixes_differs_by_the_suffix(tmp_path):
    assert _runs(_plan(tmp_path, ["d/NiO.cif", "d/NiO.mcif"]), tmp_path) == {
        "d/NiO.cif": "NiO_cif", "d/NiO.mcif": "NiO_mcif"}


def test_a_file_target_adds_the_part_to_the_stem(tmp_path):
    assert _runs(_plan(tmp_path, ["A/NiO_sp.out", "B/NiO_sp.out"], key=N.stem), tmp_path) == {
        "A/NiO_sp.out": "NiO_sp_A", "B/NiO_sp.out": "NiO_sp_B"}


# --- row 3: the read-back through every file-name form ------------------------------------------------

# the 59 words of the 118 measured that the id rule cuts when joined with "_", then plausible folder words
MEASURED = ("bulk slab sp opt band doss freq pbe pbe0 hse06 b3lyp scan blyp bp86 d3 pbe-d3 Nd3 Cd3As2 tz dz sz "
            "symm crystal molecule polymer optgeom tzvp pob dzvp def2-tzvp phonon elastic eos qha cphf tau charge "
            "potential chgpot transport coop xfac spolbp orbitals phonopy b3lyp-d3 "
            "A B C rocksalt highP lowP zincblende wurtzite fcc bcc hcp run1 run2 v2 old new test tests final copy "
            "backup 2024-01-01 300K 0GPa 10GPa strained relaxed vacancy dopant surface 001 110 111 monolayer "
            "bilayer chain cluster gamma alpha beta AFM FM NM afm1 conv prim super2x2 x y z data inputs outputs "
            "decks cifs structures project projB results mp-19009 icsd-12345 cod NiO MgO hse pbe-sol r2scan "
            "nvt npt md dft hf").split()


def _words(n=2000, seed=11):
    words = list(MEASURED)
    words += list(naming.CALC_WORDS) + [w + "2" for w in naming.CALC_WORDS] + [w.upper() for w in naming.CALC_WORDS]
    words += sorted(naming.CLASS_TOKENS) + sorted(naming.CODE_VOCAB) + sorted(naming.BASIS_TOKENS)
    words += sorted(naming.FF_METHODS) + sorted(naming.RESERVED_CODE_TOKENS)
    words += ["nvt300K", "npt300K1bar", "nve", "nph", "muvt", "osm", "nvt300K-metad", "train", "charge+potential"]
    words += ["SP", "FREQ", "BAND", "DOSS", "BULK", "OPTGEOM", "CRYSTAL", "SLAB", "POLYMER", "MOLECULE", "SYMM",
              "TZ", "DZ", "SZ", "PBE", "B3LYP", "HSE06", "PBE0", "SCAN", "BLYP", "BP86", "POB-TZVP-REV2", "DZVP",
              "PBE-D3", "phonon_band", "phonon_dos", "optimized", ".final", "f1", "f24", "s1d3abc", "ad3x"]
    rng = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_. "
    seen = {N.fold(w) for w in words}
    words = list(dict.fromkeys(words))
    while len(words) < n:
        w = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))).strip()
        if w and w not in (".", "..") and "/" not in w and N.fold(w) not in seen:
            seen.add(N.fold(w))
            words.append(w)
    return words[:n]


def _independent(run_name):
    """A few of the forms, read with the id rule itself: what a route reads back."""
    out = [run_name, run_name + "_opt", run_name + "_band", run_name + "_phonon_band", run_name + "_sp2_f24",
           run_name + "_BULK_OPTGEOM_symm_PBE-D3_POB-TZVP-REV2"]
    if naming.MATERIAL_RE.fullmatch(run_name):
        out.append(run_name + "_dft_qe_sp_PBE_f3")
    return out


@pytest.mark.parametrize("stem_", ["NiO", "1_dia", "test3-RCSR-ums", "Li0.5CoO2"])
def test_every_run_name_reads_back_for_2000_folder_words(tmp_path, monkeypatch, stem_):
    from mace.database.materials import create_material_id_from_file as rule
    words = _words()
    assert len(words) == 2000
    checked = {}
    real = N.passes

    def spy(run_name, part=None, *, material=True):
        if (run_name, part) not in checked:          # passes is pure: the partner's verdict is reused
            checked[(run_name, part)] = real(run_name, part, material=material)
        return checked[(run_name, part)]

    monkeypatch.setattr(N, "passes", spy)
    forms = {"_": 0, "-": 0, "hash": 0}
    for w in words:
        # each word beside one partner folder, so that each word is tried with "_" on its own
        rels = [w + "/" + stem_ + ".cif", "partner9/" + stem_ + ".cif"]
        plan = _plan(tmp_path, rels)
        assert len(plan.rows) == 2
        assert len({N.fold(r.run_name) for r in plan.rows}) == 2
        r = plan.by_path[str((tmp_path / rels[0]).resolve())]
        part = r.run_name[len(stem_) + 1:]
        assert r.run_name[len(stem_)] in "_-" and part
        assert checked.get((r.run_name, part)) is True, (rels, r.run_name)
        for form in _independent(r.run_name):
            assert rule(form + ".out") == r.run_name, (rels, form)
        forms["hash" if re.fullmatch(r"s[0-9a-f]{6}(-\d+)?", part) and r.run_name[len(stem_)] == "_"
              else r.run_name[len(stem_)]] += 1
    assert sum(forms.values()) == 2000
    print(stem_, forms)


def test_every_form_reads_back_a_plain_name():
    for stem_ in ("NiO", "1_dia", "test3-RCSR-ums", "Li0.5CoO2"):
        assert N._read_as(stem_) is None


def test_forms_hold_the_branch_forms_of_every_step_type_and_the_grammar():
    from mace.core.calc_types import kinds
    built = {f.build("X") for f in N.FORMS}
    for k in kinds(domains={"electronic"}):
        for i in range(1, 25):
            assert "X_%s_f%d" % (k.name.lower(), i) in built
    assert "X_dft_qe_sp_PBE_pdnc04_f24" in built
    assert {"X", "X_opt", "X_sp", "X_sp2", "X_band", "X_doss", "X_freq", "X_phonon_band", "X_opt_optimized"} <= built


def test_a_slab_and_a_bulk_folder_give_the_hyphen_form(tmp_path):
    assert _runs(_plan(tmp_path, ["slab/NiO.cif", "bulk/NiO.cif"]), tmp_path) == {
        "slab/NiO.cif": "NiO-slab", "bulk/NiO.cif": "NiO-bulk"}


def test_a_stem_with_an_underscore_and_a_d3_folder_takes_the_hash_form(tmp_path):
    runs = _runs(_plan(tmp_path, ["d3/1_dia.cif", "x/1_dia.cif"]), tmp_path)
    assert re.fullmatch(r"1_dia_s[0-9a-f]{6}", runs["d3/1_dia.cif"])


def test_a_run_name_reads_back_through_both_branch_forms():
    assert N.name("NiO_A_sp_f2.d12") == "NiO_A"
    assert N.name("NiO_A_dft_qe_sp_PBE_f2.pwi") == "NiO_A"


def test_the_batch_example_reads_back_in_the_hyphen_form(tmp_path):
    rels = ["slab/NiO.cif", "bulk/NiO.cif", "pbe/NiO.cif", "pbe/MgO.cif", "hse/NiO.cif", "hse/MgO.cif"]
    plan = _plan(tmp_path, rels)
    assert [(os.path.relpath(r.path, tmp_path), r.run_name, r.why) for r in plan.rows] == [
        ("hse/MgO.cif", "MgO-hse", "2 files are named MgO: each gets its folder"),
        ("pbe/MgO.cif", "MgO-pbe", "2 files are named MgO: each gets its folder"),
        ("bulk/NiO.cif", "NiO-bulk", "4 files are named NiO: each gets its folder"),
        ("hse/NiO.cif", "NiO-hse", "4 files are named NiO: each gets its folder"),
        ("pbe/NiO.cif", "NiO-pbe", "4 files are named NiO: each gets its folder"),
        ("slab/NiO.cif", "NiO-slab", "4 files are named NiO: each gets its folder")]


# --- row 4: the hash form, clashes across groups, the length -------------------------------------------

def test_two_identical_files_in_folders_that_clean_alike_get_two_names(tmp_path):
    for rel in ("my run/NiO.cif", "my-run/NiO.cif"):
        _touch(tmp_path, rel, b"same bytes\n")
    runs = _runs(_plan(tmp_path, ["my run/NiO.cif", "my-run/NiO.cif"]), tmp_path)
    assert len(set(runs.values())) == 2


def test_the_same_tree_under_another_root_gives_the_same_names(tmp_path):
    rels = ["my run/NiO.cif", "my-run/NiO.cif", "A/x/NiO.cif"]
    for root in ("one", "two/deeper"):
        for rel in rels:
            _touch(tmp_path / root, rel, b"same bytes\n")
    assert _runs(_plan(tmp_path / "one", rels), tmp_path / "one") == \
        _runs(_plan(tmp_path / "two/deeper", rels), tmp_path / "two/deeper")


def test_a_digest_window_holding_d3_is_skipped(tmp_path):
    for i in range(5000):
        data = b"content %d\n" % i
        digest = hashlib.sha256(data + b"\0" + b"my run/NiO.cif").hexdigest()
        if "d3" in digest[:6]:
            break
    else:
        pytest.fail("no content found")
    for rel in ("my run/NiO.cif", "my-run/NiO.cif"):
        _touch(tmp_path, rel, data)
    got = _runs(_plan(tmp_path, ["my run/NiO.cif", "my-run/NiO.cif"]), tmp_path)["my run/NiO.cif"]
    k = next(i for i in range(len(digest) - 5) if "d3" not in digest[i:i + 6].lower())
    assert got == "NiO_s" + digest[k:k + 6]


def test_a_derived_name_never_meets_another_inputs_name(tmp_path):
    runs = _runs(_plan(tmp_path, ["A/NiO.cif", "B/NiO.cif", "NiO_A.cif"]), tmp_path)
    assert len({N.fold(v) for v in runs.values()}) == 3
    assert runs["NiO_A.cif"] == "NiO_A"


def test_a_name_the_target_holds_is_never_given(tmp_path):
    runs = _runs(_plan(tmp_path, ["A/NiO.cif", "B/NiO.cif"], taken={"NiO_A"}), tmp_path)
    assert runs["B/NiO.cif"] == "NiO_B" and HASH.fullmatch(runs["A/NiO.cif"])


def test_the_part_is_cut_so_that_the_longest_form_fits(tmp_path):
    long_name = "a" * 150
    deck = long_name + "_BULK_OPTGEOM_symm_PBE-D3_POB-TZVP"
    deck += "x" * (200 - len(deck))
    assert len(deck) == 200 and N.name(deck + ".d12") == long_name
    plan = _plan(tmp_path, ["f" * 80 + "/" + deck + ".d12", "g" * 80 + "/" + deck + ".d12"])
    for r in plan.rows:
        part = r.run_name[len(long_name) + 1:]
        assert 0 < len(part) < 32
        for f in N.FORMS:
            assert len(f.build(r.run_name).encode()) + N.EXT_ROOM <= 255


def test_a_name_too_long_for_its_own_forms_still_ends(tmp_path):
    runs = _runs(_plan(tmp_path, ["f/" + "a" * 200 + ".cif", "g/" + "a" * 200 + ".cif"]), tmp_path)
    assert len(set(runs.values())) == 2


# --- row 5: names given by the user --------------------------------------------------------------------

def test_a_given_name_that_reads_as_another_material_is_refused(tmp_path):
    p = str(tmp_path / "B/NiO.cif")
    with pytest.raises(ValueError) as exc:
        N.plan([p, str(tmp_path / "A/NiO.cif")], explicit={p: "NiO_slab"})
    assert str(exc.value) == 'the name "NiO_slab" would be read as the material "NiO"; choose another'


def test_two_inputs_given_one_name_are_refused(tmp_path):
    a, b = str(tmp_path / "A/NiO.cif"), str(tmp_path / "B/NiO.cif")
    with pytest.raises(ValueError, match="two inputs are named"):
        N.plan([a, b], explicit={a: "NiO-x", b: "nio-X"})
    with pytest.raises(ValueError, match="two inputs are named"):
        N.parse_names([a + "=NiO-x", b + "=nio-X"], [a, b])


def test_a_given_name_is_shown_as_named_by_you(tmp_path):
    a, b = str(tmp_path / "A/NiO.cif"), str(tmp_path / "B/NiO.cif")
    plan = N.plan([a, b], explicit={b: "NiO-highP"})
    assert _runs(plan, tmp_path) == {"A/NiO.cif": "NiO", "B/NiO.cif": "NiO-highP"}
    assert any(line.split()[-3:] == ["named", "by", "you"] for line in N.table(plan, relative_to=tmp_path))


def test_parse_names_reads_file_equals_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = ["A/NiO.cif", "B/NiO.cif"]
    assert N.parse_names(["B/NiO.cif=NiO_highP"], files) == {str((tmp_path / "B/NiO.cif").resolve()): "NiO_highP"}
    with pytest.raises(ValueError, match='"B/NiO.cif" is not FILE=NAME'):
        N.parse_names(["B/NiO.cif"], files)
    with pytest.raises(ValueError, match="C/NiO.cif is not one of the inputs"):
        N.parse_names(["C/NiO.cif=x"], files)
    with pytest.raises(ValueError, match="B/NiO.cif is named twice"):
        N.parse_names(["B/NiO.cif=x", "B/NiO.cif=y"], files)


def test_a_given_name_another_input_owns_in_the_target_is_refused(plain_tmp):
    a, b = _touch(plain_tmp, "A/NiO.cif"), _touch(plain_tmp, "B/NiO.cif")
    out = plain_tmp / "out"
    out.mkdir()
    assert N.record.write(out, {"NiO-x.cif": a}) is None
    owners = {"NiO-x": N.record.read(out)["NiO-x.cif"]}
    with pytest.raises(ValueError, match='belongs to'):
        N.plan([str(b)], explicit={str(b): "NiO-x"}, taken={"NiO-x"}, owners=owners)
    assert N.plan([str(a)], explicit={str(a): "NiO-x"}, taken={"NiO-x"}, owners=owners).rows[0].run_name == "NiO-x"


# --- row 6: copies are noted, never folded ------------------------------------------------------------

def test_copies_both_run_and_the_later_one_is_noted(tmp_path):
    for rel in ("rocksalt/NiO.cif", "copy/NiO.cif"):
        _touch(tmp_path, rel, b"one structure\n")
    plan = _plan(tmp_path, ["rocksalt/NiO.cif", "copy/NiO.cif"])
    assert len(plan.rows) == 2
    got = {os.path.relpath(r.path, tmp_path): r for r in plan.rows}
    assert got["copy/NiO.cif"].identical_to is None
    assert got["rocksalt/NiO.cif"].identical_to == str(tmp_path / "copy/NiO.cif")
    lines = N.table(plan, relative_to=tmp_path)
    assert "  rocksalt/NiO.cif   NiO_rocksalt   2 files are named NiO: each gets its folder; " \
           "identical to copy/NiO.cif" in lines


def test_same_input_compares_bytes(tmp_path):
    a, b, c = _touch(tmp_path, "a.cif", b"x\n"), _touch(tmp_path, "b.cif", b"x\n"), _touch(tmp_path, "c.cif", b"y\n")
    assert N.same_input(a, b) and not N.same_input(a, c) and not N.same_input(a, tmp_path / "missing")


# --- row 7: a taken name, the folder record, the stage, the table ---------------------------------------

def test_two_studies_of_one_material_named_by_the_caller_get_their_folders(tmp_path):
    a, b = str(tmp_path / "A/study.json"), str(tmp_path / "B/study.json")
    plan = N.plan([a, b], named={a: "NiO", b: "NiO"})
    assert _runs(plan, tmp_path) == {"A/study.json": "NiO_A", "B/study.json": "NiO_B"}
    assert {r.why for r in plan.rows} == {"2 files are named NiO: each gets its folder"}


def test_a_studys_own_files_are_never_renamed(tmp_path):
    a, b = str(tmp_path / "s/AFM1/NiO.cif"), str(tmp_path / "s/AFM2/NiO.cif")
    plan = N.plan([a, b], studies=[a, b])
    assert {r.run_name for r in plan.rows} == {"NiO"} and plan.acted is False


def test_run_name_asks_the_plan_then_the_rule(tmp_path):
    assert N.run_name({}, "x/NiO.cif") == "NiO"
    p = tmp_path / "x/NiO.cif"
    assert N.run_name({str(p.resolve()): "NiO_x"}, p) == "NiO_x"


def test_the_workflow_example_as_printed(tmp_path):
    plan = _plan(tmp_path, ["rocksalt/NiO.cif", "highP/NiO.cif", "MgO.cif"])
    assert N.table(plan, relative_to=tmp_path) == [
        "Inputs: 3 files.",
        "  File               Runs as        Why",
        "  MgO.cif            MgO",
        "  highP/NiO.cif      NiO_highP      2 files are named NiO: each gets its folder",
        "  rocksalt/NiO.cif   NiO_rocksalt   2 files are named NiO: each gets its folder"]
    assert N.rows(plan)[1] == {"file": str(tmp_path / "highP/NiO.cif"), "name": "NiO", "runs_as": "NiO_highP",
                               "why": "2 files are named NiO: each gets its folder", "identical_to": None}


def test_one_file_is_counted_as_one():
    assert N.table(N.plan(["NiO.cif"]))[0] == "Inputs: 1 file."


def test_into_an_empty_target_both_get_their_folders(tmp_path):
    assert set(_runs(_plan(tmp_path, ["A/NiO.cif", "B/NiO.cif"]), tmp_path).values()) == {"NiO_A", "NiO_B"}


def test_the_recorded_owner_keeps_its_name(plain_tmp):
    a, b = _touch(plain_tmp, "A/NiO.cif"), _touch(plain_tmp, "B/NiO.cif")
    out = plain_tmp / "cifs"
    out.mkdir()
    assert N.record.write(out, {"NiO.cif": a}) is None
    owners = {"NiO": N.record.read(out)["NiO.cif"]}
    plan = N.plan([str(a), str(b)], taken={"NiO"}, owners=owners)
    assert _runs(plan, plain_tmp) == {"A/NiO.cif": "NiO", "B/NiO.cif": "NiO_B"}
    alone = N.plan([str(b)], taken={"NiO"}, owners=owners)
    assert alone.rows[0].run_name != "NiO" and alone.acted


def test_an_unrecorded_name_kept_apart_from_two_inputs(plain_tmp):
    a, b = _touch(plain_tmp, "A/NiO.cif"), _touch(plain_tmp, "B/NiO.cif")
    plan = N.plan([str(a), str(b)], taken={"NiO"}, written={"NiO"})
    assert _runs(plan, plain_tmp) == {"A/NiO.cif": "NiO_A", "B/NiO.cif": "NiO_B"}


def test_an_unrecorded_name_is_replaced_by_one_input_as_before(plain_tmp):
    a = _touch(plain_tmp, "A/NiO.cif")
    plan = N.plan([str(a)], taken={"NiO"}, written={"NiO"})
    assert plan.rows[0].run_name == "NiO" and plan.acted is False


def test_a_record_moved_with_its_sources_still_names_the_owner(plain_tmp):
    a = _touch(plain_tmp, "proj/A/NiO.cif")
    (plain_tmp / "proj/cifs").mkdir()
    assert N.record.write(plain_tmp / "proj/cifs", {"NiO.cif": a}) is None
    stored = json.loads((plain_tmp / "proj/cifs" / N.RECORD_FILE).read_text())
    assert stored["names"]["NiO.cif"]["source"] == "../A/NiO.cif"
    shutil.copytree(plain_tmp / "proj", plain_tmp / "moved/proj")
    (plain_tmp / "moved/proj/A/NiO.cif").write_bytes(b"edited since\n")
    assert N.record.owner(plain_tmp / "moved/proj/cifs", "NiO.cif", plain_tmp / "moved/proj/A/NiO.cif") is True
    assert N.record.owner(plain_tmp / "moved/proj/cifs", "NiO.cif", _touch(plain_tmp, "B/NiO.cif")) is False
    assert N.record.owner(plain_tmp / "moved/proj/cifs", "MgO.cif", a) is None


def test_a_copy_with_the_stored_bytes_owns_the_entry(plain_tmp):
    a = _touch(plain_tmp, "A/NiO.cif", b"bytes\n")
    (plain_tmp / "out").mkdir()
    N.record.write(plain_tmp / "out", {"NiO.cif": a})
    assert N.record.owner(plain_tmp / "out", "NiO.cif", _touch(plain_tmp, "elsewhere/x.cif", b"bytes\n")) is True


WRITER = r"""
import sys
from mace.core import names
folder, tag = sys.argv[1], sys.argv[2]
for i in range(20):
    note = names.record.write(folder, {"%s%d.cif" % (tag, i): sys.argv[3]})
    assert note is None, note
"""


def test_two_processes_write_one_record_under_the_lock(plain_tmp, tmp_path):
    out = plain_tmp / "out"
    out.mkdir()
    src = _touch(plain_tmp, "A/NiO.cif")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", N.STAGE_ENV)}
    env["TMPDIR"] = str(tmp_path / "systmp")
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, str(out), tag, str(src)], cwd=str(REPO), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) for tag in ("a", "b")]
    for p in procs:
        _, err = p.communicate(timeout=300)
        assert p.returncode == 0, err.decode()
    data = json.loads((out / N.RECORD_FILE).read_text())
    assert data["schema"] == "mace.names/1"
    assert set(data["names"]) == {"%s%d.cif" % (t, i) for t in "ab" for i in range(20)}


def test_a_record_that_cannot_be_written_is_a_note(plain_tmp):
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only folder")
    out = plain_tmp / "ro"
    out.mkdir()
    src = _touch(plain_tmp, "A/NiO.cif")
    out.chmod(0o555)
    try:
        note = N.record.write(out, {"NiO.cif": src})
    finally:
        out.chmod(0o755)
    assert note.startswith("Note: MACE could not keep its record of names in ")
    assert not (out / N.RECORD_FILE).exists()


def test_an_invalid_record_is_kept_and_not_used(plain_tmp):
    out = plain_tmp / "out"
    out.mkdir()
    (out / N.RECORD_FILE).write_text('{"schema": "other"}\n')
    assert N.record.read(out) == N.record.INVALID
    assert N.record.write(out, {"NiO.cif": _touch(plain_tmp, "A/NiO.cif")}).startswith("Note: ")
    assert (out / N.RECORD_FILE).read_text() == '{"schema": "other"}\n'
    assert N.record.owner(out, "NiO.cif", plain_tmp / "A/NiO.cif") is None


def test_stages(plain_tmp, monkeypatch):
    assert N.is_stage(plain_tmp / ".mace-decks-x")
    assert not N.is_stage(plain_tmp / "decks")
    monkeypatch.setattr(tempfile, "tempdir", str(plain_tmp))
    assert not N.is_stage(plain_tmp / "decks") and N.is_stage(plain_tmp / "mace_gui_deck_x" / "decks")
    monkeypatch.setattr(tempfile, "tempdir", str(plain_tmp.parent / "systmp"))
    monkeypatch.setenv(N.STAGE_ENV, "1")
    assert N.is_stage(plain_tmp / "decks")


def test_no_record_is_written_in_a_stage(plain_tmp, monkeypatch):
    src = _touch(plain_tmp, "A/NiO.cif")
    stage = plain_tmp / ".mace-decks-x"
    stage.mkdir()
    assert N.record.write(stage, {"NiO.cif": src}) is None
    monkeypatch.setenv(N.STAGE_ENV, "1")
    (plain_tmp / "out").mkdir()
    assert N.record.write(plain_tmp / "out", {"NiO.cif": src}) is None
    assert not (stage / N.RECORD_FILE).exists() and not (plain_tmp / "out" / N.RECORD_FILE).exists()


def test_the_module_imports_no_heavy_package():
    code = ("import sys, mace.core.names; bad = [m for m in ('ase', 'numpy', 'spglib', 'mace.database') "
            "if m in sys.modules]; assert not bad, bad")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
