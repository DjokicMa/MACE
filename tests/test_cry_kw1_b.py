"""CRY-KW1 part b: the dispersion form as a list, the verbatim carry of a parent's FRAGMENT/ATOMFREE,
FIXCOOR and GCPAUTO records, and the capability record and method read that follow (round 69 item 3).

The forms are QE's names and labels (mace/codes/qe/capabilities.py DISPERSION, qe/schema.py
DISPERSION_LABELS). D3(BJ) is the "<F>-D3" keyword MACE wrote before (CRYSTAL23 manual p. 150: "By
default, the D3 correction includes a damped (BJ damping) atom-atom pairwise term (no three-body term)");
the others are the plain keyword and a DFTD3 block after ENDDFT (p. 154's PBE0 / END / DFTD3 / ABC / END;
p. 152: VERSION "(2) Old D2 correction, (3) D3 with zero-damping, (4) D3 with Becke-Johnson damping
(default)", ABC "switches on the three-body dispersion term"). With every new question answered by
Enter the decks are the decks written before (tests/data/cry_kw1/base/, recorded at 29249609).
"""
import io
import json
import shutil
from pathlib import Path

import pytest

from conftest import REPO_ROOT

from mace.codes.crystal.d12 import d12_constants as C
from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
from mace.codes.crystal.d12.d12_writer import write_dft_section

from test_cry_kw1_a import BASE, PARENT, _convert, _drive, _after

FORM_Q = r"Select dispersion form"
ADV_GATE = {"match": r"use these default advanced settings\?", "answer": "n"}
# QE's labels, in QE's order (qe/schema.py DISPERSION_LABELS[1:6]); CRYSTAL offers no TS or MBD
QE_LABELS = ["D3(BJ)", "D3(BJ) + three-body", "D3(zero)", "D3(zero) + three-body", "D2"]
# each form's DFTD3 block, from the manual pages above
RECORDS = {
    # VERSION 4 named: CRYSTAL23 refuses p. 154's DFTD3 / ABC / END ("NO DFTD3 VERSION NUMBER PROVIDED IN
    # INPUT") and runs this block (crystal23/README.md, probes b0 and b0b)
    "D3BJ-3B": ["DFTD3", "VERSION", "4", "ABC", "END"],
    "D3ZERO": ["DFTD3", "VERSION", "3", "END"],
    "D3ZERO-3B": ["DFTD3", "VERSION", "3", "ABC", "END"],
    "D2": ["DFTD3", "VERSION", "2", "END"],
}


def _dft(deck):
    """The deck's lines from DFT to the record after ENDDFT's dispersion block (or the next record)."""
    lines = deck.splitlines()
    i = lines.index("DFT")
    j = lines.index("ENDDFT")
    k = j + 1
    if k < len(lines) and lines[k] == "DFTD3":
        k = lines.index("END", k) + 1
    return lines[i:k]


# ---------------------------------------------------------------- (1) the records on HSE06


def test_the_form_table_is_qes():
    from mace.codes.qe import capabilities as QC
    from mace.codes.qe.schema import DISPERSION_LABELS
    assert list(C.DISPERSION_FORMS) == [n for n in QC.DISPERSION if n not in ("TS", "MBD")]
    assert [lab for lab, _ in C.DISPERSION_FORMS.values()] == QE_LABELS == list(DISPERSION_LABELS[1:6])
    assert {n: list(r) for n, (_, r) in C.DISPERSION_FORMS.items() if r} == RECORDS


@pytest.mark.parametrize("form", list(RECORDS))
@pytest.mark.parametrize("functional", ["HSE06", "PBE"])
def test_each_form_writes_the_plain_keyword_and_its_block(form, functional):
    buf = io.StringIO()
    write_dft_section(buf, functional, True, "XLGRID", True, dispersion_form=form)
    assert buf.getvalue().splitlines() == ["DFT", "SPIN", functional, "XLGRID", "ENDDFT"] + RECORDS[form]


# ---------------------------------------------------------------- (1b) the forms CRYSTAL23 refuses

# probe b0b's input check (tests/data/cry_kw1/crystal23/README.md): the plain keyword + DFTD3 / VERSION n / END
# on each -D3 functional; "functional name unknown" = refused, B97 has no plain keyword
REFUSED_BY_RUN = {
    "D2": {"HSE06", "HSEsol", "LC-wPBE", "M06", "mPW1PW91", "B97"},
    "D3ZERO": {"mPW1PW91", "B97"}, "D3ZERO-3B": {"mPW1PW91", "B97"},
    "D3BJ-3B": {"M06", "mPW1PW91", "B97"},
}


def _probe_sections():
    text = (REPO_ROOT / "tests" / "data" / "cry_kw1" / "crystal23" / "probes_b.excerpt.txt").read_text()
    out = {}
    for block in text.split("\n== ")[1:]:
        head, _, body = block.partition("\n")
        out[head.split()[1]] = body
    return out


def test_the_refused_table_is_the_runs():
    # the input check's excerpts: VERSION 2 = D2, 3 = D3(zero) with or without ABC, 4 = D3(BJ) + ABC (ABC is
    # taken with VERSION 3 and 4 alike: full_pbe_v3abc / full_pbe_v4abc print E6(ABC))
    sections = _probe_sections()
    assert "E6(ABC)" in sections["full_pbe_v3abc"] and "E6(ABC)" in sections["full_pbe_v4abc"]
    assert "NO DFTD3 VERSION NUMBER PROVIDED" in sections["dia_hse06_d3bj3b"]
    forms = {"2": ("D2",), "3": ("D3ZERO", "D3ZERO-3B"), "4": ("D3BJ-3B",)}
    by_run = set()
    for name in C.D3_FUNCTIONALS:
        for v, fs in forms.items():
            if "ERROR" in sections["in_%s_v%s" % (name.replace("-", ""), v)]:
                by_run.update((f, name) for f in fs)
    assert by_run == {(f, n) for f, ns in REFUSED_BY_RUN.items() for n in ns}
    assert set(C.DISPERSION_FORM_REFUSED) == by_run
    for (form, name), text in C.DISPERSION_FORM_REFUSED.items():
        assert name in C.D3_FUNCTIONALS and form in C.DISPERSION_FORMS and form != "D3BJ"
        assert ("KEYWORD B97 NOT RECOGNIZED" if name == "B97" else "functional name unknown") in text


@pytest.mark.parametrize("name", list(C.D3_FUNCTIONALS))
def test_the_menu_offers_what_crystal23_runs(name):
    opts = {"method_type": "DFT", "functional": name + "-D3", "dispersion": True}
    offered = C.dispersion_forms_for(opts)
    refused = C.dispersion_form_refusals(opts)
    assert offered[0] == "D3BJ" and set(offered) | set(refused) == set(C.DISPERSION_FORMS)
    assert set(refused) == {f for f, ns in REFUSED_BY_RUN.items() if name in ns}
    assert not set(offered) & set(refused)


def test_a_refused_form_is_listed_with_crystals_reason_and_asked_again(tmp_path):
    # dia is HSE06-D3 (MACE's default): D2 (5) is listed "not available"; choosing it is refused with the reason
    # (asked again at a terminal; piped, the run stops: UXR2-Q1 Rule B, exit status 2, no deck); Enter = D3(BJ)
    _, questions, log = _convert(tmp_path / "refused", "dia", [ADV_GATE, {"match": FORM_Q, "answer": "5", "once": True}],
                                 status=2)
    reason = C.DISPERSION_FORM_REFUSED[("D2", "HSE06")]
    assert "5. D2 (not available: %s)" % reason in log
    assert "D2 is not available: %s" % reason in log
    assert '"5" was refused at "Select dispersion form' in log, log[-3000:]
    assert len([q for q in questions if FORM_Q.lower() in (q.get("text", "") + q.get("prompt", "")).lower()]) == 2
    deck, _, _ = _convert(tmp_path / "good", "dia", [ADV_GATE])
    assert deck == (BASE / "convert_dia.d12").read_text()


@pytest.mark.parametrize("form", [None, "D3BJ"])
def test_d3bj_is_the_keyword_written_before(form):
    buf = io.StringIO()
    write_dft_section(buf, "HSE06", True, "XLGRID", True, dispersion_form=form)
    assert buf.getvalue().splitlines() == ["DFT", "SPIN", "HSE06-D3", "XLGRID", "ENDDFT"]


def test_a_form_needs_d3_on_and_a_parametrized_functional():
    for args in (("HSE06", False), ("PBESOL", True)):
        buf = io.StringIO()
        write_dft_section(buf, args[0], args[1], "XLGRID", False, dispersion_form="D3ZERO")
        assert "DFTD3" not in buf.getvalue()


def test_enter_at_the_form_question_writes_the_base_deck(tmp_path):
    deck, questions, _ = _convert(tmp_path, "dia", [ADV_GATE])
    assert len([q for q in questions if FORM_Q.lower() in (q.get("text", "") + q.get("prompt", "")).lower()]) == 1
    assert deck == (BASE / "convert_dia.d12").read_text()


# D2 is refused on HSE06 (below); PBE takes it (test_each_form_writes_the_plain_keyword_and_its_block)
@pytest.mark.parametrize("form,label", [(n, C.DISPERSION_FORMS[n][0]) for n in RECORDS if n != "D2"])
def test_the_convert_route_writes_each_form(tmp_path, form, label):
    deck, _, _ = _convert(tmp_path, "dia", [ADV_GATE, {"match": FORM_Q, "choose": label}])
    assert _dft(deck) == ["DFT", "SPIN", "HSE06", "XLGRID", "ENDDFT"] + RECORDS[form]
    base = (BASE / "convert_dia.d12").read_text().splitlines()
    lines = deck.splitlines()
    k = lines.index("ENDDFT") + 1
    del lines[k:k + len(RECORDS[form])]
    # the title is the deck's name, which names the form (d12_constants.dispersion_name: -D3-3B, -D3ZERO, ...)
    assert lines[0] == base[0].replace("_HSE06-D3_", "_" + C.dispersion_name("HSE06", form) + "_")
    assert ["HSE06-D3" if ln == "HSE06" else ln for ln in lines[1:]] == base[1:]
    # read back: the parser names the form
    path = tmp_path / "back.d12"
    path.write_text(deck)
    parsed = CrystalInputParser(str(path)).parse()
    assert parsed["dispersion_form"] == form and parsed["dispersion"] is True


def test_no_form_question_without_d3(tmp_path):
    deck, questions, _ = _convert(tmp_path, "dia", [ADV_GATE, {"match": r"Add D3 dispersion correction", "answer": "n"}])
    assert not [q for q in questions if FORM_Q.lower() in (q.get("text", "") + q.get("prompt", "")).lower()]
    assert "DFTD3" not in deck


# ---------------------------------------------------------------- (2) parse -> write, follow-ups


@pytest.mark.parametrize("records,form", [
    (["DFTD3", "END"], "D3BJ"),
    (["DFTD3", "VERSION", "4", "END"], "D3BJ"),
    (["DFTD3", "ABC", "END"], "D3BJ-3B"),
    (["DFTD3", "VERSION", "4", "ABC", "END"], "D3BJ-3B"),
    (["DFTD3", "VERSION", "3", "END"], "D3ZERO"),
    (["DFTD3", "VERSION", "3", "ABC", "END"], "D3ZERO-3B"),
    (["DFTD3", "VERSION", "2", "END"], "D2"),
    # the parent's own parameters (p. 153's example): the same form
    (["DFTD3", "VERSION", "4", "S6", "1.0000", "S8", "1.9889", "A1", "0.3981", "A2", "4.4211", "END"], "D3BJ"),
    # GRIMME is D2 (p. 153: "the option "version 2" of the DFTD3 keyword or the keyword GRIMME")
    (["GRIMME", "1.05 20. 25.", "0"], "D2"),
    (["DFTD3", "VERSION", "5", "END"], None),
])
def test_the_form_of_a_parents_records(records, form):
    assert C.dispersion_form_of(records) == form


def _parent(tmp_path, dft_records, extra_after_dft=(), opt_records=()):
    """dia_opt with the DFT block (and records after it, and OPTGEOM records) replaced."""
    for ext in (".out", ".d12"):
        shutil.copy(PARENT / f"dia_opt{ext}", tmp_path)
    text = (PARENT / "dia_opt.d12").read_text()
    lines = text.splitlines()
    i, j = lines.index("DFT"), lines.index("ENDDFT")
    lines[i:j + 1] = list(dft_records) + list(extra_after_dft)
    if opt_records:
        k = lines.index("ENDOPT")
        lines[k:k] = list(opt_records)
    (tmp_path / "dia_opt.d12").write_text("\n".join(lines) + "\n")


def _followup(tmp_path, rules=(), args=()):
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia_opt.out", "--d12-file", "dia_opt.d12", *args],
                            list(rules))
    new = [p for p in tmp_path.glob("*.d12") if p.name != "dia_opt.d12"]
    assert len(new) == 1, log[-3000:]
    return new[0].read_text(), questions, log


EXACT = [{"match": r"use these exact settings for the new calculation", "answer": "y"}]
CUSTOM = [{"match": r"use these exact settings for the new calculation", "answer": "n"},
          {"match": r"Change advanced electronic and convergence settings\?", "answer": "y"}]


def test_a_parent_block_inside_dft_is_kept_by_enter(tmp_path):
    # DFTD3 / VERSION / 4 / END inside the DFT block: Enter at the form question (the parent's D3(BJ)) keeps
    # the block where it was and the keyword plain (no B3LYP-D3, no move after ENDDFT)
    dft = ["DFT", "SPIN", "B3LYP", "XLGRID", "DFTD3", "VERSION", "4", "END", "ENDDFT"]
    (tmp_path / "a").mkdir()
    _parent(tmp_path / "a", dft)
    exact, _, _ = _followup(tmp_path / "a", EXACT)
    (tmp_path / "b").mkdir()
    _parent(tmp_path / "b", dft)
    custom, questions, _ = _followup(tmp_path / "b", CUSTOM)
    assert [q for q in questions if FORM_Q.lower() in (q.get("text", "") + q.get("prompt", "")).lower()]
    assert _dft(custom) == dft and _dft(exact) == dft
    assert custom == exact


def test_a_parents_parameters_are_kept_verbatim(tmp_path):
    dft = ["DFT", "SPIN", "B3LYP", "XLGRID", "ENDDFT"]
    block = ["DFTD3", "VERSION", "3", "S6", "1.0000", "S8", "1.7030", "END"]
    _parent(tmp_path, dft, block)
    deck, _, _ = _followup(tmp_path, CUSTOM)
    assert _dft(deck) == dft + block


def test_another_form_replaces_the_parents_block(tmp_path):
    dft = ["DFT", "SPIN", "B3LYP", "XLGRID", "ENDDFT"]
    _parent(tmp_path, dft, ["DFTD3", "VERSION", "3", "S6", "1.0000", "END"])
    deck, _, _ = _followup(tmp_path, CUSTOM + [{"match": FORM_Q, "choose": "D3(BJ) + three-body"}])
    assert _dft(deck) == dft + RECORDS["D3BJ-3B"]
    (tmp_path / "b").mkdir()
    _parent(tmp_path / "b", dft, ["DFTD3", "VERSION", "3", "END"])
    deck, _, _ = _followup(tmp_path / "b", CUSTOM + [{"match": FORM_Q, "choose": "D3(BJ)"}])
    assert _dft(deck) == ["DFT", "SPIN", "B3LYP-D3", "XLGRID", "ENDDFT"]


def test_the_form_menu_defaults_to_the_parents(tmp_path):
    _parent(tmp_path, ["DFT", "SPIN", "B3LYP", "XLGRID", "ENDDFT"], RECORDS["D3ZERO-3B"])
    deck, questions, _ = _followup(tmp_path, CUSTOM)
    asked = [q for q in questions if FORM_Q.lower() in (q.get("text", "") + q.get("prompt", "")).lower()]
    assert asked and "(default: 4)" in asked[0].get("prompt", "") + asked[0].get("text", "")
    assert _dft(deck)[-5:] == RECORDS["D3ZERO-3B"]


@pytest.mark.parametrize("opt_records", [
    ["FRAGMENT", "1", "1"],
    ["ATOMFREE", "1", "1"],
    ["FRACTCOOR", "FIXCOOR", "1", "0 1 0.0 0.0"],
])
def test_an_untouched_follow_up_keeps_the_optgeom_records(tmp_path, opt_records):
    # decision M6: a parent's FRAGMENT/ATOMFREE (p. 205) and FIXCOOR (p. 204) records, written back as written
    _parent(tmp_path, ["DFT", "SPIN", "B3LYP-D3", "XLGRID", "ENDDFT"], opt_records=opt_records)
    deck, _, _ = _followup(tmp_path, EXACT, ["--calc-type", "OPT"])
    lines = deck.splitlines()
    k = lines.index("ENDOPT")
    assert lines[k - len(opt_records):k] == opt_records


def test_the_optgeom_records_go_with_the_parents_type(tmp_path):
    parsed = {"type": "ATOMONLY", "kept_records": ["FRAGMENT", "1", "1"], "kept_records_type": "FULLOPTG"}
    from mace.codes.crystal.d12.d12_calc_basic import write_optimization_section
    buf = io.StringIO()
    write_optimization_section(buf, "ATOMONLY", parsed)
    assert "FRAGMENT" not in buf.getvalue()


def test_an_untouched_follow_up_keeps_gcpauto(tmp_path):
    # decision M6: GCPAUTO (p. 156, "a single line in the third CRYSTAL input block"), kept after the DFT block
    dft = ["DFT", "SPIN", "B3LYP-D3", "XLGRID", "ENDDFT"]
    _parent(tmp_path, dft, ["GCPAUTO"])
    deck, _, _ = _followup(tmp_path, EXACT)
    lines = deck.splitlines()
    assert lines[lines.index("ENDDFT") + 1] == "GCPAUTO"


# ---------------------------------------------------------------- (5) the GUI rows


def test_the_gui_dispersion_row_stays_a_yes_no():
    from mace.gui import setup as S
    d = S.FIELD["dispersion"]
    assert (d.kind, d.keys, d.label) == ("yesno", ("dispersion", "use_dispersion"), "Dispersion correction")
    f = S.FIELD["dispersion_form"]
    assert (f.kind, f.section, f.keys, f.gates) == ("menu", "Method", ("dispersion_form",), ("N", "ADV"))
    assert f.rules("cif2d12", "D3(zero)") == [{"match": FORM_Q, "choose": "D3(zero)"}]


def _setup(tmp_path, answers=None):
    from test_cry_kw1_a import _setup as setup_a
    return setup_a(tmp_path, "cif2d12", "OPT", "structures/MgO.cif", answers)


def test_the_gui_form_row_lists_qes_labels(tmp_path):
    pytest.importorskip("ase")
    r, form = _setup(tmp_path)
    row = form["dispersion_form"]
    assert [o["head"] for o in row["options"]] == QE_LABELS
    assert (row["default"], row["value"], row["changed"]) == ("D3(BJ)", "D3(BJ)", False)
    assert "DFTD3" not in r["deck"]


def test_the_gui_form_row_writes_the_form(tmp_path):
    pytest.importorskip("ase")
    r, form = _setup(tmp_path, {"dispersion_form": "D3(zero)"})
    assert json.loads(r["json_text"])["dispersion_form"] == "D3ZERO"
    assert form["dispersion_form"]["value"] == "D3(zero)" and form["dispersion_form"]["changed"]
    assert r["deck"].splitlines()[r["deck"].splitlines().index("ENDDFT") + 1:][:4] == RECORDS["D3ZERO"]


def test_no_gui_form_row_without_d3(tmp_path):
    pytest.importorskip("ase")
    _, form = _setup(tmp_path, {"dispersion": False})
    assert "dispersion_form" not in form


def test_the_gui_form_row_reads_a_settings_file_with_use_dispersion(tmp_path):
    # the workflow builder's first step (and a hand-written settings file) holds D3 as use_dispersion only, with
    # no form question in that run: the row is still there, as the Dispersion correction row beside it
    pytest.importorskip("ase")
    from mace.gui import setup as S
    from test_cry_kw1_a import EXAMPLES
    r, _ = _setup(tmp_path / "a")
    js = json.loads(r["json_text"])
    js.pop("dispersion", None)
    assert js["use_dispersion"] is True and js["dft_functional"] == "HSE06"
    d = tmp_path / "b" / "src"
    shutil.copytree(EXAMPLES / "structures", d / "structures")
    store = {}
    get = lambda k: store.get(json.dumps(k, default=str))                     # noqa: E731
    put = lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v)    # noqa: E731
    src = "structures/MgO.cif"
    body = {"answers": {}, "patches": {}, "preview": True, "json_text": json.dumps(js)}
    r = S.run_setup(S.Request(body), "cif2d12", "OPT", tmp_path / "b" / "w", d / src, src, S.source_key("cif2d12", d / src),
                    get, put, None, schema_info=S.schema())
    form = {f["id"]: f for f in r["form"]}
    assert form["dispersion"]["value"] == "Yes" and form["dispersion_form"]["value"] == "D3(BJ)"


# ---------------------------------------------------------------- (6) the record and the method read


def test_the_record_lists_the_five_forms():
    from mace import codes
    caps = codes.get("crystal").capabilities
    assert caps.dispersion == frozenset(C.DISPERSION_FORMS)


@pytest.mark.parametrize("form", list(C.DISPERSION_FORMS))
def test_offer_takes_hse06_with_each_form_crystal23_runs(form):
    from mace.codes.base import OfferContext, Refusal, offer
    from mace.core.intent import Intent
    from mace.methods import descriptor
    got = offer("crystal", "SP", None, Intent(method=descriptor("HSE06")), ctx=OfferContext(dispersion=form))
    if form == "D2":        # the one table: the record refuses what the menu grays, with CRYSTAL's text
        assert isinstance(got, Refusal) and got.reason == C.DISPERSION_FORM_REFUSED[("D2", "HSE06")]
    else:
        assert not isinstance(got, Refusal), got


@pytest.mark.parametrize("form", list(RECORDS))
def test_the_method_read_names_the_decks_form(tmp_path, form):
    from mace import codes
    deck = (BASE / "convert_dia.d12").read_text().replace("HSE06-D3\nXLGRID\nENDDFT\n",
                                                          "HSE06\nXLGRID\nENDDFT\n" + "\n".join(RECORDS[form]) + "\n")
    path = tmp_path / "x.d12"
    path.write_text(deck)
    from mace.codes.crystal.read import CrystalRead
    method = CrystalRead().intent_from_input(path).method
    assert method is not None and method.name == "HSE06" and method.dispersion == form


def test_the_method_read_of_a_d3_keyword_is_d3bj(tmp_path):
    from mace import codes
    path = tmp_path / "x.d12"
    shutil.copy(BASE / "convert_dia.d12", path)
    from mace.codes.crystal.read import CrystalRead
    method = CrystalRead().intent_from_input(path).method
    assert method.name == "HSE06" and method.dispersion == "D3BJ"


# ---------------------------------------------------------------- (4) fixed atoms: verification gate (i)

# Geometry editing before the first atom table (SUPERCEL, SLABCUT, ...): the table lists the edited cell, not the
# deck's atoms, so its order is not the deck's (no fixed atoms are offered from it either)
_EDITING = ("SUPERCEL", "SUPERCON", "SCELCONF", "SCELPHONO", "SLABCUT", "SLABINFO", "ATOMSUBS", "ATOMREMO",
            "ATOMINSE", "ELASTIC")


def test_gate_i_the_full_atom_list_groups_the_decks_atoms():
    """Round 74 K1 gate (i): on every corpus output with its .d12, CRYSTAL's first atom table ("ATOMS IN THE
    ASYMMETRIC UNIT n - ATOMS IN THE UNIT CELL: m") is each irreducible atom (T) followed by its copies (F),
    and the T rows are the deck's atoms in the deck's order (atomic numbers). A table MACE cannot read whole
    (rows broken by another process's lines) is refused (None), never guessed."""
    from conftest import TEST_DATA
    if not TEST_DATA.is_dir():
        pytest.skip("test/ corpus not present (gitignored)")
    pairs = [o for o in sorted(TEST_DATA.rglob("*.out")) if o.with_suffix(".d12").is_file()]
    assert len(pairs) >= 400
    matched, multi, edited, unread = 0, 0, [], []
    for out in pairs:
        groups = C.output_atom_groups(out.read_text(errors="replace"))
        deck = out.with_suffix(".d12").read_text(errors="replace")
        zs = [int(a["atomic_number"]) % 100 for a in CrystalInputParser(str(out.with_suffix(".d12"))).parse()["atoms"]]
        if any(k in deck.split() for k in _EDITING):
            edited.append(out.name)
            continue
        if groups is None:
            unread.append(out.name)
            continue
        assert [z for z, _ in groups] == zs, out
        matched += 1
        multi += any(k > 1 for _, k in groups)
    # 2026-11-10 (workstation corpus): 398 of 401 match, 88 of them with orbits of more than one atom; two
    # SUPERCEL decks; one 76-atom table broken by "PROCESS 9 OF 32 WORKING"
    assert matched >= 398 and multi >= 88 and len(unread) <= 1, (matched, multi, edited, unread)


@pytest.mark.parametrize("fixed,orbits,labels", [
    ([1], [1] * 10, list(range(2, 11))),             # EC (P1 molecule): fix atom 1
    ([1], [1, 1], [2]),                              # hBN (P1 slab): fix B
    ([1], [2, 8], list(range(3, 11))),               # a symmetrized 3D deck: atom 1's orbit is labels 1-2
    ([2], [2, 8], [1, 2]),
])
def test_fragment_lists_the_free_atoms(fixed, orbits, labels):
    assert C.fragment_labels(fixed, orbits) == (labels, None)


def test_fragment_refusals():
    assert C.fragment_labels([1, 2], [1, 1])[1].startswith("every atom is fixed")
    assert C.fragment_labels([3], [1, 1])[1] == "fixed atom 3 is not one of the deck's atoms 1-2"
    assert C.fixed_atoms_refusal("CELLONLY") == "fixed atoms need an optimization that moves atoms: CELLONLY moves no atoms"
    assert C.fixed_atoms_refusal("ITATOCEL").startswith("fixed atoms are offered for ATOMONLY and FULLOPTG")
    assert C.fixed_atoms_refusal("ATOMONLY") is None and C.fixed_atoms_refusal("FULLOPTG") is None
    assert C.parse_atom_numbers("1 3-5, 7") == [1, 3, 4, 5, 7] and C.parse_atom_numbers("0") is None
    assert C.parse_atom_numbers("5-3") is None and C.parse_atom_numbers("x") is None


# ---------------------------------------------------------------- (4b) fixed atoms: the question, the deck

FIX_Q = r"Keep some atoms fixed \(FRAGMENT\)\?"
ATOMS_Q = r"Fixed atoms \(the deck's atom numbers"


def _fragment(deck):
    lines = deck.splitlines()
    if "FRAGMENT" not in lines:
        return None
    i = lines.index("FRAGMENT")
    assert lines[i + 3] == "ENDOPT"
    return int(lines[i + 1]), [int(n) for n in lines[i + 2].split()]


def test_fixed_atoms_on_a_p1_molecule_write_the_free_atoms(tmp_path):
    # EC (0D, written as MOLECULE 1): fix atom 1, the nine others are FRAGMENT's labels (probe b0's EC deck)
    deck, questions, _ = _convert(tmp_path, "ec", [{"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": "1"}])
    assert _fragment(deck) == (9, list(range(2, 11)))
    base = (BASE / "convert_ec.d12").read_text().splitlines()
    lines = deck.splitlines()
    i = lines.index("FRAGMENT")
    assert lines[:i] + lines[i + 3:] == base


def test_enter_at_the_fixed_atoms_question_writes_the_base_deck(tmp_path):
    deck, questions, _ = _convert(tmp_path, "ec")
    assert len(_asked_q(questions, FIX_Q)) == 1 and not _asked_q(questions, ATOMS_Q)
    assert deck == (BASE / "convert_ec.d12").read_text()


def test_fixed_atoms_are_not_asked_for_cellonly(tmp_path):
    _, questions, _ = _convert(tmp_path, "dia", [{"match": r"Select optimization type", "answer": "2"}])
    assert not _asked_q(questions, FIX_Q)


def test_a_bad_atom_list_is_asked_again_and_all_fixed_is_refused(tmp_path):
    # a bad list is asked again; piped, the good list after it no longer writes the deck: the refused answer stops the
    # run before it writes (UXR2-Q1 Rule B: exit status 2, no deck); the good list alone writes the FRAGMENT
    _, questions, log = _convert(tmp_path / "refused", "ec", [{"match": FIX_Q, "answer": "y"},
                                                              {"match": ATOMS_Q, "answer": "1 x", "once": True},
                                                              {"match": ATOMS_Q, "answer": "2-3"}], status=2)
    assert len(_asked_q(questions, ATOMS_Q)) == 2, log[-3000:]
    assert '"1 x" was refused at ' in log, log[-3000:]
    deck, _, _ = _convert(tmp_path / "good", "ec", [{"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": "2-3"}])
    assert _fragment(deck) == (8, [1] + list(range(4, 11)))
    import json
    import subprocess
    import sys
    from test_cry_kw1_a import DRIVER, MACE_CLI, _env
    work = tmp_path / "all"
    work.mkdir()
    spec = work / "rules.json"
    spec.write_text(json.dumps({"rules": [{"match": r"use these default settings\?", "answer": "n", "once": True},
                                          {"match": r"Select system dimensionality", "answer": "4"},
                                          {"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": "1-10"}],
                                "known": [r"[\s\S]"]}))
    run = subprocess.run([sys.executable, str(DRIVER), str(spec), str(work / "t.json"), str(MACE_CLI), "convert",
                          "--no-banner", "--cif_dir", str(tmp_path / "good" / "cif"), "--output_dir", "out"],
                         cwd=work, env=_env(work), capture_output=True, text=True, timeout=300)
    log = run.stdout + run.stderr
    assert not list((work / "out").glob("*.d12")), log[-3000:]
    assert "every atom is fixed: FRAGMENT needs at least one atom free to move" in log


def test_fixed_atoms_on_a_symmetrized_3d_deck_free_the_other_orbits(tmp_path):
    # dia3 (Fd-3m, written symmetrized): atom 1's orbit in CRYSTAL's full list is the first labels; the
    # deck's orbit sizes come from ASE's expansion in the deck's setting over the F centering (4)
    pytest.importorskip("ase")
    from mace.codes.crystal.d12.NewCifToD12 import deck_orbit_sizes
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / "tests/data/3_dia3_opt_BULK_OPTGEOM_symm.cif", tmp_path / "cif")
    _, log = _drive(tmp_path, ["convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                    [{"match": r"use these default settings\?", "answer": "n", "once": True},
                     {"match": r"Select system dimensionality", "answer": "1"},
                     {"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": "1"}])
    deck = next((tmp_path / "out").glob("*.d12")).read_text()
    lines = deck.splitlines()
    n = int(lines[lines.index("CRYSTAL") + 4])
    atoms = [ln.split() for ln in lines[lines.index("CRYSTAL") + 5:lines.index("CRYSTAL") + 5 + n]]
    orbits, why = deck_orbit_sizes([a[-1] for a in atoms], [[float(x) for x in a[1:4]] for a in atoms], "CRYSTAL",
                                   int(lines[lines.index("CRYSTAL") + 2]), [float(lines[lines.index("CRYSTAL") + 3])] * 3
                                   + [90.0] * 3, lines[lines.index("CRYSTAL") + 1])
    assert why is None and orbits[0] >= 1 and len(orbits) == n
    assert _fragment(deck) == (sum(orbits) - orbits[0], list(range(orbits[0] + 1, sum(orbits) + 1)))


def test_a_symmetrized_slab_is_refused_with_the_reason():
    from mace.codes.crystal.d12.NewCifToD12 import deck_orbit_sizes
    orbits, why = deck_orbit_sizes(["B", "N"], [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]], "SLAB", 78, [2.5, 2.5, 500, 90, 90, 120])
    assert orbits is None and why.startswith("fixed atoms are numbered on CRYSTAL's full atom list") and "layer group 78" in why
    assert deck_orbit_sizes(["B", "N"], [[0, 0, 0], [0.5, 0.5, 0]], "SLAB", 1, [2.5] * 3 + [90] * 3) == ([1, 1], None)


def test_the_writer_replaces_a_parents_fragment_and_keeps_fixcoor():
    from mace.codes.crystal.d12.d12_calc_basic import write_optimization_section
    kept = ["FRAGMENT", "2", "5 7", "FIXCOOR", "1", "0 3"]
    for settings, expect in (
            ({"fragment_labels": [1, 2]}, ["FRAGMENT", "2", "1 2", "FIXCOOR", "1", "0 3"]),
            ({"fixed_atoms": []}, ["FIXCOOR", "1", "0 3"]),
            ({}, kept)):
        buf = io.StringIO()
        write_optimization_section(buf, "ATOMONLY", dict(settings, type="ATOMONLY", kept_records=kept,
                                                         kept_records_type="ATOMONLY"))
        lines = buf.getvalue().splitlines()
        assert lines[lines.index("TOLDEE") + 2:-1] == expect


def _asked_q(questions, pattern):
    import re
    return [q for q in questions if re.search(pattern, q.get("text", "") + q.get("prompt", ""), re.I | re.S)]


def test_a_slab_with_one_free_atom_is_refused_with_crystals_message():
    # probe b0: hBN (P1, B fixed, N free) stopped under ATOMONLY and FULLOPTG ("SCHLEGEL ALGO. FAILED")
    why = C.fragment_refusal("SLAB", [2])
    assert why and "SCHLEGEL ALGO. FAILED" in why
    assert "SCHLEGEL ALGO. FAILED" in _probe_sections()["hbn_atomonly_frag"] + _probe_sections()["hbn_fulloptg_frag"]
    assert C.fragment_refusal("SLAB", [2, 3]) is None and C.fragment_refusal("MOLECULE", [2]) is None


# ---------------------------------------------------------------- (4c) gate (ii): the dev-node FRAGMENT runs

GATE_II = REPO_ROOT / "tests" / "data" / "cry_kw1" / "crystal23"


def _gate_ii(kind="excerpt"):
    """gate_ii.{excerpt,decks}.txt by run name: the excerpt's lines without their output line numbers."""
    import re
    out = {}
    for block in (GATE_II / f"gate_ii.{kind}.txt").read_text().split("\n== ")[1:]:
        head, _, body = block.partition("\n")
        name = head.split()[1].removesuffix(".d12")
        out[name] = (head, "\n".join(re.sub(r"^\d+:", "", ln) for ln in body.splitlines()) + "\n")
    return out


def _tables(text):
    """Every atom table of an output as {label: coordinates}, the fractional columns (X/A, Y/B, Z/C) as such."""
    import re
    tables = []
    lines = text.splitlines()
    for k, line in enumerate(lines):
        if "ATOMS IN THE ASYMMETRIC UNIT" in line:
            frac = ["/" in col for col in lines[k + 1].split()[1:4]]
            rows = {}
            for row in lines[k + 3:]:
                m = re.match(r"^\s*(\d+)\s+[TF]\s+\d+\s+\w+\s+(\S+)\s+(\S+)\s+(\S+)", row)
                if not m:
                    break
                rows[int(m.group(1))] = [float(m.group(i)) for i in (2, 3, 4)]
            tables.append((frac, rows))
    return tables


def test_gate_ii_crystal23_frees_the_atoms_mace_wrote_and_keeps_the_others():
    """Gate (ii): on each MACE-written deck CRYSTAL23 echoes FRAGMENT's labels as written, and the fixed atoms end
    where they started (fractional coordinates modulo 1: dia3's atom 2 reads -0.5 then +0.5, one lattice vector)."""
    import re
    decks, runs = _gate_ii("decks"), _gate_ii()
    assert set(decks) == set(runs) and len(runs) >= 8
    for name, (head, body) in runs.items():
        deck = decks[name][1]
        _, labels = _fragment(deck)
        echo = body[body.index("FRAGMENT OF"):body.index("SYMMETRY MAY BE BROKEN")]
        assert [int(n) for n in re.findall(r"(\d+)\(\s*\d+\)", echo)] == labels, name
        (frac, first), (_, last) = _tables(body)[0], _tables(body)[-1]
        fixed = [n for n in first if n not in labels]
        assert fixed, name
        for n in fixed:
            for f, a, b in zip(frac, first[n], last[n]):
                d = (a - b) % 1.0 if f else a - b
                assert min(abs(d), abs(1 - abs(d))) < 1e-9 if f else abs(d) < 1e-9, (name, n, first[n], last[n])
        ended = "OPT END - CONVERGED" in body
        assert ended == ("rc=0" in head), name


def test_gate_ii_runs_that_did_not_end_are_the_unverified_pairs():
    """A (dimensionality, type) a gate (ii) run did not finish, or finished without a step (converged in one point:
    nothing moved), is refused with the reason (C.FIXED_ATOMS_UNVERIFIED); the others are offered."""
    runs = _gate_ii()
    dims = {"dia3": "CRYSTAL", "hbn22": "SLAB", "hbn22d": "SLAB", "pa": "POLYMER", "ec": "MOLECULE"}
    verified = set()
    for name, (head, body) in runs.items():
        stem, opt = name.rsplit("_", 1)
        points = [int(p) for p in __import__("re").findall(r"OPT END - CONVERGED .* POINTS\s+(\d+)", body)]
        if points and points[0] > 1:
            verified.add((dims[stem], opt.upper()))
    for pair in [(d, t) for d in ("CRYSTAL", "SLAB", "POLYMER", "MOLECULE") for t in C.FIXED_ATOMS_OPT_TYPES]:
        assert (pair in C.FIXED_ATOMS_UNVERIFIED) == (pair not in verified), pair
        assert (C.fixed_atoms_refusal(pair[1], pair[0]) is None) == (pair in verified), pair


def test_the_follow_up_numbers_a_symmetrized_parent_from_its_last_atom_table():
    # dia3 (Fd-3m) after gate (ii)'s FULLOPTG: the last table's irreducible atoms are the deck's two C, with
    # orbits 2 and 8, so fixing atom 1 frees labels 3-10, the list CRYSTAL23 echoed for that run
    text = (GATE_II / "gate_ii_dia3_fulloptg.out").read_text()
    atoms = [{"atom_number": "6"}, {"atom_number": "6"}]
    assert C.fixed_atoms_orbits(227, atoms, text) == ([2, 8], None)
    assert C.fragment_labels([1], [2, 8]) == (list(range(3, 11)), None)
    assert C.fixed_atoms_orbits(227, atoms[:1], text)[0] is None          # not the deck's atoms: refused
    assert C.fixed_atoms_orbits(227, atoms, "")[1].endswith("write the deck in P1")
    assert C.fixed_atoms_orbits(1, atoms[:1], "") == ([1], None)


def _dia3_parent(tmp_path):
    shutil.copy(GATE_II / "gate_ii_dia3_fulloptg.out", tmp_path / "dia3.out")
    (tmp_path / "dia3.d12").write_text(_gate_ii("decks")["dia3_fulloptg"][1].lstrip("\n").rstrip("\n") + "\n")


@pytest.mark.parametrize("answer,fragment", [
    ("1", (8, list(range(3, 11)))),       # atom 1's orbit (labels 1-2) fixed, as the parent's run
    ("2", (2, [1, 2])),                   # atom 2's orbit (labels 3-10) fixed
    ("", (8, list(range(3, 11)))),        # Enter keeps the parent's FRAGMENT as written
])
def test_the_opt2d12_route_writes_fragment_from_a_real_symmetrized_parent(tmp_path, answer, fragment):
    _dia3_parent(tmp_path)
    questions, log = _drive(tmp_path, ["opt2d12", "--out-file", "dia3.out", "--d12-file", "dia3.d12", "--calc-type", "OPT"],
                            CUSTOM + [{"match": r"Change optimization settings\?", "answer": "y"},
                                      {"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": answer}])
    new = [p for p in tmp_path.glob("*.d12") if p.name != "dia3.d12"]
    assert len(new) == 1, log[-3000:]
    assert _asked_q(questions, ATOMS_Q) and "Enter = the parent's FRAGMENT" in str(_asked_q(questions, ATOMS_Q)[0])
    deck = new[0].read_text()
    assert _fragment(deck) == fragment
    assert deck.count("FRAGMENT") == 1


def test_fixed_atoms_are_offered_for_slabs_as_the_runs_verified(tmp_path):
    # hBN (P1 slab): the question is asked under FULLOPTG (MACE's default type) once ("SLAB", "FULLOPTG") is verified
    # (b5r), and answered n the deck is the base deck; an unverified slab type would not be asked, and the writer
    # refuses a slab deck that carries fixed atoms for it with the table's reason
    deck, questions, _ = _convert(tmp_path, "hbn", [{"match": FIX_Q, "answer": "n"}])
    offered = ("SLAB", "FULLOPTG") not in C.FIXED_ATOMS_UNVERIFIED
    assert bool(_asked_q(questions, FIX_Q)) == offered
    assert deck == (BASE / "convert_hbn.d12").read_text()
    for t in C.FIXED_ATOMS_OPT_TYPES:
        why = C.fragment_refusal("SLAB", [2, 3], t)
        assert why == C.FIXED_ATOMS_UNVERIFIED.get(("SLAB", t)), t
        assert C.fragment_refusal("CRYSTAL", [2, 3], t) is None and C.fragment_refusal("MOLECULE", [2, 3], t) is None


def test_a_slab_with_one_free_atom_is_refused_when_the_deck_is_written(tmp_path):
    # hBN's 2-atom cell with atom 1 fixed leaves one free atom, which CRYSTAL23 stops on (probe b0): the questions
    # take the answer, then convert writes no deck, names CRYSTAL's words and exits 1
    pytest.importorskip("ase", reason="CIF parsing needs ase (absent in CI)")
    import subprocess
    import sys
    from test_cry_kw1_a import DRIVER, MACE_CLI, STRUCTURES, _env
    cif, dim, _ = STRUCTURES["hbn"]
    (tmp_path / "cif").mkdir()
    shutil.copy(REPO_ROOT / cif, tmp_path / "cif")
    rules = [{"match": r"use these default settings\?", "answer": "n", "once": True},
             {"match": r"Select system dimensionality", "answer": dim},
             {"match": r"use these default symmetry settings\?", "answer": "n"},
             {"match": r"Select symmetry handling", "answer": "3"},
             {"match": FIX_Q, "answer": "y"}, {"match": ATOMS_Q, "answer": "1"}]
    (tmp_path / "rules.json").write_text(json.dumps({"rules": rules, "known": [r"[\s\S]"]}))
    run = subprocess.run([sys.executable, str(DRIVER), str(tmp_path / "rules.json"), str(tmp_path / "transcript.json"),
                          str(MACE_CLI), "convert", "--no-banner", "--cif_dir", "cif", "--output_dir", "out"],
                         cwd=tmp_path, env=_env(tmp_path), capture_output=True, text=True, timeout=300)
    log = run.stdout + run.stderr
    record = json.loads((tmp_path / "transcript.json").read_text())
    assert not record.get("error") and _asked_q(record.get("questions") or [], ATOMS_Q), log[-3000:]
    assert run.returncode == 1 and not list((tmp_path / "out").glob("*.d12")), log[-3000:]
    assert "SCHLEGEL ALGO. FAILED" in log and "free at least two atoms" in log, log[-3000:]


# ---------------------------------------------------------------- (7) the gCP correction (K3 (a), b7)

GCP_Q = r"Select gCP correction"
GCP_CHOOSE = {"match": GCP_Q, "choose": C.GCP_OPTIONS["GCPAUTO"]}


@pytest.mark.parametrize("functional,basis,basis_type,expect", [
    ("HSE06-D3", "POB-TZVP", "INTERNAL", None),                     # probe b0: taken
    ("HSE06", "POB-TZVP-REV2", "INTERNAL", "gCP BASIS NOT KNOWN"),  # probe b0: refused (MACE's default basis)
    ("B3LYP", "6-31G*", "INTERNAL", None), ("PBE0", "def2-SV(P)", "INTERNAL", None),
    ("PBE-D3", "def2-SVP", "INTERNAL", None), ("BLYP", "MINIS", "INTERNAL", None),
    ("PBE-D3", "POB-TZVP", "INTERNAL", "with GGA functionals"),       # p. 155: pob-TZVP has no GGA column entry
    ("HSE06", "MINIS", "INTERNAL", "with hybrid functionals"),       # p. 155: MINIS has no DFT column entry
    ("HSE06", "POB-TZVP", "EXTERNAL", "needs a basis set named by BASISSET"),
    ("HSESOL3C", "SOLDEF2MSVP", "INTERNAL", "includes its own gCP correction"),
    ("SVWN", "def2-SVP", "INTERNAL", "not LDA functionals"),
])
def test_gcp_is_offered_for_the_manuals_table(functional, basis, basis_type, expect):
    why = C.gcp_refusal({"method_type": "DFT", "functional": functional, "basis_set": basis, "basis_set_type": basis_type})
    assert (why is None) if expect is None else (expect in why), why
    assert not C.gcp_asked({"method_type": "HF", "functional": "RHF"})


def test_the_gcp_records_are_the_probes():
    probes = _probe_sections()
    assert "GCP_INPUT **** WITH AUTOMATIC PARAMETER SETUP" in probes["dia_hse06d3_pobtzvp_gcpauto"]
    assert "SCF ENDED" in probes["dia_hse06d3_pobtzvp_gcpauto"]
    assert "gCP BASIS NOT KNOWN" in probes["dia_hse06d3_rev2_gcpauto"]


def _b5d(kind="excerpt"):
    text = (REPO_ROOT / "tests" / "data" / "cry_kw1" / "crystal23" / f"b5_forms.{kind}.txt").read_text()
    return {b.partition("\n")[0].split()[1].removesuffix(".d12"): b for b in text.split("\n== ")[1:]}


def test_the_b5d_runs_take_the_forms_and_gcp_mace_writes():
    # run b5d: MACE-written diamond SP decks; each form's block is the table's, CRYSTAL23 names its damping, the SCF
    # ends; GCPAUTO with POB-TZVP on HSE06-D3 runs, and by hand on PBE-D3 it is refused with the text gcp_refusal quotes
    runs, decks = _b5d(), _b5d("decks")
    echo = {"D3BJ-3B": "DFT-D3(BJ) IN THE BECKE-JOHNSON DAMPING SCHEME", "D3ZERO": "DFT-D3 IN THE ZERO DAMPING SCHEME",
            "D3ZERO-3B": "DFT-D3 IN THE ZERO DAMPING SCHEME", "D2": "PERFORM DISPERSION CORRECTION DFT-D2"}
    for form, name in (("D3BJ-3B", "dia_hse06_d3bj3b"), ("D3ZERO", "dia_hse06_d3zero"),
                       ("D3ZERO-3B", "dia_hse06_d3zero3b"), ("D2", "dia_pbe_d2")):
        assert "\nENDDFT\n" + "\n".join(C.DISPERSION_FORMS[form][1]) + "\n" in decks[name], name
        assert echo[form] in runs[name] and "SCF ENDED" in runs[name] and "rc=0" in runs[name].partition("\n")[0], name
        assert ("E6(ABC)" in runs[name]) == form.endswith("-3B"), name
    assert "GCPAUTO" in decks["dia_hse06_pobtzvp_gcpauto"] and "GCP ENERGY (AU)" in runs["dia_hse06_pobtzvp_gcpauto"]
    hand = runs["dia_pbe_pobtzvp_gcpauto_hand"]
    assert "rc=1" in hand.partition("\n")[0] and "ERROR IN GCP INPUT" in hand
    why = C.gcp_refusal({"method_type": "DFT", "functional": "PBE-D3", "basis_set": "POB-TZVP", "basis_set_type": "INTERNAL"})
    assert '"BASIS SET NOT PARAMETRIZED"' in why and "BASIS SET NOT PARAMETRIZED" in hand


def test_enter_at_the_gcp_question_writes_the_base_deck(tmp_path):
    # MACE's default basis (POB-TZVP-REV2): the entry is listed, not offered, with the reason; choosing it is refused
    # (asked again at a terminal; piped, the run stops: UXR2-Q1 Rule B, exit status 2, no deck); Enter = the base deck
    _, questions, log = _convert(tmp_path / "refused", "dia", [ADV_GATE, {"match": GCP_Q, "answer": "2", "once": True}],
                                 status=2)
    asked = _asked_q(questions, GCP_Q)
    assert len(asked) == 2, log[-2000:]
    assert "2. gCP (automatic, GCPAUTO) (not available: CRYSTAL23 has no gCP parameters for POB-TZVP-REV2" in log
    assert "gCP (automatic, GCPAUTO) is not available: CRYSTAL23 has no gCP parameters" in log
    assert '"2" was refused at ' in log, log[-3000:]
    deck, questions, log = _convert(tmp_path / "good", "dia", [ADV_GATE])
    assert len(_asked_q(questions, GCP_Q)) == 1, log[-2000:]
    assert "GCPAUTO" not in deck.split()
    assert deck == (BASE / "convert_dia.d12").read_text()


def test_gcpauto_with_pob_tzvp_goes_after_the_dft_and_dftd3_blocks(tmp_path):
    from mace.gui import setup as S
    rules = S.FIELD["basis_set"].rules("cif2d12", "POB-TZVP") + [ADV_GATE, GCP_CHOOSE,
                                                                 {"match": FORM_Q, "choose": "D3(BJ) + three-body"}]
    deck, questions, log = _convert(tmp_path, "dia", rules)
    lines = deck.splitlines()
    assert lines[lines.index("ENDDFT") + 1:lines.index("ENDDFT") + 7] == list(RECORDS["D3BJ-3B"]) + ["GCPAUTO"], log[-2000:]
    assert lines.count("GCPAUTO") == 1 and lines[lines.index("BASISSET") + 1] == "POB-TZVP"
    # parsed back as the parent's gCP records, and the method read carries the correction
    parsed = CrystalInputParser(str(next((tmp_path / "out").glob("*.d12")))).parse()
    assert parsed["custom_gcp"] == ["GCPAUTO"]
    from mace.codes.crystal.read import CrystalRead
    method = CrystalRead().intent_from_input(next((tmp_path / "out").glob("*.d12"))).method
    assert method is not None and "gCP" in method.corrections


def _gcp_parent(tmp_path, gcp=True):
    """dia_opt with HSE06-D3 on POB-TZVP (an internal basis), with or without GCPAUTO after the DFT block."""
    _parent(tmp_path, ["DFT", "SPIN", "HSE06-D3", "XLGRID", "ENDDFT"], ["GCPAUTO"] if gcp else [])
    d12 = tmp_path / "dia_opt.d12"
    lines = d12.read_text().splitlines()
    i = lines.index("END") if "BASISSET" not in lines else lines.index("BASISSET")
    j = lines.index("DFT")
    lines[i:j] = ["BASISSET", "POB-TZVP"]
    d12.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("gcp,answer,written", [
    (True, None, True),          # Enter: the parent's GCPAUTO, the default
    (True, "1", False),          # None over the parent's: dropped
    (False, None, False),        # Enter: none, as before
    (False, "2", True),          # GCPAUTO chosen on a follow-up
])
def test_the_follow_up_gcp_defaults_to_the_parents(tmp_path, gcp, answer, written):
    _gcp_parent(tmp_path, gcp)
    rules = CUSTOM + ([{"match": GCP_Q, "answer": answer}] if answer else []) + [
        {"match": r"Keep the basis set from the original D12\?", "answer": "y"}]
    deck, questions, log = _followup(tmp_path, rules)
    asked = _asked_q(questions, GCP_Q)
    assert asked and f"(default: {2 if gcp else 1})" in asked[0].get("prompt", "") + asked[0].get("text", ""), log[-2000:]
    lines = deck.splitlines()
    assert (lines.count("GCPAUTO") == 1) == written, log[-2000:]
    if written:
        assert lines[lines.index("ENDDFT") + 1] == "GCPAUTO"


def test_the_gui_gcp_row_lists_both_entries_and_grays_the_second(tmp_path):
    pytest.importorskip("ase")
    _, rows = _setup(tmp_path)
    row = rows["gcp"]
    assert row["label"] == "gCP correction" and row["section"] == "Method"
    heads = [o["head"] for o in row["options"]]
    assert heads == ["None", "gCP (automatic, GCPAUTO)"]
    assert row["options"][1].get("disabled") and "gCP BASIS NOT KNOWN" in row["options"][1]["text"]


@pytest.mark.parametrize("answers,fid,head,offered", [
    ({"basis_set": "POB-TZVP"}, "gcp", "gCP (automatic, GCPAUTO)", True),        # probe b0: taken with HSE06
    ({"basis_set": "POB-TZVP-REV2"}, "gcp", "gCP (automatic, GCPAUTO)", False),
    ({"functional": "PBE"}, "dispersion_form", "D2", True),                        # run b5d: D2 on PBE
    ({}, "dispersion_form", "D2", False),                                          # HSE06: refused
])
def test_the_gui_rows_gray_for_the_forms_settings(tmp_path, answers, fid, head, offered):
    # a basis set or functional changed in the form does not ask the advanced questions again: the rows gray by
    # this run's settings, as the CLI menu does, so GCPAUTO can be picked once the basis set is POB-TZVP
    pytest.importorskip("ase")
    _, rows = _setup(tmp_path, answers)
    o = next(o for o in rows[fid]["options"] if o["head"] == head)
    assert bool(o.get("disabled")) != offered, o
