"""Tests for ``mace/core/naming.py``: the naming grammar (CORE contract §13; SPEC §5.7; P8 "Naming tests").

The N4(a) parts list file names only (no file is opened). The corpus parts read the names of the read-only
``test/`` corpus and skip without it; run them under ``$RO``.
"""
import itertools
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from corpus_golden import item_08
from helpers import REPO_ROOT, minimal_env
from mace.core import naming
from mace.core.identity import material_id_from_file
from mace.core.naming import (BASIS_TOKENS, CLASS_TOKENS, CODE_TOKENS, CODE_VOCAB, FF_CLASSES, FF_METHODS,
                              MATERIAL_RE, OPTIONAL_SLOTS, RESERVED_CODE_TOKENS, SLOTS, FormattedName,
                              NameParts, TokenPolicy, auto_omitted, effective_omit, format_name,
                              is_variant_token, parse_name, token_policy)

BASE_CALCS = ("sp", "opt", "freq", "band", "doss", "transport", "tau", "charge", "potential", "chgpot",
              "orbitals", "elastic", "eos", "qha", "cphf", "phonopy")
GOOD_CALCS = BASE_CALCS + ("opt2", "phonopy3", "nve", "nvt300K", "nvt298p15K", "npt298p15K1bar",
                           "npt300K1p01325bar", "npt300K10GPa", "nvt300K-metad", "muvt300K-umb", "osm", "train")
BAD_CALCS = ("nvt298.15K", "nvt298p15", "nvtK", "md", "scf", "opt-2", "opt_2", "")
REASON = "another run in this folder or the database differs only in %s"


def _parts(material="SOD", cls="dft", code="crys", calc="opt", method="PBE", **kw):
    return NameParts(material, cls, code, calc, method, **kw)


def _omit_sets():
    return [frozenset(c) for r in range(len(OPTIONAL_SLOTS) + 1) for c in itertools.combinations(OPTIONAL_SLOTS, r)]


# --- 1. vocabularies ------------------------------------------------------------------------------

def test_vocabularies():
    assert CLASS_TOKENS == {"dft", "hf", "post", "xtb", "dftb", "mlip", "ff", "md"}
    assert FF_CLASSES == {"ff", "md"} and FF_CLASSES <= CLASS_TOKENS
    assert "crys" in CODE_VOCAB
    assert not CODE_VOCAB & RESERVED_CODE_TOKENS
    assert set(CODE_TOKENS.values()) <= CODE_VOCAB
    assert CODE_TOKENS["crystal"] == "crys"
    assert SLOTS == ("material", "class", "code", "calc", "method", "basis", "tag")
    assert OPTIONAL_SLOTS == SLOTS[1:]
    assert all(t == t.lower() for t in CLASS_TOKENS | CODE_VOCAB | RESERVED_CODE_TOKENS | BASIS_TOKENS)


# --- 2. calc tokens -------------------------------------------------------------------------------

@pytest.mark.parametrize("calc", GOOD_CALCS)
def test_calc_tokens_accepted(calc):
    assert naming.CALC_RE.fullmatch(calc)
    assert _parts(calc=calc).calc == calc
    p = parse_name("SOD_dft_crys_%s_PBE" % calc.upper())
    assert p is not None and p.calc == calc


@pytest.mark.parametrize("calc", BAD_CALCS)
def test_calc_tokens_rejected(calc):
    assert naming.CALC_RE.fullmatch(calc) is None
    with pytest.raises(ValueError, match="^N0: "):
        _parts(calc=calc)
    p = parse_name("SOD_dft_crys_%s_PBE" % calc)
    assert p is None or p.calc != calc


@pytest.mark.parametrize("calc", ["OPT", "nvt300k", "NVT298P15K", "npt300K10gpa", "nvt300K-METAD"])
def test_calc_tokens_must_be_canonical_in_parts(calc):
    with pytest.raises(ValueError, match="^N0: "):
        _parts(calc=calc)


# --- 3. round trip --------------------------------------------------------------------------------

def test_round_trip_full_and_reduced():
    materials = ("SOD", "1_dia", "diamond_cphf", "TiPbO3_mp-19845_sg221_sym", "a_dft_crys")
    methods = ("HSEsol3c", "PBE", "HSE06-D3", "PBE0+U")
    tag_sets = ((), ("atomonly",), ("a", "b-2"))
    bases = (None,) + tuple(sorted(BASIS_TOKENS))
    pairs = [(c, m) for c in sorted(CLASS_TOKENS - FF_CLASSES) for m in methods]
    pairs += [(c, m) for c in sorted(FF_CLASSES) for m in sorted(FF_METHODS)]
    omits = _omit_sets()
    seen, checked, refused = set(), 0, 0
    for k, (material, (cls, method), calc) in enumerate(itertools.product(materials, pairs, GOOD_CALCS)):
        tags = tag_sets[k % len(tag_sets)]
        basis = bases[(k // len(tag_sets)) % len(bases)]
        p = _parts(material, cls, "crys", calc, method, basis=basis, tags=tags)
        seen.add((method, tags, basis))
        full = format_name(p)
        assert parse_name(full.name) == p
        assert parse_name(full.name).form == "full"
        for omit in omits:
            try:
                f = format_name(p, omit=omit)
            except ValueError as exc:
                assert str(exc).startswith("N2: ")
                refused += 1
                continue
            assert isinstance(f, FormattedName) and f.written_back == ()
            assert f.written_slots[0] == "material"
            if f.written_slots == ("material",):
                assert f.name == material
            else:
                assert f.name.startswith(material + "_")
            back = parse_name(f.name, record=p.tokens(), written_slots=f.written_slots)
            assert back == p, (f.name, omit)
            dropped = any(s in omit for s in ("class", "code", "calc", "method"))
            dropped = dropped or ("basis" in omit and basis is not None) or ("tag" in omit and tags != ())
            assert back.form == ("reduced" if dropped else "full"), (f.name, omit)
            checked += 1
    assert {m for m, _, _ in seen} == set(methods) | FF_METHODS and {t for _, t, _ in seen} == set(tag_sets)
    assert {b for _, _, b in seen} == set(bases)
    print("round trip: %d names checked, %d reduced forms refused (N2)" % (checked, refused))


def test_round_trip_literals():
    assert format_name(_parts(method="HSEsol3c")).name == "SOD_dft_crys_opt_HSEsol3c"
    f = format_name(_parts(calc="nvt298p15K", tags=("x-1",)))
    assert f.name == "SOD_dft_crys_nvt298p15K_PBE_x-1"
    assert f.written_slots == ("material", "class", "code", "calc", "method", "tag")
    assert parse_name(f.name) == _parts(calc="nvt298p15K", tags=("x-1",))
    r = format_name(_parts(), omit=frozenset({"code"}))
    assert r.name == "SOD_dft_opt_PBE" and r.written_slots == ("material", "class", "calc", "method")


# --- 4. force-field classes -----------------------------------------------------------------------

def test_ff_md_need_force_field_methods():
    if FF_METHODS:
        pytest.skip("FF_METHODS is filled (PQ-A): test_round_trip_full_and_reduced covers ff/md")
    for cls in sorted(FF_CLASSES):
        with pytest.raises(ValueError, match="^N0: "):
            _parts(cls=cls, calc="nvt300K", method="UFF")
    assert parse_name("SOD_md_crys_nvt300K_UFF") is None
    assert parse_name("SOD_ff_crys_opt_UFF4MOF") is None


# --- 5. N1: leftmost parse and None ---------------------------------------------------------------

def test_parse_leftmost_and_none():
    p = parse_name("x_hf_y_dft_crys_sp_PBE")
    assert p == _parts("x_hf_y", "dft", "crys", "sp", "PBE") and p.form == "full"
    for stem in ("dft_crys_opt_PBE", "SOD_dft_crys_opt", "SOD_dft_vasp_opt_PBE", "SOD_xtb_xtb_opt_GFN2",
                 "a.b_dft_crys_opt_PBE", "SOD_dft_crys_opt_PBE_a.b", "", "_", "SOD_dft_crys_opt_PBE_",
                 "SOD__dft_crys_opt_PBE", "SOD_dft_crys_opt_PBE.out", "SOD_dƒt_crys_opt_PBE"):
        assert parse_name(stem) is None, stem
    if "qe" not in CODE_VOCAB:
        assert parse_name("SOD_dft_qe_opt_PBE") is None
    assert parse_name("SOD_DFT_CRYS_OPT_PBE") == _parts()
    assert parse_name("SOD_DFT_CRYS_OPT_pbe").method == "pbe"
    for bad in (1, None, b"SOD_dft_crys_opt_PBE", Path("SOD_dft_crys_opt_PBE")):
        with pytest.raises(TypeError):
            parse_name(bad)


def test_parse_basis_and_tags():
    assert parse_name("SOD_dft_crys_opt_PBE_a_b-2").tags == ("a", "b-2")
    for basis in sorted(BASIS_TOKENS):
        p = parse_name("SOD_dft_crys_opt_PBE_%s_x" % basis.upper())
        assert p.basis == basis and p.tags == ("x",)


# --- 6. N2: format refuses ------------------------------------------------------------------------

def test_format_refuses():
    def _raises(make):
        with pytest.raises(ValueError) as exc:
            make()
        assert str(exc.value).startswith(("N0: ", "N2: ")), str(exc.value)

    _raises(lambda: format_name(_parts("x_dft_crys_opt")))
    for material in ("", "_a", "a_", "a__b", "a/b", "a b", "a.b", "a+b"):
        _raises(lambda: format_name(_parts(material)))
    _raises(lambda: format_name(_parts(), omit=frozenset({"material"})))
    _raises(lambda: format_name(_parts(), omit=frozenset({"spin"})))
    _raises(lambda: format_name(_parts(), omit="class"))
    _raises(lambda: format_name(_parts("a_dft_crys"), omit=frozenset({"class", "code"})))
    for basis in sorted(BASIS_TOKENS):
        _raises(lambda: format_name(_parts(tags=(basis,))))
    with pytest.raises(TypeError):
        format_name("SOD_dft_crys_opt_PBE")
    assert format_name(_parts("a_dft_crys")).name == "a_dft_crys_dft_crys_opt_PBE"


# --- 7. reduced names need the record -------------------------------------------------------------

def test_reduced_needs_the_record():
    p = _parts(tags=("a",))
    f = format_name(p, omit=frozenset({"class"}))
    assert f.name == "SOD_crys_opt_PBE_a"
    assert parse_name(f.name, record=p.tokens(), written_slots=f.written_slots) == p
    # the omitted value is the record's own: a record that differs there gives its own parts back
    hf = replace(p, cls="hf")
    assert parse_name(f.name, record=hf.tokens(), written_slots=f.written_slots) == hf
    # a record that differs in a written slot, or whose written slots are not the name's, gives None
    for other in (replace(p, method="PBE0"), replace(p, calc="sp"), replace(p, material="SOD_x"),
                  replace(p, tags=("b",)), replace(p, tags=("a", "b"))):
        assert parse_name(f.name, record=other.tokens(), written_slots=f.written_slots) is None
    assert parse_name(f.name, record=p.tokens(), written_slots=SLOTS) is None
    assert parse_name(f.name, record=p.tokens(), written_slots=("material", "calc", "method", "tag")) is None
    assert parse_name(f.name, record=p.tokens(), written_slots=f.written_slots[1:]) is None
    assert parse_name(f.name, record=p.tokens(), written_slots=f.written_slots + ("spin",)) is None
    assert parse_name(f.name, record=p.tokens(), written_slots="material") is None
    assert parse_name(f.name, record=(("material", "SOD"),), written_slots=f.written_slots) is None
    assert parse_name(f.name, record=p.tokens() + (("spin", "u"),), written_slots=f.written_slots) is None
    assert parse_name(f.name, record=[("material", "SOD", "x")], written_slots=f.written_slots) is None
    # slot tokens match case-insensitively, the material and the method exactly
    assert parse_name("SOD_CRYS_OPT_PBE_A", record=p.tokens(), written_slots=f.written_slots) == p
    assert parse_name("sod_crys_opt_PBE_a", record=p.tokens(), written_slots=f.written_slots) is None
    assert parse_name("SOD_crys_opt_pbe_a", record=p.tokens(), written_slots=f.written_slots) is None
    # without a record a reduced name never gives the record's parts
    for omit in _omit_sets():
        try:
            g = format_name(p, omit=omit)
        except ValueError:
            continue
        if parse_name(g.name, record=p.tokens(), written_slots=g.written_slots).form == "reduced":
            assert parse_name(g.name) != p, g.name
    assert parse_name("SOD_dft_opt_PBE") is None
    # a record without written_slots reads a full name only
    assert parse_name("SOD_dft_crys_opt_PBE_a", record=p.tokens()) == p
    assert parse_name(f.name, record=p.tokens()) is None
    # written_slots without a record: the plain parse, kept only when it writes exactly those slots
    full = format_name(p)
    assert parse_name(full.name, written_slots=full.written_slots) == p
    assert parse_name(full.name, written_slots=f.written_slots) is None


# --- 8. N3: the collision guard -------------------------------------------------------------------

def test_collision_guard():
    p = _parts(tags=("a",))
    omit_class = frozenset({"class"})
    # (a) another run differs only in the omitted class
    f = format_name(p, omit=omit_class, existing=[replace(p, cls="hf")])
    assert f.written_back == (("class", REASON % "class"),)
    assert f.name == "SOD_dft_crys_opt_PBE_a" and "class" in f.written_slots
    assert parse_name(f.name, record=p.tokens(), written_slots=f.written_slots) == p
    # (b) class first; the tag only while the clash remains
    both = frozenset({"class", "tag"})
    e1 = replace(p, cls="hf", tags=("b",))
    f = format_name(p, omit=both, existing=[e1])
    assert f.written_back == (("class", REASON % "class"),) and f.name == "SOD_dft_crys_opt_PBE"
    e2 = replace(p, tags=("b",))
    f = format_name(p, omit=both, existing=[e1, e2])
    assert f.written_back == (("class", REASON % "class"), ("tag", REASON % "tag"))
    assert f.name == "SOD_dft_crys_opt_PBE_a"
    # (c) the same run is no clash, whatever form it was read in
    for same in (p, replace(p, form="reduced")):
        assert format_name(p, omit=omit_class, existing=[same]).written_back == ()
    # (d) another material is no clash
    assert format_name(p, omit=omit_class, existing=[replace(p, material="SOD2", cls="hf")]).written_back == ()
    # a run that differs in a written slot already has another name
    assert format_name(p, omit=omit_class, existing=[replace(p, cls="hf", calc="sp")]).written_back == ()
    # (e) written slots compare case-folded (file systems may ignore case)
    f = format_name(p, omit=omit_class, existing=[replace(p, cls="hf", method="pbe")])
    assert f.written_back == (("class", REASON % "class"),)
    # an omitted slot without a value is never written back
    f = format_name(p, omit=frozenset({"basis", "class"}), existing=[replace(p, cls="hf")])
    assert [s for s, _ in f.written_back] == ["class"]
    # (f) an iterable is read once
    gen = (e for e in [e1, e2])
    assert format_name(p, omit=both, existing=gen) == format_name(p, omit=both, existing=[e1, e2])
    with pytest.raises(TypeError):
        format_name(p, omit=omit_class, existing=["SOD_hf_crys_opt_PBE_a"])


# --- 9-11. N4(a): names that parse keep the canonical material id ---------------------------------

def _names_under(rel):
    names = set()
    for p in (REPO_ROOT / rel).rglob("*"):
        if p.is_file():
            n = p.name[:-3] if p.name.endswith(".xz") else p.name
            if item_08._wanted(n):
                names.add(n)
    return sorted(names, key=str)


def _corpus_names():
    root = REPO_ROOT / "test"
    if not root.is_dir():
        pytest.skip("[needs corpus] test/ absent")
    if not any(root.iterdir()):
        pytest.skip("[needs corpus] test/ is an empty mount point: run under $RO")
    names = []
    for folder in item_08.CORPUS_DIRS:
        d = root / folder
        if d.is_dir():
            names += sorted((n for n in os.listdir(str(d)) if item_08._wanted(n) and (d / n).is_file()), key=str)
    return names


def _check_n4a(names, label):
    parsed, bad = 0, []
    for name in names:
        p = parse_name(Path(name).stem)
        if p is None:
            continue
        parsed += 1
        canonical = material_id_from_file(name)
        if p.material != canonical:
            bad.append((name, p.material, canonical))
    print("N4(a) %s: %d names, %d parsed / %d None" % (label, len(names), parsed, len(names) - parsed))
    assert not bad, "N4(a) fails (CORE N4: a stop, hand the list over): %r" % (bad,)


def test_n4a_suite_names():
    names = item_08._suite_names(REPO_ROOT)
    assert len(names) >= 132
    _check_n4a(names, "suite")


def test_n4a_corpus_names():
    names = _corpus_names()
    assert len(names) >= 1673
    _check_n4a(names, "corpus")


@pytest.mark.parametrize("rel,least", [("examples/gui", 12), ("tests/data", 113)])
def test_n4a_other_repo_names(rel, least):
    names = _names_under(rel)
    assert len(names) >= least
    _check_n4a(names, rel)


# --- 12. the material id is the same in every token mode ------------------------------------------

def _mode_omits():
    def pol(value):
        return token_policy(None, None, value)
    one, two = auto_omitted(["crystal"], ["dft"]), auto_omitted(["crystal", "qe"], ["dft"])
    assert one == {"code", "class"} and two == {"class"}
    assert effective_omit(pol(None), has_legacy_names=True) is None
    return [("full", effective_omit(pol("full"), has_legacy_names=False)),
            ("material,calc,method", effective_omit(pol("material,calc,method"), has_legacy_names=True)),
            ("auto, one code", effective_omit(pol("auto"), has_legacy_names=True, auto_omitted=one)),
            ("auto, two codes", effective_omit(pol("auto"), has_legacy_names=True, auto_omitted=two)),
            ("legacy, no legacy names", effective_omit(pol("legacy"), has_legacy_names=False))]


def _check_modes(names, label):
    modes = _mode_omits()
    ids = sorted({material_id_from_file(n) for n in names}, key=str)
    outside = [m for m in ids if not MATERIAL_RE.fullmatch(m)]
    bad = []
    for m in ids:
        if m in outside:
            continue
        p = _parts(m)
        full = parse_name(format_name(p).name)
        if full is None or full.material != m:
            bad.append((m, "full, no record", full))
        for mode, omit in modes:
            try:
                f = format_name(p, omit=omit)
            except ValueError as exc:
                bad.append((m, mode, str(exc)))
                continue
            back = parse_name(f.name, record=p.tokens(), written_slots=f.written_slots)
            if back is None or back.material != m:
                bad.append((m, mode, f.name, back))
    print("modes %s: %d ids, %d outside MATERIAL_RE %r" % (label, len(ids), len(outside), outside[:20]))
    assert not bad, bad


def test_material_id_same_in_every_mode():
    names = item_08._suite_names(REPO_ROOT) + _names_under("examples/gui") + _names_under("tests/data")
    _check_modes(names, "suite + examples/gui + tests/data")
    # N4(b): the legacy rule does not give a grammar name's material (why P8-A2's pre-check exists)
    assert parse_name("SOD_dft_crys_opt_HSEsol3c").material == "SOD"
    # CORE §13 N4 (contracts/CORE.md): a grammar name's material id is parts.material through P8-A2's
    # pre-check; N1 reads the material as the tokens before the class/code/calc/method window: "SOD"
    assert material_id_from_file("SOD_dft_crys_opt_HSEsol3c.out") == "SOD"


def test_material_id_same_in_every_mode_corpus():
    _check_modes(_corpus_names(), "corpus")


# --- 13. token policy -----------------------------------------------------------------------------

POLICY_EXPECT = {"legacy": ("legacy", ()), "full": ("full", SLOTS), "auto": ("auto", ()),
                 "material,calc,method": ("list", ("material", "calc", "method")),
                 "calc": ("list", ("material", "calc"))}


@pytest.mark.parametrize("value", sorted(POLICY_EXPECT))
def test_token_policy_same_answer_from_each_source(value):
    got = [token_policy(value, None, None), token_policy(None, value, None), token_policy(None, None, value)]
    assert len({(t.mode, t.slots, t.notes) for t in got}) == 1
    assert (got[0].mode, got[0].slots) == POLICY_EXPECT[value]
    assert [t.origin for t in got] == ["profile", "site", "flag"]
    assert all(isinstance(t, TokenPolicy) for t in got)


def test_token_policy_precedence():
    values = {"flag": "full", "profile": "auto", "site": "material,calc,method"}
    for mask in itertools.product((False, True), repeat=3):
        given = {k: (values[k] if on else None) for k, on in zip(("profile", "site", "flag"), mask)}
        pol = token_policy(given["profile"], given["site"], given["flag"])
        winner = next((k for k in ("flag", "profile", "site") if given[k] is not None), None)
        if winner is None:
            assert pol == TokenPolicy("legacy", (), "default")
        else:
            assert (pol.mode, pol.slots, pol.origin) == POLICY_EXPECT[values[winner]] + (winner,), given


def test_token_policy_normalizes_lists():
    pol = token_policy(None, None, " method, Material ,calc,method")
    assert (pol.mode, pol.slots, pol.notes) == ("list", ("material", "calc", "method"), ())
    pol = token_policy(None, "calc,class", None)
    assert (pol.mode, pol.slots, pol.origin) == ("list", ("material", "class", "calc"), "site")
    assert pol.notes == ("material is always written (added)",)
    assert token_policy("FULL ", None, None) == TokenPolicy("full", SLOTS, "profile")


@pytest.mark.parametrize("value", ["", "  ", "short", "material,spin", "material,,calc", "material,"])
def test_token_policy_refuses(value):
    with pytest.raises(ValueError) as exc:
        token_policy(None, None, value)
    msg = str(exc.value)
    assert msg.startswith("N5: ")
    assert all(s in msg for s in SLOTS) and all(w in msg for w in ("legacy", "full", "auto"))


# --- 14. effective_omit and auto_omitted ----------------------------------------------------------

def test_effective_omit_and_auto_omitted():
    def pol(value):
        return token_policy(None, None, value)
    assert effective_omit(pol("legacy"), has_legacy_names=True) is None
    assert effective_omit(pol("legacy"), has_legacy_names=False) == frozenset()
    assert effective_omit(pol(None), has_legacy_names=True) is None
    assert effective_omit(pol(None), has_legacy_names=False) == frozenset()
    assert effective_omit(pol("auto"), has_legacy_names=False, auto_omitted=frozenset({"class"})) == frozenset()
    assert effective_omit(pol("auto"), has_legacy_names=True, auto_omitted=frozenset({"class"})) == {"class"}
    assert effective_omit(pol("auto"), has_legacy_names=True) == frozenset()
    for legacy in (True, False):
        assert effective_omit(pol("full"), has_legacy_names=legacy) == frozenset()
        assert effective_omit(pol("material,calc,method"), has_legacy_names=legacy) == {"class", "code", "basis",
                                                                                        "tag"}
        assert effective_omit(pol("material"), has_legacy_names=legacy) == set(OPTIONAL_SLOTS)
    for got in (effective_omit(pol("full"), has_legacy_names=True),
                effective_omit(pol("calc"), has_legacy_names=True)):
        assert type(got) is frozenset
    with pytest.raises(ValueError, match="^N5: "):
        effective_omit(pol("auto"), has_legacy_names=True, auto_omitted=frozenset({"material"}))
    with pytest.raises(ValueError, match="^N5: "):
        effective_omit(pol("auto"), has_legacy_names=True, auto_omitted=frozenset({"spin"}))

    assert auto_omitted([], []) == frozenset()
    assert auto_omitted(["crystal"], ["dft"]) == {"code", "class"}
    assert auto_omitted(["crystal", "crystal"], ["dft", "hf"]) == {"code"}
    assert auto_omitted(["crystal", "qe"], ["dft"]) == {"class"}
    assert auto_omitted(["crystal", "xtb"], []) == frozenset()          # a hidden code keeps the slot
    assert auto_omitted(iter(["crystal"]), iter(["dft", "dft"])) == {"code", "class"}
    assert type(auto_omitted([], [])) is frozenset
    with pytest.raises(TypeError):
        auto_omitted("crystal", [])


# --- 15. variant tokens ---------------------------------------------------------------------------

def test_is_variant_token():
    for tok in ("a", "A-1", "x" * 48, "0", "-"):
        assert is_variant_token(tok), tok
    for tok in ("", "a_b", "a.b", "x" * 49, "a b", None, b"a", 1, "é", "a\n"):
        assert not is_variant_token(tok), tok


# --- 16. record shape -----------------------------------------------------------------------------

def test_name_parts_record_shape():
    from mace.core.run import RunRecord
    p = _parts(calc="nvt298p15K", tags=("a", "b-2"))
    toks = p.tokens()
    assert toks == (("material", "SOD"), ("class", "dft"), ("code", "crys"), ("calc", "nvt298p15K"),
                    ("method", "PBE"), ("tag", "a"), ("tag", "b-2"))
    r = RunRecord(code="crystal", calc_type="OPT", material_id="SOD", name_tokens=toks,
                  written_slots=format_name(p).written_slots)
    assert r.name_tokens == toks
    assert NameParts.from_tokens(toks) == p
    assert NameParts.from_tokens([list(t) for t in toks]) == p
    for bad in (toks[1:], toks + (("method", "x"),), toks + (("spin", "u"),)):
        with pytest.raises(ValueError, match="^N0: "):
            NameParts.from_tokens(bad)
    with pytest.raises(FrozenInstanceError):
        p.material = "x"
    assert hash(p) == hash(replace(p, form="reduced")) and p == replace(p, form="reduced")
    assert len({p, replace(p, form="reduced"), _parts()}) == 2
    with pytest.raises(ValueError, match="^N0: "):
        replace(p, form="short")
    with pytest.raises(ValueError, match="^N0: "):
        _parts(tags=["a"])
    with pytest.raises(ValueError, match="^N0: "):
        _parts(basis="")


# --- 17. imports alone ----------------------------------------------------------------------------

def test_import_alone():
    # Only what the import adds counts: site may load an environment's own .pth helpers before it.
    code = ("import sys; sys.path.insert(0, %r); before = set(sys.modules); import mace.core.naming; "
            "print(sorted(m for m in set(sys.modules) - before if m.split('.')[0] not in sys.stdlib_module_names))"
            % str(REPO_ROOT))
    proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(REPO_ROOT), capture_output=True,
                          text=True, env=minimal_env(), timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "['mace', 'mace.core', 'mace.core.naming']", proc.stdout
