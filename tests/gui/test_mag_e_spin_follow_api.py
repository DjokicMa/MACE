"""Spin polarized follows Magnetic order, and a follow-up's Magnetic order (MAG-SPEC §4.1, §4.7), server side,
without a browser.

Nonmagnetic is the one setting of the two rows: chosen in Magnetic order it shows Spin polarized read-only at No with
T-19, posts the order alone (a spin answer beside it is not the CLI's: the writer derives the spin from the order),
and writes the study's NM folder without SPIN (CRYSTAL) or with nspin = 1 (Quantum ESPRESSO); a structure without a
magnetic site gets its plain input. Spin polarized turned off by hand keeps its row editable.

A follow-up offers Not set, Nonmagnetic and Custom: Ferromagnetic, Antiferromagnetic and Ferrimagnetic are grayed
with T-18 (a follow-up keeps its parent's cell), the row's default line is T-29 (the parent's ordering when its
study lists it), Nonmagnetic on a spin-polarized parent says T-30, and Custom writes the parent's atoms' starting
spins (CRYSTAL: the follow-up's --atomspin). Not set keeps the parent's ATOMSPIN, and the written deck stays a run of
the parent's ordering (``mace.magnetic.study.find``); Nonmagnetic writes no pointer.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

from mace.gui import setup as S  # noqa: E402
from mace.magnetic import study, texts  # noqa: E402

sys.path.insert(0, str(H.REPO_ROOT / "tests"))
from test_fix_p456b_atomspin import _parent, atomspin_block  # noqa: E402

NIO_CIF = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
O1 O 0.5 0.5 0.5
"""
DIAMOND = """data_C
_cell_length_a 3.567
_cell_length_b 3.567
_cell_length_c 3.567
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F d -3 m'
_symmetry_Int_Tables_number 227
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0 0 0
"""
LISTED = ("ferromagnetic", "antiferromagnetic", "ferrimagnetic")


@pytest.fixture(scope="module")
def nio(tmp_path_factory):
    d = tmp_path_factory.mktemp("nio")
    p = d / "NiO.cif"
    p.write_text(NIO_CIF)
    return p


def _run(src, work, answers=None, mode="cif2d12", calc="OPT"):
    store = {}
    req = S.Request({"source": {"path": src.name}, "answers": answers or {}, "patches": {}, "preview": True,
                     "host": "setup"})
    return S.run_setup(req, mode, calc, work, src, src.name, S.source_key(mode, src),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


def _field(r, key):
    return next((f for f in r["optionform"]["fields"] if f["key"] == key), None)


def _spin_lines(deck):
    return [ln for ln in deck.splitlines() if ln.strip() in ("SPIN", "UHF")]


# ---------------------------------------------------------------- Spin polarized follows Magnetic order

def test_nonmagnetic_shows_spin_polarized_read_only_at_no(nio, tmp_path):
    r = _run(nio, tmp_path / "w", {"magnetic.order": "nonmagnetic"})
    spin = _field(r, "spin")
    assert spin["locked"] == texts.T19
    assert spin["default"]["value"] is False and spin["default"]["display"] == "No"
    assert "--magnetic-order nonmagnetic" in r["command"]
    assert [d["name"].split("/")[0] for d in r["decks"]] == ["NM"]
    assert not _spin_lines(r["decks"][0]["text"])


def test_a_spin_answer_beside_nonmagnetic_is_not_posted_to_the_cli(nio, tmp_path):
    alone = _run(nio, tmp_path / "a", {"magnetic.order": "nonmagnetic"})
    both = _run(nio, tmp_path / "b", {"magnetic.order": "nonmagnetic", "spin": "y"})
    assert both["json_text"] == alone["json_text"]
    assert [d["text"] for d in both["decks"]] == [d["text"] for d in alone["decks"]]
    assert _field(both, "spin")["locked"] == texts.T19


def test_spin_turned_off_by_hand_keeps_its_row_editable(nio, tmp_path):
    r = _run(nio, tmp_path / "w", {"magnetic.order": "nonmagnetic", "spin": "n"})
    assert "locked" not in _field(r, "spin")
    assert [d["name"].split("/")[0] for d in r["decks"]] == ["NM"]
    unset = _run(nio, tmp_path / "u")
    assert "locked" not in _field(unset, "spin")


def test_t17_goes_when_an_order_is_set_or_spin_is_off(nio, tmp_path):
    t17 = texts.for_code("crystal")["T17"].format(El="Ni")
    has = lambda r: [p for p in r["problems"] if p["message"] == t17]           # noqa: E731
    assert has(_run(nio, tmp_path / "u"))
    assert not has(_run(nio, tmp_path / "n", {"magnetic.order": "nonmagnetic"}))
    assert not has(_run(nio, tmp_path / "s", {"spin": "n"}))


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_e_follow")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    (s.root / "NiO.cif").write_text(NIO_CIF)
    (s.root / "diamond.cif").write_text(DIAMOND)
    try:
        yield s
    finally:
        s.stop()


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*")
                  if p.is_file() and not p.name.startswith("."))


def _write(srv, path, answers, calc="OPT", flags=None):
    body = {"source": {"path": path}, "calc_type": calc, "answers": answers, "host": "setup", "wait": 300}
    if flags:
        body["flags"] = flags
    st, _, r = srv.req("api/setup/run", body)
    if st == 202:
        st, r = srv.task_result((st, None, r))
    assert st == 200, r
    save = {"source": {"path": path}, "calc_type": calc, "json_text": r["json_text"], "layout": "own",
            "write_decks": True}
    if flags:
        save["flags"] = flags
    st, _, s = srv.req("api/setup/save", save)
    if st == 202:
        st, s = srv.task_result((st, None, s))
    assert st == 200 and s["code"] == 0, s
    return r, s


def test_write_input_with_nonmagnetic_writes_nm_without_spin_and_diamond_plain(srv):
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    _, s = _write(srv, "NiO.cif", {"magnetic.order": "nonmagnetic"})
    decks = [w for w in s["written"] if w.endswith(".d12")]
    assert len(decks) == 1 and decks[0].startswith("setup/NiO/NM/"), s["written"]
    assert not _spin_lines((srv.root / decks[0]).read_text())
    _, s = _write(srv, "diamond.cif", {"magnetic.order": "nonmagnetic"})
    files = _files(srv.root / "setup" / "diamond")
    assert [f for f in files if f.endswith(".d12") and "/" not in f], files
    assert "magnetic_orderings.json" not in files


def test_quantum_espresso_nonmagnetic_reads_spin_polarized_read_only_and_writes_nspin_1(srv):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": {"magnetic.order": "nonmagnetic"},
            "path": "NiO.cif"}
    st, _, f = srv.req("api/setup/form", body)
    assert st == 200, f
    spin = next(x for x in f["fields"] if x["key"] == "spin.polarized")
    assert spin["locked"] == texts.T19 and spin["default"]["value"] is False and spin["default"]["display"] == "No"
    by_hand = dict(body, values={"magnetic.order": "nonmagnetic", "spin.polarized": False})
    st, _, f = srv.req("api/setup/form", by_hand)
    assert "locked" not in next(x for x in f["fields"] if x["key"] == "spin.polarized")
    shutil.rmtree(srv.root / "setup", ignore_errors=True)
    st, w = srv.task_result(srv.req("api/setup/code/write", {**body, "layout": "own", "wait": 120}), timeout=300)
    assert st == 200 and w["code"] == 0, w
    pwi = [x for x in w["written"] if x.endswith(".pwi")]
    assert len(pwi) == 1 and pwi[0].startswith("setup/NiO/NM/"), w["written"]
    text = (srv.root / pwi[0]).read_text().replace(" ", "")
    assert "nspin=2" not in text and "starting_magnetization" not in text, text[:600]      # pw.x's nspin = 1


# ---------------------------------------------------------------- a follow-up's Magnetic order

def _study_tree(root):
    """``root/NiO/`` with the study of NiO.cif's AFM-2 and the hand-off deck and output in ``AFM-2/``, listed."""
    root.mkdir(parents=True)
    (root / "NiO.cif").write_text(NIO_CIF)
    from mace.magnetic import cli as magnetic_cli
    st = study.plan(magnetic_cli.read_structure(root / "NiO.cif"),
                    study.Request(order="antiferromagnetic", cell="2x", pick=("AFM-2",)), code="crystal",
                    source=root / "NiO.cif")
    study.write(st, study.pick(st), root, name="NiO")
    work = _parent(root / "NiO" / "AFM-2")
    study.add_inputs(root / "NiO", "AFM-2", [work / "nio.d12"])
    return work


def _follow(srv, rel, answers=None, flags=None):
    body = {"source": {"path": rel}, "calc_type": "SP", "answers": answers or {}, "host": "setup", "wait": 300}
    if flags:
        body["flags"] = flags
    st, _, r = srv.req("api/setup/run", body)
    if st == 202:
        st, r = srv.task_result((st, None, r))
    assert st == 200, r
    return r


def _save_follow(srv, rel, r, flags=None):
    body = {"source": {"path": rel}, "calc_type": "SP", "json_text": r["json_text"], "write_decks": True}
    if flags:
        body["flags"] = flags
    st, _, s = srv.req("api/setup/save", body)
    if st == 202:
        st, s = srv.task_result((st, None, s))
    assert st == 200 and s["code"] == 0, s
    return s


def test_a_follow_up_offers_not_set_nonmagnetic_and_custom_with_its_parent_s_line(srv):
    work = _study_tree(srv.root / "f1")
    rel = (work / "nio.out").relative_to(srv.root).as_posix()
    r = _follow(srv, rel)
    keys = [f["key"] for f in r["optionform"]["fields"]]
    assert keys[keys.index("spin") + 1:keys.index("spin") + 3] == ["magnetic.order", "magnetic.moments"]
    assert not [k for k in keys if k.startswith("magnetic.") and k not in ("magnetic.order", "magnetic.moments")]
    order = _field(r, "magnetic.order")
    offered = {c["value"]: c for c in order["choices"]}
    assert [v for v, c in offered.items() if c["offered"]] == ["nonmagnetic", "custom"]
    for v in LISTED:
        assert offered[v]["reason"] == texts.T18
    assert order["default"]["line"] == "Not set: as the parent (AFM-2, antiferromagnetic)"
    assert _field(r, "magnetic.moments")["visible_when"] == {"op": "eq", "ref": "field:magnetic.order",
                                                             "value": "custom"}
    assert not [a for a in r["argv"] if a.startswith("--magnetic") or a == "--atomspin"]
    assert atomspin_block(r["decks"][0]["text"]) is not None          # the parent's ATOMSPIN, as before
    s = _save_follow(srv, rel, r)
    deck = [w for w in s["written"] if w.endswith(".d12")][0]
    assert (srv.root / deck).parent.joinpath("magnetic_ordering.json").is_file()
    found = study.find(srv.root / deck)
    assert found is not None and found[1]["id"] == "AFM-2"


def test_a_follow_up_s_rows_are_the_parent_s_atoms_under_custom(srv):
    work = _study_tree(srv.root / "f2")
    rel = (work / "nio.out").relative_to(srv.root).as_posix()
    r = _follow(srv, rel)
    m = _field(r, "magnetic.moments")
    assert [(x["label"], x["element"]) for x in m["sites"]] == [(x["label"], x["element"]) for x in r["site_labels"]]
    c = _follow(srv, rel, {"magnetic.order": "custom", "magnetic.moments": {"1": 2, "2": 2}})
    a = c["argv"]
    assert a[a.index("--atomspin"):a.index("--atomspin") + 4] == ["--atomspin", "1=1", "--atomspin", "2=1"], a
    assert atomspin_block(c["decks"][0]["text"]) != atomspin_block(r["decks"][0]["text"])
    s = _save_follow(srv, rel, c)
    assert "--atomspin 1=1 --atomspin 2=1" in s["command"]


def test_nonmagnetic_on_a_spin_polarized_parent_says_t30_and_writes_no_pointer(srv):
    work = _study_tree(srv.root / "f3")
    rel = (work / "nio.out").relative_to(srv.root).as_posix()
    r = _follow(srv, rel, {"magnetic.order": "nonmagnetic"})
    assert _field(r, "magnetic.order")["note"] == texts.T30
    assert _field(r, "spin")["locked"] == texts.T19
    deck = r["decks"][0]["text"]
    assert atomspin_block(deck) is None and not _spin_lines(deck)
    s = _save_follow(srv, rel, r)
    written = [w for w in s["written"] if w.endswith(".d12")][0]
    assert study.find(srv.root / written) is None


def test_a_parent_outside_a_study_says_its_starting_spins(srv):
    work = _parent(srv.root / "f4")
    rel = (work / "nio.out").relative_to(srv.root).as_posix()
    r = _follow(srv, rel)
    assert _field(r, "magnetic.order")["default"]["line"] == texts.T29["spins"]


def test_quantum_espresso_s_follow_up_form_grays_the_listed_orders(srv):
    src = H.REPO_ROOT / "tests" / "data" / "qe" / "hpcc_mag" / "nio_afm_label"
    d = srv.root / "qf"
    d.mkdir(exist_ok=True)
    for p in src.iterdir():
        shutil.copyfile(p, d / p.name)
    pwo = next(p.name for p in d.iterdir() if p.suffix == ".pwo")
    st, _, f = srv.req("api/setup/form", {"selection": {"code": "qe", "calc_type": "SP"}, "values": {},
                                          "path": "qf/" + pwo})
    assert st == 200, f
    keys = [x["key"] for x in f["fields"] if x["key"].startswith("magnetic.")]
    assert keys == ["magnetic.order", "magnetic.moments"], keys
    order = next(x for x in f["fields"] if x["key"] == "magnetic.order")
    offered = {c["value"]: c for c in order["choices"]}
    assert [v for v, c in offered.items() if c["offered"]] == ["nonmagnetic", "custom"]
    assert all(offered[v]["reason"] == texts.T18 for v in LISTED)
    assert order["default"]["line"] == texts.T29["spins"]


def test_an_input_opened_without_its_run_keeps_a_new_calculation_s_rows():
    """A code's input opened as the source of a new calculation (no run beside it: the answer's follow-up is an input)
    keeps the rows of a new calculation; the follow-up's rows are a finished run's only."""
    import types
    from mace.gui import magnetic_routes
    from mace.magnetic import form
    new = [f["key"] for f in form.fields("qe")]
    ans = types.SimpleNamespace(follow=types.SimpleNamespace(refusal=None, input="NiO.pwi"), parent_values={}, cif=None)
    out = magnetic_routes.stamp({"fields": [dict(f) for f in form.fields("qe")]}, {"values": {}}, ans)
    assert [f["key"] for f in out["fields"]] == new
    ans.follow.input = None
    out = magnetic_routes.stamp({"fields": [dict(f) for f in form.fields("qe")]}, {"values": {}}, ans)
    assert [f["key"] for f in out["fields"]] == ["magnetic.order", "magnetic.moments"]
