"""Custom's rows of Magnetic order, server side, without a browser (MAG-SPEC §4.4, §4.6).

The list's route answers Custom with what the rows show: one row per element, one row per set of symmetry-equivalent
atoms ("Per site…", its Wyckoff orbit), the warning a linked row shows before its atoms are set separately (T-1 with
the group the server finds for two atoms, T-2 for more), each atom's name and fractional position for the split rows,
the line under the rows (T-3), T-21 when the pattern was flipped as a whole, and T-31 naming the listed ordering the
pattern equals. Write Input with Custom writes the CUSTOM folder of the structure's study.
"""
import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

from mace.magnetic import form, texts  # noqa: E402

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
# NiO's two-formula-unit tetragonal cell (a = 4.17 / sqrt 2), written out in P1: its two Ni atoms are one orbit of
# Fm-3m, so opposite moments on them lower the symmetry
NIO_TET = """data_NiO_tet
_cell_length_a 2.94864
_cell_length_b 2.94864
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
_symmetry_Int_Tables_number 1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni1 Ni 0 0 0
Ni2 Ni 0.5 0.5 0.5
O1 O 0.5 0.5 0
O2 O 0 0 0.5
"""
TYPE_I = {"1": 2, "2": 2, "3": -2, "4": -2}


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_e_custom")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    (s.root / "NiO.cif").write_text(NIO_CIF)
    (s.root / "NiO_tet.cif").write_text(NIO_TET)
    try:
        yield s
    finally:
        s.stop()


def _custom(srv, path, moments, code="crystal"):
    st, _, r = srv.req("api/setup/magnetic", {"path": path, "code": code, "order": "custom", "moments": moments})
    assert st == 200, r
    assert "custom" in r, sorted(r)
    return r


def test_per_site_names_the_four_ni_of_the_cubic_cell_and_t2_is_their_warning(srv):
    r = _custom(srv, "NiO.cif", {"Ni": 2})
    c = r["custom"]
    ni = [o for o in c["orbits"] if o["element"] == "Ni"]
    assert len(ni) == 1, c["orbits"]
    o = ni[0]
    assert o["atoms"] == [1, 2, 3, 4] and o["wyckoff"] == "4a" and o["name"] == "Ni ×4 (4a)"
    assert o["key"] == "Ni" and o["linked"] is True and o["equivalent_in"] == "Fm-3m"
    assert o["split"]["text"] == texts.T2.format(G="Fm-3m (225)", n=4, El="Ni")
    assert o["split"]["button"] == texts.BUTTONS["T2"] and "signs" not in o["split"]
    assert [e["key"] for e in c["elements"]] == ["Ni", "O"]
    assert c["elements"][0]["atoms"] == [1, 2, 3, 4]
    assert c["symmetry"] == texts.T3["unchanged"].format(G="Fm-3m", G_number=225)
    assert c["flipped"] is None


def test_the_split_rows_name_each_atom_with_its_position(srv):
    c = _custom(srv, "NiO.cif", {"Ni": 2})["custom"]
    atoms = {a["atom"]: a for a in c["atoms"]}
    assert [atoms[i]["name"] for i in (1, 2, 3, 4)] == ["Ni1", "Ni2", "Ni3", "Ni4"]
    assert atoms[1]["frac"] == [0.0, 0.0, 0.0] and atoms[2]["frac"] == [0.0, 0.5, 0.5]
    assert atoms[1]["element"] == "Ni" and atoms[5]["element"] == "O"


def test_moments_two_two_minus_two_minus_two_lower_the_symmetry_and_name_afm_1(srv):
    r = _custom(srv, "NiO.cif", dict(TYPE_I))
    assert r["custom"]["symmetry"] == "Symmetry with these moments: P4/mmm (123), lowered from Fm-3m (225)."
    assert r["equals"]["text"] == "This is AFM-1 of cells up to 2×: ferromagnetic (001) planes, alternating (type I)."
    assert r["custom"]["flipped"] is None


def test_a_pattern_starting_down_is_flipped_as_a_whole_and_says_so(srv):
    r = _custom(srv, "NiO.cif", {"1": -2, "2": -2, "3": 2, "4": 2})
    assert r["custom"]["flipped"] == texts.T21
    assert r["equals"]["id"] == "AFM-1"


def test_two_equivalent_ni_get_t1_with_the_group_the_server_finds(srv):
    c = _custom(srv, "NiO_tet.cif", {"Ni": 2})["custom"]
    o = next(x for x in c["orbits"] if x["element"] == "Ni")
    assert o["atoms"] == [1, 2] and o["name"] == "Ni ×2 (4a)"
    assert o["split"]["text"] == texts.T1.format(G="Fm-3m (225)", El="Ni", H="P4/mmm (123)")
    assert o["split"]["button"] == "Reduce symmetry to P4/mmm (123)"
    assert o["split"]["signs"] == [1, -1]


def test_the_rows_words_and_t23_come_with_the_answer(srv):
    c = _custom(srv, "NiO.cif", {"Ni": 2})["custom"]
    assert c["texts"] == {"per_site": form.PER_SITE, "split": form.SPLIT, "merge": form.MERGE, "T23": texts.T23,
                          "split_undo": form.SPLIT_UNDO}
    assert form.PER_SITE == "Per site…" and form.SPLIT == "Set atoms separately…"
    assert form.MERGE == "Make equivalent again" and form.SPLIT_UNDO == "Magnetic sites: {El} set separately"


def test_another_order_has_no_custom_block(srv):
    st, _, r = srv.req("api/setup/magnetic", {"path": "NiO.cif", "code": "crystal", "order": "ferromagnetic"})
    assert st == 200 and "custom" not in r


def test_quantum_espresso_s_custom_answers_the_same_rows(srv):
    c = _custom(srv, "NiO.cif", dict(TYPE_I), code="qe")["custom"]
    assert c["symmetry"] == "Symmetry with these moments: P4/mmm (123), lowered from Fm-3m (225)."
    assert [o["name"] for o in c["orbits"]] == ["Ni ×4 (4a)", "O ×4 (4b)"]


def test_write_input_with_custom_writes_the_custom_folder(srv):
    answers = {"magnetic.order": "custom", "magnetic.moments": dict(TYPE_I)}
    st, _, r = srv.req("api/setup/run", {"source": {"path": "NiO.cif"}, "calc_type": "OPT", "answers": answers,
                                         "host": "setup", "wait": 300})
    if st == 202:
        st, r = srv.task_result((st, None, r))
    assert st == 200 and not r.get("save_blocked"), r
    st, _, s = srv.req("api/setup/save", {"source": {"path": "NiO.cif"}, "calc_type": "OPT", "json_text": r["json_text"],
                                          "layout": "own", "write_decks": True})
    if st == 202:
        st, s = srv.task_result((st, None, s))
    assert st == 200 and s["code"] == 0, s
    assert "--magnetic-order custom" in s["command"]
    assert "setup/NiO/CUSTOM/NiO.mcif" in s["written"]
    assert [w for w in s["written"] if w.startswith("setup/NiO/CUSTOM/") and w.endswith(".d12")]


def _moments_field(srv, answers):
    st, _, r = srv.req("api/setup/run", {"source": {"path": "NiO.cif"}, "calc_type": "OPT", "answers": answers,
                                         "host": "setup", "wait": 300})
    if st == 202:
        st, r = srv.task_result((st, None, r))
    assert st == 200, r
    return next(f for f in r["optionform"]["fields"] if f["key"] == "magnetic.moments")


def test_starting_moments_is_basic_under_custom_and_advanced_otherwise(srv):
    """MAG-SPEC 4.1's table: Starting moments is a Basic row under Custom (Custom is set in its rows) and an Advanced
    row under any other order, so a Basic section shows Custom's rows before a moment is typed."""
    assert not _moments_field(srv, {"magnetic.order": "custom"}).get("advanced")
    assert _moments_field(srv, {"magnetic.order": "ferromagnetic"}).get("advanced") is True


def test_quantum_espresso_s_starting_moments_is_basic_under_custom(srv):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "path": "NiO.cif"}
    rows = {}
    for order in ("custom", "ferromagnetic"):
        st, _, f = srv.req("api/setup/form", dict(body, values={"magnetic.order": order}))
        assert st == 200, f
        rows[order] = next(x for x in f["fields"] if x["key"] == "magnetic.moments")
    assert not rows["custom"].get("advanced"), rows["custom"]
    assert rows["ferromagnetic"].get("advanced") is True, rows["ferromagnetic"]
