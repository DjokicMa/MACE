"""Custom's Starting moments are pre-filled from a file's own moments (MAG-SPEC §4.4, §4.8; round 235 part 4), server
side, without a browser: in CRYSTAL's Calculation Setup and in Quantum ESPRESSO's form alike, a magnetic CIF opened
with Custom shows its moments as the rows' values (one row per site label here), and those rows write what the
command line writes from the file. Any other order, a plain CIF and rows the user gave are left as they were.
"""
import json
import shutil

import pytest

import guiharness as H
import submit_util as SU

pytestmark = H.needs_ase
pytest.importorskip("spglib")

from mace.gui import setup as S  # noqa: E402
from mace.magnetic import texts  # noqa: E402

MCIF = H.REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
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
CUSTOM = {"magnetic.order": "custom"}
OWN = {"Ni1": 1.9, "Ni2": -1.9}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("mag_k_custom")
    shutil.copyfile(MCIF, d / MCIF.name)
    (d / "NiO.cif").write_text(NIO_CIF)
    return d


def _run(src, work, answers=None, calc="SP"):
    store = {}
    req = S.Request({"source": {"path": src.name}, "answers": answers or {}, "patches": {}, "preview": True,
                     "host": "setup"})
    return S.run_setup(req, "cif2d12", calc, work, src, src.name, S.source_key("cif2d12", src),
                       lambda k: store.get(json.dumps(k, default=str)),
                       lambda k, v, n: store.__setitem__(json.dumps(k, default=str), v), None, schema_info=S.schema())


def _moments(r):
    return next(f for f in r["optionform"]["fields"] if f["key"] == "magnetic.moments")


def test_custom_shows_the_magnetic_cif_s_own_moments_in_crystal_s_pane(files, tmp_path):
    r = _run(files / MCIF.name, tmp_path / "w", dict(CUSTOM))
    f = _moments(r)
    assert f["default"]["value"] == OWN
    assert [(s["label"], s["element"], s["moment"]) for s in f["sites"]] == [("Ni1", "Ni", 1.9), ("Ni2", "Ni", -1.9)]
    assert f["texts"] == {"T2": texts.T2, "T2_button": texts.BUTTONS["T2"]}
    order = next(x for x in r["optionform"]["fields"] if x["key"] == "magnetic.order")
    assert order["default"]["line"].startswith("Not set: the file's own moments (Ni1 +1.9 μB")


def test_the_rows_as_shown_write_what_the_file_writes(files, tmp_path):
    """Posting the pre-filled rows writes the deck that Custom with no row writes: the command line takes the
    file's signed moments when no row is given, so what the rows show is what is written."""
    bare = _run(files / MCIF.name, tmp_path / "a", dict(CUSTOM))
    given = _run(files / MCIF.name, tmp_path / "b", {**CUSTOM, "magnetic.moments": dict(OWN)})
    assert not bare.get("save_blocked") and not given.get("save_blocked"), (bare.get("save_blocked"), given.get("save_blocked"))
    decks = lambda r: [(d["name"], d["text"]) for d in r.get("decks") or []] or [(r["deck_name"], r["deck"])]   # noqa: E731
    assert decks(bare) == decks(given)
    assert any("ATOMSPIN" in text.splitlines() for _, text in decks(given))
    assert "--magnetic-moment Ni1=1.9 --magnetic-moment Ni2=-1.9" in given["command"]


def test_rows_given_another_order_and_a_plain_cif_are_left_alone(files, tmp_path):
    mine = _moments(_run(files / MCIF.name, tmp_path / "a", {**CUSTOM, "magnetic.moments": {"Ni1": 2.0}}))
    assert mine["default"]["value"] is None and [s["label"] for s in mine["sites"]] == ["Ni1", "Ni2"]
    fm = _moments(_run(files / MCIF.name, tmp_path / "b", {"magnetic.order": "ferromagnetic"}))
    assert fm["default"]["value"] is None and "sites" not in fm and "texts" not in fm
    plain = _moments(_run(files / "NiO.cif", tmp_path / "c", dict(CUSTOM)))
    assert plain["default"]["value"] is None and plain["texts"]["T2"] == texts.T2
    # no moments in the file: one empty row per element, so Custom's rows can be typed and flipped in the pane
    assert plain["sites"] == [{"label": "Ni", "element": "Ni", "moment": None}, {"label": "O", "element": "O", "moment": None}]


def test_the_rows_split_per_atom_where_a_label_holds_both_signs():
    from types import SimpleNamespace as NS
    s = NS(numbers=(28, 28, 8, 8), labels=("Ni", "Ni", "O", "O"), magmoms=(2.0, -2.0, 0.0, 0.0))
    got = S.file_moments(s)
    assert got["values"] == {"1": 2.0, "2": -2.0}
    assert [(x["label"], x["element"]) for x in got["sites"]] == [("1", "Ni"), ("2", "Ni")]
    same = S.file_moments(NS(numbers=(28, 28, 8), labels=("Ni1", "Ni2", "O1"), magmoms=(2.0, 2.0, 0.0)))
    assert same["values"] == {"Ni": 2.0}
    assert S.file_moments(NS(numbers=(28, 8), labels=None, magmoms=None)) is None


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mag_k_custom_srv")
    site = tmp / "site.toml"
    site.write_text("")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo))
    shutil.copyfile(MCIF, s.root / MCIF.name)
    try:
        yield s
    finally:
        s.stop()


def test_quantum_espresso_s_form_takes_the_same_rows(srv):
    body = {"selection": {"code": "qe", "calc_type": "SP"}, "values": dict(CUSTOM), "path": MCIF.name}
    st, _, form = srv.req("api/setup/form", body)
    assert st == 200, form
    f = next(x for x in form["fields"] if x["key"] == "magnetic.moments")
    assert f["default"]["value"] == OWN
    assert [s["label"] for s in f["sites"]] == ["Ni1", "Ni2"]
    st, _, form = srv.req("api/setup/form", {**body, "values": {"magnetic.order": "ferromagnetic"}})
    assert st == 200, form
    f = next(x for x in form["fields"] if x["key"] == "magnetic.moments")
    assert not (f.get("default") or {}).get("value") and "texts" not in f       # its own site list stays
