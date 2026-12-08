"""U-407 (UXR-CLI-144): ``setup_templates`` of the real ``mace mcp`` over stdio gives every D3 template a
description (eight answered ""), the four that had one keep it; a preview's ``log`` holds no banner lines (already
true at the package's base: kept by this test)."""
import pytest

import test_mcp_server as M

KEPT = {
    "coop_default": "Bonding populations: COOP and COHP of the symmetry-distinct bonded pairs, bands by index",
    "potential_map": "2D potential map (POTM): the plane through the cell's origin and its first two lattice vectors, "
                     "50 points along B-A",
    "spolbp_default": "Spontaneous polarization by the Berry phase: the parents' NEWK mesh (IS at least 4); set "
                      "reference to the reference structure's SCF output",
    "xfac_default": "X-ray structure factors: every reflection of the 5-90 degree pattern at Cu K-alpha, conventional "
                    "cell, the SCF density",
}
NEW = ("band_auto_everything", "band_high_symmetry", "charge_density_3d", "charge_density_difference",
       "doss_element_orbital_auto", "doss_orbital_projections", "doss_total_only", "transport_auto_fermi")


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "NaCl.cif").write_text(M.NACL_CIF)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    yield c
    assert c.close() == 0


def test_every_d3_template_has_a_description(client):
    rows = {r["name"]: r for r in client.call("setup_templates", {"kind": "d3"})["structuredContent"]["d3"]}
    assert set(rows) == set(KEPT) | set(NEW)
    assert {k: rows[k]["description"] for k in KEPT} == KEPT
    for name in NEW:
        text = rows[name]["description"]
        # coop_default's form: what it computes, then its main choices after a colon
        assert text and text[0].isupper() and ": " in text and not text.endswith("."), (name, text)
    assert len({rows[n]["description"] for n in NEW}) == len(NEW)


def test_a_preview_log_holds_no_banner(client):
    M._needs_ase()                                   # a preview reads the CIF with ase and spglib
    out = client.call("setup_d12_preview", {"structure": "NaCl.cif", "template": "quick_screen"})["structuredContent"]
    assert out["decks"], out
    assert "New entirely reworked script" not in out["log"] and "Based on" not in out["log"]
