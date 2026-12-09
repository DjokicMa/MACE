"""U-405 (UXR-CLI-142): ``setup_code_options`` and ``setup_code_preview`` of the real ``mace mcp`` over stdio.

- a refused choice whose reason says a later release ("arrives in MACE 1.2.1", "arrives in the MACE 1.2.0 full
  release") answers ``"status": "later"`` and ``"later": true``; another refused choice keeps its status;
- the code menu names each code in full (``mace.codes.entry(code).display_name``: "Quantum ESPRESSO");
- a preview's settings carry no float noise: a float is rounded to 10 significant digits.

The reasons themselves stay the shared ones (``tests/test_surface_parity.py`` compares them with the GUI's)."""
import pytest

import test_mcp_server as M


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "NaCl.cif").write_text(M.NACL_CIF)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    yield c
    assert c.close() == 0


def _ok(r):
    assert not r["isError"], r
    return r["structuredContent"]


def test_a_choice_of_a_later_release_says_later(client):
    axes = _ok(client.call("setup_code_options", {"code": "qe"}))["axes"]
    calc = {c["value"]: c for c in axes["calc_type"]}
    for kind in ("FREQ", "BAND", "DOSS"):
        assert calc[kind]["reason"] == (f"{kind} in Quantum ESPRESSO arrives in MACE 1.2.1" if kind == "FREQ" else
                                        f"{kind} in Quantum ESPRESSO arrives in the MACE 1.2.0 full release")
        assert calc[kind]["offered"] is False and calc[kind]["status"] == "later" and calc[kind]["later"] is True
    assert calc["TRANSPORT"]["offered"] is False and calc["TRANSPORT"]["later"] is False
    assert calc["TRANSPORT"]["status"] == "supported"


def test_the_code_menu_names_each_code_in_full(client):
    from mace import codes
    axes = _ok(client.call("setup_code_options", {"code": "qe"}))["axes"]
    labels = {c["value"]: c["label"] for c in axes["code"]}
    assert labels == {n: codes.entry(n).display_name for n in labels}
    assert labels["qe"] == "Quantum ESPRESSO"


def test_a_previews_settings_carry_no_float_noise(client):
    M._needs_ase()                                   # a preview reads the CIF with ase and spglib
    out = _ok(client.call("setup_code_preview", {"code": "qe", "calc_type": "SP", "structure": "NaCl.cif"}))
    floats = {s["key"]: s["value"] for s in out["settings"] if isinstance(s["value"], float)}
    assert floats, out["settings"]
    assert {k: v for k, v in floats.items() if v != float("%.10g" % v)} == {}
