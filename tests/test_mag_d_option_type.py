"""MAG-d row 1: the option type ``orderings`` and the grayed field (contract CODES §8, §11).

``magnetic.pick`` is the one spec of this type (``mace.magnetic.specs``). Its value is a tuple of ordering ids, the
string ``"all"`` or the string ``"first:N"`` (N from 1); every surface but the GUI's list carries it as one string
(ids joined by commas). The form field names the server function its entries come from (``"source"``) and no
route; a spec declared with ``grayed_reason`` is drawn disabled with that reason (``"grayed"``). The Quantum
ESPRESSO catalog holds all eight magnetic specs; LAMMPS's holds Magnetic order alone, grayed.
"""
import json

import pytest

from helpers import REPO_ROOT
from mace.codes import schema
from mace.core.options import TYPES, OptionSpec
from mace.core.selection import PartialSelection
from mace.magnetic import specs, texts


def _pick():
    return next(s for s in specs.option_specs("qe") if s.key == "magnetic.pick")


def test_the_type_is_declared_after_site_map():
    assert TYPES[TYPES.index("site_map") + 1] == "orderings"


def test_the_qe_catalog_builds_all_eight():
    built = specs.option_specs("qe")
    assert [s.key for s in built] == [f.key for f in specs.FIELDS if f.codes is None or "qe" in f.codes]
    assert {s.key: s.type for s in built}["magnetic.pick"] == "orderings"
    assert all(s.default is None for s in built)        # MAG-b: no field takes a neutral default


@pytest.mark.parametrize("canonical, token", [(("AFM-1", "AFM-3"), "AFM-1,AFM-3"), ("all", "all"),
                                              ("first:2", "first:2")], ids=["ids", "all", "first"])
def test_canonical_cli_and_mcp_round_trip(canonical, token):
    spec = _pick()
    assert schema.coerce(spec, token, source="cli") == canonical
    shown = schema._surface(spec, canonical, "mcp")
    assert shown == token
    assert schema.coerce(spec, shown, source="mcp") == canonical
    assert schema.coerce(spec, canonical, source="plan") == canonical
    assert schema.coerce(spec, list(canonical) if isinstance(canonical, tuple) else canonical,
                         source="gui") == canonical


def test_numbers_are_taken_on_the_command_line():
    assert schema.coerce(_pick(), "1,3", source="cli") == (1, 3)
    assert schema.coerce(_pick(), " First:3 ", source="cli") == "first:3"


@pytest.mark.parametrize("raw", ["first:0", "first:x", "", "AFM 1", "first:"])
def test_a_bad_value_is_refused_with_a_sentence(raw):
    with pytest.raises(ValueError) as exc:
        schema.coerce(_pick(), raw, source="cli")
    text = str(exc.value)
    assert text.startswith("'magnetic.pick' takes ") and "first:N" in text and not text.endswith("."), text


def test_the_mcp_schema_is_a_string():
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    out = schema.to_mcp_schema(specs.option_specs("qe"), sel)
    assert out["properties"]["magnetic_pick"]["type"] == "string"


def test_the_form_field_names_its_source_and_no_route():
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    form = schema.to_form_json(specs.option_specs("qe"), sel)
    by = {f["key"]: f for f in form["fields"]}
    assert by["magnetic.pick"]["source"] == "magnetic"
    assert "route" not in by["magnetic.pick"] and "/api/" not in json.dumps(by["magnetic.pick"])
    assert all("source" not in f for k, f in by.items() if k != "magnetic.pick")
    assert all("grayed" not in f for f in form["fields"])


def test_a_grayed_spec_gives_its_reason():
    spec = OptionSpec(key="magnetic.order", type="choice", choices=("nonmagnetic", "ferromagnetic"),
                      scope="method", label="Magnetic order", grayed_reason=texts.GRAYED_LAMMPS)
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    field = schema.to_form_json([spec], sel)["fields"][0]
    assert field["grayed"] == texts.GRAYED_LAMMPS
    assert OptionSpec(key="x.y", type="bool", scope="code").grayed_reason == ""


def test_the_qe_catalog_lists_them_after_spin_polarized():
    from mace.codes.qe import schema as qschema
    keys = [k for _, k, _ in qschema.CATALOG]
    at = keys.index("spin.polarized") + 1
    qe = [f.key for f in specs.FIELDS if f.codes is None or "qe" in f.codes]
    assert keys[at:at + 8] == qe
    for kind in ("SP", "OPT"):
        mag = [s for s in qschema.specs_for_kind(kind) if s.key.startswith("magnetic.")]
        assert [s.key for s in mag] == qe, kind
        assert not any(s.record for s in mag)            # "Not set" stores nothing: no run record moves


def test_the_lammps_catalog_holds_magnetic_order_grayed():
    from mace.codes.lammps import schema as lschema
    for kind in ("SP", "OPT", "MD"):
        mag = [s for s in lschema.specs_for_kind(kind) if s.key.startswith("magnetic.")]
        assert [s.key for s in mag] == ["magnetic.order"], kind
        assert mag[0].grayed_reason == texts.GRAYED_LAMMPS and mag[0].record is False


def test_the_form_schema_file_takes_the_new_keys():
    data = json.loads((REPO_ROOT / "tests" / "data" / "form_schema.json").read_text())
    field = data["definitions"]["field"]
    assert "orderings" in field["properties"]["type"]["enum"]
    assert field["properties"]["source"] == {"type": "string", "minLength": 1}
    assert field["properties"]["grayed"] == {"type": "string", "minLength": 1}
    jsonschema = pytest.importorskip("jsonschema")
    sel = PartialSelection(code="qe", calc_type="SP", extra={"method_class": "dft"})
    form = schema.to_form_json(specs.option_specs("qe"), sel)
    jsonschema.validate(form, data)
