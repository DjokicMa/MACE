"""MAG-b row 4: the one declaration of the nine Magnetic order options, ``mace.magnetic.specs`` (MAG-SPEC §4.1,
§6.1; CM-15).

The keys, flags and types in the SPEC's order; the five stored values of Magnetic order in order; one help line
each, under 80 columns with its flag; ``Field.default`` None everywhere ("Not set" stores no key). ``option_specs``
builds valid ``OptionSpec`` records for the fields whose type ``mace.core.options`` already has
(``magnetic.pick`` has the type ``orderings``, which MAG-d adds; it is not built here), with the flags of ``FIELDS``
and a ``When`` for each "Shown when"; Hold the starting net spin is CRYSTAL's only.
"""
import pytest

from mace.magnetic import specs

KEYS = (("magnetic.order", "choice", "--magnetic-order"), ("magnetic.cell", "choice", "--magnetic-cell"),
        ("magnetic.supercell", "matrix3i", "--magnetic-supercell"), ("magnetic.pick", "orderings", "--magnetic-pick"),
        ("magnetic.with_fm", "bool", "--magnetic-with-fm"), ("magnetic.with_nm", "bool", "--magnetic-with-nm"),
        ("magnetic.moments", "site_map", "--magnetic-moment"), ("magnetic.symprec", "float", "--magnetic-symprec"),
        ("magnetic.lock_cycles", "int", "--magnetic-lock-cycles"))


def test_the_nine_keys_flags_and_types_in_order():
    assert tuple((f.key, f.type, f.cli_flag) for f in specs.FIELDS) == KEYS


def test_the_order_choices_and_the_extra_values():
    order = specs.field("magnetic.order")
    assert order.choices == ("nonmagnetic", "ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom")
    assert order.choice_labels == ("Nonmagnetic", "Ferromagnetic", "Antiferromagnetic", "Ferrimagnetic", "Custom")
    assert specs.field("magnetic.cell").choices == ("this", "2x", "4x", "supercell")
    assert specs.EXTRA_ORDER_VALUES == ("not-set", "ask")


def test_labels_units_and_tiers():
    assert [f.label for f in specs.FIELDS] == [
        "Magnetic order", "Search in", "Supercell", "Orderings", "Also write the ferromagnetic state",
        "Also write the nonmagnetic calculation", "Starting moments", "Symmetry tolerance", "Hold the starting net spin"]
    assert specs.field("magnetic.moments").units == "μB" and specs.field("magnetic.symprec").units == "Å"
    assert [f.key for f in specs.FIELDS if f.advanced] == ["magnetic.moments", "magnetic.symprec", "magnetic.lock_cycles"]


def test_every_help_is_one_line_under_80_columns_with_its_flag():
    for f in specs.FIELDS:
        assert f.help and "\n" not in f.help
        assert len("  %s  %s" % (f.cli_flag, f.help)) < 80, f.key


def test_every_default_is_none():
    assert [f.default for f in specs.FIELDS] == [None] * 9


def test_shown_when():
    assert specs.field("magnetic.order").shown is None
    assert specs.field("magnetic.supercell").shown == ("cell", "eq", "supercell")
    assert specs.field("magnetic.pick").shown == ("order", "in", ("antiferromagnetic", "ferrimagnetic"))
    assert specs.field("magnetic.with_nm").shown == (
        "order", "in", ("ferromagnetic", "antiferromagnetic", "ferrimagnetic", "custom"))


def test_option_specs_without_the_pick_field_builds_seven_valid_specs():
    from mace.core.options import OptionSpec, When
    built = specs.option_specs("qe", skip=("magnetic.pick",))
    assert len(built) == 7 and all(isinstance(s, OptionSpec) for s in built)
    assert [s.cli_flag for s in built] == [f.cli_flag for f in specs.FIELDS
                                           if f.key not in ("magnetic.pick", "magnetic.lock_cycles")]
    assert all(s.scope == "method" and s.section == "method" and s.default is None for s in built)
    by_key = {s.key: s for s in built}
    assert by_key["magnetic.order"].visible_when is None
    cell = by_key["magnetic.cell"].visible_when
    assert isinstance(cell, When) and cell({"field:magnetic.order": "custom"})
    assert not cell({"field:magnetic.order": None})
    assert by_key["magnetic.supercell"].visible_when({"field:magnetic.cell": "supercell"})
    assert by_key["magnetic.with_fm"].type == "bool" and by_key["magnetic.symprec"].units == "Å"
    for s in built:
        assert OptionSpec.from_dict(s.to_dict()) == s
    crystal = specs.option_specs("crystal", skip=("magnetic.pick",))
    assert crystal[:-1] == built and crystal[-1].key == "magnetic.lock_cycles" and crystal[-1].type == "int"
