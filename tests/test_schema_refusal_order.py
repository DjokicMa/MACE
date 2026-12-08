"""The shared schema path says why once (the Builder contract §15.7 through ``codes.schema.validate_with_origins``,
which the CLI, the GUI and MCP all call): a dynamic choice whose every offered entry is grayed is refused with the
grayed entries' reason, not with "must be one of none"; a setting already refused, or a required dynamic choice whose
list is all grayed, is not refused a second time with "needs a value"; the spec's own check does not repeat the same
reason. Static choices are unchanged.

Cases: the twisted-bilayer kind (``surface.moire``) on the example suite's graphene layer (``examples/suite/3-slab-2d/
graphene``, read as ``tests/test_bld_moire.py`` reads it) with an atom limit no commensurate angle fits (R-moire-1),
and with the suite's h-BN layer on top under a strain limit below their 1.37 % mismatch (the strain refusal); QE's
static dispersion list. V2: the expected texts are the Builder's own refusal constants and QE's capability texts,
read at run time; the 1.37 % is ``test_bld_moire``'s hand value from the two decks' lattice constants.
"""
import lzma

import pytest

from conftest import REPO_ROOT

SUITE = REPO_ROOT / "examples" / "suite" / "3-slab-2d"
KIND = "surface.moire"


def _m():
    from mace.builder import moire
    return moire


def _layer(name):
    from test_bld_moire import _hex_layer
    return _hex_layer(name)


def _out(tmp_path, name):
    target = tmp_path / f"{name}_sp.out"
    target.write_text(lzma.open(SUITE / name / "SP" / f"{name}_sp.out.xz", "rt").read())
    return target


def _refusals(values, structure):
    from mace import builder
    from mace.codes import schema
    from mace.core.selection import OfferContext, PartialSelection
    kind = builder.get(KIND)
    _, refusals = schema.validate_with_origins(builder.specs(kind), values, PartialSelection(extra={"kind": KIND}),
                                               ctx=OfferContext(structure=structure), source="cli")
    return [r.reason for r in refusals]


def test_r_moire_1_once_with_and_without_an_angle():
    g = _layer("graphene")
    want = [_m().R_MOIRE_1.format(n=10)]
    assert _refusals({"moire.max_atoms": 10}, g) == want
    assert _refusals({"moire.max_atoms": 10, "moire.angle": "38.213"}, g) == want
    # an angle not on a list that offers angles keeps the list's text (test_bld_moire's case)
    got = _refusals({"moire.max_atoms": 100, "moire.angle": "1.050"}, g)
    assert len(got) == 1 and got[0].startswith("'moire.angle' must be one of 21.787, 38.213, 27.796"), got


def test_the_strain_refusal_once_with_and_without_an_angle(tmp_path):
    pytest.importorskip("ase")
    g = _layer("graphene")
    top = {"path": str(_out(tmp_path, "hBN"))}
    want = [_m().R_MOIRE_STRAIN.format(s="1.37", max="1")]
    assert _refusals({"moire.top": top, "moire.max_strain": 0.01}, g) == want
    assert _refusals({"moire.top": top, "moire.max_strain": 0.01, "moire.angle": "21.787"}, g) == want


def test_a_value_refused_by_its_type_is_not_also_missing():
    """A required setting whose typed value is refused says only why (no "needs a value" after it)."""
    from mace import builder
    from mace.codes import schema
    spec = next(s for s in builder.specs(builder.get(KIND)) if s.key == "moire.angle")
    with pytest.raises(ValueError) as exc:
        schema.coerce(spec, 21.787, source="cli")                         # a number where the list holds text
    assert _refusals({"moire.max_atoms": 100, "moire.angle": 21.787}, _layer("graphene")) == [str(exc.value)]


def _mcp(root, values):
    """The tool's error: (its message line, the refusals of the data that follows it)."""
    import json
    from mace import builder
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig
    from mace.mcp_server.server import Dispatcher
    top = mcp.SHARED + ("confirm",)
    out = Dispatcher(ServerConfig(root=root)).call_tool("builder_run", {
        "kind": builder.get(KIND).id, "settings": {k: v for k, v in values.items() if k not in top},
        **{k: v for k, v in values.items() if k in top}})
    assert out["isError"], out
    head, _, data = out["content"][0]["text"].partition("\n")
    return head, json.loads(data)["refusals"]


def test_mcp_says_the_reason_once(tmp_path):
    """MCP's tool schema requires ``moire_angle`` (a call without it is refused by the schema check first), so each
    call names an angle the list would hold for the default limits."""
    pytest.importorskip("ase")
    root = tmp_path / "served"
    root.mkdir()
    _out(root, "graphene")
    _out(root, "hBN")
    m = _m()
    want = m.R_MOIRE_1.format(n=10)
    assert _mcp(root, {"path": "graphene_sp.out", "moire_max_atoms": 10, "moire_angle": "38.213",
                       "output": "bilayer.extxyz"}) == (want, [want])
    want = m.R_MOIRE_STRAIN.format(s="1.37", max="1")
    assert _mcp(root, {"path": "graphene_sp.out", "moire_top": {"path": "hBN_sp.out"}, "moire_max_strain": 0.01,
                       "moire_angle": "21.787", "output": "bilayer.extxyz"}) == (want, [want])
    assert not (root / "bilayer.extxyz").exists()


def test_a_static_choice_is_refused_once():
    """QE's dispersion list (a static choice): a name it does not list, and D2 with a functional pw.x has no s6 for
    (the spec's check), each give one line."""
    from mace.codes import schema
    from mace.codes import cli as code_cli
    from mace.codes.qe import capabilities as caps
    sel = code_cli._selection("qe", "SP", None, "dft", 3)
    specs = schema.specs_for(sel)
    _, refusals = schema.validate_with_origins(specs, {"method.dispersion": "D9"}, sel, source="cli")
    assert [r.reason for r in refusals] == [schema._bounded(
        "'method.dispersion' must be one of {listing}", ("none",) + caps.DISPERSION)]
    (d, functional), need = next((k, v) for k, v in caps.override_limits().items()
                                 if k[1] in caps.offered_functionals())
    _, refusals = schema.validate_with_origins(specs, {"method.functional": functional, "method.dispersion": d}, sel,
                                               source="cli")
    assert [r.reason for r in refusals] == [need]
