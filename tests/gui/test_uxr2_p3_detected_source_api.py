"""SF1's point 5, the server's half: where Setup's run answers the Dimensionality itself (a CIF whose vacuum makes it a
slab, as `mace convert` detects it; a structure with no 3D cell), the request it builds says the value is detected
(`default_sources["dimensionality"] == "detected"`), the source `setup.Request` reads for the form's line "<kind> ·
detected from the structure". An answer the user gave is left alone. In process (server._setup_detected and
server._setup_dimensionality, the source read replaced by the structure); the form's own line is SF2's (below)."""
import types

import pytest

pytest.importorskip("ase")


def _slab(periodic=True):
    from ase.build import graphene
    g = graphene(vacuum=10.0)
    g.pbc = True if periodic else [True, True, False]
    return g


def test_a_detected_slab_is_sent_as_detected(monkeypatch):
    from mace.gui import server
    monkeypatch.setattr(server, "_source", lambda st, src: types.SimpleNamespace(atoms=_slab()))
    body = {"source": {"path": "slab/graphene.cif"}, "answers": {}, "mode": "cif2d12"}
    assert server._setup_detected(None, body) is True
    assert body["answers"]["dimensionality"] == "SLAB" and body["default_sources"] == {"dimensionality": "detected"}
    # beside the page's own Settings sources
    body = {"source": {"path": "slab/graphene.cif"}, "answers": {}, "mode": "cif2d12",
            "default_sources": {"basis_set": "folder"}}
    server._setup_detected(None, body)
    assert body["default_sources"] == {"basis_set": "folder", "dimensionality": "detected"}
    # the user's answer wins and is not called detected
    body = {"source": {"path": "slab/graphene.cif"}, "answers": {"dimensionality": "CRYSTAL"}, "mode": "cif2d12"}
    assert server._setup_detected(None, body) is False and "default_sources" not in body


def test_a_structure_with_no_3d_cell_is_sent_as_detected(monkeypatch):
    from mace.gui import server
    monkeypatch.setattr(server, "_source", lambda st, src: types.SimpleNamespace(atoms=_slab(periodic=False)))
    monkeypatch.setattr(server, "_structural_source", lambda src: True)
    body = {"source": {"session": "s1"}, "answers": {}}
    server._setup_dimensionality(None, body)
    assert body["answers"]["dimensionality"] == "SLAB" and body["default_sources"] == {"dimensionality": "detected"}
