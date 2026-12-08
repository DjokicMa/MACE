"""FIX-P456e (e2), F456-32: Swap a Node or Linker on an EPINET-built framework refuses and says why.

``framework.swap_slot`` rebuilds the source's topology through PORMAKE's RCSR library; an EPINET framework's record
names ``epinet:<net>`` (``framework.build_epinet``'s ``fields["topology"]``), a net PORMAKE does not hold and a
result that must carry EPINET's license tag. The kind refuses before PORMAKE starts, naming the net and the kind
that builds it again. Sources (V2): the record form is build_epinet's own (``topology = "epinet:" + net``, its
``building_blocks`` in ``_slots``' form); the sentence is ``frameworks.EPINET_SWAP``.
"""
import pytest

from mace.core.refusal import RefusedError
from mace.core.structure import BuildRecord, Structure


def _epinet_framework():
    rec = BuildRecord(topology="epinet:sqc26", building_blocks=("node:0=N10", "edge:0-0=none"), tool="pormake")
    s = Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]], pbc=(True, True, True))
    import dataclasses
    return dataclasses.replace(s, origin=rec)


def test_swap_on_an_epinet_framework_is_refused_with_its_reason(monkeypatch):
    from mace.builder import frameworks as F
    started = []
    monkeypatch.setattr(F, "_worker", lambda *a, **k: started.append(1) or (_ for _ in ()).throw(AssertionError))
    with pytest.raises(RefusedError) as exc:
        F.swap_slot(_epinet_framework(), {"swap.slot": "node:0", "swap.block": "N12"})
    assert [r.reason for r in exc.value.refusals] == [F.EPINET_SWAP.format(net="sqc26")]
    assert not started                                     # refused before PORMAKE starts
