"""Development fake codes (CODES §6 G4, G5; SPEC decision 18).

Codes that run nothing real, for exercising the code-neutral machinery without CRYSTAL, QE or LAMMPS:
``fake`` (a DFT code with the electronic facet), ``fake_md`` (a classical code with the dynamics and
forcefield facets) and ``fake_mc`` (a Monte Carlo code with the forcefield facet). They are registered
only by the registry's development switch (with ``dev=True, submittable=False``) or by a test fixture,
and they are never documented. Importing this package registers nothing.

``fake_mc`` runs the ``MC`` kind, which has no production entry (CORE CK3): ``register_all`` adds it
as a test kind (``register_kind(..., test=True)``) when it registers ``fake_mc`` and the kind is not in
the table yet, and ``release_kinds`` removes it again (the switch reset and the fixture teardown call
it). The kind table has no per-kind removal, so ``release_kinds`` drops every test kind.

Imports: the standard library and ``mace.codes`` (CODES §1, L6); a fake's module is imported only when
its entry is first used, and ``mace.core.calc_types`` only when the ``MC`` kind is added or released.
"""
from typing import List

from mace.codes import CodeEntry

DEV_NAMES = ("fake", "fake_md", "fake_mc")
# name -> (target, label)
_ENTRIES = {
    "fake": ("mace.codes.devfakes.fake:FakeCode", "FAKE"),
    "fake_md": ("mace.codes.devfakes.fake_md:FakeMDCode", "FAKEMD"),
    "fake_mc": ("mace.codes.devfakes.fake_mc:FakeMCCode", "FAKEMC"),
}
_ADDED_KINDS: List[str] = []           # the test kinds register_all added (removed by release_kinds)


def _add_mc_kind() -> None:
    from mace.core import calc_types
    if "MC" in calc_types.KINDS:
        return
    calc_types.register_kind(calc_types.CalcKind(
        name="MC", stage="dynamics", depends_on=(), produces=frozenset({"loading_series", "isotherm_point"}),
        domain="classical", time_evolution=False, valid_method_classes=frozenset({"forcefield"}), role="calc",
        title="Monte Carlo"), test=True)
    _ADDED_KINDS.append("MC")


def register_all(register, *, submittable: bool = False) -> List[str]:
    """Register each fake of ``DEV_NAMES`` that is not registered yet through ``register``
    (``mace.codes.register``) as a dev entry; returns the names it registered. The test-only ``MC``
    kind is added just before ``fake_mc`` is registered."""
    from mace import codes
    done = []
    for name in DEV_NAMES:
        if name in codes.names(include_hidden=True):
            continue
        if name == "fake_mc":
            _add_mc_kind()
        target, label = _ENTRIES[name]
        register(CodeEntry(name, target, label, dev=True, submittable=submittable))
        done.append(name)
    return done


def release_kinds() -> None:
    """Test-only (G5): remove the test kinds ``register_all`` added. The kind table has no per-kind
    removal, so this drops every test kind (``calc_types._reset_test_kinds``); nothing when none was added."""
    if not _ADDED_KINDS:
        return
    from mace.core import calc_types
    calc_types._reset_test_kinds()
    del _ADDED_KINDS[:]
