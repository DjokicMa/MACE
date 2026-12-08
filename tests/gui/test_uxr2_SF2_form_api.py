"""What CRYSTAL's Setup pane draws from the form document that the legacy pane drew itself (UXR2-SF2, the mount's
reds): the Spin-orbit coupling switch's default line names its source ("Default No · CRYSTAL default"); a
parent whose settings have SOC on keeps the switch outside a single point, so it can be turned off; the Charged
system's Advanced switches (round 69 Q1) and its one Locked spin control (T5). setup.to_optionform only: no CLI run,
no browser."""
import sys

import pytest

import guiharness as H

sys.path.insert(0, str(H.REPO_ROOT))
from mace.gui import setup as S  # noqa: E402


def _soc(base=None, values=None):
    return {"base": base or {}, "values": values or {}, "guesses": [], "changes": []}


def _field(doc, key):
    return next((f for f in doc["fields"] if f["key"] == key), None)


@pytest.mark.parametrize("mode, follow_source, line", [
    ("cif2d12", "", "Default No · CRYSTAL default"),
    ("opt2d12", "parent deck", "Default No · parent deck"),
])
def test_the_soc_switch_starts_off_and_names_its_source(mode, follow_source, line):
    doc, post = S.to_optionform([], mode, "SP", soc=_soc(), parent_source=follow_source)
    f = _field(doc, "soc")
    # the value stays unset (posting the document's values writes no soc key: SF1's default-values case)
    assert f["default"]["value"] is None and f["default"]["line"] == line and post["soc"] == "patches", f


def test_a_parent_with_soc_on_keeps_the_switch_outside_a_single_point():
    doc, post = S.to_optionform([], "opt2d12", "OPT", soc=_soc({"soc": True}, {"soc": True}), parent_source="parent deck")
    assert [f["key"] for f in doc["fields"] if f["section"] == "soc"] == ["soc"]
    assert _field(doc, "soc")["default"]["line"] == "Default Yes · parent deck" and post["soc"] == "patches"
    note = next(s for s in doc["sections"] if s["id"] == "soc")["note"]
    assert note == S.SOC_NOT_FOR_OPT
    # turned off by a patch: still drawn (the switch stays where it was turned off)
    doc, _ = S.to_optionform([], "opt2d12", "OPT", soc=_soc({"soc": True}, {"soc": False}), patches={"soc": False},
                             parent_source="parent deck")
    assert _field(doc, "soc")["default"]["line"] == "Default No · yours"
    # a parent without SOC: the note alone, as before
    doc, post = S.to_optionform([], "opt2d12", "OPT", soc=_soc(), parent_source="parent deck")
    assert _field(doc, "soc") is None and "soc" not in post


@pytest.mark.parametrize("mode", ["cif2d12", "opt2d12"])
def test_the_charged_system_s_advanced_switches(mode):
    doc, _ = S.to_optionform([], mode, "OPT")
    adv = {f["key"][len(S.CHARGE_FIELD):] for f in doc["fields"]
           if f["key"].startswith(S.CHARGE_FIELD) and f.get("advanced")}
    want = {"site_states", "chemod", "fragment_bond_scale", "spinlock_cycles"} | ({"spinlock"} if mode == "opt2d12" else set())
    assert adv == want


def test_one_locked_spin_control():
    row = {"id": "spinlock", "label": "Locked spin (nα-nβ)", "section": "k-points and SCF", "kind": "value", "how": "cli",
           "source": "CRYSTAL default"}
    doc, _ = S.to_optionform([row], "cif2d12", "OPT")
    keys = [f["key"] for f in doc["fields"]]
    assert "spinlock" in keys and S.CHARGE_FIELD + "spinlock" not in keys
    # given on the command line: drawn so it can be changed or removed
    doc, _ = S.to_optionform([row], "cif2d12", "OPT", flags={"spinlock": 2})
    assert S.CHARGE_FIELD + "spinlock" in [f["key"] for f in doc["fields"]]
