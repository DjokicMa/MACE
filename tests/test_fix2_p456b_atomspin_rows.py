"""RF456-R3-N4: a follow-up's Starting spins rows say where an unset site's spin comes from. For the hand-off's
antiferromagnetic NiO (``tests/data/handoff_structures/nio_afm.d12``: ``ATOMSPIN`` / ``2`` / ``1 1 2 -1``, beside the
start of its CRYSTAL23 output) the rows carry the parent deck's spins, and GUI Setup said "Not set: +1 from the
structure"; the server's rows now name the parent deck and the pane says "from the parent deck". A magnetic CIF's
rows (cif2d12) still say "from the structure" (``tests/gui/test_crystal_mag_e2e.py``)."""
import shutil

from helpers import REPO_ROOT

HANDOFF = REPO_ROOT / "tests" / "data" / "handoff_structures"


def test_a_follow_ups_rows_name_the_parent_deck(tmp_path):
    from mace.codes.crystal.d12.CRYSTALOptToD12 import followup_atomspin_sites
    shutil.copyfile(HANDOFF / "nio_afm.d12", tmp_path / "nio.d12")
    shutil.copyfile(HANDOFF / "nio_afm_scf_start.out", tmp_path / "nio.out")
    rows = followup_atomspin_sites(tmp_path / "nio.out")
    assert [(r["label"], r["element"], r.get("spin"), r.get("from")) for r in rows] == [
        ("1", "Ni", 1, "the parent deck"), ("2", "Ni", -1, "the parent deck"), ("3", "O", 0, "the parent deck")]


def test_a_parent_without_atomspin_names_nothing(tmp_path):
    from mace.codes.crystal.d12.CRYSTALOptToD12 import followup_atomspin_sites
    deck = (HANDOFF / "nio_afm.d12").read_text().splitlines()
    k = deck.index("ATOMSPIN")
    (tmp_path / "nio.d12").write_text("\n".join(deck[:k] + deck[k + 3:]) + "\n")
    shutil.copyfile(HANDOFF / "nio_afm_scf_start.out", tmp_path / "nio.out")
    assert all("from" not in r and "spin" not in r for r in followup_atomspin_sites(tmp_path / "nio.out"))
