"""A pair the names join did not compare says why on every route: which count stopped it (atoms, full checks,
anchor trials or comparisons), the pair's count against the count in force, and the ``[naming]`` key of site.toml
that sets it. The words are made from the ``not_compared`` record the material stores (``names_join``
``not_compared_reason``), so the stored record and every route say the same.

- In process: the size rule and a comparison past its full checks raise ``NotCompared`` with the key and the count;
  a question whose count is spent records the question's key; the reason of each key.
- ``mace workflow --spec`` and ``mace submit --progress`` (``[naming] compare_atoms = 1``): T-N13's refusal ends with
  the reason. The GUI's workflow builder checks the same pair in the server's process (``spec.validate_spec``) and
  gives the same sentence.
- ``mace run --track`` and ``mace submit --track`` (the GUI's and the MCP job tools' submissions run this command:
  ``mace.gui.submit``) and the folder build (``mace analyze --extract-properties --register``, the GUI's database
  build): T-N7 holds the reason; the stored record holds the key and the count it was made from.

Sources of the expected values (V2): the pair and the diamond runs are those of ``test_names_join_any_speed.py``
(every structure there is diamond: space group 227 with one C at 8a, 8 atoms in the conventional cell the decks
give, International Tables vol. A, Fd-3m, Wyckoff 8a multiplicity 8); the 216-atom antisite
pair needs more than 64 full checks (``test_names_join_any_speed.py``, counted there with no limit)."""
import json
import subprocess
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("spglib")

import test_names_join_any_speed as N  # noqa: E402
import test_names_join_routes as R  # noqa: E402
from mace.database import names_join as J  # noqa: E402

ATOMS_ONE = "where site.toml's [naming] compare_atoms allows 1"


def test_the_size_rule_says_its_key_and_the_pair_s_atoms():
    s = N.M.p1(J.GIVEN_MAX + 1, 1)
    with pytest.raises(J.NotCompared) as got:
        J.same_structure(s, s)
    assert (got.value.why, got.value.cap, got.value.count) == ("size", "compare_atoms", J.GIVEN_MAX + 1)
    clock = J._Clock()
    assert clock.same(s, s) is False
    rec = clock.record("NiO")
    assert (rec["why"], rec["cap"], rec["count"]) == ("size", "compare_atoms", J.GIVEN_MAX + 1)
    assert J.not_compared_reason(rec) == "257 atoms where site.toml's [naming] compare_atoms allows 256"


def test_a_comparison_past_its_full_checks_says_compare_checks():
    near, far = N._antisite(3)
    clock = J._Clock()
    assert clock.same(near, far) is False
    rec = clock.record("NiO")
    assert (rec["why"], rec["cap"], rec["count"]) == ("work", "compare_checks", J.FULL_MAX + 1), rec
    assert J.not_compared_reason(rec) == ("65 full checks in one comparison where site.toml's [naming] "
                                          "compare_checks allows 64")


def test_a_spent_question_says_its_own_key(monkeypatch):
    near, far = N._antisite(3)
    monkeypatch.setattr(J, "FULL_RUN_MAX", J.FULL_MAX)
    clock = J._Clock()
    assert clock.same(near, far) is False
    assert clock.cap in ("compare_checks", "question_checks")
    first = clock.cap
    assert clock.same(near, far) is False                # asked when nothing is left: the first stop is kept
    assert clock.cap == first
    fresh = J._Clock()
    fresh.full = J.FULL_MAX
    assert fresh.same(near, far) is False
    assert (fresh.cap, fresh.count) == ("question_checks", J.FULL_MAX + 1)


@pytest.mark.parametrize("cap,words", [
    ("compare_atoms", "300 atoms where site.toml's [naming] compare_atoms allows 256"),
    ("compare_checks", "300 full checks in one comparison where site.toml's [naming] compare_checks allows 64"),
    ("compare_trials", "300 anchor trials in one comparison where site.toml's [naming] compare_trials allows 2048"),
    ("question_checks", "300 full checks in all its comparisons where site.toml's [naming] question_checks allows "
                        "256"),
    ("question_trials", "300 anchor trials in all its comparisons where site.toml's [naming] question_trials allows "
                        "8192"),
    ("question_comparisons", "300 comparisons where site.toml's [naming] question_comparisons allows 8")])
def test_each_key_has_its_words(cap, words):
    limits = {k: getattr(J, name) for k, name in J.LIMITS}
    assert J.not_compared_reason({"why": "work", "limits": limits, "cap": cap, "count": 300}) == words


def _pair(tmp_path):
    fake, env, root = N._folder(tmp_path, N.PAIR)
    env["MACE_SITE_CONFIG"] = str(N._site(tmp_path))
    return fake, env, root


@N.needs_ase
def test_the_workflow_routes_say_which_count(tmp_path):
    fake, env, root = _pair(tmp_path)
    (root / "spec.json").write_text(json.dumps({"version": 1, "template": "opt_sp",
                                                "inputs": {"type": "d12", "files": sorted(N.PAIR)}}))
    run = dict(cwd=str(root), env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    tail = ("List one of them (in the workflow file, or to mace submit --progress). The structures were not "
            "compared: 8 atoms " + ATOMS_ONE + ".")
    check = subprocess.run([sys.executable, str(N.MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json"], **run)
    assert check.returncode == 2 and tail in N._said(check), N._said(check)[-3000:]
    p = subprocess.run([sys.executable, str(N.MACE_CLI), "--no-banner", "submit", "--progress", "opt_sp", "."], **run)
    assert p.returncode == 1 and tail in N._said(p), N._said(p)[-3000:]
    assert not fake.calls("sbatch")


@N.needs_ase
def test_the_gui_builder_s_check_says_which_count(tmp_path, monkeypatch):
    _fake, env, root = _pair(tmp_path)
    monkeypatch.setenv("MACE_SITE_CONFIG", env["MACE_SITE_CONFIG"])
    monkeypatch.setenv("MACE_SITE_GROUP_CONFIG", "none")
    from mace.workflow import spec as S
    with pytest.raises(ValueError) as got:
        S.validate_spec({"version": 1, "template": "opt_sp", "inputs": {"type": "d12", "files": sorted(N.PAIR)}},
                        root)
    assert ("The structures were not compared: 8 atoms " + ATOMS_ONE + ".") in str(got.value), str(got.value)


@pytest.mark.parametrize("route", R.ROUTES)
def test_the_recording_routes_say_which_count_and_store_it(tmp_path, route):
    R.structures()
    f = R.Folder(tmp_path, route)
    dia, out = R.diamond_run(f)
    f.record(dia, out)
    other = N._retitled(f, "projB")
    f.env["MACE_SITE_CONFIG"] = str(N._site(tmp_path))
    f.record(other)
    assert f.notes() == [R.prefix(route) + "Note: projB/NiO.d12 could not be compared with the material NiO (8 atoms "
                         + ATOMS_ONE + "): recorded as NiO_projB; its files keep the name NiO"], f.text[-4000:]
    got = f.metadata("NiO_projB").get("not_compared") or {}
    assert (got.get("why"), got.get("cap"), got.get("count")) == ("size", "compare_atoms", 8), got
    assert J.not_compared_reason(got) == "8 atoms " + ATOMS_ONE


@N.needs_ase
def test_the_folder_build_says_which_count(tmp_path):
    tree, db = tmp_path / "proj", tmp_path / "materials.db"
    N.put_run(tree / "A", N.DIA_OPT)
    N.put_run(tree / "B", N.DIA_SP, stem="NiO_sp")
    (tmp_path / "site.toml").write_text("[naming]\ncompare_atoms = 1\n")
    p = N.cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    notes = [ln for ln in (p.stdout + p.stderr).splitlines() if "could not be compared" in ln]
    assert len(notes) == 1 and notes[0].endswith(" could not be compared with the material NiO_A (8 atoms "
                                                 + ATOMS_ONE + "): recorded as NiO_B"), notes
    got = N._stored(db, "NiO_B").get("not_compared") or {}
    assert (got.get("cap"), got.get("count")) == ("compare_atoms", 8), got
