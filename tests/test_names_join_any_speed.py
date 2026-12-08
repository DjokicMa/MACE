"""The names join gives the same answer on any machine at any load: it reads no clock, it counts its work.

Whether two structures are one is decided by counts alone: the atoms given (``GIVEN_MAX``), the anchor trials and
the full atom-for-atom checks of one comparison (``TRIALS_MAX``, ``FULL_MAX``) and of one question
(``TRIALS_RUN_MAX``, ``FULL_RUN_MAX``, ``COMPARE_RUN_MAX``); ``[naming]`` in site.toml sets each one. A pair past a
count is not compared, and that is never "not the same".

1. A clock that reads 1000 s later at each reading (on ``names_join``, every function a clock has) changes no answer,
   in this process: two decks of one structure are one material ("structure"), and a deck of the recorded structure
   in another folder joins its material by test 4 with no line.
2. The same clock through ``mace_cli`` (``slow_clock.py`` installs it and runs ``mace_cli`` as ``__main__``):
   ``mace workflow --spec`` (check, plan, launch) and ``mace submit --progress`` run the pair as two steps of one
   material; ``mace run --track`` and ``mace submit --track`` (then ``mace status``) join the deck to its material;
   the folder build (``mace analyze --extract-properties --register``, which the GUI's database build runs) makes one
   material of an OPT and its SP, in one build or two.
3. The work counts bound a comparison and a question: a 216-atom NiO cell with one antisite pair, against the same
   cell with the pair elsewhere and against itself turned, is not compared ("work") within ``FULL_MAX`` full checks
   and ``TRIALS_MAX`` trials; a question whose full checks are spent asks its later pairs without comparing.
4. The size rule is read first: past ``GIVEN_MAX`` atoms a pair is not compared before any reduction, molecule
   distance or vacuum reading; two structures of two formulas are still not the same.
5. What the user reads and what is stored, through ``mace_cli`` with ``[naming] compare_atoms = 1`` in site.toml:
   the workflow routes refuse the pair with the sentence they give for two structures ("MACE cannot show they
   hold one structure"), the recording routes print T-N7 once and store ``not_compared`` (the material, why,
   the counts in force, spglib's version) with the new material, and the folder build prints T-N7 (never "is not the
   structure of") against the material of the name, or after its table against the class it could not compare.

Sources of the expected values (V2): the decks are tests/data/existing_calcs/fresh_opt.d12 and its SP form, and the
example suite's diamond OPT and SP; the NiO cells are tests/test_names_join_measure.py's; the counts of real pairs
(at most 1 full check and 192 trials a comparison, 4 comparisons a question) are the golden items 06 and 18 counted
comparison by comparison; the 216-atom antisite pair needs more than 64 full checks (counted with no limit)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("spglib")

import test_names_join_measure as M  # noqa: E402
import test_names_join_routes as R  # noqa: E402
from mace.database import names_join as J  # noqa: E402
from test_names_records_build import DIA_OPT, DIA_SP, by_run, q  # noqa: E402
from test_names_records_build import put as put_run  # noqa: E402
from test_uxr2_fix10d_slow_reads import OPT, PAIR, REFUSED, _first_step, _folder, _ok, _said  # noqa: E402
from test_value_parity_routes import cli  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MACE_CLI = REPO / "mace_cli"
needs_ase = pytest.mark.skipif(importlib.util.find_spec("ase") is None,
                               reason="a CRYSTAL deck's structure is read with ase")

SLOW_CLOCK = '''
import runpy
import sys
import time
from pathlib import Path

repo = Path(sys.argv[1])
sys.argv = [str(repo / "mace_cli")] + sys.argv[2:]
sys.path.insert(0, str(repo))
from mace.database import names_join as J


class _Later:
    """Every reading of any clock 1000 s after the one before."""

    def __init__(self):
        self.now = 0.0

    def _next(self, *args):
        self.now += 1000.0
        return self.now

    monotonic = perf_counter = time = process_time = thread_time = _next

    def __getattr__(self, name):
        return getattr(time, name)


J.time = _Later()
runpy.run_path(sys.argv[0], run_name="__main__")
'''


class _Later:
    """Every reading of any clock 1000 s after the one before."""

    def __init__(self):
        self.now = 0.0

    def _next(self, *args):
        self.now += 1000.0
        return self.now

    monotonic = perf_counter = time = process_time = thread_time = _next


def _slow_clock(monkeypatch):
    """names_join's clock in this process reads 1000 s later at each reading; returns each question's
    ``timed_out`` after each comparison it asked."""
    monkeypatch.setattr(J, "time", _Later(), raising=False)
    monkeypatch.setattr(J, "_READ", {})
    seen = []
    same = J._Clock.same

    def counted(self, a, b):
        got = same(self, a, b)
        seen.append(self.timed_out)
        return got
    monkeypatch.setattr(J._Clock, "same", counted)
    return seen


def _clock_cli(tmp_path, cwd, env, *args):
    """``mace_cli`` with the slow clock (``slow_clock.py``), piped."""
    wrapper = tmp_path / "slow_clock.py"
    if not wrapper.is_file():
        wrapper.write_text(SLOW_CLOCK)
    return subprocess.run([sys.executable, str(wrapper), str(REPO), "--no-banner", *map(str, args)], cwd=str(cwd),
                          env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)


def _site(tmp_path, text="[naming]\ncompare_atoms = 1\n"):
    path = tmp_path / "site_naming.toml"
    path.write_text(text)
    return path


def _not_compared(material, why, **limits):
    want = {k: getattr(J, name) for k, name in J.LIMITS}
    want.update(limits)
    return {"material": material, "why": why, "limits": want}


def _stored(db, material_id):
    rows = q(db, "SELECT metadata_json FROM materials WHERE material_id = ?", material_id)
    assert rows, material_id
    return json.loads(rows[0][0] or "{}")


# --- 1. a clock changes no answer, in this process ------------------------------------------------------------------

@needs_ase
def test_two_decks_of_one_structure_are_one_material_whatever_a_clock_reads(tmp_path, monkeypatch):
    for name, text in PAIR.items():
        (tmp_path / name).write_text(text)
    seen = _slow_clock(monkeypatch)
    assert J.same_material(tmp_path / "NiO_opt.d12", tmp_path / "NiO_sp.d12") == J.Proof(True, "structure")
    assert seen and not any(seen)


@needs_ase
def test_a_deck_of_the_recorded_structure_joins_its_material_whatever_a_clock_reads(tmp_path, monkeypatch):
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    first = tmp_path / "A" / "dia.d12"
    first.parent.mkdir()
    first.write_text(OPT)
    db.create_material("dia", "C")
    db.create_calculation("dia", "OPT", input_file=str(first))
    other = tmp_path / "B" / "dia.d12"
    other.parent.mkdir()
    other.write_text("another title\n" + OPT.split("\n", 1)[1])
    seen = _slow_clock(monkeypatch)
    got = J.material_for(db, "dia", other)
    assert got[:3] == ("dia", 4, None), got
    assert seen and not any(seen)


def _slow_reads_everywhere(monkeypatch):
    """Each structure read takes 1000 s on every clock this process can read (names_join's, and the time module's
    own ``monotonic``, ``perf_counter``, ``time``, ``process_time`` and ``thread_time``), without waiting."""
    import time
    ahead = [0.0]
    for name in ("monotonic", "perf_counter", "time", "process_time", "thread_time"):
        real = getattr(time, name)
        monkeypatch.setattr(time, name, lambda real=real: real() + ahead[0])
    monkeypatch.setattr(J, "time", time, raising=False)
    read = J._read

    def slow_read(*args, **kwargs):
        got = read(*args, **kwargs)
        ahead[0] += 1000.0
        return got
    monkeypatch.setattr(J, "_read", slow_read)
    monkeypatch.setattr(J, "_READ", {})
    return ahead


@needs_ase
def test_slow_deck_reads_never_change_a_join_s_answer(tmp_path, monkeypatch):
    from mace.database.materials import MaterialDatabase
    for name, text in PAIR.items():
        (tmp_path / name).write_text(text)
    db = MaterialDatabase(str(tmp_path / "materials.db"))
    first = tmp_path / "A" / "dia.d12"
    first.parent.mkdir()
    first.write_text(OPT)
    db.create_material("dia", "C")
    db.create_calculation("dia", "OPT", input_file=str(first))
    other = tmp_path / "B" / "dia.d12"
    other.parent.mkdir()
    other.write_text("another title\n" + OPT.split("\n", 1)[1])
    ahead = _slow_reads_everywhere(monkeypatch)
    assert J.same_material(tmp_path / "NiO_opt.d12", tmp_path / "NiO_sp.d12") == J.Proof(True, "structure")
    assert J.material_for(db, "dia", other)[:3] == ("dia", 4, None)
    assert ahead[0] >= 4000.0                              # the reads were slow


# --- 2. the same clock through mace_cli -----------------------------------------------------------------------------

@needs_ase
def test_the_workflow_routes_run_the_pair_as_two_steps_whatever_a_clock_reads(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    (root / "spec.json").write_text(json.dumps({"version": 1, "template": "opt_sp",
                                                "inputs": {"type": "d12", "files": sorted(PAIR)}}))
    check = _clock_cli(tmp_path, root, env, "workflow", "--spec", "spec.json")
    assert REFUSED not in _said(check), _said(check)[-3000:]
    assert "Inputs: 2 files, 1 material to run." in _said(_ok(check)), _said(check)[-3000:]
    w = json.loads(_ok(_clock_cli(tmp_path, root, env, "workflow", "--spec", "spec.json", "--write-plan",
                                  "--json")).stdout)
    _ok(_clock_cli(tmp_path, root, env, *w["launch"][1:]))
    assert _first_step(root, w["workflow_id"]) == ["NiO"]
    assert len(fake.calls("sbatch")) == 1

    import re
    again = tmp_path / "again"
    again.mkdir()
    fake2, env2, root2 = _folder(again, PAIR)
    p = _clock_cli(again, root2, env2, "submit", "--progress", "opt_sp", ".")
    assert REFUSED not in _said(p), _said(p)[-3000:]
    _ok(p)
    wid = re.search(r"Workflow ID:\s*(workflow_\S+)", p.stdout + p.stderr).group(1)
    assert _first_step(root2, wid) == ["NiO"]


class _ClockFolder(R.Folder):
    """A route's working folder whose ``mace`` commands run with the slow clock."""

    def mace(self, *args, **env):
        r = _clock_cli(self.tmp, self.work, {**self.env, **env}, *args)
        r.text = r.stdout + r.stderr
        self.text += r.text
        return r


def _retitled(f, folder):
    """The diamond OPT deck of ``projA`` with another title line, as ``folder/NiO.d12``: the same structure in
    other bytes (test 2 cannot join it)."""
    text = (f.work / "projA" / "NiO.d12").read_text()
    d = f.work / folder / "NiO.d12"
    d.parent.mkdir(parents=True)
    d.write_text("another title\n" + text.split("\n", 1)[1])
    return d


@pytest.mark.parametrize("route", R.ROUTES)
def test_the_recording_routes_join_the_same_structure_whatever_a_clock_reads(tmp_path, route):
    R.structures()
    f = _ClockFolder(tmp_path, route)
    dia, out = R.diamond_run(f)
    f.record(dia, out)
    other = _retitled(f, "projB")
    f.record(other)
    assert f.ids(dia, other) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO"}
    assert f.notes() == [] and f.materials() == ["NiO"], f.text[-4000:]


def _clock_build(root, tree, db):
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    e.update(MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg")
    p = _clock_cli(root, root, e, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


@needs_ase
def test_the_folder_build_makes_one_material_of_an_opt_and_its_sp_whatever_a_clock_reads(tmp_path):
    """Two builds (the SP added in a second one: a material of the name exists) and one build of both."""
    tree, db = tmp_path / "proj", tmp_path / "materials.db"
    put_run(tree / "A", DIA_OPT)
    _clock_build(tmp_path, tree, db)
    put_run(tree / "B", DIA_SP, stem="NiO_sp")
    p = _clock_build(tmp_path, tree, db)
    said = p.stdout + p.stderr
    assert "is not the structure of" not in said and "could not be compared" not in said, said[-3000:]
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO", "B/NiO_sp.out": "NiO"}

    one, db1 = tmp_path / "one", tmp_path / "one.db"
    put_run(one / "A", DIA_OPT)
    put_run(one / "B", DIA_SP, stem="NiO_sp")
    p = _clock_build(tmp_path, one, db1)
    assert by_run(db1, one) == {"A/NiO_opt.out": "NiO", "B/NiO_sp.out": "NiO"}, p.stdout[-3000:]


# --- 3. the work counts bound a comparison and a question -----------------------------------------------------------

def _nio(k):
    return M.supercell(M.CONV, [[k, 0, 0], [0, k, 0], [0, 0, k]])


def _swapped(s, i, j):
    nums = list(s.numbers)
    nums[i], nums[j] = nums[j], nums[i]
    return M.S(nums, s.positions, M.vectors(s))


def _antisite(k):
    """NiO k x k x k (conventional cells) with one Ni swapped with its nearest O, and with an O far from it (a stable
    sort: of O atoms at one distance, the first; an unstable sort picks another on another CPU)."""
    s = _nio(k)
    pos, z = np.array(s.positions), np.array(s.numbers)
    ni = int(np.flatnonzero(z == 28)[len(z) // 4])
    o = np.flatnonzero(z == 8)
    d = np.linalg.norm(pos[o] - pos[ni], axis=1)
    return _swapped(s, ni, int(o[np.argmin(d)])), _swapped(s, ni, int(o[np.argsort(d, kind="stable")[len(o) // 3]]))


def test_a_comparison_past_its_full_checks_is_not_compared():
    near, far = _antisite(3)
    assert len(near.numbers) == 216
    for other in (far, M.turned(near)):
        clock = J._Clock()
        with pytest.raises(J.NotCompared) as got:
            J.same_structure(near, other, work=clock)
        assert got.value.why == "work"
        assert 0 < clock.full <= J.FULL_MAX and clock.trials <= J.TRIALS_MAX, (clock.full, clock.trials)
    small, _ = _antisite(2)
    clock = J._Clock()
    assert J.same_structure(small, M.turned(small), work=clock) is True      # 64 atoms: 45 full checks
    assert clock.full <= J.FULL_MAX


def test_a_question_whose_full_checks_are_spent_asks_its_later_pairs_without_comparing(monkeypatch):
    near, far = _antisite(3)
    monkeypatch.setattr(J, "FULL_RUN_MAX", 2 * J.FULL_MAX)
    matched = []
    match = J._match

    def counted(*args, **kwargs):
        matched.append(1)
        return match(*args, **kwargs)
    monkeypatch.setattr(J, "_match", counted)
    clock = J._Clock()
    assert [clock.same(near, far) for _ in range(4)] == [False] * 4
    assert clock.timed_out and clock.why == "work"
    assert len(matched) == 2 and clock.full == 2 * J.FULL_MAX


# --- 4. the size rule is read first ---------------------------------------------------------------------------------

def _no_library(monkeypatch):
    def called(*args, **kwargs):
        raise AssertionError("a library call before the size rule")
    for name in ("_primitive", "_lowered", "_pair_distances", "_nearest", "_match", "_reach"):
        monkeypatch.setattr(J, name, called)


def test_past_the_size_rule_a_pair_is_not_compared_before_any_library_call(monkeypatch):
    over = J.GIVEN_MAX + 1
    cell = M.p1(over, 1)
    rng = np.random.default_rng(5)
    molecule = M.S([6] * over, [tuple(p) for p in rng.random((over, 3)) * 30.0], [])
    big = _nio(4)                                           # 512 atoms
    vacancy = M.S(big.numbers[:-1], big.positions[:-1], M.vectors(big))
    L = np.array(M.vectors(M.CONV))                         # NiO 8 x 8 x 4 less one O: 2,047 atoms
    nums, pos = [], []
    for i in range(8):
        for j in range(8):
            for k in range(4):
                for z, p in zip(M.CONV.numbers, M.CONV.positions):
                    nums.append(z)
                    pos.append(tuple(np.array(p) + np.array([i, j, k]) @ L))
    near_symmetric = M.S(nums[:-1], pos[:-1], [tuple(n * L[q]) for q, n in enumerate((8, 8, 4))])
    _no_library(monkeypatch)
    for a, b in ((cell, cell), (molecule, M.turned(molecule)), (vacancy, M.turned(vacancy)),
                 (near_symmetric, M.turned(near_symmetric))):
        with pytest.raises(J.NotCompared) as got:
            J.same_structure(a, b)
        assert got.value.why == "size"
    substituted = M.S([12] + list(big.numbers[1:]), big.positions, M.vectors(big))
    assert J.same_structure(big, substituted) is False      # two formulas: not the same, at any size


def test_a_pair_within_the_size_rule_is_compared():
    s = M.p1(200, 200)
    assert J.same_structure(s, M.turned(s)) is True
    assert J.same_structure(s, M.moved(s)) is False


# --- 5. what the user reads and what is stored ----------------------------------------------------------------------

@needs_ase
def test_two_decks_not_compared_are_not_called_different(tmp_path, monkeypatch):
    for name, text in PAIR.items():
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(J, "GIVEN_MAX", 1)
    monkeypatch.setattr(J, "_READ", {})
    assert J.same_material(tmp_path / "NiO_opt.d12", tmp_path / "NiO_sp.d12") == J.Proof(
        False, None, J.WHY_NOT_COMPARED.format(reason="8 atoms where site.toml's [naming] compare_atoms allows 1"))


def test_the_counts_are_settings_and_a_bad_value_is_said_once(tmp_path, monkeypatch, capsys):
    site = _site(tmp_path, "[naming]\ncompare_trials = 100\ncompare_checks = 0\nquestion_trials = \"many\"\n")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    monkeypatch.setenv("MACE_SITE_GROUP_CONFIG", "none")
    monkeypatch.setattr(J, "_WARNED", set())
    got = [J._Clock().limits() for _ in range(2)]
    assert got[0] == got[1] == dict(_not_compared("", "")["limits"], compare_trials=100)
    err = capsys.readouterr().err
    assert err.count("naming compare_checks in site.toml: 0 is not a whole number of 1 or more; using 64") == 1, err
    assert err.count("naming question_trials in site.toml: 'many' is not a whole number of 1 or more; using "
                     "8192") == 1, err


@needs_ase
def test_the_workflow_routes_refuse_a_pair_not_compared_with_their_words(tmp_path):
    fake, env, root = _folder(tmp_path, PAIR)
    env["MACE_SITE_CONFIG"] = str(_site(tmp_path))
    (root / "spec.json").write_text(json.dumps({"version": 1, "template": "opt_sp",
                                                "inputs": {"type": "d12", "files": sorted(PAIR)}}))
    run = dict(cwd=str(root), env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    check = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", "spec.json"], **run)
    assert check.returncode == 2, _said(check)[-3000:]
    assert ("Error: inputs.files: NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) " + REFUSED + ": neither is started. List "
            "one of them (in the workflow file, or to mace submit --progress).") in _said(check), _said(check)[-3000:]
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "submit", "--progress", "opt_sp", "."], **run)
    assert p.returncode == 1, _said(p)[-3000:]
    assert "Error: NiO_opt.d12 (OPT) and NiO_sp.d12 (SP) " + REFUSED in _said(p), _said(p)[-3000:]
    assert not fake.calls("sbatch")


@pytest.mark.parametrize("route", R.ROUTES)
def test_a_run_not_compared_is_said_once_and_stored_apart_with_why(tmp_path, route):
    R.structures()
    f = R.Folder(tmp_path, route)
    site = _site(tmp_path)
    dia, out = R.diamond_run(f)
    f.record(dia, out)
    other = _retitled(f, "projB")
    f.env["MACE_SITE_CONFIG"] = str(site)
    f.record(other)
    assert f.notes() == [R.prefix(route) + "Note: projB/NiO.d12 could not be compared with the material NiO "
                         "(8 atoms where site.toml's [naming] compare_atoms allows 1): recorded as NiO_projB; its "
                         "files keep the name NiO"], f.text[-4000:]
    meta = f.metadata("NiO_projB")
    got = meta.get("not_compared") or {}
    assert {k: got.get(k) for k in ("material", "why", "limits")} == _not_compared("NiO", "size", compare_atoms=1)
    assert isinstance(got.get("spglib"), str), got
    assert meta["split_from"] == "NiO"
    # a changed setting never rewrites a stored join by itself
    f.env["MACE_SITE_CONFIG"] = "none"
    assert f.ids(dia, other) == {"projA/NiO.d12": "NiO", "projB/NiO.d12": "NiO_projB"}


@needs_ase
def test_the_folder_build_says_a_run_not_compared_with_the_material_of_its_name(tmp_path):
    """A material of the name exists (an earlier build): T-N7 against it, never T-N6."""
    tree, db = tmp_path / "proj", tmp_path / "materials.db"
    put_run(tree / "A", DIA_OPT)
    cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    put_run(tree / "B", DIA_SP, stem="NiO_sp")
    (tmp_path / "site.toml").write_text("[naming]\ncompare_atoms = 1\n")
    p = cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    said = (p.stdout + p.stderr).splitlines()
    assert not [ln for ln in said if "is not the structure of" in ln or "placed otherwise" in ln], said[-40:]
    notes = [ln for ln in said if "could not be compared" in ln]
    assert len(notes) == 1 and notes[0].startswith("  Note: ") and "B/NiO_sp" in notes[0], said[-40:]
    assert notes[0].endswith(" could not be compared with the material NiO (8 atoms where site.toml's [naming] "
                             "compare_atoms allows 1): recorded as NiO_B"), notes
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO", "B/NiO_sp.out": "NiO_B"}
    got = _stored(db, "NiO_B").get("not_compared") or {}
    assert {k: got.get(k) for k in ("material", "why", "limits")} == _not_compared("NiO", "size", compare_atoms=1)


@needs_ase
def test_one_folder_build_says_which_class_a_run_could_not_be_compared_with(tmp_path):
    """No material of the name yet: after the table, T-N7 against the class's material."""
    tree, db = tmp_path / "proj", tmp_path / "materials.db"
    put_run(tree / "A", DIA_OPT)
    put_run(tree / "B", DIA_SP, stem="NiO_sp")
    (tmp_path / "site.toml").write_text("[naming]\ncompare_atoms = 1\n")
    p = cli(tmp_path, "analyze", "--extract-properties", tree, "--register", "--db-path", db)
    said = p.stdout.splitlines()
    assert "2 files are named NiO: each gets its folder" in p.stdout, said[-40:]
    notes = [ln for ln in said if "could not be compared" in ln]
    assert len(notes) == 1 and "B/NiO_sp" in notes[0], said[-40:]
    assert notes[0].endswith(" could not be compared with the material NiO_A (8 atoms where site.toml's [naming] "
                             "compare_atoms allows 1): recorded as NiO_B"), notes
    table = [i for i, ln in enumerate(said) if "each gets its folder" in ln]
    assert table and said.index(notes[0]) > table[-1], said[-40:]
    assert by_run(db, tree) == {"A/NiO_opt.out": "NiO_A", "B/NiO_sp.out": "NiO_B"}
    got = _stored(db, "NiO_B").get("not_compared") or {}
    assert {k: got.get(k) for k in ("material", "why", "limits")} == _not_compared("NiO_A", "size", compare_atoms=1)
    assert "not_compared" not in _stored(db, "NiO_A")
