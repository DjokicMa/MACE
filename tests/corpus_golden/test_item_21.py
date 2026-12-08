"""Golden item 21 (`mace recover --prepare-only` over the real failure outputs) and
the pure tests of its case list, cap, staging, parsers and the mace check."""
from pathlib import Path

import pytest

from corpus_golden import item_21 as I
from corpus_golden.run import CASE_ID_RE, REPO_ROOT, Case, Context, golden_params


@pytest.mark.parametrize("case_id", golden_params(21))
def test_item_21(case_id, golden):
    golden.check(21, case_id)


# ---------------------------------------------------------------- cases

def _cases(corpus=None):
    return I.cases(Context(REPO_ROOT, corpus))


def _fake_corpus(tmp_path):
    for rel, _, run, _ in I.CORPUS_CASES:
        for name in (rel, run + ".d12", run + ".sh"):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("")
    return tmp_path


def test_case_ids_unique_and_valid(tmp_path):
    ids = [c.id for c in _cases(_fake_corpus(tmp_path))]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID_RE.fullmatch(i) and i != "ALL" for i in ids)


def test_repo_cases_are_the_opt_restart_fixtures():
    cs = _cases()
    assert all(c.source == "repo" for c in cs)
    assert sorted((c.params["job"], c.params["error_type"], c.params["scratch"]) for c in cs) == \
        sorted((job, etype, state) for job, etype, state, _ in I.REPO_CASES)
    assert all(c.params["scratch"] in I.SCRATCH_STATES for c in cs)


def test_corpus_cases_added_only_with_a_corpus(tmp_path):
    corpus = _fake_corpus(tmp_path)
    cs = _cases(corpus)
    assert len(cs) == len(I.REPO_CASES) + len(I.CORPUS_CASES)
    assert sorted(c.params["out"] for c in cs if c.source == "corpus") == sorted(r for r, _, _, _ in I.CORPUS_CASES)
    (corpus / (I.CORPUS_CASES[0][2] + ".sh")).unlink()
    with pytest.raises(FileNotFoundError):
        _cases(corpus)


def test_every_case_class_is_one_the_recovery_handles():
    # the shipped defaults of ErrorRecoveryEngine.load_recovery_config (mace/recovery/recovery.py)
    handled = {"shrink_error", "memory_error", "convergence_error", "timeout_error", "opt_trust_radius_error",
               "opt_unconverged_error", "finalrun_loop", "disk_space_error"}
    classes = {e for _, e, _, _ in I.CORPUS_CASES} | {e for _, e, _, _ in I.REPO_CASES}
    assert classes <= handled


def test_the_docstring_cap_holds(tmp_path):
    cs = _cases(_fake_corpus(tmp_path))
    assert len(cs) <= I.CAP_TOTAL
    for cls in {c.params["error_type"] for c in cs}:
        assert sum(c.params["error_type"] == cls for c in cs) <= I.CAP_PER_CLASS
    assert "at most CAP_PER_CLASS cases of a class" in I.__doc__ and (I.CAP_PER_CLASS, I.CAP_TOTAL) == (40, 300)


def test_cap_cases_keeps_the_first_of_each_class():
    many = [Case("a%03d" % n, "repo", {"error_type": "memory_error"}) for n in range(45)]
    many += [Case("b%03d" % n, "repo", {"error_type": "timeout_error"}) for n in range(3)]
    kept, cut = I.cap_cases(many)
    assert cut == 5 and len(kept) == 43
    assert [c.id for c in kept[:40]] == ["a%03d" % n for n in range(40)]
    flood = [Case("c%03d" % n, "repo", {"error_type": "e%d" % (n // 40)}) for n in range(400)]
    kept, cut = I.cap_cases(flood)
    assert len(kept) == I.CAP_TOTAL and cut == 100


# ---------------------------------------------------------------- staging, parsers, normalization

class _Ctx:
    def __init__(self, workdir, case, corpus=None, repo=REPO_ROOT, env=None):
        self.workdir, self.case, self.corpus, self.repo = Path(workdir), case, corpus, repo
        self.env = dict(env or {})


def test_repo_staging_is_a_copy_with_the_scratch_record(tmp_path):
    case = next(c for c in _cases() if c.params["scratch"] == "present")
    job, deck, out = I.stage(case, _Ctx(tmp_path, case))
    assert deck == tmp_path / "run" / (job + ".d12") and out.read_bytes() == \
        (REPO_ROOT / I.FIXTURES / (job + ".out")).read_bytes()
    script = (tmp_path / "run" / (job + ".sh")).read_text()
    assert "#SBATCH -J %s\n" % job in script and "export JOB=%s\n" % job in script
    assert "${JOB}.out" in script and "{job}" not in script
    record = (tmp_path / "run" / (".%s.scratch" % job)).read_text().strip()
    assert Path(record) == tmp_path / "scratch" / "crys23" / job and (Path(record) / "OPTINFO.DAT").is_file()
    assert (tmp_path / "run" / (job + ".d12")).stat().st_mtime_ns == I.MTIME_NS


def test_commands_parser():
    text = ("Preparing fixed inputs for failed calculations...\nMemory increased from 5GB to 7GB\n"
            "Prepared recovery for 1 calculation(s)\n"
            "mace recover --prepare-only prepares fixed inputs and job scripts; it submits nothing. Submit ...\n"
            "Next, submit the prepared recovery files:\n  cd /w/run && sbatch a_recovery_1.sh\n")
    assert I.parse_commands(text) == {"prepared": 1, "nothing_submitted_line": True,
                                      "commands": ["cd /w/run && sbatch a_recovery_1.sh"]}
    assert I.parse_commands("Prepared recovery for 0 calculation(s)\n") == \
        {"prepared": 0, "nothing_submitted_line": False, "commands": []}


def test_only_the_stamp_is_masked():
    assert I.mask_stamp("a_recovery_20261101_214502.sh MAXCYCLE 2600 20261101") == \
        "a_recovery_@STAMP@.sh MAXCYCLE 2600 20261101"
    assert I.artifact_name("run/3,4^2T7_x_recovery_20261101_214502.sh", "3,4^2T7_x") == "file.run_JOB_recovery_STAMP.sh"


def test_written_files_names_copies_and_pins_the_rest(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "j.out").write_text("out\n")
    (run / "j.d12").write_text("deck\n")
    before = I.snapshot([run], tmp_path)
    (run / "j.out.timeout1").write_text("out\n")
    (run / "j.d12").write_text("deck 2\n")
    (run / "j_recovery_20261101_000000.sh").write_text("#SBATCH -t 14-00:00:00\n")
    files, texts = I.written_files(before, I.snapshot([run], tmp_path), tmp_path, "j")
    assert files == {"removed": [], "written": [
        {"name": "run/j.d12", "status": "changed", "artifact": "file.run_JOB.d12"},
        {"name": "run/j.out.timeout1", "status": "new", "copy_of": "run/j.out"},
        {"name": "run/j_recovery_@STAMP@.sh", "status": "new", "artifact": "file.run_JOB_recovery_STAMP.sh"}]}
    assert texts == {"file.run_JOB.d12": "deck 2\n", "file.run_JOB_recovery_STAMP.sh": "#SBATCH -t 14-00:00:00\n"}


def test_child_env_sets_pythonpath_and_the_fake_slurm(tmp_path):
    ctx = _Ctx(tmp_path, None, repo=Path("/fake/repo"), env={"HOME": "/h", "PATH": "/usr/bin"})
    env = I.child_env(ctx, tmp_path / "fakebin", tmp_path)
    assert env["PYTHONPATH"] == "/fake/repo" and env["PATH"] == "%s:/usr/bin" % (tmp_path / "fakebin")
    assert env["FAKE_SLURM_LOG"] == str(tmp_path / "fake_slurm_log.jsonl") and "PYTHONPATH" not in ctx.env


def test_produce_refuses_a_mace_outside_the_repo(tmp_path):
    # PYTHONPATH names this checkout, ctx.repo another folder: the probe's mace is not ctx.repo's
    foreign = tmp_path / "other"
    foreign.mkdir()
    ctx = _Ctx(tmp_path, None, repo=foreign, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO_ROOT)})
    env = dict(ctx.env)
    with pytest.raises(RuntimeError, match="mace was imported from"):
        I.check_mace_file(ctx, env)
    good = _Ctx(tmp_path, None, repo=REPO_ROOT, env={"PATH": "/usr/bin:/bin"})
    seen = I.check_mace_file(good, I.child_env(good))
    assert Path(seen) == (REPO_ROOT / "mace" / "__init__.py").resolve()
