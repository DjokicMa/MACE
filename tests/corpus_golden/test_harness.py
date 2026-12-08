"""The golden harness (tests/corpus_golden/run.py) on its dummy item.

Every golden item (G1-G13) plugs into this harness, so it must be
deterministic (two runs, any worker count: byte-identical manifests and
caches), keep every comparison exact, regenerate only the case ids it is
given, and run each case in a clean process whose environment does not depend
on the caller's shell. Nothing here depends on where tmp_path lives (on
GitHub it is under /tmp, locally under ~/scratch).
"""
import json
import os
import re
import time
from pathlib import Path

import pytest

from corpus_golden import _dummy_item as dummy
from corpus_golden import normalize, run
from corpus_golden.run import REPO_ROOT, UsageError

MANIFEST = "item_01.jsonl"
ABS_PATH = re.compile(r"(?<![@\w])/(home|tmp|mnt|opt|usr|root|var)/")
# Exactly the keys of run.py's child environment (an allowlist built from {}).
EXPECTED_ENV_KEYS = [
    "COLORTERM", "COLUMNS", "HOME", "LANG", "LC_ALL", "LINES", "LOGNAME",
    "MACE_GUI_HISTORY_DIR", "MACE_GUI_UPDATE_CHECK", "MACE_MODULES_NO_PROFILE",
    "MACE_NO_BANNER", "MACE_QUEUE_STATE_DIR", "MACE_SITE_GROUP_CONFIG",
    "MPLBACKEND", "MPLCONFIGDIR", "PATH", "PYTHONDONTWRITEBYTECODE",
    "PYTHONHASHSEED", "QT_QPA_PLATFORM", "TMPDIR", "TZ", "USER",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
]
EXPECTED_ENV_KEYS.sort()
# One BLAS/OpenMP thread in every case (F456-211): with every core, MKL's threads made one PHONOPY case of
# item 02 spend about 1,000 CPU-s for 16 s of wall under load, and a dev node's `ulimit -t` killed it.
THREAD_KEYS = ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@pytest.fixture(autouse=True)
def _no_switches(monkeypatch):
    for key in list(os.environ):
        if key.startswith("DUMMY_") or key in ("MACE_REGEN_GOLDEN", "MACE_GOLDEN_CORPUS"):
            monkeypatch.delenv(key)
    run.cases_cache_clear()
    yield
    run.cases_cache_clear()


@pytest.fixture(scope="module")
def mplconfig(tmp_path_factory):
    return tmp_path_factory.mktemp("golden_mplconfig")


@pytest.fixture
def h(tmp_path, mplconfig, monkeypatch):
    return _Harness(tmp_path, mplconfig, monkeypatch)


class _Harness:
    """run_items/main on the dummy item, with manifests and outputs in tmp_path."""

    def __init__(self, tmp, mplconfig, monkeypatch):
        self.tmp, self.mplconfig, self.mp = tmp, mplconfig, monkeypatch
        self.md = tmp / "manifests"
        self.n = 0

    @property
    def manifest(self):
        return self.md / MANIFEST

    def switch(self, **kv):
        for k, v in kv.items():
            if v is None:
                self.mp.delenv(k, raising=False)
            else:
                self.mp.setenv(k, v)
        run.cases_cache_clear()

    def out(self, name=None):
        self.n += 1
        return self.tmp / (name or "out%d" % self.n)

    def run(self, mode="check", out=None, **kw):
        kw.setdefault("corpus", None)
        kw.setdefault("workers", 2)
        kw.setdefault("manifest_dir", self.md)
        kw.setdefault("mplconfig", self.mplconfig)
        return run.run_items([dummy], mode=mode, out=out or self.out(), **kw)

    def capture(self, **kw):
        res = self.run("regen", case_ids=["ALL"], **kw)
        assert res.exit_code == 0, res.lines
        return self.manifest.read_bytes()

    def main(self, *argv, regen=False):
        def load_item(n):
            if n == 1:
                return dummy
            raise UsageError("no golden item %d" % n)
        self.mp.setattr(run, "load_item", load_item)
        self.mp.setattr(run, "default_corpus", lambda: None)
        if regen:
            self.mp.setenv("MACE_REGEN_GOLDEN", "1")
        else:
            self.mp.delenv("MACE_REGEN_GOLDEN", raising=False)
        argv = ["--only", "1", "--manifest-dir", str(self.md), "--workers", "2", *argv]
        if "--out" not in argv:
            argv += ["--out", str(self.out())]
        return run.main(argv, refuse_roots=())


def _statuses(res):
    return {cid: st.status for (item, cid), st in res.statuses.items()}


def _tree(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _lines(path):
    return path.read_bytes().splitlines(keepends=True)


# 1, 2: determinism

def test_capture_then_two_checks_are_identical(h, tmp_path):
    res = h.run("regen", case_ids=["ALL"], mplconfig=None)      # the run's own (warmed) mplconfig
    assert _statuses(res) == {"a": "written", "b": "written", "c": "written",
                              "r": "skipped", "z": "skipped"}
    assert res.exit_code == 0
    man = h.manifest.read_bytes()
    one, two = h.run(out=tmp_path / "one"), h.run(out=tmp_path / "two")
    for res in (one, two):
        assert res.exit_code == 0, res.lines
        assert _statuses(res) == {"a": "same", "b": "same", "c": "same", "r": "skipped", "z": "skipped"}
    assert h.manifest.read_bytes() == man
    assert _tree(tmp_path / "one") == _tree(tmp_path / "two")
    assert sorted(_tree(tmp_path / "one")) == sorted(
        "item_01/%s/%s" % (c, a) for c in "abc" for a in ("data", "modules", "text"))
    assert (tmp_path / "one.timing.json").is_file()
    assert not (tmp_path / "one.work").exists()                  # workdirs removed without --keep-work
    timing = json.loads((tmp_path / "one.timing.json").read_text())
    assert timing["python"] and "numpy" in timing
    assert "mace_no_such_module_xyz" in timing["modules"]


def test_worker_count_does_not_change_manifest_or_cache(h, tmp_path):
    one = h.capture(workers=1, out=tmp_path / "w1")
    h.md = tmp_path / "manifests2"
    two = h.capture(workers=2, out=tmp_path / "w2")
    assert one == two
    assert _tree(tmp_path / "w1") == _tree(tmp_path / "w2")


# 3, 4: normalization

def test_cached_text_has_placeholders_and_no_absolute_path(h, tmp_path):
    h.capture(out=tmp_path / "o")
    text = (tmp_path / "o" / "item_01" / "a" / "text").read_text()
    for token in ("@TMP@", "@REPO@", "@PY@", "@HOME@", "@DATETIME@"):
        assert token in text, text
    assert ABS_PATH.search(text) is None, text
    assert "home @HOME@\n" in text and "workdir @TMP@\n" in text


def test_nested_paths_resolve_to_the_most_specific_token(tmp_path):
    base = tmp_path.resolve()
    (base / "repo").mkdir()
    (base / "elsewhere").mkdir()
    (base / "repo" / "test").symlink_to(base / "elsewhere")
    table = normalize.path_table(corpus=base / "repo" / "test", workdir=base / "w", repo=base / "repo",
                                 python="/opt/py/bin/python", home=base / "w" / "home")
    lits = [lit for lit, _ in table]
    assert lits == sorted(lits, key=lambda s: (-len(s), s))
    got = normalize.normalize_text(
        "%s/repo/test/x.out %s/elsewhere/x.out %s/repo/y %s/w/home/z %s/w/q /opt/py/bin/python -V"
        % ((base,) * 5), table)
    assert got == "@CORPUS@/x.out @CORPUS@/x.out @REPO@/y @HOME@/z @TMP@/q @PY@ -V"


def test_python_prefixes_become_one_token_and_the_interpreter_stays_specific():
    table = normalize.path_table(corpus=None, workdir="/w/case", repo="/w/repo", home="/w/case/home",
                                 python="/opt/py/bin/python", prefixes=("/opt/venv", "/opt/py", "/usr"))
    got = normalize.normalize_text(
        "/opt/py/bin/python /opt/py/lib/python3.11/site-packages/numpy/x.py "
        "/opt/venv/lib/python3.11/site-packages/y.py /usr/bin/env", table)
    assert got == ("@PY@ @PYPREFIX@/lib/python3.11/site-packages/numpy/x.py "
                   "@PYPREFIX@/lib/python3.11/site-packages/y.py /usr/bin/env")


def test_masks_are_opt_in(h, tmp_path, monkeypatch):
    monkeypatch.setattr(dummy, "MASKS", ())
    h.run(out=tmp_path / "o", case_ids=["a"])
    text = (tmp_path / "o" / "item_01" / "a" / "text").read_text()
    assert "@DATETIME@" not in text
    assert re.search(r"now \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", text), text
    assert normalize.normalize_text("at 2026-10-28T10:11:12.5Z", []) == "at 2026-10-28T10:11:12.5Z"


@pytest.mark.parametrize("mask, text, want", [
    ("iso_datetime", "t=2026-10-28T10:11:12.345+02:00 and 2026-10-28 10:11:12Z.",
     "t=@DATETIME@ and @DATETIME@."),
    ("crystal_date", " EEEEEEEEEE STARTING  DATE 29 05 2024 TIME 10:17:45.3\n",
     " EEEEEEEEEE STARTING  DATE @DATE@ TIME @TIME@\n"),
    ("slurm_jobid", "Submitted batch job 12345\nSLURM_JOB_ID=678 x 9\n",
     "Submitted batch job @JOBID@\nSLURM_JOB_ID=@JOBID@ x 9\n"),
    ("cksum", "# cksum of the lines above: 123 456 \n", "# cksum of the lines above: @CKSUM@ \n"),
    ("host", "# CRYSTAL does not load on dev-amd20; using mpirun\nSLURMD_NODENAME=nvf-018\n",
     "# CRYSTAL does not load on @HOST@; using mpirun\nSLURMD_NODENAME=@HOST@\n"),
])
def test_each_mask(mask, text, want):
    assert normalize.normalize_text(text, [], (mask,), hostname="nohost-here") == want
    assert normalize.normalize_text(text, [], ()) == text                 # off unless named


def test_host_mask_only_whole_words_and_names_of_four_or_more():
    name = "nodeq7"
    text = "run on %s, not %sx or x%s\n" % (name, name, name)
    assert normalize.normalize_text(text, [], ("host",), hostname=name) == "run on @HOST@, not %sx or x%s\n" % (name, name)
    assert normalize.normalize_text("Zoro abc ab\n", [], ("host",), hostname="abc") == "Zoro abc ab\n"


def test_canonical_and_digest():
    assert normalize.canonical({"b": [1], "a": "é"}) == '{\n "a": "é",\n "b": [\n  1\n ]\n}\n'
    assert normalize.digest("x") == "sha256:2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"


# 5-9: check, regen and their failure modes

def test_changed_case_names_only_that_case(h, tmp_path):
    h.capture()
    h.switch(DUMMY_SALT_b="pepper")
    res = h.run()
    assert res.exit_code == 1
    assert _statuses(res) == {"a": "same", "b": "changed", "c": "same", "r": "skipped", "z": "skipped"}
    named = [ln for ln in res.lines if ln.startswith("item_01 ")]
    assert [ln.split()[1] for ln in named if ln.split()[2] == "changed"] == ["b"]
    line = next(ln for ln in named if ln.split()[2] == "changed")
    m = re.search(r"\btext ([0-9a-f]{12}) -> ([0-9a-f]{12})\b", line)
    assert m and m.group(1) != m.group(2), line
    assert not any("pepper" in ln or "salt" in ln or "@TMP@" in ln for ln in res.lines)


def test_regen_rewrites_only_the_listed_ids(h, capsys):
    h.capture()
    before = _lines(h.manifest)
    h.switch(DUMMY_SALT_a="new-a", DUMMY_SALT_b="new-b")
    res = h.run("regen", case_ids=["b"])
    assert res.exit_code == 0 and _statuses(res)["b"] == "written"
    after = _lines(h.manifest)
    assert len(after) == len(before) == 3
    assert after[0] == before[0] and after[2] == before[2]          # a, c byte for byte
    assert after[1] != before[1]
    assert res.lines[0] == "regen item_01: b"
    with pytest.raises(UsageError):
        h.run("regen", case_ids=None)
    with pytest.raises(UsageError):
        h.run("regen", case_ids=["ALL"])                              # the manifest exists
    with pytest.raises(UsageError):
        h.run("rewrite")
    assert h.main(regen=True) == 2                                    # MACE_REGEN_GOLDEN=1 without ids
    capsys.readouterr()
    h.switch(DUMMY_SALT_c="new-c")
    assert h.main("--case", "c", regen=True) == 0
    out = capsys.readouterr().out.splitlines()
    assert out.index("regen item_01: c") < out.index(next(ln for ln in out if ln.startswith("item_01 c written")))
    assert _lines(h.manifest)[0] == before[0]


def test_regen_case_file(h, tmp_path):
    h.capture()
    h.switch(DUMMY_SALT_a="x", DUMMY_SALT_c="y")
    ids = tmp_path / "ids.txt"
    ids.write_text("# the ids to regenerate\n\nc\n")
    before = _lines(h.manifest)
    assert h.main("--case-file", str(ids), regen=True) == 0
    after = _lines(h.manifest)
    assert after[:2] == before[:2] and after[2] != before[2]


def test_regen_of_a_case_without_its_source_exits_2_and_keeps_the_file(h, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    h.capture(corpus=corpus)                                         # z captured with a corpus
    man = h.manifest.read_bytes()
    assert b'"case":"z"' in man
    assert h.main("--case", "z", regen=True) == 2                    # no corpus now
    assert h.manifest.read_bytes() == man
    assert h.main("--case", "r", regen=True) == 2                    # r's module is missing
    assert h.manifest.read_bytes() == man
    h.switch(DUMMY_DROP_z="1")                                       # z gone, its line is a corpus line
    assert h.main("--case", "z", regen=True) == 2
    assert h.manifest.read_bytes() == man


def test_cases_raising_exits_2_and_writes_nothing(h):
    h.capture()
    man = h.manifest.read_bytes()
    h.switch(DUMMY_CASES_RAISE="1")
    assert h.main() == 2
    assert h.main("--case", "a", regen=True) == 2
    assert h.main("--list") == 2
    assert h.manifest.read_bytes() == man


def test_first_capture_of_a_corpus_item_without_corpus_exits_2_and_writes_nothing(h, tmp_path, monkeypatch):
    monkeypatch.setattr(dummy, "CORPUS", True, raising=False)
    with pytest.raises(UsageError, match="CORPUS = True and there is no test/ corpus"):
        h.run("regen", case_ids=["ALL"])
    assert h.main("--case", "ALL", regen=True) == 2
    assert not h.manifest.exists() and not h.md.exists()
    assert _statuses(h.run())["z"] == "skipped"                      # a check is not refused
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    h.capture(corpus=corpus)                                         # with the corpus it captures z too
    assert b'"case":"z"' in h.manifest.read_bytes()


def test_corpus_flag_must_be_a_bool(h, monkeypatch):
    monkeypatch.setattr(dummy, "CORPUS", "yes", raising=False)
    with pytest.raises(UsageError, match="CORPUS must be True or False"):
        h.run()


def test_corpus_case_skips_without_corpus_and_runs_with_one(h, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    h.capture(corpus=corpus)
    res = h.run(corpus=None)
    assert _statuses(res)["z"] == "skipped" and res.exit_code == 0
    res = h.run(corpus=corpus)
    assert _statuses(res)["z"] == "same" and res.exit_code == 0
    assert _statuses(res)["r"] == "skipped"
    assert "mace_no_such_module_xyz" in res.statuses[(1, "r")].reason


def test_regen_error_keeps_the_old_line(h):
    h.capture()
    before = h.manifest.read_bytes()
    h.switch(DUMMY_RAISE_b="1", DUMMY_SALT_a="x")
    res = h.run("regen", case_ids=["a", "b"])
    assert _statuses(res) == {"a": "written", "b": "error"}
    assert res.exit_code == 1
    after = _lines(h.manifest)
    assert after[1] == _lines_from(before)[1]
    assert after[0] != _lines_from(before)[0]


def _lines_from(data):
    return data.splitlines(keepends=True)


def test_new_missing_and_removed(h):
    h.capture()
    lines = _lines(h.manifest)
    h.manifest.write_bytes(lines[0] + lines[2])                      # drop b's line
    res = h.run()
    assert _statuses(res)["b"] == "new" and res.exit_code == 1
    h.manifest.write_bytes(b"".join(lines))
    h.switch(DUMMY_DROP_c="1")
    res = h.run()
    assert _statuses(res)["c"] == "missing" and res.exit_code == 1
    res = h.run("regen", case_ids=["c"])
    assert _statuses(res) == {"c": "removed"} and res.exit_code == 0
    assert _lines(h.manifest) == lines[:2]


def test_error_in_produce(h):
    h.switch(DUMMY_RAISE_a="1")
    res = h.run("regen", case_ids=["ALL"])
    assert _statuses(res)["a"] == "error" and res.exit_code == 1
    assert b'"case":"a"' not in h.manifest.read_bytes()
    res = h.run()
    assert _statuses(res)["a"] == "error" and res.exit_code == 1
    assert not any("DUMMY_RAISE" in ln for ln in res.lines)       # the traceback goes to the timing file
    timing = json.loads(res.timing.read_text())
    assert "DUMMY_RAISE" in timing["cases"]["item_01/a"]["stderr_tail"]


def test_a_child_killed_by_a_signal_is_an_error_never_written(h):
    """REV-W14 finding 4: a case whose child was killed from outside (SIGKILL on a loaded node, rc -9)
    recorded the rc as an artifact, so check mode called it "changed" and regen wrote it as the golden."""
    h.capture()
    before = h.manifest.read_bytes()
    h.switch(DUMMY_KILL_a="1")
    res = h.run()
    assert _statuses(res)["a"] == "error" and res.exit_code == 1
    timing = json.loads(res.timing.read_text())
    assert "the dummy child killed by signal 9" in timing["cases"]["item_01/a"]["stderr_tail"]
    res = h.run("regen", case_ids=["a"])
    assert _statuses(res) == {"a": "error"} and res.exit_code == 1
    assert h.manifest.read_bytes() == before


def test_check_child():
    class P:
        def __init__(self, rc):
            self.returncode = rc
    for rc in (0, 1, 2):
        p = P(rc)
        assert run.check_child(p, "x") is p
    with pytest.raises(RuntimeError, match="mace opt2d12 killed by signal 9"):
        run.check_child(P(-9), "mace opt2d12")


@pytest.mark.parametrize("item", ["item_01", "item_02", "item_03", "item_04", "item_05", "item_16", "item_21"])
def test_every_recorded_child_is_checked_for_a_signal(item):
    """Each item that records a child's exit code passes every subprocess.run through check_child."""
    src = (Path(__file__).parent / (item + ".py")).read_text()
    calls = [m.start() for m in re.finditer(r"subprocess\.run\(", src)]
    assert calls
    assert all(src[:i].rstrip().endswith("check_child(") for i in calls), item


def test_unknown_case_id_is_a_usage_error(h):
    with pytest.raises(UsageError):
        h.run(case_ids=["nope"])
    with pytest.raises(UsageError):
        h.run(case_ids=["bad/id"])
    assert h.main("--case", "nope") == 2
    assert h.main("--only", "2") == 2


# 10: where the cache may go and how many workers

def test_refuse_out_and_clamp_workers(h, tmp_path, monkeypatch):
    assert run.refuse_out(Path("/tmp/x"))
    assert run.refuse_out(Path("/dev/shm/x"))
    assert run.refuse_out(REPO_ROOT / "x")
    assert run.refuse_out(tmp_path / "o", roots=()) is None
    target = Path("/tmp/mace-golden-refuse-check")
    assert not target.exists()
    h.main()                                                          # installs the dummy loader
    assert run.main(["--only", "1", "--manifest-dir", str(h.md), "--out", str(target)]) == 2
    assert not target.exists() and not Path(str(target) + ".work").exists()
    assert not Path(str(target) + ".timing.json").exists()
    monkeypatch.delenv(run.OUT_ENV, raising=False)                    # no --out and no default: refused
    assert run.main(["--only", "1", "--manifest-dir", str(h.md)]) == 2
    monkeypatch.setenv(run.OUT_ENV, str(target))                      # the variable is the default --out
    assert run.main(["--only", "1", "--manifest-dir", str(h.md)]) == 2
    assert not target.exists()
    n, note = run.clamp_workers(99, 16)
    assert n == 8 and note
    assert run.clamp_workers(2, 16) == (2, None)
    n, note = run.clamp_workers(4, None)                              # cpu_count unknown: 2 assumed, cap 1
    assert n == 1 and note
    assert run.clamp_workers(0, 16)[0] == 1


# 11: the pytest parameters

def test_golden_params_skip_marks(h, tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    h.capture(corpus=corpus)
    line = json.loads(_lines(h.manifest)[0])
    line.update({"case": "q", "requires": ["mace_no_such_module_xyz"]})
    h.manifest.write_bytes(h.manifest.read_bytes() + (json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n").encode())

    def skips():
        out = {}
        for p in run.golden_params(1, manifest_dir=h.md):
            out[p.id] = [m.kwargs.get("reason", "") for m in p.marks if m.name == "skip"]
        return out

    monkeypatch.setattr(run, "default_corpus", lambda: corpus)
    got = skips()
    assert sorted(got) == ["a", "b", "c", "q", "z"]
    assert got["a"] == [] and got["z"] and "MACE_GOLDEN_CORPUS" in got["z"][0]
    assert "mace_no_such_module_xyz" in got["q"][0]
    monkeypatch.setenv("MACE_GOLDEN_CORPUS", "1")
    assert skips()["z"] == []
    monkeypatch.setattr(run, "default_corpus", lambda: None)
    assert skips()["z"]
    empty = run.golden_params(1, manifest_dir=tmp_path / "none")
    assert len(empty) == 1 and [m.name for m in empty[0].marks] == ["skip"]


def test_requires_names_numerics_by_version_and_blas(monkeypatch):
    """"numpy<2" and "numpy+mkl" name the numerics a manifest was captured with:
    a numpy 2 or a numpy built on OpenBLAS skips those cases by name."""
    for good in ("ase", "numpy<2", "numpy>=2", "numpy+mkl", "a.b<10"):
        assert run._require_ok(good), good
    for bad in ("ase+mkl", "numpy<", "numpy<=2", "numpy 2", "", "+mkl"):
        assert not run._require_ok(bad), bad
    assert isinstance(run._numpy_blas(), str)                       # the real lookup never raises
    monkeypatch.setattr(run, "_major", lambda name: 1)
    monkeypatch.setattr(run, "_numpy_blas", lambda: "mkl-sdl")
    assert run.missing_modules(["numpy<2", "numpy+mkl", "numpy>=2"]) == ["numpy>=2"]
    monkeypatch.setattr(run, "_major", lambda name: 2)
    monkeypatch.setattr(run, "_numpy_blas", lambda: "scipy-openblas")
    assert run.missing_modules(["numpy<2", "numpy+mkl", "numpy>=2"]) == ["numpy<2", "numpy+mkl"]
    assert run.missing_modules(["mace_no_such_module_xyz<2"]) == ["mace_no_such_module_xyz<2"]
    mod = type("BadRequires", (), {"ITEM": 99, "cases": staticmethod(lambda ctx: [run.Case("a", "repo", {}, ("ase+mkl",))])})
    with pytest.raises(run.CasesError, match="numpy\\+mkl"):
        run.item_cases(mod, None)


def test_numpy_blas_sees_mkl_loaded_at_run_time(monkeypatch):
    """numpy's build answer comes first; a numpy built on a generic BLAS that
    loads MKL at run time (conda-forge's BLAS switch) is "mkl" when
    threadpoolctl or /proc/self/maps shows MKL."""
    numpy = pytest.importorskip("numpy")

    def blas(name=None, maps="", pool=()):
        cfg = {"Build Dependencies": {"blas": {"name": name}}} if name else {}
        monkeypatch.setattr(numpy, "show_config", lambda mode=None: cfg)
        monkeypatch.setattr(run, "_proc_maps", lambda: maps)
        monkeypatch.setattr(run, "_threadpool_apis", lambda: list(pool))
        run._numpy_blas.cache_clear()
        try:
            return run._numpy_blas()
        finally:
            run._numpy_blas.cache_clear()

    assert blas("mkl-sdl") == "mkl-sdl"
    assert blas("blas", maps="7f00-7f01 r-xp 0 00:00 1 /env/lib/libmkl_rt.so.2\n") == "mkl"
    assert blas("blas", pool=("mkl",)) == "mkl"
    assert blas("scipy-openblas", maps="7f00-7f01 r-xp 0 00:00 1 /env/lib/libscipy_openblas64_.so\n",
                pool=("openblas",)) == "scipy-openblas"
    assert blas(None) == ""


def test_check_case_passes_and_fails_with_ids_and_hashes(h, tmp_path, monkeypatch):
    h.capture()
    monkeypatch.setattr(run, "load_item", lambda n: dummy)
    run.check_case(1, "a", tmp_path / "t1", manifest_dir=h.md, mplconfig=h.mplconfig)
    h.switch(DUMMY_SALT_a="other")
    with pytest.raises(pytest.fail.Exception) as exc:
        run.check_case(1, "a", tmp_path / "t2", manifest_dir=h.md, mplconfig=h.mplconfig)
    msg = str(exc.value)
    assert "item_01 a changed" in msg and "run.py --only 1 --case a" in msg
    assert re.search(r"text [0-9a-f]{12} -> [0-9a-f]{12}", msg) and "other" not in msg


# 12, 13: ids and the manifest format

def test_case_ids(h):
    assert run.case_id_from_path("SP/a b.out", "sp") == "SP__a_b.out@sp"
    assert run.case_id_from_path("x~y.out") == "x_y.out"                # "~" only in shortened ids
    long_path, variant = "a/" * 70 + "x.out", "v" * 60
    assert len(long_path) == 145
    cid = run.case_id_from_path(long_path, variant)
    assert len(cid) == 200 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+=@-]{182}~[0-9a-f]{16}", cid)
    assert run.case_id_from_path(long_path, variant) == cid
    assert run.CASE_ID_RE.fullmatch(cid)
    assert run.case_id_from_path("b" * 100) == "b" * 100
    h.switch(DUMMY_DUP="1")
    with pytest.raises(UsageError, match="dup__a_b.out"):
        h.run()


def test_manifest_line_format(h):
    h.capture()
    data = h.manifest.read_bytes()
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")
    first = data.splitlines()[0].decode()
    obj = json.loads(first)
    assert first == json.dumps(obj, sort_keys=True, separators=(",", ":"))
    assert sorted(obj) == ["artifacts", "bytes", "case", "requires", "source"]
    assert obj["case"] == "a" and obj["source"] == "repo" and obj["requires"] == []
    assert sorted(obj["artifacts"]) == sorted(obj["bytes"]) == ["data", "modules", "text"]
    assert all(re.fullmatch(r"sha256:[0-9a-f]{64}", d) for d in obj["artifacts"].values())
    assert [json.loads(ln)["case"] for ln in data.splitlines()] == ["a", "b", "c"]


# 14-17: the child process

def test_child_environment_is_exactly_the_allowlist(h, tmp_path, monkeypatch):
    for key, value in (("PYTHONPATH", str(REPO_ROOT)), ("MACE_DB_PATH", str(tmp_path / "x.db")),
                       ("NO_COLOR", "1"), ("TERM", "xterm"), ("SSH_CONNECTION", "1.2.3.4 1 5.6.7.8 22")):
        monkeypatch.setenv(key, value)
    h.switch(DUMMY_ENV_KEYS="1")
    h.run(out=tmp_path / "o", case_ids=["a"])
    keys = json.loads((tmp_path / "o" / "item_01" / "a" / "env_keys").read_text())
    assert keys == EXPECTED_ENV_KEYS
    assert sorted(run.CHILD_ENV_KEYS) == EXPECTED_ENV_KEYS


def test_every_case_runs_one_blas_thread():
    assert {k: run._FIXED_ENV.get(k) for k in THREAD_KEYS} == dict.fromkeys(THREAD_KEYS, "1")
    for item in sorted((REPO_ROOT / "tests" / "corpus_golden").glob("item_[0-9][0-9].py")):
        env = re.search(r"^ENV = (\{.*?\})$", item.read_text(), re.S | re.M)
        pinned = sorted(set(re.findall(r'"([A-Z_]+)":', env.group(1))) & set(run._FIXED_ENV)) if env else []
        assert pinned == [], "%s sets the pinned keys %s (the harness refuses them)" % (item.name, pinned)


def test_child_sees_one_copy_of_the_harness(h, tmp_path):
    h.run(out=tmp_path / "o", case_ids=["a"])
    mods = json.loads((tmp_path / "o" / "item_01" / "a" / "modules").read_text())
    assert mods == {"one_case_class": True, "conftest_loaded": False}


def test_timeout_kills_the_process_group(h, tmp_path):
    pids = tmp_path / "pids"
    h.switch(DUMMY_SLEEP_a=str(pids))
    # 10 s: ample for the child to start on a loaded runner (well under the
    # dummy's `sleep 60`), and the timeout itself is not what is measured
    res = h.run(case_ids=["a"], workers=1, timeout=10)
    assert _statuses(res) == {"a": "error"} and res.exit_code == 1
    assert "timed out" in json.loads(res.timing.read_text())["cases"]["item_01/a"]["reason"]
    assert pids.exists(), "the case's child never started within the 10 s timeout"
    pgid, sleep_pid = (int(x) for x in pids.read_text().split())
    deadline = time.monotonic() + 30                                  # the sleep would end on its own at 60 s
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline, "process group %d still alive" % pgid
        time.sleep(0.1)


def test_reused_out_keeps_only_what_the_run_produced(h, tmp_path):
    out = tmp_path / "o"
    h.capture(out=out)
    assert sorted(p.name for p in (out / "item_01").iterdir()) == ["a", "b", "c"]
    h.switch(DUMMY_DROP_c="1")
    h.run(out=out)
    assert sorted(p.name for p in (out / "item_01").iterdir()) == ["a", "b"]
    h.switch(DUMMY_DROP_c=None, DUMMY_DROP_b="1")
    h.run(out=out, case_ids=["a"])
    assert sorted(p.name for p in (out / "item_01").iterdir()) == ["a", "b"]


def test_list_runs_nothing(h, capsys, tmp_path):
    assert h.main("--list", "--out", str(tmp_path / "never")) == 0
    out = capsys.readouterr().out
    assert "item_01 a repo" in out and "item_01 z corpus" in out and "mace_no_such_module_xyz" in out
    assert not (tmp_path / "never").exists()
