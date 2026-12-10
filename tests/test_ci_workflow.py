"""The GitHub Actions workflow keeps its shape (polish CI2): the two pytest
jobs on ubuntu-24.04 running under pytest-xdist (one test file per worker), plus `gui-smoke`, which runs the browser smoke subset with
headless Firefox and Chromium and fails (never skips) without a browser. `gui-smoke` is a matrix of two
shards: shard 1 runs the files listed in tests/gui/smoke_shards.txt, shard 2 every other guismoke test.
`pytest-optional` is a matrix of three shards the same way (F456-219, FIXCI2): shard 1 runs the paths listed in
tests/optional_shards.txt (the corpus golden items, every Builder file and the slowest other files), shard 2 those
listed in tests/optional_shards_2.txt, shard 3 every other test; with `-n logical` (its psutil makes "auto" count
physical cores)."""
import ast
import os
import re
import shutil
import subprocess
import sys

import pytest
import yaml

from conftest import REPO_ROOT

WF = REPO_ROOT / ".github" / "workflows" / "tests.yml"
SHARDS = REPO_ROOT / "tests" / "gui" / "smoke_shards.txt"
# what every shard's command starts with; the rest of the line selects the shard's files
PREFIX = "xvfb-run -a python -m pytest -m guismoke -ra -p no:cacheprovider"
OPTIONAL_PREFIX = "python -m pytest -ra -n logical --dist loadfile"


def jobs():
    return yaml.safe_load(WF.read_text())["jobs"]


def smoke_steps(job, marker="-m guismoke"):
    """{shard: step} for the steps that run the smoke tests (or the steps whose command holds ``marker``), each
    guarded by `if: matrix.shard == N`."""
    steps = {}
    for s in job["steps"]:
        if marker in s.get("run", ""):
            m = re.fullmatch(r"matrix\.shard\s*==\s*(\d+)", str(s.get("if", "")).strip())
            assert m, f"a smoke step without its shard guard: {s.get('name')}"
            steps[int(m.group(1))] = s
    return steps


def shard_args(run, cwd, prefix=PREFIX):
    """The arguments the runner's shell passes to pytest after ``prefix``: bash expands the step's own
    text (the $(grep ...) over the shard list), so the test reads what CI runs, not a copy of it."""
    run = run.strip()
    assert run.startswith(prefix) and "\n" not in run, run
    if shutil.which("bash") is None:
        pytest.skip("bash is needed to expand the shard commands as the runner does")
    out = subprocess.run(["bash", "-c", "printf '%s\\n' " + run[len(prefix):]],
                         cwd=cwd, capture_output=True, text=True, check=True)
    return [a for a in out.stdout.split("\n") if a]


def guismoke_files():
    """Every tests/**/*.py whose source marks a test guismoke (a decorator, `pytestmark`, or
    `pytest.param(..., marks=...)`): found in the syntax tree, since a module without selenium
    or ASE skips at import and a live collection then sees none of it."""
    found = set()
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "guismoke" not in src:
            continue
        if any(isinstance(n, ast.Attribute) and n.attr == "guismoke" and isinstance(n.value, ast.Attribute)
               and n.value.attr == "mark" for n in ast.walk(ast.parse(src, filename=str(path)))):
            found.add(path.relative_to(REPO_ROOT).as_posix())
    return found


def test_gui_smoke_job():
    j = jobs()["gui-smoke"]
    assert j["runs-on"] == "ubuntu-24.04" and 0 < j["timeout-minutes"] <= 35
    assert j["strategy"]["matrix"]["shard"] == [1, 2] and j["strategy"]["fail-fast"] is False
    steps = j["steps"]
    uses = [s["uses"] for s in steps if "uses" in s]
    assert uses and all(u.startswith("actions/") for u in uses), uses
    run = "\n".join(s.get("run", "") for s in steps)
    assert "requirements-gui-test.txt" in run and "requirements.txt" in run
    smoke = smoke_steps(j)
    assert sorted(smoke) == [1, 2]
    for shard, s in smoke.items():
        assert s["env"]["MACE_GUI_REQUIRE_BROWSER"] == "1", shard
        assert "pytest -m guismoke" in s["run"], shard
        # headless Firefox has no WebGL without an X display: the smoke run needs Xvfb
        assert s["run"].startswith("xvfb-run "), shard
    assert "xvfb" in run.split("pip install")[0]
    # two jobs cannot upload under one artifact name: each shard names its own
    up = [s for s in steps if "upload-artifact" in s.get("uses", "")]
    assert len(up) == 1
    names = {up[0]["with"]["name"].replace("${{ matrix.shard }}", str(k)) for k in (1, 2)}
    assert len(names) == 2, names


def test_pytest_jobs_shape():
    j = jobs()
    assert j["pytest"]["strategy"]["matrix"]["python-version"] == ["3.11", "3.12"]
    for name in ("pytest", "pytest-optional"):
        assert j[name]["runs-on"] == "ubuntu-24.04", name
        runs = [s.get("run", "") for s in j[name]["steps"]]
        assert any("python -m pytest -ra" in r for r in runs), name
        run = next(r for r in runs if "python -m pytest" in r)
        # the optional job's psutil makes "auto" count physical cores: "logical" gives it the runner's CPUs
        workers = "-n logical" if name == "pytest-optional" else "-n auto"
        assert workers in run and "--dist loadfile" in run, name
        # the whole suite takes over 30 minutes on a runner (1.1.5 hit that cap)
        assert 60 <= j[name]["timeout-minutes"] <= 120, name


def test_no_loadgroup_and_gui_smoke_serial():
    # check the parsed values: a comment may name loadgroup
    j = jobs()
    for name, job in j.items():
        for s in job["steps"]:
            vals = [s.get("run", ""), str(s.get("with", "")), str(s.get("env", ""))]
            assert not any("loadgroup" in v for v in vals), name
    smoke = smoke_steps(j["gui-smoke"])
    assert sorted(smoke) == [1, 2]
    for shard, s in smoke.items():
        assert " -n " not in s["run"] and "xdist" not in s["run"], shard


def test_requirements_pin_xdist():
    reqs = (REPO_ROOT / "requirements-test.txt").read_text().splitlines()
    assert any(re.match(r"^pytest-xdist==\d+\.\d+\.\d+$", r) for r in reqs)


def test_shard_list_comment_header_never_reaches_pytest(tmp_path):
    # a header comment, an indented comment and blank lines go nowhere; each listed file goes
    # to shard 1 as a path and to shard 2 as an --ignore
    (tmp_path / "tests" / "gui").mkdir(parents=True)
    (tmp_path / "tests" / "gui" / "smoke_shards.txt").write_text(
        "# shard 1 of the gui-smoke job: timing from the a11y run, 2026\n\n"
        "tests/gui/test_one.py\n   # tests/gui/test_commented_out.py\n\ntests/gui/test_two.py\n")
    smoke = smoke_steps(jobs()["gui-smoke"])
    assert shard_args(smoke[1]["run"], tmp_path) == ["tests/gui/test_one.py", "tests/gui/test_two.py"]
    assert shard_args(smoke[2]["run"], tmp_path) == ["--ignore=tests/gui/test_one.py",
                                                     "--ignore=tests/gui/test_two.py"]


def _collect(args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "guismoke",
                          "-p", "no:cacheprovider", *args],
                         cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    # -q prints the ids, a blank line, then the summary
    ids = out.stdout.split("\n\n", 1)[0].splitlines()
    assert all("::" in i for i in ids), ids
    return ids


def test_every_guismoke_test_runs_in_exactly_one_shard():
    smoke = smoke_steps(jobs()["gui-smoke"])
    one, two = shard_args(smoke[1]["run"], REPO_ROOT), shard_args(smoke[2]["run"], REPO_ROOT)
    # (1) static, in every job: shard 1 runs exactly the listed files, shard 2 the whole tree
    # (testpaths) without them, so a guismoke file missing from the list runs in shard 2
    assert one and all(re.fullmatch(r"tests/\S+\.py", a) for a in one), one
    assert len(set(one)) == len(one), one
    assert two and all(a.startswith("--ignore=") for a in two), two
    ignored = {a[len("--ignore="):] for a in two}
    assert ignored == set(one)
    marked = guismoke_files()
    assert set(one) <= marked, sorted(set(one) - marked)
    in_two = marked - ignored
    assert in_two, "shard 2 runs no guismoke file"
    assert set(one) | in_two == marked and not set(one) & in_two

    # (2) live: pytest's own collection, where the guismoke modules import
    pytest.importorskip("selenium", reason="the guismoke modules skip at import without selenium")
    pytest.importorskip("ase", reason="the guismoke modules skip at import without ASE")
    # tests/gui plus any guismoke file outside it, not the whole tree (three collections of it are slow)
    roots = ["tests/gui"] + sorted(f for f in marked if not f.startswith("tests/gui/"))
    every = _collect(roots)
    s1, s2 = _collect(one), _collect(roots + two)
    assert every and s1 and s2
    assert len(s1) + len(s2) == len(every)
    assert set(s1) | set(s2) == set(every) and not set(s1) & set(s2)


def test_every_test_file_runs_in_exactly_one_optional_shard():
    """F456-219: the optional job in one piece ran past 80 % of its timeout, so it runs in shards; FIXCI2: three
    (with two, shard 2 was cut by GitHub's timeout). Shard 1 runs the paths of tests/optional_shards.txt, shard 2
    those of tests/optional_shards_2.txt with shard 1's paths --ignore'd (it lists folders that hold shard 1 files),
    shard 3 the whole tree (testpaths) with both lists --ignore'd, so a test file runs in exactly one shard and a new
    one runs in shard 3 until it is listed; the corpus golden items and every Builder file (test_bld_*) are in shard
    1, the split's rule (other files may be listed in either list to balance the shards' times)."""
    j = jobs()["pytest-optional"]
    assert j["strategy"]["matrix"]["shard"] == [1, 2, 3] and j["strategy"]["fail-fast"] is False
    steps = smoke_steps(j, marker="python -m pytest")
    assert sorted(steps) == [1, 2, 3]
    one = shard_args(steps[1]["run"], REPO_ROOT, OPTIONAL_PREFIX)
    two_args = shard_args(steps[2]["run"], REPO_ROOT, OPTIONAL_PREFIX)
    two = [a for a in two_args if not a.startswith("--ignore=")]
    three = shard_args(steps[3]["run"], REPO_ROOT, OPTIONAL_PREFIX)
    for paths in (one, two):
        assert paths and len(set(paths)) == len(paths), paths
        assert all(re.fullmatch(r"tests/\S+", a) and (REPO_ROOT / a).exists() for a in paths), paths
    assert {a[len("--ignore="):] for a in two_args if a.startswith("--ignore=")} == set(one)
    assert three and all(a.startswith("--ignore=") for a in three), three
    assert {a[len("--ignore="):] for a in three} == set(one) | set(two)
    assert re.search(r"^testpaths\s*=\s*tests\s*$", (REPO_ROOT / "pytest.ini").read_text(), re.M)
    files = sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").rglob("test_*.py"))

    def under(f, a):
        return f == a or f.startswith(a.rstrip("/") + "/")
    # no listed path inside another of its list (each file would run once anyway, but the list names each place
    # once), and each listed path holds test files (shard 2's: test files that shard 1 does not run)
    for paths in (one, two):
        assert not [(a, b) for a in paths for b in paths if a != b and under(b, a)], paths
    assert all(any(under(f, a) for f in files) for a in one), one
    shard1 = {f for f in files if any(under(f, a) for a in one)}
    assert all(any(under(f, a) and f not in shard1 for f in files) for a in two), two
    shard2 = {f for f in files if any(under(f, a) for a in two)} - shard1
    shard3 = set(files) - shard1 - shard2
    assert shard1 and shard2 and shard3
    builder = {f for f in files if f.rsplit("/", 1)[-1].startswith("test_bld_")}
    golden = {f for f in files if f.startswith("tests/corpus_golden/")}
    assert builder and golden and builder | golden <= shard1, sorted((builder | golden) - shard1)
