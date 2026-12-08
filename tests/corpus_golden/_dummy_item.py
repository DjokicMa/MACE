"""A stand-in golden item for the harness's own tests (test_harness.py).

Not a real item (its name does not match item_NN.py, so run.py never
discovers it, and it is not test_*, so pytest never collects it). The child
environment is an allowlist, so the tests' switches cannot reach produce()
through the environment: cases(), which runs in the harness process, reads
every DUMMY_* switch into the case's params.

    DUMMY_SALT_<id>=s     the case's text changes (a "changed" case)
    DUMMY_RAISE_<id>=1    produce() raises
    DUMMY_SLEEP_<id>=f    produce() starts `sleep 60` in a grandchild, writes
                          "<process group> <sleep pid>" to the file f and waits
    DUMMY_KILL_<id>=1     produce() records the exit code of a child killed by SIGKILL
    DUMMY_DROP_<id>=1     cases() does not yield the case
    DUMMY_ENV_KEYS=1      produce() adds the artifact env_keys (the child's keys)
    DUMMY_CASES_RAISE=1   cases() raises
    DUMMY_DUP=1           cases() also yields two paths that sanitize to one id
"""
import datetime
import os
import subprocess
import sys

from corpus_golden.run import REPO_ROOT, Case, case_id_from_path

ITEM = 1
TITLE = "harness self-test (dummy)"
MASKS = ("iso_datetime",)

_CASES = (
    ("a", "repo", ()),
    ("b", "repo", ()),
    ("c", "repo", ()),
    ("r", "repo", ("mace_no_such_module_xyz",)),
    ("z", "corpus", ()),
)


def cases(ctx):
    env = os.environ
    if env.get("DUMMY_CASES_RAISE") == "1":
        raise RuntimeError("DUMMY_CASES_RAISE is set")
    out = []
    for cid, source, requires in _CASES:
        if env.get("DUMMY_DROP_" + cid) == "1":
            continue
        params = {"salt": env.get("DUMMY_SALT_" + cid, ""),
                  "raise": env.get("DUMMY_RAISE_" + cid) == "1",
                  "sleep": env.get("DUMMY_SLEEP_" + cid, ""),
                  "kill": env.get("DUMMY_KILL_" + cid) == "1",
                  "env_keys": env.get("DUMMY_ENV_KEYS") == "1"}
        out.append(Case(cid, source, params, requires))
    if env.get("DUMMY_DUP") == "1":
        for rel in ("dup/a b.out", "dup/a?b.out"):
            out.append(Case(case_id_from_path(rel), "repo", {"salt": rel}))
    return out


def produce(case, ctx):
    params = case.params
    if params.get("raise"):
        raise RuntimeError("DUMMY_RAISE for case " + case.id)
    if params.get("sleep"):
        proc = subprocess.Popen(["sleep", "60"])
        with open(params["sleep"], "w") as fh:
            fh.write("%d %d\n" % (os.getpgid(0), proc.pid))
        proc.wait()
    import corpus_golden.run as run_module
    rc = None
    if params.get("kill"):
        # as the real items record a mace_cli child's exit code (item_02's files.json "rc")
        rc = run_module.check_child(subprocess.run(["sh", "-c", "kill -9 $$"]), "the dummy child").returncode
    text = ("workdir %s\nrepo %s\npython %s\nhome %s\nnow %s\nsalt %s\n"
            % (os.getcwd(), REPO_ROOT, sys.executable, os.environ["HOME"],
               datetime.datetime.now().isoformat(), params.get("salt", "")))
    arts = {
        "text": text,
        "data": {"case": case.id, "source": case.source, "numbers": [1, 2.5, "x"],
                 "salt": params.get("salt", "")},
        "modules": {"one_case_class": sys.modules["corpus_golden.run"].Case is type(case)
                    and run_module.Case is type(case),
                    "conftest_loaded": "conftest" in sys.modules},
    }
    if rc is not None:
        arts["rc"] = {"rc": rc}
    if params.get("env_keys"):
        arts["env_keys"] = sorted(os.environ)
    return arts
