"""P6-C: one copy of the submit helpers and CRYSTAL's one submit core.

mace/submission/crystal.py holds the helpers that crystal.py and
properties.py had in two equal copies, and the submit core both main()s
run (the .d12 / .d3 differences are the D3 delta in properties.py);
mace_cli builds the argv of its seven submit blocks in one helper.
Nothing a user sees changes. The refactor oracle is the W12 base (its
hash is in the P6-C hand-off): every expected value below was recorded
there by these same tests, so `mace submit` must give the same argv to
each main(), the same job scripts, printed lines, exit codes and fake
SLURM calls. The digests are re-recorded only for accepted
classes, each named beside its digest.
"""
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _decks, _env, _mace, _norm, _snapshot

# The helpers that were equal twins (AST without docstrings) in both modules:
# properties.py imports crystal.py's. generate_or_use_script is not one of
# them although its text is equal: it calls _warn_if_pre_guard, which
# differs (properties=True), through its own module.
SHARED = ("_budget", "_NoBudget", "_budget_sbatch", "_note_submission", "get_default_amd20_exclusion",
          "_site", "_site_account", "_site_check", "_site_hint", "_site_resources", "_memory_label",
          "_max_cores", "get_safe_integer_input", "prompt_node_exclusion", "_temp_generator",
          "remove_custom_slurm_script", "_job_name_helpers", "_refuse_unusable_name", "_reuse_conflicts",
          "_conflict_message", "_remove_custom_scripts", "check_existing_sh_file", "_finish")


def test_properties_uses_crystals_helpers():
    from mace.submission import crystal, properties
    assert len(SHARED) == 23
    for name in SHARED:
        assert getattr(properties, name) is getattr(crystal, name), name
    assert properties._HINTS_SAID is crystal._HINTS_SAID
    assert properties.generate_or_use_script is not crystal.generate_or_use_script


def test_both_mains_run_crystals_core():
    from mace.submission import crystal, properties
    assert properties._submit_main is crystal._submit_main
    assert (crystal._D12.suffix, properties._D3.suffix) == (".d12", ".d3")


@pytest.mark.parametrize("mod_name,getter", [("mace.submission.crystal", "get_default_d12_resources"),
                                             ("mace.submission.properties", "get_default_d3_resources")])
def test_the_resources_default_has_no_exclusion(monkeypatch, mod_name, getter):
    """No node exclusion by default (FIX-W12-AMD20): the module's resources
    default no longer reads get_default_amd20_exclusion, even when a test
    (tests/test_submit_walltime.py) patches it on either module."""
    mod = importlib.import_module(mod_name)
    monkeypatch.setattr(mod, "get_default_amd20_exclusion", lambda: "x")
    assert getattr(mod, getter)()["node_exclusion"] is None


def _actual(case, **values):
    """The assertion message: what this run gave, to record or compare."""
    return "P6C-ACTUAL " + json.dumps(dict(case=case, **values), sort_keys=True)


# ---------------------------------------------------------------- bare scripts
# python -I <copy>/submission/<script> --help, without the mace package:
# (exit status, stdout) at the W12 base. Both stop at an import there, with
# nothing on stdout: crystal.py's of preflight, properties.py's of site.py's
# own imports.
BARE = {
    'crystal.py': [1, ""],
    'properties.py': [1, ""],
}


@pytest.mark.parametrize("script", ["crystal.py", "properties.py"])
def test_bare_script_runs_as_at_the_base(tmp_path, script):
    copy = tmp_path / "submission"
    shutil.copytree(REPO_ROOT / "mace" / "submission", copy,
                    ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    r = subprocess.run([sys.executable, "-I", str(copy / script), "--help"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=120)
    got = [r.returncode, _norm(r.stdout, tmp_path)]
    assert BARE.get(script) == got, _actual(script, bare=got, stderr_tail=r.stderr[-300:])


# ---------------------------------------------------------------- mace submit --nosubmit
MIXED = ["a_opt.d12", "b_sp.d12", "c_band.d3", "d_band.d3"]
SHAPES = {                                    # decks, target, menu answer
    "file_d12": (["a_opt.d12"], "decks/a_opt.d12", ""),
    "file_d3": (["c_band.d3"], "decks/c_band.d3", ""),
    "dir_d12": (["a_opt.d12", "b_sp.d12"], "decks", ""),
    "dir_d3": (["c_band.d3", "d_band.d3"], "decks", ""),
    "mixed_1": (MIXED, "decks", "1\n"),
    "mixed_2": (MIXED, "decks", "2\n"),
    "mixed_3": (MIXED, "decks", "3\n"),
}
VARIANTS = {
    "plain": [],
    "flags": ["--exclude-nodes", "n[1-2]", "--walltime", "0:30:00", "--overwrite-sh"],
    "i_array": ["-i", "--array", "--max-running", "2"],
}
# -i: customize, keep each default, keep the node exclusion
SESSION = "y\n" + "\n" * 4 + "n\n"
# a job script an older MACE wrote (no scratch guard): reused, with a warning
OLD_SH = '#!/bin/bash\ncp $DIR/$JOB.{ext} $scratch/$JOB/INPUT\n'

# mace_cli's submit blocks import submission.crystal / submission.properties;
# this logs the argv each main() is called with.
SHIM = '''
import importlib.abc, importlib.machinery, json, os, sys
class _Log(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in ("submission.crystal", "submission.properties"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        exec_module = spec.loader.exec_module
        def run(module):
            exec_module(module)
            main = module.main
            def logged(*a, **k):
                with open(os.environ["P6C_ARGV_LOG"], "a") as fh:
                    fh.write(json.dumps([name] + sys.argv) + "\\n")
                return main(*a, **k)
            module.main = logged
        spec.loader.exec_module = run
        return spec
sys.meta_path.insert(0, _Log())
'''

CASES = {f"{s}-{v}": (s, v) for s in SHAPES for v in VARIANTS}
CASES["reuse_old_d12-plain"] = ("reuse_old_d12", "plain")
CASES["reuse_old_d3-plain"] = ("reuse_old_d3", "plain")

# (the argv each main() saw, sha256 of the normalized run) at the W12 base; the -flags and -i_array
# digests since FIX-W12-AMD20 (no default exclusion: its scontrol node query and the -i summary's
# "AMD20 ... by default" lines are gone, nothing else changed; P6C_DUMP_DIR diff in its hand-off).
# 2026-11-14 (FIX-P2i, BARRIER-P2 B10): the 21 dir_/file_/mixed_ digests re-recorded for BUG-1's job-script
# lines only: BG-4a (the SciPy-bundle module line) and BG-4c (the completion step's numpy pre-check) in every
# script, BG-4b (FREQINFO.DAT staged for a RESTART, FREQINFO.DAT and HESSFREQ.DAT copied back) in the .d12
# scripts; with those lines undone each P6C_DUMP_DIR run equals F_P1's byte for byte, and the argv, printed
# lines, exit codes and fake SLURM calls did not move (the reuse_old_ digests did not move either)
# 2026-11-20 (V1-P456): the 23 digests re-recorded for the accepted classes only: CPb-TPL (the SPOLBP lines of
# the properties template), CPa (the COOP line), CPb-RES + S1-PROMPT (the -i Account prompt and summary), G1/G2/G4
# (no built-in account line, no account query); the argv did not move
# 2026-12-22: the 21 dir_/file_/mixed_ digests re-recorded for the job script's ending only (it runs the completion step
# of a MACE install, no file of the job's folder): the lines that changed in the array_default_golden files
EXPECTED = {
    'dir_d12-flags': [[["submission.crystal", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        'af46dce41adca153c69ad260d9d8823bcb28a08e014a31e5e8cfa1b18e7da2e6'],
    'dir_d12-i_array': [[["submission.crystal", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        '9732e0968575a5a11f2b1d66bce417878b77446a3fe58b49662960eebb15947d'],
    'dir_d12-plain': [[["submission.crystal", "submit_script", "decks", "--nosubmit"]],
        '88e04f0f0992ce4691d8aacfbc5ed2977e10217d4441f5ceb8e69df4c65e5646'],
    'dir_d3-flags': [[["submission.properties", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        '6f7875b3e0f02888c1fc924d9d1ef2ff5652ca1870167d57a8784d7bdfb5e831'],
    'dir_d3-i_array': [[["submission.properties", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        '72f8b542d125b62ed81a0a48aa86b74ef1747245e13e2388005fdbc3841cfd66'],
    'dir_d3-plain': [[["submission.properties", "submit_script", "decks", "--nosubmit"]],
        '56e70090cc93edcff72e1f55112c1c0f55c256160b81e17754153d7905172455'],
    'file_d12-flags': [[["submission.crystal", "submit_script", "decks/a_opt.d12", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        'b09fe16b3b5ccb747ed1dc44a1c1294ba925d5237fdb658c8dc37715df29e2ac'],
    'file_d12-i_array': [[["submission.crystal", "submit_script", "decks/a_opt.d12", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        '0623820d54f18f99bf2fbd6c26dce0f9f419f05eebe69bb691784f91472a5b89'],
    'file_d12-plain': [[["submission.crystal", "submit_script", "decks/a_opt.d12", "--nosubmit"]],
        '1047013f6ce37df9779a4186affaee77013f91bae6688cec0961bccd35aba0a4'],
    'file_d3-flags': [[["submission.properties", "submit_script", "decks/c_band.d3", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        '9dd4fe59bd6f10fd2a7f0c43701f645d916aca6fbd08066ccb6499e9ccb8ec6f'],
    'file_d3-i_array': [[["submission.properties", "submit_script", "decks/c_band.d3", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        'bd6ec7365dcd09d53f3be72f536ae6af08a3d6188ab4e74d01533cd4741b5909'],
    'file_d3-plain': [[["submission.properties", "submit_script", "decks/c_band.d3", "--nosubmit"]],
        'efe00dd49dbfb6a76ee78447a78e92e27cf4145b16c8ced7fe596ca475172686'],
    'mixed_1-flags': [[["submission.crystal", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        'a5fff54dbd49c0e8d6141ad0b29c70412f7e53bf466aacc8d1f1cf93567f3d48'],
    'mixed_1-i_array': [[["submission.crystal", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        '11d8e9019512a225ae560445883cbb69d2c3c7ccb70d5b2465d79bc34eeb1b0e'],
    'mixed_1-plain': [[["submission.crystal", "submit_script", "decks", "--nosubmit"]],
        '431da4ca031d854553a45b1f91881471ce7c57622237e7ed5d0c16d8ecdc4419'],
    'mixed_2-flags': [[["submission.properties", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        'd00f926e1bf00d10d82f46d8a95045e5a630029ce0eb7275159febe23d868256'],
    'mixed_2-i_array': [[["submission.properties", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        '04c054a1e62d03fbcf1fa84d7e9f7e103dbf535b77e92d34eb087be9fde67190'],
    'mixed_2-plain': [[["submission.properties", "submit_script", "decks", "--nosubmit"]],
        '6fa16ef3c6ff7edbc91a92eeba37c2b29383f6ad186505b4fe89e2dab995b08b'],
    'mixed_3-flags': [[["submission.crystal", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"], ["submission.properties", "submit_script", "decks", "--nosubmit", "--overwrite-sh", "--exclude-nodes", "n[1-2]", "--walltime", "0:30:00"]],
        'a4004020ea8c21b0c9d8a67359f75f01721918d4de9250997bb6b86b4b1ce115'],
    'mixed_3-i_array': [[["submission.crystal", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"], ["submission.properties", "submit_script", "decks", "--interactive", "--nosubmit", "--array", "--max-running", "2"]],
        'd01f9187fd6e6bdd1adc31c726ebd9f2eba9ef0709382c9a8955a59cc4a5d374'],
    'mixed_3-plain': [[["submission.crystal", "submit_script", "decks", "--nosubmit"], ["submission.properties", "submit_script", "decks", "--nosubmit"]],
        'ce6408f8777c9a9b179191f023b18f6f2f6583b39074105ffb5b5dd7f1bb598d'],
    'reuse_old_d12-plain': [[["submission.crystal", "submit_script", "decks", "--nosubmit"]],
        '96d312e0a5d5b038c16cfe1fa9ed4bfdfee890256216c7602a20e48ecda883ac'],
    'reuse_old_d3-plain': [[["submission.properties", "submit_script", "decks", "--nosubmit"]],
        '9a526ace31443f2d5a7548c51d77bb0e30f32b52129abb485fb3c42ae2599225'],
}


def _run(tmp_path, shape, variant):
    if shape.startswith("reuse_old_"):
        ext = shape.rsplit("_", 1)[1]
        names, target, menu = ([f"old.{ext}"], "decks", "")
        _decks(tmp_path / "decks", names)
        (tmp_path / "decks" / "old.sh").write_text(OLD_SH.format(ext=ext))
    else:
        names, target, menu = SHAPES[shape]
        _decks(tmp_path / "decks", names)
    fake = FakeSlurm(tmp_path)
    env = _env(tmp_path, fake)
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(SHIM)
    env["PYTHONPATH"] = str(shim)
    env["P6C_ARGV_LOG"] = str(tmp_path / "argv.jsonl")
    args = VARIANTS[variant]
    kinds = {n.rsplit(".", 1)[1] for n in names}
    sessions = len(kinds) if menu in ("", "3\n") else 1
    stdin = menu + (SESSION * sessions if "-i" in args else "")
    p = _mace(tmp_path, env, "submit", "--nosubmit", *args, target, stdin=stdin)
    log = tmp_path / "argv.jsonl"
    argv = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    argv = [[_norm(a, tmp_path) for a in call] for call in argv]
    snap = _snapshot(tmp_path, fake)
    # the job scripts in path order (two arrays written in one second differ
    # only in a counter, which _norm's file keys would merge)
    snap["files"] = [[_norm(str(f.relative_to(tmp_path)), tmp_path), _norm(f.read_text(), tmp_path)]
                     for f in sorted(tmp_path.rglob("*.sh"))
                     if f.relative_to(tmp_path).parts[0] not in ("fakebin", "home")]
    snap.update(rc=p.returncode, stdout=_norm(p.stdout, tmp_path), stderr=_norm(p.stderr, tmp_path))
    text = json.dumps(snap, sort_keys=True, indent=1)
    # an array's name and job name count the arrays written in the same second
    text = re.sub(r"(arr_<TS>_|mace_arr_d1?[23]_)\d+", r"\1<N>", text)
    if os.environ.get("P6C_DUMP_DIR"):            # to diff two refs' runs by hand
        out = os.path.join(os.environ["P6C_DUMP_DIR"], f"{shape}-{variant}.json")
        with open(out, "w") as fh:
            fh.write(text)
    return argv, hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("case", sorted(CASES))
def test_submit_runs_as_at_the_base(tmp_path, case):
    argv, digest = _run(tmp_path, *CASES[case])
    assert EXPECTED.get(case) == [argv, digest], _actual(case, argv=argv, digest=digest)
