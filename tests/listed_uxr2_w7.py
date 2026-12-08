"""Adapter for the listed pins of UXR2 wave 7 (MAG-c's S-47; NAMES-b1's S-54, S-57; NAMES-d1b's S-65, S-66).

steps(text, then=(), copy=(), sub=(), look=(), glob=None): ``text`` and each command of ``then`` are `mace` command
lines run through mace_cli one after another in one empty folder; ``copy`` lists [repo file, name in the folder]
pairs (an ``.xz`` source is unpacked), ``sub`` lists [name, old, new] replacements made after the copies. Returns
{"exit": the status of each command, "seen": whether each of ``look`` is in the output of any, "files": the sorted
folder-relative paths matching ``glob``}.

piped(text, answers, look=(), glob=None): ``mace convert`` of the NiO CIF of tests/test_mag_b_study.py (``NiO.cif``)
with ``answers`` empty lines piped in (the command line ``text`` after ``convert``), at 80 columns. Returns {"exit",
"seen", "files"}.

workflow(text, make, files): tests/test_names_workflow_cif.py's folder and fake SLURM; ``make`` lists [path, kind]
(kind ``rocksalt`` or ``highP``: a rock-salt NiO CIF of that cell; ``MgO``: the repository's MgO.cif; ``bad``: a CIF
no input can be written from), ``files`` is the workflow file's ``inputs.files``; ``mace workflow --spec spec.json
--write-plan --json`` then ``--execute`` of that plan (``text`` names the case). Returns {"exit": the two statuses
(one when the plan is refused), "runs": the first step's material folders, "jobs": the number of sbatch calls}.

submit(text, answer): tests/test_names_tools_submit.py's folder ``decks`` (NiO.d12, NiO.d3, NiO.f9, MgO.d12) and the
fake SLURM; ``mace <text>`` with ``answer`` piped in. Returns {"exit", "submitted": the sorted script names sbatch
was given, "pair": whether the pair's refusal was said}.
"""
import lzma
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"


def _env(tmp):
    from helpers import mace_env
    sys_tmp = Path(tmp) / "systmp"
    sys_tmp.mkdir(exist_ok=True)
    return mace_env(Path(tmp) / "env", MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(Path(tmp) / "site.toml"),
                    TMPDIR=str(sys_tmp))


def _put(work, copy, sub):
    for item in copy:
        src, dst = REPO_ROOT / item[0], work / item[1]
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if src.name.endswith(".xz") and not dst.name.endswith(".xz"):
            data = lzma.decompress(data)
        dst.write_bytes(data)
    for name, old, new in sub:
        text = (work / name).read_text()
        if old not in text:
            raise ValueError(f"{name}: {old!r} not found")
        (work / name).write_text(text.replace(old, new))


def _files(work, glob):
    return sorted(q.relative_to(work).as_posix() for q in work.glob(glob) if q.is_file())


def steps(text, then=(), copy=(), sub=(), look=(), glob=None):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        _put(work, copy, sub)
        said, codes = "", []
        for line in [text, *then]:
            p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *shlex.split(line)], cwd=str(work),
                               env=_env(tmp), capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
            codes.append(p.returncode)
            said += p.stdout + p.stderr
        result = {"exit": codes, "seen": [s in said for s in look]}
        if glob:
            result["files"] = _files(work, glob)
    return result


def piped(text, answers, look=(), glob=None):
    import pytest
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib")
    if str(REPO_ROOT) not in sys.path:          # the helpers import mace; a driver outside pytest has no root on the path
        sys.path.insert(0, str(REPO_ROOT))
    from test_mag_b_study import NIO_CIF
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        work = tmp / "w"
        work.mkdir()
        (work / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
        env = dict(_env(tmp), COLUMNS="80")
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "convert", *shlex.split(text)],
                           cwd=str(work), env=env, input="\n" * answers, capture_output=True, text=True, timeout=900)
        said = p.stdout + p.stderr
        result = {"exit": p.returncode, "seen": [s in said for s in look]}
        if glob:
            result["files"] = _files(work, glob)
    return result


def workflow(text, make, files):
    import json
    import pytest
    pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
    import test_names_workflow_cif as N
    with tempfile.TemporaryDirectory() as tmp:
        fake, env, root = N._root(Path(tmp))
        for path, kind in make:
            if kind == "MgO":
                N._mgo(root / path)
            elif kind == "bad":
                N._bad(root / path)
            else:
                N._nio(root / path, {"rocksalt": N.ROCKSALT, "highP": N.HIGHP}[kind])
        N._spec(root, files)
        p = N._mace(root, env, "workflow", "--spec", "spec.json", "--write-plan", "--json")
        if p.returncode != 0:
            return {"exit": [p.returncode], "runs": [], "jobs": len(fake.calls("sbatch"))}
        w = json.loads(p.stdout)
        run = N._mace(root, env, "workflow", "--execute", w["plan_file"])
        steps_ = sorted((root / "workflow_outputs" / w["workflow_id"]).glob("step_001_*"))
        runs = sorted(d.name for d in steps_[0].iterdir() if d.is_dir()) if steps_ else []
        return {"exit": [p.returncode, run.returncode], "runs": runs, "jobs": len(fake.calls("sbatch"))}


def submit(text, answer):
    from fake_slurm import FakeSlurm
    from test_array_default_path_golden import SP_D12, _env as slurm_env, _mace
    doss = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "DOSS" / "diamond_doss.d3"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        fake = FakeSlurm(tmp)
        d = tmp / "decks"
        d.mkdir()
        (d / "NiO.d12").write_text(SP_D12)
        (d / "NiO.d3").write_text(doss.read_text())
        (d / "NiO.f9").write_text("fort9 placeholder\n")
        (d / "MgO.d12").write_text(SP_D12)
        p = _mace(tmp, slurm_env(tmp, fake), *shlex.split(text), stdin=answer)
        said = (p.stdout + p.stderr).replace("\n", " ")
        return {"exit": p.returncode, "submitted": sorted(Path(c["argv"][-1]).name for c in fake.calls("sbatch")),
                "pair": "would both write NiO.out" in said}
