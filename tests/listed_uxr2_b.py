"""Adapter for the UXR2-b listed pins (UXR2-B-cphf-tensor, UXR2-B-manager-dry-run).

cphf_optics(text): text is a repo-relative path to a CRYSTAL output (an `.xz` one is read through lzma); returns
what `mace analyze elastic` reads of its dielectric tensor: [optical class, the three principal refractive indices
(4 decimals), the components MACE fills as equal by symmetry, whether the tensor is called unphysical].

manager(text): text is the argument list of `mace manager` (split on spaces), run through `mace_cli` in a folder
with two SP decks and a fake SLURM (tests/fake_slurm.py), as tests/test_uxr2_b_manager_dry_run.py runs it; returns
{"exit", "refused" (its refusal sentence on stderr), "sbatch_calls", "materials_db" (whether it exists after the
run)}. With ``with_db=True`` the folder's materials.db is made first (S-21, UXR2-s: `mace manager --status` reads an
existing database only).
"""
import lzma
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read(rel):
    path = REPO_ROOT / rel
    if path.suffix == ".xz":
        with lzma.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def cphf_optics(text):
    from mace.elastic import analysis
    data = analysis.analyze(_read(text))
    optics = data.get("optics") or {}
    pr = optics.get("principal") or {}
    return [pr.get("optical_class"), [round(x, 4) for x in pr.get("n") or []],
            optics.get("equal_by_symmetry") or {}, bool(pr.get("unphysical"))]


def manager(text, with_db=False):
    from test_array_default_path_golden import _mace
    from test_uxr2_b_manager_dry_run import SENTENCE, _folder
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        fake, env, work = _folder(tmp)
        if with_db:
            from mace.database.materials import MaterialDatabase
            MaterialDatabase(str(work / "materials.db"))
        p = _mace(tmp, env, "manager", *text.split(), cwd=work)
        return {"exit": p.returncode, "refused": SENTENCE in p.stderr,
                "sbatch_calls": len(fake.calls("sbatch")), "materials_db": (work / "materials.db").exists()}
