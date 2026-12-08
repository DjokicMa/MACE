"""The dated promises in MACE's own words (Marcus's texts of the release rulings, used exactly):

- "LSF and SGE/UGE arrive in MACE 1.2.1": ``mace site check`` without a scheduler, ``mace site --help`` and the
  comment of the ``site.toml`` that ``mace site --init`` writes (each said "planned for MACE 1.2.0");
- "custom launchers are planned for a later release" (said "planned for MACE 1.2");
- "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release" (said "arrives in MACE 1.2.0", the release this
  preview is named after) and "xtb in LAMMPS arrives in MACE 1.2.1" (round 330).
"""
import json

from test_cli_code_qe import child_env, mace

LSF = "LSF and SGE/UGE arrive in MACE 1.2.1"


def test_the_scheduler_texts(tmp_path):
    env = child_env(tmp_path, PATH="/usr/bin:/bin")
    rep = json.loads(mace(env, "site", "check", "--json", "--no-sbatch", cwd=tmp_path).stdout)
    item = next(i for i in rep["items"] if i["item"] == "SLURM")
    if item["status"] == "fail" and "MACE found no SLURM" in item["detail"]:
        assert LSF + ". mace run runs decks on this node." in item["detail"], item
    from mace.submission import site_check
    assert site_check.NO_SLURM == ("MACE found no SLURM or PBS/Torque commands here; " + LSF
                                   + ". mace run runs decks on this node.")
    helped = mace(env, "site", "--help", cwd=tmp_path)
    assert LSF + " (mace run runs decks on the node you are on)" in " ".join(helped.stdout.split())
    env["MACE_SITE_CONFIG"] = str(tmp_path / "new" / "site.toml")
    assert mace(env, "site", "--init", cwd=tmp_path).returncode == 0
    assert "(%s)" % LSF in (tmp_path / "new" / "site.toml").read_text(encoding="utf-8")
    for text in (rep, helped.stdout, (tmp_path / "new" / "site.toml").read_text(encoding="utf-8")):
        assert "planned for MACE 1.2" not in str(text)


def test_a_custom_launcher(tmp_path):
    from mace.submission import site
    (tmp_path / "site.toml").write_text('[mpi]\nlauncher = "mpiexec -n 4 {exe}"\n', encoding="utf-8")
    try:
        site.load({"MACE_SITE_CONFIG": str(tmp_path / "site.toml")})
    except site.SiteConfigError as exc:
        said = str(exc)
    else:
        raise AssertionError("not refused")
    assert "custom launchers are planned for a later release; use mpirun or srun" in said, said


def test_the_lammps_texts():
    from mace.codes.lammps import capabilities as caps
    assert caps.RL1 == "MLIP support in LAMMPS arrives in the MACE 1.2.0 full release"
    assert caps.RL1_XTB == "xtb in LAMMPS arrives in MACE 1.2.1"
    rec = caps.record("forcefield")
    assert rec.method_classes["mlip"] == ("unsupported", caps.RL1)
    assert rec.method_classes["semiempirical"] == ("unsupported", caps.RL1_XTB)
