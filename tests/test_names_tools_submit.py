"""mace submit DIR with a .d12 and a .d3 of one name (S-65), and a job script written for another input.

NiO.d12 and NiO.d3 in one folder would both write NiO.out and NiO.sh there:
with "Both" chosen, tracked or not, the pair is not submitted, every other
deck is, and the command ends with exit status 1. An existing <name>.sh is
used only when its copy line names the input; a script MACE wrote for
another input is written again, an edited one is refused. Every case runs
mace_cli with the fake SLURM first on PATH.
"""
from pathlib import Path

from fake_slurm import FakeSlurm
from test_array_default_path_golden import SP_D12, _env, _mace
from test_submit_code_inputs import env_for, golden_pwi

SUITE = Path(__file__).resolve().parent.parent / "examples" / "suite" / "2-dense-3d" / "diamond"
REFUSED = ("NiO.d12 and NiO.d3 would both write NiO.out in decks: neither is submitted. "
           "Submit NiO.d3 after NiO.d12 has finished, or rename it.")


def _folder(tmp_path):
    d = tmp_path / "decks"
    d.mkdir()
    (d / "NiO.d12").write_text(SP_D12)
    (d / "NiO.d3").write_text((SUITE / "DOSS" / "diamond_doss.d3").read_text())
    (d / "NiO.f9").write_text("fort9 placeholder\n")
    (d / "MgO.d12").write_text(SP_D12)
    return d


def _submitted(fake):
    return sorted(Path(c["argv"][-1]).name for c in fake.calls("sbatch"))


def _both(tmp_path, *flags):
    fake = FakeSlurm(tmp_path)
    d = _folder(tmp_path)
    proc = _mace(tmp_path, _env(tmp_path, fake), "submit", "decks", *flags, stdin="3\n")
    return fake, d, proc


def test_both_submits_the_rest_and_not_the_pair(tmp_path):
    fake, d, proc = _both(tmp_path)
    assert _submitted(fake) == ["MgO.sh"], proc.stdout[-3000:] + proc.stderr[-3000:]
    assert REFUSED in proc.stderr.replace("\n", " ")
    assert proc.returncode == 1
    assert not (d / "NiO.sh").exists()


def test_both_with_track_submits_the_rest_and_not_the_pair(tmp_path):
    fake, d, proc = _both(tmp_path, "--track")
    assert _submitted(fake) == ["MgO.sh"], proc.stdout[-3000:] + proc.stderr[-3000:]
    assert REFUSED in proc.stderr.replace("\n", " ")
    assert proc.returncode == 1
    assert not (d / "NiO.sh").exists()


def test_the_d12_decks_alone_are_not_a_pair(tmp_path):
    fake = FakeSlurm(tmp_path)
    _folder(tmp_path)
    proc = _mace(tmp_path, _env(tmp_path, fake), "submit", "decks", stdin="1\n")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert _submitted(fake) == ["MgO.sh", "NiO.sh"]
    assert "would both write" not in proc.stdout + proc.stderr


def test_a_qe_input_does_not_take_the_script_written_for_the_deck(tmp_path):
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    (inp.parent / "job.d12").write_text(SP_D12)
    first = _mace(tmp_path, env, "submit", "--nosubmit", "job.d12", cwd=inp.parent)
    assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
    assert '$JOB.d12' in (inp.parent / "job.sh").read_text()
    (inp.parent / "job.d12").unlink()
    proc = _mace(tmp_path, env, "submit", "--nosubmit", "job.pwi", cwd=inp.parent)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-3000:]
    script = (inp.parent / "job.sh").read_text()
    assert '$JOB.pwi' in script and '$JOB.d12' not in script
    assert "Using existing script" not in proc.stdout


def test_an_edited_script_of_another_input_is_refused_with_both_names(tmp_path):
    fake = FakeSlurm(tmp_path)
    env = env_for(tmp_path, fake)
    inp = golden_pwi(tmp_path / "w")
    (inp.parent / "job.d12").write_text(SP_D12)
    assert _mace(tmp_path, env, "submit", "--nosubmit", "job.d12", cwd=inp.parent).returncode == 0
    sh = inp.parent / "job.sh"
    sh.write_text(sh.read_text() + "# edited by hand\n")
    edited = sh.read_text()
    proc = _mace(tmp_path, env, "submit", "job.pwi", cwd=inp.parent)
    assert proc.returncode != 0
    assert "job.sh is the job script of job.d12, not of job.pwi" in proc.stdout + proc.stderr
    assert sh.read_text() == edited
    assert fake.calls("sbatch") == []
