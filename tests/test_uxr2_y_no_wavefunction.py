"""`mace opt2d3 --non-interactive` with no wavefunction beside the output writes no deck, says so in one line and
ends with exit status 2 (U-350; Upgrading sentence S-23).

Before: "Warning: No wavefunction file (fort.9/fort.98) found!", "The D3 calculation will fail without the
wavefunction file.", then (at a terminal) "Continue anyway? [y/N]" or "Aborting D3 file creation (no wavefunction, no
terminal to confirm)." and "No D3 file was generated.", exit status 1. Now one line on stderr names the file it looked
for. A run that may ask (no --non-interactive) is unchanged: it warns and asks.

Every run is `mace_cli opt2d3` as a subprocess on the example suite's diamond SCF output, with no .f9 beside it.
"""
import lzma
import shutil

from helpers import REPO_ROOT, mace_env, run_mace

DIAMOND_SP = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP"
LINE = "mace opt2d3: no wavefunction (diamond_sp.f9) beside the output: no deck written"


def staged(tmp_path, name):
    work = tmp_path / name
    work.mkdir()
    with lzma.open(DIAMOND_SP / "diamond_sp.out.xz") as fh:
        (work / "diamond_sp.out").write_bytes(fh.read())
    shutil.copy(DIAMOND_SP / "diamond_sp.d12", work / "diamond_sp.d12")
    return work


def test_non_interactive_without_a_wavefunction_is_one_line_and_status_2(tmp_path):
    work = staged(tmp_path, "ni")
    proc = run_mace("opt2d3", "-i", "diamond_sp.out", "-t", "BAND", "--non-interactive", "-o", "out", cwd=work,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin=None)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert [ln for ln in proc.stderr.splitlines() if ln.strip()] and LINE in proc.stderr
    assert sum(LINE in ln for ln in proc.stderr.splitlines()) == 1
    assert "Continue anyway?" not in proc.stdout + proc.stderr
    assert "No wavefunction file" not in proc.stdout + proc.stderr
    assert not list(work.rglob("*.d3"))


def test_a_run_that_may_ask_still_asks(tmp_path):
    work = staged(tmp_path, "ask")
    proc = run_mace("opt2d3", "-i", "diamond_sp.out", "-t", "BAND", "-o", "out", cwd=work,
                    env=mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none"), stdin="\n" * 40)
    out = proc.stdout + proc.stderr
    assert "No wavefunction file (fort.9/fort.98) found!" in out and "Continue anyway? [y/N]" in out, out
    assert LINE not in out
    assert not list(work.rglob("*.d3"))
