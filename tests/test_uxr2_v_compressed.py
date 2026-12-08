"""A folder build says how many compressed outputs it skipped (U-458).

The example suite keeps most outputs as `.xz` until `mace examples hydrate` unpacks them; a build of a copy that
was never unpacked read none of them and said nothing. Its closing line now counts them: every `.out.xz` and
`.pwo.xz` with no unpacked copy beside it, and every LAMMPS run skipped because its data file is still `.data.xz`.
Through `mace_cli` on a copy of the repository's (un-hydrated) suite."""
import lzma
import shutil
import subprocess
import sys

from conftest import REPO_ROOT
from test_uxr2_v_registration import _env

MACE_CLI = REPO_ROOT / "mace_cli"
SUITE = REPO_ROOT / "examples" / "suite"
TAIL = "(.xz). mace examples hydrate unpacks the example suite; elsewhere unpack them first."


def _build(folder, tmp_path):
    r = subprocess.run([sys.executable, str(MACE_CLI), "analyze", "--extract-properties", ".", "--db-path",
                        "materials.db", "--register"], cwd=str(folder), env=_env(tmp_path), capture_output=True,
                       text=True, timeout=900, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_unhydrated_suite_copy(tmp_path):
    dst = tmp_path / "suite"
    shutil.copytree(SUITE, dst)
    out = _build(dst, tmp_path)
    packed = sum(1 for pat in ("*.out.xz", "*.pwo.xz") for _ in dst.rglob(pat))
    no_data = out.count("Skipping: its data file")
    assert packed > 50 and no_data > 0, out[-3000:]
    last = [l.strip() for l in out.splitlines() if l.strip().startswith("Database updated:")]
    assert len(last) == 1, out[-3000:]
    assert last[0].endswith(f". Skipped {packed + no_data} compressed outputs {TAIL}"), last[0]


def test_one_and_none(tmp_path):
    src = SUITE / "2-dense-3d" / "diamond" / "SP"
    one = tmp_path / "one"
    one.mkdir()
    shutil.copyfile(src / "diamond_sp.out.xz", one / "diamond_sp.out.xz")
    assert f"Skipped 1 compressed output {TAIL}" in _build(one, tmp_path)
    both = tmp_path / "both"                 # unpacked beside its .xz (a hydrated folder): nothing to say
    both.mkdir()
    shutil.copyfile(src / "diamond_sp.d12", both / "diamond_sp.d12")
    shutil.copyfile(src / "diamond_sp.out.xz", both / "diamond_sp.out.xz")
    (both / "diamond_sp.out").write_bytes(lzma.decompress((src / "diamond_sp.out.xz").read_bytes()))
    assert "compressed" not in _build(both, tmp_path)
