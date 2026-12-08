"""Refusals and words of the command line that a user meets before anything is written, ``mace_cli`` as a subprocess:
each refusal is one line on stderr naming what was typed, with status 2, never a traceback."""
import lzma
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

DIAMOND_SP = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"


def _mace(tmp_path, *argv, stdin=None, **env):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *argv], cwd=str(work),
                          env=mace_env(tmp_path, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG="none", COLUMNS="80",
                                       **env),
                          input=stdin, stdin=subprocess.DEVNULL if stdin is None else None,
                          capture_output=True, text=True, timeout=600)


def _said(p):
    """stderr's lines but the notes of the environment: a Python without ASE, Matplotlib's first font cache."""
    return [ln for ln in p.stderr.splitlines()
            if not ln.startswith(("Warning: ASE not available", "Matplotlib is building the font cache"))]


def test_a_missing_transport_file_is_one_line_and_nothing_drawn_is_2(tmp_path):
    p = _mace(tmp_path, "plotting", "--transport", "nope.SIGMA.DAT", "-o", "O")
    assert p.returncode == 2, p.stdout + p.stderr
    assert _said(p) == ["mace plotting: nope.SIGMA.DAT: no such file"], p.stderr
    assert "Traceback" not in p.stdout + p.stderr


def test_a_database_in_a_missing_folder_is_refused_before_anything_is_read(tmp_path):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "diamond_sp.out").write_bytes(lzma.decompress(DIAMOND_SP.read_bytes()))
    p = _mace(tmp_path, "analyze", "--extract-properties", ".", "--db-path", "nofolder/m.db")
    assert p.returncode == 2, p.stdout + p.stderr
    assert _said(p) == ["mace analyze: nofolder: no such folder"], p.stderr
    assert "Traceback" not in p.stdout + p.stderr and "Found" not in p.stdout, p.stdout
    assert not (tmp_path / "work" / "nofolder").exists()


def test_extract_properties_without_a_folder_is_one_line(tmp_path):
    p = _mace(tmp_path, "analyze", "--extract-properties")
    assert p.returncode == 2, p.stdout + p.stderr
    assert _said(p) == ["mace analyze: give a folder: mace analyze --extract-properties DIR"], p.stderr
    assert "--scan-directory" not in p.stdout + p.stderr and "\u274c" not in p.stdout + p.stderr, p.stdout


def test_a_dos_file_it_cannot_read_is_named_once(tmp_path):
    pytest.importorskip("plotly", reason="without plotly the DOS figure is the older engine's")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "g.DOSS.DAT").write_text("not a DOSS file\n", encoding="utf-8")
    p = _mace(tmp_path, "plotting", "--dos", "g.DOSS.DAT", "-o", "O")
    assert p.returncode == 2, p.stdout + p.stderr
    assert _said(p) == ["mace plotting: g.DOSS.DAT: no NPROJ in the header and no .d3 beside it"], p.stderr


def test_the_top_level_help_has_the_form_of_the_command_pages(tmp_path):
    p = _mace(tmp_path, "--help")
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert p.stdout.startswith("Usage: mace ["), p.stdout[:200]
    assert not [ln for ln in lines if ln.startswith(("usage:", "options:", "positional arguments:"))], p.stdout
    assert "Options:" in lines and not [ln for ln in lines if len(ln) > 79], [ln for ln in lines if len(ln) > 79]


def test_crystal_s_settings_say_yes_and_no(tmp_path):
    """The Enter path of ``mace convert`` for NiO: the settings it shows say Yes or No, never True or False."""
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    from test_mag_b_study import NIO_CIF
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = _mace(tmp_path, "convert", "--magnetic-order", "not-set", stdin="\n" * 80)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    spin = [ln for ln in p.stdout.splitlines() if ln.startswith("Spin polarized: ")]
    assert spin and set(spin) == {"Spin polarized: Yes"}, spin
    assert not [ln for ln in p.stdout.splitlines() if ln.endswith((": True", ": False"))], p.stdout
