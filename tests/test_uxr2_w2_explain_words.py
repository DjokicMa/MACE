"""``--explain-defaults`` says where each value comes from in words, and leaves the code's own defaults to
``--explain-defaults-all`` (U-315, UXR-CLI-317).

Origins read "MACE's default", "from the structure", "pw.x's default", "from the parent", "yours"; a setting left at
the code's default is counted in one last line ("N other pw.x keys are at pw.x's defaults
(--explain-defaults-all)") and listed with what the code does under ``--explain-defaults-all`` (also spelled with
underscores). ``mace_cli`` as a subprocess.
"""
import re
import shutil

from test_cli_code_qe import HBN_CIF, _ase, child_env, mace

RAW = re.compile(r"\((?:deviation|manual|policy|user|parent|parent-mapped|MACE)[;)]")


def _explain(tmp_path, *extra):
    _ase()
    work = tmp_path / "w"
    work.mkdir(parents=True)
    shutil.copy(HBN_CIF, work / HBN_CIF.name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", *extra, HBN_CIF.name, cwd=work)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout.split("QE defaults (value, origin):\n", 1)[1].splitlines()


def test_origins_in_words_and_the_unset_counted(tmp_path):
    rows = _explain(tmp_path, "--explain-defaults", "--qe-vacuum", "15")
    assert [r for r in rows if RAW.search(r)] == []
    assert "  Functional: HSE06 (MACE's default)" in rows, rows
    assert any(r.startswith("  Vacuum: 15 Å (yours") for r in rows), rows
    assert any(r.startswith("  Spin polarized: Yes (") for r in rows), rows
    assert not any(r.startswith("  Number of bands:") for r in rows), rows
    assert re.fullmatch(r"\d+ other pw\.x keys are at pw\.x's defaults \(--explain-defaults-all\)", rows[-1]), rows


def test_every_setting_with_the_long_flag(tmp_path):
    rows = _explain(tmp_path, "--explain-defaults-all")
    assert "  Number of bands: Not set: pw.x chooses" in rows, rows
    assert not any("--explain-defaults-all)" in r for r in rows)
    assert _explain(tmp_path / "u", "--explain_defaults_all") == rows


def test_the_flag_is_on_the_help_page(tmp_path):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--help", cwd=tmp_path)
    assert p.returncode == 0 and "--explain-defaults-all" in p.stdout
