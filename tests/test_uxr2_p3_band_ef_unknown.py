"""A lone BAND.DAT whose Fermi level is not known (CRYSTAL wrote -1.0, SPINLOCK, and no .out is beside it to
derive one from): the band payload says so (``fermi_known`` False), and `mace plotting --band` with plotly labels
its energy axis "Energy (eV), E_F not known" (a real subscript) and draws no E_F line, as the matplotlib figure
does (tests/test_uxr2_l_figures.py's lone-file case). With its .out beside it, nothing changes."""
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

BAND = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "BAND"
NOT_KNOWN = r"Energy \(eV\), E(<|\\u003c)sub(>|\\u003e)F(<|\\u003c)(/|\\/|\\u002f)sub(>|\\u003e) not known"


def _stage(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = BAND / name
        if src.exists():
            shutil.copy(src, folder / name)
        else:
            (folder / name).write_bytes(lzma.decompress((BAND / (name + ".xz")).read_bytes()))
    return folder


def _plotting(tmp_path, cwd, *argv):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "plotting", *argv], cwd=str(cwd),
                          env=mace_env(tmp_path, MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG="none", COLUMNS="80"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def test_the_payload_says_the_fermi_level_is_not_known(tmp_path):
    from mace.gui import results
    alone = _stage(tmp_path / "alone", "diamond_band.BAND.DAT")
    d = results.band_data(alone / "diamond_band.BAND.DAT")
    assert d.get("fermi_known") is False and d["reference"] == "fermi", {k: d.get(k) for k in ("fermi_known", "fermi_note")}
    run = _stage(tmp_path / "run", "diamond_band.BAND.DAT", "diamond_band.out")
    assert "fermi_known" not in results.band_data(run / "diamond_band.BAND.DAT")


def _html(tmp_path, d):
    p = _plotting(tmp_path, d, "--band", "diamond_band.BAND.DAT", "--backend", "plotly", "--no-band-dos",
                  "--format", "html", "-o", "O")
    assert p.returncode == 0, p.stderr[-2000:]
    files = sorted((d / "O").glob("*.html"))
    assert len(files) == 1, files
    return files[0].read_text(encoding="utf-8")


def test_the_plotly_figure_of_a_lone_file_does_not_call_its_zero_e_f(tmp_path):
    pytest.importorskip("plotly")
    html = _html(tmp_path, _stage(tmp_path / "alone", "diamond_band.BAND.DAT"))
    assert re.search(NOT_KNOWN, html), re.findall(r'"title":\{"text":"[^"]*"', html)
    assert '"name":"fermi"' not in html
    html = _html(tmp_path, _stage(tmp_path / "run", "diamond_band.BAND.DAT", "diamond_band.out"))
    assert not re.search(NOT_KNOWN, html) and '"name":"fermi"' in html
