"""``band_structure_k_points`` counts each k point once (U-380, EXT2-09).

A spin-polarized BAND.DAT writes the path once per spin block (``# NKPT 1001 NBND 288 NSPIN 2`` for the suite's SOD):
the count of the analyzer's k axis was 2002, beside ``band_dat_num_kpoints`` 1001. Independent source: the file's own
NKPT header, read here. A closed-shell file (NSPIN 1: the suite's diamond cut to its alpha block) keeps its count.
"""
import lzma
import re
import sqlite3

import pytest

from test_value_parity_routes import REPO_ROOT, cli

SUITE = REPO_ROOT / "examples" / "suite"


def _unpack(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name.endswith(".xz"):
            (dst / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        elif p.is_file():
            (dst / p.name).write_bytes(p.read_bytes())
    return dst


def _stored(db, out_name, *names):
    with sqlite3.connect(str(db)) as conn:
        rows = dict(conn.execute(
            "SELECT p.property_name, p.property_value FROM properties p JOIN calculations c ON c.calc_id = p.calc_id "
            "WHERE c.output_file LIKE ? AND p.property_name IN (%s)" % ",".join("?" * len(names)),
            ("%" + out_name, *names)).fetchall())
    return [rows.get(n) for n in names]


def test_a_spin_polarized_band_run_counts_its_path_once(tmp_path):
    d = _unpack(SUITE / "1-porous" / "SOD" / "BAND", tmp_path / "SOD" / "BAND")
    nk, ns = map(int, re.search(r"NKPT\s+(\d+)\s+NBND\s+\d+\s+NSPIN\s+(\d+)",
                                (d / "SOD_band.BAND.DAT").read_text()).groups())
    assert (nk, ns) == (1001, 2)
    cli(tmp_path, "analyze", "--extract-properties", tmp_path / "SOD", "--db-path", tmp_path / "m.db")
    assert _stored(tmp_path / "m.db", "SOD_band.out", "band_structure_k_points", "band_dat_num_kpoints") == [1001, 1001]


def test_a_closed_shell_band_file_keeps_its_count(tmp_path):
    d = _unpack(SUITE / "2-dense-3d" / "diamond" / "BAND", tmp_path / "diamond" / "BAND")
    dat = d / "diamond_band.BAND.DAT"
    text = dat.read_text()
    nk = int(re.search(r"NKPT\s+(\d+)", text).group(1))
    out, seen = [], 0
    for ln in text.splitlines():
        if ln.startswith("# NKPT"):
            ln = re.sub(r"NSPIN\s+2", "NSPIN     1", ln)
        elif ln.strip() and not ln.startswith(("#", "@", "&")):
            seen += 1
            if seen > nk:                   # the beta block: dropped
                continue
        out.append(ln)
    assert seen == 2 * nk
    dat.write_text("\n".join(out) + "\n")
    from mace.utils.advanced_electronic_analyzer import AdvancedElectronicAnalyzer
    r = AdvancedElectronicAnalyzer().analyze_material(dat, None)
    assert r["band_k_points"] == nk == 1001
