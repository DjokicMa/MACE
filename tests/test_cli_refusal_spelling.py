"""A setting refused for the selection is named as the user typed it (F456-154, QL-DOC F5; FIX-P456g3).

``mace convert --code lammps --calc-type OPT --lammps-box-relax`` on a molecule was refused with "'lammps.box_relax'
does not apply to LAMMPS OPT": the schema's key, which the command line never shows. On the command line the reason
names the flag (``schema._flag``, the spelling ``--help`` lists); in an options file it names the file's key.
"""
import json
import shutil

import pytest

from mace.codes import schema
from mace.core.selection import PartialSelection

from test_cli_code_qe import EC_CIF, child_env, mace


def _box_relax_flag():
    sel = PartialSelection(code="lammps", calc_type="OPT", dimensionality=3, extra={"method_class": "forcefield"})
    (spec,) = [s for s in schema.specs_for(sel) if s.key == "lammps.box_relax"]
    return schema._flag(spec)


def test_the_flag_is_named_on_the_command_line(tmp_path):
    pytest.importorskip("ase", reason="mace convert reads structures with ASE")
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(EC_CIF, work / EC_CIF.name)
    flag = _box_relax_flag()
    assert flag == "--lammps-box-relax"
    p = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", flag, EC_CIF.name,
             cwd=work)
    assert p.returncode == 2, p.stdout[-2000:] + p.stderr[-2000:]
    assert "--lammps-box-relax does not apply to LAMMPS OPT" in p.stderr, p.stderr[-2000:]
    assert "'lammps.box_relax'" not in p.stderr
    # the options file's own key, where the file sets it
    (work / "lammps_options.json").write_text(json.dumps({"values": {"lammps.box_relax": True}}), encoding="utf-8")
    f = mace(child_env(tmp_path), "convert", "--code", "lammps", "--batch", "--calc-type", "OPT", "--options_file",
             "lammps_options.json", EC_CIF.name, cwd=work)
    assert f.returncode == 2 and "'lammps.box_relax' does not apply to LAMMPS OPT" in f.stderr, f.stderr[-2000:]
