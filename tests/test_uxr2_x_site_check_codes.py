"""``mace site check --code CODE``: only the check lines of the codes named.

A check for a LAMMPS-only submit printed CRYSTAL's lines ("CRYSTAL: no module system here; job scripts load
CRYSTAL/23-intel-2023a", CRYSTAL's scf and prop job sizes, the dry submission of CRYSTAL's decks). With ``--code``
(repeatable; the names ``mace.codes`` registers) the check leaves out the CRYSTAL item and the CRYSTAL job script
unless CRYSTAL is named, reports each named code's own job size under Resources and names only those codes under
Code versions. Without the flag nothing changes (the pins of ``tests/test_site_check.py`` stand as they are).
A fake SLURM (``tests/fake_slurm.py``, the cluster of ``tests/test_site_check.py``) answers.
"""
import json

from test_site_check import ITEMS, SINFO, _check, _items
from test_site_generic_cluster import _cluster


def _report(tmp_path, *args):
    env, fake = _cluster(tmp_path, owner=False)
    fake.update(sinfo=SINFO)
    r, _ = _check(tmp_path, env, "--json", "--no-sbatch", *args)
    return r


def test_a_lammps_check_has_no_crystal_line(tmp_path):
    from mace import codes
    r = _report(tmp_path, "--code", "lammps")
    rep = json.loads(r.stdout)
    names = [i["item"] for i in rep["items"]]
    assert names == [n for n in ITEMS if n not in ("CRYSTAL", "Job script")], names
    items = _items(r)
    label = codes.entry("lammps").label
    assert items["Resources"]["detail"].startswith(label + ": --ntasks="), items["Resources"]
    assert "scf:" not in items["Resources"]["detail"] and "prop:" not in items["Resources"]["detail"]
    parts = items["Code versions"]["detail"].split("; ")
    assert parts[0].startswith(label) and not any(p.startswith(codes.entry(c).label + ":")
                                                  for p in parts for c in codes.names() if c != "lammps"), parts


def test_two_codes_and_crystal(tmp_path):
    r = _report(tmp_path, "--code", "crystal", "--code", "qe")
    names = [i["item"] for i in json.loads(r.stdout)["items"]]
    assert "CRYSTAL" in names and "Job script" in names
    res = _items(r)["Resources"]["detail"]
    assert "scf: " in res and "QE: --ntasks=" in res, res


def test_an_unknown_code_is_refused(tmp_path):
    r = _report(tmp_path, "--code", "nosuch")
    assert r.returncode == 2 and "--code" in r.stderr and "nosuch" in r.stderr, r.stderr
