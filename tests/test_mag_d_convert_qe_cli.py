"""MAG-d row 2: the Magnetic order flags of ``mace convert --code qe`` (MAG-SPEC §6.1), ``mace_cli`` as a subprocess.

One declaration: the catalog (``mace.magnetic.specs``) generates the eight flags, each listed once in the set's order
with the help CRYSTAL's flags carry (``specs.FIELDS``; MAG-c wires CRYSTAL's parser later), ``--magnetic-order``
with its two command-line values; ``--magnetic-list`` prints the table and writes nothing; the conflicts are
refused with exit status 2 and their sentences (T-15, T-15b, T-25, the spin lock's own refusal, a magnetic flag
without an order); an options file written before Magnetic order existed reads as before.
"""
import re

import pytest

from helpers import REPO_ROOT
from mace.magnetic import specs, texts
from test_cli_code_qe import child_env, mace, written
from test_mag_b_study import NIO_CIF

GOLD = REPO_ROOT / "tests" / "data" / "mag_golden"
#: what ``mace convert --code qe --save-options`` wrote at the base for NiO.cif, SP (Enter at every question)
BASE_OPTIONS = """{
 "calc_type": "SP",
 "code": "qe",
 "dimensionality": null,
 "method": null,
 "schema": "mace.convert-options/1",
 "values": {}
}
"""
REFUSED = ""                     # a refusal of mace convert --code is its sentence alone


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")


@pytest.fixture
def work(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return w


def _flags(text):
    """``--help``'s rows of the magnetic flags: (flag, help with its whitespace joined)."""
    rows, current = [], None
    for line in text.splitlines():
        m = re.match(r"^  (--magnetic-[a-z-]+)(?: [A-Z][A-Za-z0-9,{}.=-]*)?\s*(.*)$", line)
        if m:
            current = [m.group(1), m.group(2)]
            rows.append(current)
        elif current is not None and line.startswith("    ") and not line.lstrip().startswith("-"):
            current[1] += " " + line.strip()
        else:
            current = None
    return [(f, " ".join(h.split())) for f, h in rows]


def test_help_lists_the_flags_once_in_the_sets_order(tmp_path, work):
    p = mace(child_env(tmp_path, COLUMNS="200"), "convert", "--code", "qe", "--calc-type", "SP", "--help", cwd=work)
    assert p.returncode == 0, p.stderr
    rows = _flags(p.stdout)
    qe = [f for f in specs.FIELDS if f.codes is None or "qe" in f.codes]       # Hold the starting net spin: CRYSTAL's
    assert [f for f, _ in rows] == [f.cli_flag for f in qe] + ["--magnetic-list"]
    helps = dict(rows)
    order = ", ".join(("not-set",) + specs.ORDER_VALUES + ("ask",))
    assert helps["--magnetic-order"] == texts.ORDER_HELP.format(help=specs.FIELDS[0].help, values=order)
    for f in qe[1:]:
        assert helps[f.cli_flag] == f.help, f.cli_flag
    assert helps["--magnetic-list"] == "print the orderings and write nothing"
    assert all(len(line) <= 200 for line in p.stdout.splitlines())


def test_magnetic_list_prints_the_table_and_writes_nothing(tmp_path, work):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "NiO.cif", "--magnetic-order",
             "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-list", cwd=work)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    table = (GOLD / "list_NiO.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
    out = p.stdout.splitlines()
    at = out.index(table[0])
    assert out[at:at + len(table)] == table
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


@pytest.mark.parametrize("extra, other", [(("--qe-starting-magnetization", "Ni=0.5"), "Starting magnetization"),
                                          (("--spin-initial-moment", "0.2"), "Starting magnetization")],
                         ids=["qe-starting-magnetization", "spin-initial-moment"])
def test_another_source_of_moments_is_refused(tmp_path, work, extra, other):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif",
             "--magnetic-order", "ferromagnetic", *extra, cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert p.stderr.strip() == REFUSED + texts.T15.format(other=other)
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


def test_a_spin_lock_is_refused_with_its_own_sentence(tmp_path, work):
    from mace.codes.qe.write import LOCK_STARTING
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif",
             "--magnetic-order", "ferromagnetic", "--spin-lock", "2", cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert p.stderr.strip() == REFUSED + LOCK_STARTING
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


@pytest.mark.parametrize("args, text", [
    (("--no-spin-polarized", "--magnetic-order", "ferromagnetic"), texts.T15B["cli"].format(Order="Ferromagnetic")),
    (("--spin-polarized", "--magnetic-order", "nonmagnetic"), texts.T25),
    (("--magnetic-cell", "2x"), texts.NEEDS_ORDER.format(flag="--magnetic-cell")),
], ids=["T-15b", "T-25", "no-order"])
def test_the_spin_conflicts_are_refused(tmp_path, work, args, text):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif", *args,
             cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert p.stderr.strip() == REFUSED + text
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


def test_a_bad_pick_is_refused_by_the_codec(tmp_path, work):
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif",
             "--magnetic-order", "antiferromagnetic", "--magnetic-pick", "first:0", cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert "first:N with N from 1, not 'first:0'" in p.stderr
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


def test_an_options_file_of_the_base_reads_as_before(tmp_path, work):
    (work / "qe_options.json").write_text(BASE_OPTIONS, encoding="utf-8")
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", "--options-file", "qe_options.json", "NiO.cif", cwd=work)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    got = {x.name: x.read_bytes() for x in written(work) if x.suffix == ".pwi"}
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    q = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif", cwd=plain)
    assert q.returncode == 0, q.stderr
    assert got == {x.name: x.read_bytes() for x in written(plain) if x.suffix == ".pwi"} and got
    assert not (work / "magnetic_orderings.json").exists() and not (work / "NiO").exists()


def test_not_set_writes_todays_input(tmp_path, work):
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif", "--magnetic-order", "not-set",
             cwd=work)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    q = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "NiO.cif", cwd=plain)
    pwi = {x.name: x.read_bytes() for x in written(work) if x.suffix == ".pwi"}
    assert pwi and pwi == {x.name: x.read_bytes() for x in written(plain) if x.suffix == ".pwi"}
    assert "magnetic" not in p.stdout.lower()
