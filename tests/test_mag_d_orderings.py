"""MAG-d row 3: ``mace convert --code qe`` writes one input per ordering (MAG-SPEC §5.1, §5.2, §5.3), ``mace_cli`` as
a subprocess.

Each ordering is the job's own write with its magnetic CIF as the structure, the study's material as the material id
and the ordering's id in the name's tag slot, into the ordering's folder; ``NM`` is the source structure with Spin
polarized off. The inputs equal ``tests/data/mag_golden/qe/``. A follow-up of an ordering's run stays a run of that
ordering (the pointer file beside it, ``mace.magnetic.study.find``), through ``mace convert`` and ``mace next``; a
follow-up of a run in no study writes no pointer and loads none of the study's modules.
"""
import json
import lzma
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from mace.magnetic import study, texts
from test_cli_code_qe import MACE_CLI, SUITE, child_env, mace
from test_mag_b_study import NIO_CIF

GOLD = REPO_ROOT / "tests" / "data" / "mag_golden" / "qe"
SUITE_NIO = SUITE / "qe" / "2-dense-3d" / "NiO" / "SP"
SUITE_STEM = "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"
ALL = ("--batch", "--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none",
       "--magnetic-order", "antiferromagnetic", "--magnetic-cell", "2x", "--magnetic-pick", "all",
       "--magnetic-with-fm", "--magnetic-with-nm")
NAMES = {i: "NiO_dft_qe_sp_PBE_pdnc04_%s.pwi" % i for i in ("FM", "AFM-1", "AFM-2", "NM")}


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _nio(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return folder


def _pw(path):
    """(the &SYSTEM keys, the species labels, CELL_PARAMETERS rows, the atom count) of a pw.x input."""
    text = Path(path).read_text(encoding="utf-8")
    system = dict(re.findall(r"^\s+(\S+) = (.+)$", text.split("&SYSTEM", 1)[1].split("/\n", 1)[0], re.M))
    species = re.findall(r"^\s+(\S+) [0-9.]+ \S+\.upf$", text.split("ATOMIC_SPECIES", 1)[1], re.M)
    cell = [[float(x) for x in line.split()] for line in
            text.split("CELL_PARAMETERS", 1)[1].splitlines()[1:4]]
    return system, species, cell, text


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")
    tmp = tmp_path_factory.mktemp("all")
    work = _nio(tmp / "w")
    p = mace(child_env(tmp), "convert", "--code", "qe", *ALL, "NiO.cif", cwd=work)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    return tmp, work, p


def test_the_tree_of_four_orderings(written):
    _, work, p = written
    root = work / "NiO"
    assert sorted(x.name for x in work.iterdir()) == ["NiO", "NiO.cif"]
    assert sorted(x.name for x in root.iterdir()) == ["AFM-1", "AFM-2", "FM", "NM", study.STUDY_FILE]
    for oid, name in NAMES.items():
        assert (root / oid / name).is_file(), sorted(x.name for x in (root / oid).iterdir())
        side = json.loads((root / oid / name.replace(".pwi", ".mace.json")).read_text(encoding="utf-8"))
        assert side["material_id"] == "NiO", oid
        assert study.find(root / oid / name)[1]["id"] == oid
    assert not (root / "NM" / "NiO.mcif").exists() and (root / "AFM-2" / "NiO.mcif").is_file()
    assert "Wrote %s" % ("NiO/AFM-2/" + NAMES["AFM-2"]) in p.stdout


def test_the_afm2_input(written):
    _, work, _ = written
    system, species, cell, text = _pw(work / "NiO" / "AFM-2" / NAMES["AFM-2"])
    assert system["nat"] == "4" and system["ntyp"] == "3" and sorted(species) == ["Ni1", "Ni2", "O"]
    at = {s: i + 1 for i, s in enumerate(species)}
    up = float(system["starting_magnetization(%d)" % at["Ni1"]])
    down = float(system["starting_magnetization(%d)" % at["Ni2"]])
    side = json.loads((work / "NiO" / "AFM-2" / NAMES["AFM-2"].replace(".pwi", ".mace.json")).read_text())
    zval = side["run"]["pseudo"]["files"]["Ni"]["z_valence"]
    assert up == pytest.approx(2 / zval, abs=1e-4) and down == pytest.approx(-up, abs=1e-9)
    assert "nosym" not in text
    _, _, suite_cell, _ = _pw(SUITE_NIO / (SUITE_STEM + ".pwi"))
    assert sum(cell, []) == pytest.approx(sum(suite_cell, []), abs=1e-6)


def test_the_afm1_fm_and_nm_inputs(written):
    _, work, _ = written
    system, species, cell, _ = _pw(work / "NiO" / "AFM-1" / NAMES["AFM-1"])
    assert system["nat"] == "4" and sorted(species) == ["Ni1", "Ni2", "O"]
    lengths = sorted(sum(x * x for x in row) ** 0.5 for row in cell)
    assert lengths[0] == pytest.approx(lengths[1], abs=1e-6) and lengths[2] != pytest.approx(lengths[0], abs=1e-3)
    system, species, _, _ = _pw(work / "NiO" / "FM" / NAMES["FM"])
    assert system["nat"] == "2" and [s for s in species if s.startswith("Ni")] == ["Ni"]
    assert float(system["starting_magnetization(%d)" % (species.index("Ni") + 1)]) > 0
    system, _, _, text = _pw(work / "NiO" / "NM" / NAMES["NM"])
    assert system["nspin"] == "1" and "starting_magnetization" not in text


def test_the_files_equal_the_goldens(written):
    _, work, _ = written
    root = work / "NiO"
    for oid, name in NAMES.items():
        assert (root / oid / name).read_bytes() == (GOLD / name).read_bytes(), oid
    for oid in ("FM", "AFM-1", "AFM-2"):
        assert (root / oid / "NiO.mcif").read_bytes() == (GOLD / ("%s.mcif" % oid)).read_bytes(), oid
    assert (root / study.STUDY_FILE).read_bytes() == (GOLD / study.STUDY_FILE).read_bytes()


def test_without_a_pick_nothing_is_written(tmp_path):
    work = _nio(tmp_path / "w")
    args = [a for a in ALL if a not in ("--magnetic-pick", "all")]
    p = mace(child_env(tmp_path), "convert", "--code", "qe", *args, "NiO.cif", cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert p.stderr.strip() == texts.T26.format(n=2)
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


def test_eleven_distinct_moments_are_refused_with_r16(tmp_path):
    from ase.io import read, write
    from mace.codes.qe import capabilities as caps
    from mace.magnetic.cli import read_structure
    work = _nio(tmp_path / "w")
    write(str(work / "big.cif"), read(str(work / "NiO.cif")).repeat((3, 1, 1)), format="cif")
    numbers = read_structure(work / "big.cif").numbers
    ni = [i + 1 for i, z in enumerate(numbers) if z == 28][:11]
    moments = ",".join("%d=%.1f" % (a, 1.0 + 0.1 * k) for k, a in enumerate(ni))
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--magnetic-order",
             "custom", "--magnetic-moment", moments, "big.cif", cwd=work)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert caps.R16.format(El="Ni") in p.stderr


def test_a_saved_options_file_replays_the_same_four(tmp_path, written):
    _, first, _ = written
    env = child_env(tmp_path)
    save = _nio(tmp_path / "save")
    p = mace(env, "convert", "--code", "qe", *ALL, "--save-options", "NiO.cif", cwd=save)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    saved = json.loads((save / "qe_options.json").read_text(encoding="utf-8"))["values"]
    assert saved["magnetic.order"] == "antiferromagnetic" and saved["magnetic.pick"] == "all"
    again = _nio(tmp_path / "again")
    shutil.copyfile(save / "qe_options.json", again / "qe_options.json")
    q = mace(env, "convert", "--code", "qe", "--batch", "--options-file", "qe_options.json", "NiO.cif", cwd=again)
    assert q.returncode == 0, (q.stdout[-2000:], q.stderr[-2000:])
    for oid, name in NAMES.items():
        assert (again / "NiO" / oid / name).read_bytes() == (first / "NiO" / oid / name).read_bytes(), oid


def test_nonmagnetic_on_diamond_writes_a_plain_input(tmp_path):
    env = child_env(tmp_path)
    diamond = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"
    work, plain = tmp_path / "w", tmp_path / "plain"
    for w in (work, plain):
        w.mkdir()
        shutil.copyfile(diamond, w / diamond.name)
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--magnetic-order", "nonmagnetic",
             diamond.name, cwd=work)
    q = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--no-spin-polarized", diamond.name,
             cwd=plain)
    assert p.returncode == 0 and q.returncode == 0, (p.stderr[-2000:], q.stderr[-2000:])
    got = sorted(x.name for x in work.iterdir())
    assert got == sorted(x.name for x in plain.iterdir()) and not any(x.is_dir() for x in work.iterdir())
    pwi = [n for n in got if n.endswith(".pwi")]
    assert pwi and all((work / n).read_bytes() == (plain / n).read_bytes() for n in pwi)


# --- a follow-up stays a run of its ordering ----------------------------------------------------------------------

def _afm2_run(tmp_path, written):
    """The written study with the suite's real NiO R-3m run copied beside the AFM-2 input, under its name."""
    _, first, _ = written
    root = tmp_path / "study"
    shutil.copytree(first / "NiO", root / "NiO")
    folder = root / "NiO" / "AFM-2"
    stem = NAMES["AFM-2"][:-4]
    for p in sorted(SUITE_NIO.iterdir()):
        if p.name.startswith(SUITE_STEM + ".") and p.suffix in (".pwo", ".xz"):
            name = stem + p.name[len(SUITE_STEM):]
            if name.endswith(".xz"):
                (folder / name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
            else:
                shutil.copyfile(p, folder / name)
    return folder / (stem + ".pwo")


@pytest.mark.parametrize("command", ["convert", "next"])
def test_a_follow_up_stays_a_run_of_its_ordering(tmp_path, written, command):
    out = _afm2_run(tmp_path, written)
    child = tmp_path / "opt"
    child.mkdir()
    args = ("convert", "--code", "qe", "--batch") if command == "convert" else ("next", "--code", "qe", "--batch")
    p = mace(child_env(tmp_path), *args, "--calc-type", "OPT", str(out), cwd=child)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    new = [x for x in child.iterdir() if x.suffix == ".pwi"]
    assert len(new) == 1 and (child / study.POINTER_FILE).is_file(), sorted(x.name for x in child.iterdir())
    found = study.find(new[0])
    assert found is not None and found[1]["id"] == "AFM-2"
    assert found[1]["carried_from"] == "../study/NiO/AFM-2/" + NAMES["AFM-2"]


def test_a_nonmagnetic_follow_up_has_no_pointer(tmp_path, written):
    out = _afm2_run(tmp_path, written)
    child = tmp_path / "nm"
    child.mkdir()
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "OPT", "--magnetic-order",
             "nonmagnetic", str(out), cwd=child)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert not (child / study.POINTER_FILE).exists()
    assert [x.name for x in child.iterdir() if x.is_dir()] == []
    system, _, _, _ = _pw(next(x for x in child.iterdir() if x.suffix == ".pwi"))
    assert system["nspin"] == "1"


def test_a_follow_up_in_no_study_writes_no_pointer_and_loads_no_study(tmp_path):
    src = SUITE / "qe" / "2-dense-3d" / "diamond" / "SP"
    run = tmp_path / "run"
    run.mkdir()
    for p in src.iterdir():
        if p.name.endswith(".xz"):
            (run / p.name[:-3]).write_bytes(lzma.decompress(p.read_bytes()))
        else:
            shutil.copyfile(p, run / p.name)
    out = next(x for x in run.iterdir() if x.suffix == ".pwo")
    child = tmp_path / "opt"
    child.mkdir()
    env = child_env(tmp_path)
    p = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--no-banner", "convert", "--code", "qe",
                        "--batch", "--calc-type", "OPT", str(out)], cwd=str(child), env=env, capture_output=True,
                       text=True, timeout=170)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-2000:])
    assert not (child / study.POINTER_FILE).exists()
    loaded = set(re.findall(r"\|\s+(mace\.magnetic\.\w+)\s*$", p.stderr, re.M))
    assert loaded and not loaded & {"mace.magnetic.study", "mace.magnetic.sites", "mace.magnetic.qe"}
