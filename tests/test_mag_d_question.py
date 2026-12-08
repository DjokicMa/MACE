"""MAG-d row 5: the Magnetic order question of ``mace convert --code qe`` (MAG-SPEC §6.2; S-47), ``mace_cli`` as a
subprocess with piped answers.

For a structure that holds an element that can carry a moment, the question follows "QE keep these default
settings? [Y/n]" answered yes (the Enter path), or the Spin polarized prompt answered yes (the custom path); Enter
("Not set") writes the input, sidecar and options file a run without the question writes, none holding "magnetic".
Structures without such an element are not asked (their transcripts, ``qe_diamond_opt.txt`` and ``qe_hbn_sp.txt``,
are pinned elsewhere); ``--batch`` and ``--magnetic-order not-set`` ask nothing. A refused piped answer at the
question writes nothing and ends with status 2 (Rule B, S-71).

A folder (``--cif-dir``, MAG-SPEC §6.2, §11.2) is asked once, at the first file's place, when any of its files holds
such an element, in the folder's form (no Custom, no supercell, "all" or "first N" for each structure); the answers
are the rule for every file, as the folder's other answers are ("use these answers for the other N files?" as
before); the summary of the folder and "QE write N inputs for M structures? [Y/n]" come before anything is written.
"""
import re
import shutil

import pytest

from helpers import REPO_ROOT
from mace.codes import schema
from mace.magnetic import texts
from test_cli_code_qe import DIAMOND_CIF, _layout_case, child_env, driven, mace, written
from test_mag_b_study import NIO_CIF

UX = REPO_ROOT / "tests" / "data" / "ux"
PROMPT = "Select QE magnetic order (1-6) [Not set]: "
REFUSED = "piped answer was refused, so the answers after it are out of step with the questions; nothing was written."
REUSE = "QE use these answers for the other 1 file? [Y/n] "
METHOD = ("--method-functional", "PBE", "--method-dispersion", "none")


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert reads CIF files with ASE")
    pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _work(tmp_path, name="w"):
    w = tmp_path / name
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return w


def _run(tmp_path, stdin, *extra, name="w"):
    work = _work(tmp_path, name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", "NiO.cif", *extra, cwd=work,
             stdin=stdin)
    return work, p


def test_the_enter_path_transcript_and_files(tmp_path):
    work, p = _run(tmp_path, "\n" * 60)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    first_use = "was unpacked on first use"    # the session's first run unpacks the family (a path of its own)
    assert [ln for ln in p.stdout.splitlines() if first_use not in ln] == (
        UX / "qe_nio_magnetic_enter.txt").read_text(encoding="utf-8").splitlines()
    block = ["QE NiO.cif holds Ni, which can carry a magnetic moment.", "  1: Not set", "  2: Nonmagnetic",
             "  3: Ferromagnetic", "  4: Antiferromagnetic", "  5: Ferrimagnetic", "  6: Custom"] + list(texts.T27["cli"])
    lines = p.stdout.splitlines()
    gate = next(i for i, ln in enumerate(lines) if "QE keep these default settings? [Y/n] " in ln)
    assert lines[gate].endswith("[Y/n] " + block[0]) and lines[gate + 1:gate + len(block)] == block[1:]
    assert lines[gate + len(block)].startswith(PROMPT)
    plain, q = _run(tmp_path, "\n" * 60, "--magnetic-order", "not-set", name="plain")
    assert q.returncode == 0 and PROMPT not in q.stdout
    mine = {x.name: x.read_bytes() for x in written(work, keep=(".cif", ".json", ".sha256"))} | {
        "qe_options.json": (work / "qe_options.json").read_bytes()}
    theirs = {x.name: x.read_bytes() for x in written(plain, keep=(".cif", ".json", ".sha256"))} | {
        "qe_options.json": (plain / "qe_options.json").read_bytes()}
    assert mine == theirs and len(mine) == 2 and all(b"magnetic" not in v for v in mine.values())
    side = [x for x in work.iterdir() if x.name.endswith(".mace.json")]
    assert len(side) == 1 and b"magnetic" not in side[0].read_bytes()
    assert sorted(x.name for x in work.iterdir() if x.is_dir()) == []


def test_four_two_all_writes_afm1_and_afm2(tmp_path):
    work, p = _run(tmp_path, "\n\n4\n2\nall\nn\nn\n" + "\n" * 20, "--method-functional", "PBE",
                   "--method-dispersion", "none")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    got = sorted(x.relative_to(work).as_posix() for x in work.rglob("*.pwi"))
    assert got == ["NiO/AFM-1/NiO_dft_qe_sp_PBE_pdnc04_AFM-1.pwi", "NiO/AFM-2/NiO_dft_qe_sp_PBE_pdnc04_AFM-2.pwi"]


def test_b_at_the_cell_prompt_goes_back_to_the_order(tmp_path):
    work, p = _run(tmp_path, "\n\n4\nb\n\n" + "\n" * 20)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert p.stdout.count(PROMPT) == 2 and "Select QE where to search (1-4) [This cell]: " in p.stdout
    assert not (work / "NiO").exists() and len([x for x in work.iterdir() if x.suffix == ".pwi"]) == 1


@pytest.mark.parametrize("spin", ["y", "n"])
def test_the_custom_path_asks_after_spin_polarized_only_when_yes(tmp_path, spin):
    _, sel, specs, layout, known = _layout_case(tmp_path)
    work = _work(tmp_path)
    rx = schema.layout_regexes("QE", layout)
    spin_rx = schema._regex(next(s for s in specs if s.key == "spin.polarized"), "QE")
    rules = [{"match": rx["defaults"], "answer": "n"}, {"match": spin_rx, "answer": spin}]
    known = list(known) + ["^" + re.escape(PROMPT) + "$"]
    proc, tr = driven(child_env(tmp_path), tmp_path, rules, known, "convert", "--code", "qe", "--calc-type", "OPT",
                      "NiO.cif", cwd=work)
    assert proc.returncode == 0, (proc.stderr[-3000:], tr and tr.get("error"))
    prompts = [q.get("prompt") or q["question"] for q in tr["questions"]]
    at = next(i for i, q in enumerate(prompts) if re.search(spin_rx, q))
    if spin == "y":
        assert prompts[at + 1] == PROMPT
    else:
        assert PROMPT not in prompts


@pytest.mark.parametrize("extra", [("--batch",), ("--magnetic-order", "not-set")], ids=["batch", "not-set"])
def test_no_question_when_driven(tmp_path, extra):
    _, p = _run(tmp_path, "\n" * 60, *extra)
    assert p.returncode == 0, p.stderr[-2000:]
    assert PROMPT not in p.stdout and "holds Ni" not in p.stdout


def test_a_refused_answer_at_the_question_writes_nothing(tmp_path):
    work, p = _run(tmp_path, "\n\n9\n" + "\n" * 40)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert '"9" was refused at' in p.stderr and REFUSED in p.stderr, p.stderr
    assert sorted(x.name for x in work.iterdir()) == ["NiO.cif"]


# --- a folder: asked once, the answers are the rule for every file (MAG-SPEC §6.2, §11.2) -------------------------------

def _folder(tmp_path, name):
    """``cifs/C.cif`` (the suite's diamond: no element that can carry a moment, and first by name) and
    ``cifs/NiO.cif``."""
    work = tmp_path / name
    (work / "cifs").mkdir(parents=True)
    shutil.copyfile(DIAMOND_CIF, work / "cifs" / "C.cif")
    (work / "cifs" / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    return work


def _folder_run(tmp_path, stdin, name="f"):
    work = _folder(tmp_path, name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", *METHOD, "--cif-dir", "cifs",
             "--output-dir", "out", cwd=work, stdin=stdin)
    return work, p


def _tree(root):
    return sorted(x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()) if root.exists() else []


def _files(folder):
    """{name: content} of a folder's inputs: bytes, a run record as its ``run.options`` (its notes name the
    pseudopotential table unpacked on first use)."""
    import json
    return {x.name: (json.loads(x.read_text(encoding="utf-8"))["run"]["options"] if x.name.endswith(".mace.json")
                     else x.read_bytes()) for x in written(folder, keep=(".cif",))}


def _alone(tmp_path):
    """C.cif written by ``--batch`` alone (no question)."""
    work = tmp_path / "alone"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "C.cif")
    q = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "SP", *METHOD, "C.cif",
             cwd=work)
    assert q.returncode == 0, q.stderr[-2000:]
    return _files(work)


def test_a_folder_is_asked_once_and_the_answers_are_the_rule(tmp_path):
    """The first file (C.cif) holds no magnetic element, NiO.cif does: the block is asked in C.cif's flow, in the
    folder's form; "use these answers" once; the summary and the confirmation; C.cif as usual, NiO's study."""
    work, p = _folder_run(tmp_path, "\n\n4\n2\nfirst 2\ny\nn\nn\n\n\n" + "\n" * 20)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    out = p.stdout
    assert out.count(PROMPT) == 1 and out.count(REUSE) == 1, out[-4000:]
    assert "QE " + texts.plural(texts.T28["folder"].format(k=1, n=2, El="Ni")) in out
    assert texts.CUSTOM_FOLDER in out and texts.CELL_FOLDER in out
    assert "QE orderings to write for each structure (all, or first N): " in out
    flat = " ".join(out.split())
    assert ("Magnetic order for 2 structures: Antiferromagnetic, cells up to 2x, first 2 for each, with the "
            "ferromagnetic state.") in flat
    assert "This writes 4 inputs for 2 structures: 1 with orderings (3 inputs), 1 as usual." in flat
    assert out.count("QE write 4 inputs for 2 structures? [Y/n] ") == 1
    pwi = [x for x in _tree(work / "out") if x.endswith(".pwi")]
    assert sorted(x.split("/")[1] for x in pwi if x.startswith("NiO/")) == ["AFM-1", "AFM-2", "FM"], pwi
    alone = _alone(tmp_path)
    assert len(alone) == 3 and _files(work / "out") == alone, sorted(alone)
    assert [x for x in pwi if not x.startswith("NiO/")] == [n for n in alone if n.endswith(".pwi")]


@pytest.mark.parametrize("confirm", ["y", "n"])
def test_a_folder_whose_other_files_are_asked_keeps_the_rule(tmp_path, confirm):
    """"n" at "use these answers": NiO.cif is asked its own questions, not the magnetic block again, and is written
    under the rule (Ferromagnetic); "n" at the confirmation writes nothing (exit 0)."""
    work, p = _folder_run(tmp_path, "\n\n3\nn\nn\nn\n\n\nn\n%s\n" % confirm + "\n" * 20)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert p.stdout.count(PROMPT) == 1 and p.stdout.count(REUSE) == 1, p.stdout[-4000:]
    assert p.stdout.count("Select QE dimensionality (1-4)") == 2
    assert p.stdout.count("QE write 2 inputs for 2 structures? [Y/n] ") == 1
    pwi = [x for x in _tree(work / "out") if x.endswith(".pwi")]
    if confirm == "y":
        assert len(pwi) == 2 and [x for x in pwi if x.startswith("NiO/")] == [
            "NiO/FM/NiO_dft_qe_sp_PBE_pdnc04_FM.pwi"], pwi
    else:
        assert _tree(work / "out") == []


def test_a_refused_answer_at_the_folder_question_writes_nothing(tmp_path):
    """Rule B: "9" refused at the folder's order prompt, then an order: exit 2, nothing written."""
    work, p = _folder_run(tmp_path, "\n\n9\n3\nn\nn\n\n\n" + "\n" * 20)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert '"9" was refused at' in p.stderr and REFUSED in p.stderr, p.stderr
    assert texts.WRONG["order_folder"] in p.stdout
    assert _tree(work / "out") == [] and sorted(x.name for x in work.iterdir() if x.is_file()) == []
