"""A CRYSTAL deck from a Quantum ESPRESSO run asks CRYSTAL's own questions (round 225 "3 a", U-324, contract MIXED
§2.2a).

``mace next --code crystal`` after a QE run wrote the deck of the cross-code hand-off without a question and without
showing its method. It now shows the options the hand-off writes (the ladder's method, CRYSTAL's preset, the carried
dimensionality) and asks ``mace convert``'s questions for the calculation type (``get_calculation_options_new`` with
``fixed``), less the ones the hand-off fixes: the dimensionality, the calculation type and the symmetry block. Enter
writes the deck as before; an answer that differs from the shown option is the step's own ``overrides`` and marks the
method as the user's only when the method differs. ``--batch`` asks nothing and prints the settings block.

``mace_cli`` as a subprocess, answers piped by ``mace/gui/answer_driver.py`` (the rules name each question) or as
lines. Parents: the example suite's finished QE runs (NiO SP at PBE, diamond SP, hBN SP, polyacetylene SP at
HSE06-D3), copied with their input and record. The deck ``$BASE`` writes is the hand-off's own writer
(``handoff_in.write_deck`` of the verdict, unchanged here), as ``tests/test_cli_next.py`` builds it.
"""
import dataclasses
import json
import lzma
import re
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, driven, mace

QE = REPO_ROOT / "examples" / "suite" / "qe"
NIO = (QE / "2-dense-3d" / "NiO" / "SP", "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04")
DIAMOND = (QE / "2-dense-3d" / "diamond" / "SP", "diamond_dft_qe_sp_HSE06-D3_pdnc04")
HBN = (QE / "3-slab-2d" / "hBN" / "SP", "hBN_dft_qe_sp_HSE06-D3_pdnc04")
CHAIN = (QE / "4-polymer-1d" / "polyacetylene" / "SP", "polyacetylene_dft_qe_sp_HSE06-D3_pdnc04")
GATE = r"use these default settings"
ENTER = [r"."]                                   # every other question: Enter (the CLI's own default)


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the QE parent's structure is read with ASE")


def _parent(tmp_path, case, name="parent"):
    """The suite's finished QE run (its output, input and record) in its own folder."""
    folder, stem = case
    work = tmp_path / name
    work.mkdir(parents=True)
    out = work / (stem + ".pwo")
    if (folder / (stem + ".pwo")).is_file():
        shutil.copyfile(folder / (stem + ".pwo"), out)
    else:
        out.write_bytes(lzma.decompress((folder / (stem + ".pwo.xz")).read_bytes()))
    for suffix in (".pwi", ".mace.json"):
        shutil.copyfile(folder / (stem + suffix), work / (stem + suffix))
    return out


def _next(tmp_path, out, folder, *flags, rules=(), known=ENTER):
    folder.mkdir(parents=True, exist_ok=True)
    return driven(child_env(tmp_path), folder, [{"match": GATE, "answer": "n"}, *rules] if rules is not None else [],
                  known, "next", "--code", "crystal", *flags, str(out), cwd=folder)


def _deck(folder):
    (deck,) = Path(folder).glob("*.d12")
    return deck


def _record(folder):
    (path,) = Path(folder).glob("*.handoff/handoff.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _base_deck(out, kind, folder):
    """The deck the hand-off writes with no answer: ``handoff_in.write_deck`` of the verdict ($BASE's writer)."""
    from mace.codes import cli, next as code_next
    from mace.codes.crystal import handoff_in
    from mace.core.selection import PartialSelection
    found = cli.follow_up_values(out, "crystal", PartialSelection(code="crystal", calc_type=kind))
    verdict = found.handoff["verdict"]
    calc = dataclasses.replace(found.handoff["child"], method=verdict.intent.method)
    return handoff_in.write_deck(calc, verdict.structure, folder, code_next._job_name(found.material, kind))


def _prompts(transcript, after=GATE):
    """The questions asked after the closing choice ``after``, as typed at the prompt."""
    qs = transcript["questions"]
    start = next(i for i, q in enumerate(qs) if re.search(after, q["question"], re.I))
    return [q.get("prompt", "") for q in qs[start + 1:]]


# --- (a) the custom path: the user's method and basis set ------------------------------------------------------------

def test_a_custom_path_writes_the_users_functional_and_basis_set(tmp_path):
    from mace.codes.handoff import METHOD_SET_FOR_STEP
    out = _parent(tmp_path, NIO)
    p, tr = _next(tmp_path, out, tmp_path / "a", "--calc-type", "SP",
                  rules=[{"match": r"Select method type", "answer": "PBE0"},
                         {"match": r"Select internal basis set", "choose": "POB-DZVP-REV2"}])
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:], tr and tr["error"])
    deck = _deck(tmp_path / "a").read_text()
    assert re.search(r"^DFT\n(SPIN\n)?PBE0\n", deck, re.M), deck[:1500]
    assert "POB-DZVP-REV2" in deck and "POB-TZVP-REV2" not in deck, deck[:1500]
    notes = _record(tmp_path / "a")["handoff"]["notes"]
    assert METHOD_SET_FOR_STEP.format(child="CRYSTAL", name="PBE0", source="PBE") in notes, notes


# --- (b) Enter writes the deck the hand-off wrote before, and the screen says its method ------------------------------

@pytest.mark.parametrize("case, functional", [(NIO, "PBE"), (DIAMOND, "HSE06-D3")], ids=["pbe", "hse06-d3"])
def test_b_enter_writes_the_hand_offs_deck_and_shows_its_method(tmp_path, case, functional):
    out = _parent(tmp_path, case)
    p = mace(child_env(tmp_path), "next", "--code", "crystal", "--calc-type", "SP", str(out), cwd=out.parent,
             stdin="\n" * 40)
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    screen = p.stdout.split("use these default settings")[0]
    assert "\nFunctional: %s\n" % functional in screen, screen[-2000:]
    assert "HSE06" not in screen or functional.startswith("HSE06"), screen[-2000:]
    assert _deck(out.parent).read_text() == _base_deck(out, "SP", tmp_path / "base").read_text()


def test_b2_custom_path_with_every_answer_enter_is_the_same_deck(tmp_path):
    from mace.codes.handoff import METHOD_SET_FOR_STEP
    out = _parent(tmp_path, NIO)
    p, tr = _next(tmp_path, out, tmp_path / "c", "--calc-type", "SP")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:], tr and tr["error"])
    assert _deck(tmp_path / "c").read_text() == _base_deck(out, "SP", tmp_path / "base").read_text()
    head = METHOD_SET_FOR_STEP.split("{")[0]
    assert not any(head and n.startswith(head) or ", set for this step" in n
                   for n in _record(tmp_path / "c")["handoff"].get("notes", [])), _record(tmp_path / "c")


# --- (c) the questions are mace convert's, less the ones the hand-off fixes ------------------------------------------

def test_c_the_questions_are_mace_converts_less_the_fixed_ones(tmp_path):
    out = _parent(tmp_path, DIAMOND)
    batch = mace(child_env(tmp_path), "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(out),
                 cwd=out.parent)
    assert batch.returncode == 0, batch.stderr[-3000:]
    (cif,) = out.parent.glob("*.handoff/*.cif")
    conv = tmp_path / "convert"
    conv.mkdir()
    shutil.copyfile(cif, conv / cif.name)
    cp, ct = driven(child_env(tmp_path), conv, [{"match": GATE, "answer": "n"},
                                                {"match": r"Select calculation type", "choose": "SP"}],
                    ENTER, "convert", cwd=conv)
    assert ct is not None and ct["error"] is None, (cp.stdout[-3000:], ct)
    np_, nt = _next(tmp_path, out, tmp_path / "next", "--calc-type", "SP")
    assert np_.returncode == 0 and nt["error"] is None, (np_.stdout[-3000:], np_.stderr[-3000:], nt)
    asked = _prompts(ct)
    asked = asked[:next(i for i, q in enumerate(asked) if q.startswith("Save these options"))]
    dims = next(i for i, q in enumerate(asked) if q.startswith("Select system dimensionality"))
    kind = next(i for i, q in enumerate(asked) if q.startswith("Select calculation type"))
    assert dims >= 1 and kind == dims + 1, asked          # the symmetry block, then the two axis questions
    skipped = asked[:kind + 1]
    assert _prompts(nt) == asked[kind + 1:], (_prompts(nt), asked)
    assert not any(q in _prompts(nt) for q in skipped)


# --- (d) --batch: the settings block and the hint, nothing asked -----------------------------------------------------

def test_d_batch_prints_the_settings_and_asks_nothing(tmp_path):
    from mace.codes import next as code_next
    out = _parent(tmp_path, NIO)
    p = mace(child_env(tmp_path), "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(out),
             cwd=out.parent)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "--- Selected Options Summary ---" in p.stdout and "\nFunctional: PBE\n" in p.stdout, p.stdout
    assert code_next.BATCH_HINT in p.stdout
    assert p.stdout.index(code_next.BATCH_HINT) < p.stdout.index("Wrote ")
    assert "use these default settings" not in p.stdout
    assert _deck(out.parent).read_text() == _base_deck(out, "SP", tmp_path / "base").read_text()


# --- (e) a slab's layer group is shown; a chain's rod group is asked unless its flag names it -------------------------

def test_e_a_slabs_layer_group_is_shown_not_asked(tmp_path):
    out = _parent(tmp_path, HBN)
    p, tr = _next(tmp_path, out, tmp_path / "s", "--calc-type", "SP")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:], tr and tr["error"])
    head = p.stdout.split("use these default settings")[0]
    assert "written in layer group 78" in head, head[-2000:]
    assert not any(re.search(r"layer group", q, re.I) for q in _prompts(tr)), _prompts(tr)


def test_e_a_chains_symmetry_is_asked_and_its_flag_skips_it(tmp_path):
    out = _parent(tmp_path, CHAIN)
    p, tr = _next(tmp_path, out, tmp_path / "asked", "--calc-type", "FREQ", "--freq-geometry", "direct")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:], tr and tr["error"])
    assert any(q.startswith("Symmetry of the chain") for q in _prompts(tr)), _prompts(tr)
    g, gt = _next(tmp_path, out, tmp_path / "given", "--calc-type", "FREQ", "--freq-geometry", "direct",
                  "--rod-group", "1")
    assert g.returncode == 0, (g.stdout[-3000:], g.stderr[-3000:], gt and gt["error"])
    assert not any(q.startswith("Symmetry of the chain") for q in _prompts(gt)), _prompts(gt)


# --- (f) a k-point mesh the deck's group refuses is refused at the question, as mace convert refuses it ---------------

def test_f_a_mesh_the_group_refuses_is_refused_at_the_question(tmp_path):
    out = _parent(tmp_path, NIO)
    batch = mace(child_env(tmp_path), "next", "--batch", "--code", "crystal", "--calc-type", "SP", str(out),
                 cwd=out.parent)
    assert batch.returncode == 0, batch.stderr[-3000:]
    (cif,) = out.parent.glob("*.handoff/*.cif")
    conv = tmp_path / "convert"
    conv.mkdir()
    shutil.copyfile(cif, conv / cif.name)
    mesh = {"match": r"k-point mesh", "answer": "8 8 4", "once": True}
    cp, ct = driven(child_env(tmp_path), conv, [{"match": GATE, "answer": "n"},
                                                {"match": r"Select calculation type", "choose": "SP"}, mesh],
                    ENTER, "convert", cwd=conv)
    np_, nt = _next(tmp_path, out, tmp_path / "next", "--calc-type", "SP", rules=[mesh])

    def again(tr):                               # what was printed before the mesh question was asked again
        qs = [q for q in tr["questions"] if (q.get("prompt") or "").startswith("k-point mesh")]
        assert len(qs) == 2, tr["questions"][-6:]
        return qs[1]["question"].rsplit("k-point mesh", 1)[0].strip()

    said = again(ct)
    assert said and said == again(nt), (said, again(nt))
    assert np_.returncode == 2 and not list((tmp_path / "next").glob("*.d12")), np_.stderr[-2000:]   # Rule B


# --- (g) an options file is the answer: nothing asked ------------------------------------------------------------------

def test_g_an_options_file_asks_nothing(tmp_path):
    out = _parent(tmp_path, NIO)
    opts = out.parent / "mine.json"
    opts.write_text(json.dumps({"basis_set": "POB-DZVP-REV2", "basis_set_type": "INTERNAL"}), encoding="utf-8")
    p = mace(child_env(tmp_path), "next", "--code", "crystal", "--calc-type", "SP", "--options-file", opts.name,
             str(out), cwd=out.parent, stdin="")
    assert p.returncode == 0, (p.stdout[-3000:], p.stderr[-3000:])
    assert "use these default settings" not in p.stdout and "--- Selected Options Summary ---" in p.stdout
    assert "POB-DZVP-REV2" in _deck(out.parent).read_text()
