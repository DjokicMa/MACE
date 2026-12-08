"""Golden item 2 (out -> d12): each committed case reproduces its manifest line.

Repo cases (the suite's OPT/SP outputs) run by default; corpus cases run with
MACE_GOLDEN_CORPUS=1; PHONOPY cases skip without phonopy.
"""
import pytest

from corpus_golden.run import golden_params


@pytest.mark.parametrize("case_id", golden_params(2))
def test_item_02(case_id, golden):
    golden.check(2, case_id)


def test_round_floats():
    from corpus_golden.item_02 import round_floats
    a = round_floats("x 2.215607985463 y")
    assert a == round_floats("x 2.215607985462 y") == "x    2.215607985 y"
    assert round_floats("  2.215607985463") == "     2.215607985"
    assert len(round_floats("  -1.234567890123 ")) == len("  -1.234567890123 ")
    z = round_floats("-0.000000000000 0.000000000000")
    assert z.split() == ["0.000000000", "0.000000000"] and len(z) == len("-0.000000000000 0.000000000000")
    assert round_floats("12 3.141593 1.23456789 0.5") == "12 3.141593 1.23456789 0.5"
    assert round_floats("-0.0000000000004") == "0.000000000".rjust(16)


def test_written_size_of_phonopy_disp_does_not_follow_the_phonopy_version(tmp_path):
    from corpus_golden.item_02 import written_size
    head = "phonopy:\n  version: %s\n  calculator: crystal\n  frequency_unit_conversion_factor: 15.633302\n\n"
    disp = ("displacements:\n- atom:    1\n  displacement:\n"
            "    [         -0.005773503,         0.005773503,         0.005773503 ]\n")
    more = "- atom:   49\n  displacement:\n    [          0.005773503,        -0.005773503,        -0.005773503 ]\n"
    texts = {"4.8.6": head % "4.8.6" + disp, "4.10.0": head % "4.10.0" + disp, "moved": head % "4.8.6" + disp + more}
    sizes, raw = {}, {}
    for name, text in texts.items():
        f = tmp_path / name / "phonopy_disp.yaml"
        f.parent.mkdir()
        f.write_text(text, encoding="utf-8")
        sizes[name], raw[name] = written_size(f, None), f.stat().st_size
    assert raw["4.10.0"] == raw["4.8.6"] + 1                      # what files.json recorded before
    assert sizes["4.8.6"] == sizes["4.10.0"] == len(head % "@PHONOPY_VERSION@" + disp)
    assert sizes["moved"] == sizes["4.8.6"] + len(more)          # a changed displacement set still moves it
    other = tmp_path / "SOD_opt.d12"
    other.write_text("SOD\nCRYSTAL\n", encoding="utf-8")
    assert written_size(other, None) == 12
    (tmp_path / "mace_phonopy.json").write_text("{}", encoding="utf-8")
    assert written_size(tmp_path / "mace_phonopy.json", None) is None
