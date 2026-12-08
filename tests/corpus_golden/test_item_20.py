"""Golden item 20 (`mace preopt` and `mace calc` end to end) and the pure tests of
its case list, argv, parsers and normalizer."""
from pathlib import Path

import pytest

from corpus_golden import item_20 as I
from corpus_golden.run import CASE_ID_RE, REPO_ROOT, Context, golden_params


@pytest.mark.parametrize("case_id", golden_params(20))
def test_item_20(case_id, golden):
    golden.check(20, case_id)


# ---------------------------------------------------------------- cases

def _cases(corpus=None):
    return I.cases(Context(REPO_ROOT, corpus))


def test_case_ids_unique_and_valid():
    ids = [c.id for c in _cases()]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID_RE.fullmatch(i) and i != "ALL" for i in ids)


def test_repo_cases_are_six_inputs_times_four_kinds():
    cs = _cases()
    assert len(cs) == 24
    assert all(c.source == "repo" and c.requires[0] == "ase" for c in cs)
    assert {(c.params["src"], c.params["kind"]) for c in cs if c.requires != ("ase",)} == \
        {(s, k) for s, k in I.NUMPY1_ONLY if s.startswith("suite/")}
    for kind in I.KINDS:
        assert sum(c.params["kind"] == kind for c in cs) == 6
    assert {c.params["src"] for c in cs} == {"suite/" + r for r in I.SUITE_CIFS}


def test_corpus_cases_added_only_with_a_corpus(tmp_path):
    (tmp_path / "SP").mkdir()
    for name in I.CORPUS_CIFS:
        (tmp_path / name).write_text("")
    cs = _cases(tmp_path)
    assert len(cs) == 24 + 4 * len(I.CORPUS_CIFS)
    assert sum(c.source == "corpus" for c in cs) == 4 * len(I.CORPUS_CIFS)
    (tmp_path / I.CORPUS_CIFS[0]).unlink()
    with pytest.raises(FileNotFoundError):
        _cases(tmp_path)


# ---------------------------------------------------------------- argv

def test_argv_per_kind():
    assert I.argv_for("preopt", "in/a.cif") == ["preopt", "in/a.cif", "--method", "springs", "--steps", "200",
                                                "--time-limit", "120", "--threads", "1", "--json", "-o", "out"]
    assert I.argv_for("sp", "in/a.cif") == ["calc", "sp", "in/a.cif", "-b", "uff", "--threads", "1", "--json",
                                            "-o", "out"]
    assert I.argv_for("opt", "in/a.cif") == ["calc", "opt", "in/a.cif", "-b", "uff", "--steps", "20",
                                             "--threads", "1", "--json", "-o", "out"]
    assert I.argv_for("charges", "in/a.cif") == ["calc", "charges", "in/a.cif", "--threads", "1", "--json",
                                                 "-o", "out"]
    with pytest.raises(ValueError):
        I.argv_for("freq", "x")


# ---------------------------------------------------------------- parsers

CIF = """# a header
# mace-preopt: method=springs
data_x
_cell_length_a    2.50400000
_cell_length_b    2.50400000
_cell_length_c    20.00000000(3)
_cell_angle_alpha 90.00000000
_cell_angle_beta  90.00000000
_cell_angle_gamma 120.00000000
_symmetry_space_group_name_H-M 'P -6 m 2'
_symmetry_Int_Tables_number 187

loop_
_space_group_symop_operation_xyz
  'x,y,z'
  '-y,x-y,z'

loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
B1 B 0.3333333333 0.6666666667 0.0000000000 1.0
N1 N 0.6666666667 0.3333333333 0.5 1.0
"""


def test_cif_parser_two_atoms():
    p = I.parse_cif(CIF)
    assert p["cell"] == [2.504, 2.504, 20.0, 90.0, 90.0, 120.0]
    assert p["symbols"] == ["B", "N"] and p["labels"] == ["B1", "N1"]
    assert p["positions"][1] == [0.6666666667, 0.3333333333, 0.5]
    assert p["space_group"] == {"name": "P -6 m 2", "number": "187", "symops": 2}
    assert p["pbc"] is None and p["occupancy"] == [1.0, 1.0] and len(p["comments"]) == 2


def test_extxyz_parser_two_atoms():
    text = ('2\nLattice="3 0 0 0 3 0 0 0 20" Properties=species:S:1:pos:R:3 pbc="T T F"\n'
            "B 0.0 0.0 0.0\nN 1.5 1.5 0.25\n")
    p = I.parse_structure("a.extxyz", text)
    assert p["cell"] == [3.0, 0, 0, 0, 3.0, 0, 0, 0, 20.0] and p["pbc"] == [True, True, False]
    assert p["symbols"] == ["B", "N"] and p["positions"][1] == [1.5, 1.5, 0.25]


def test_report_parser_skips_progress_lines():
    assert I.parse_report('Ran: x\nWrote y\n{\n  "a": 1\n}\n') == {"a": 1}
    assert I.parse_report("no json here\n") is None


def test_springs_bound_check():
    ok = {"attempts": [{"method": "springs", "status": "ok", "steps": 7, "converged": True}]}
    I.check_springs_bound(ok)
    full = {"attempts": [{"method": "springs", "status": "ok", "steps": I.STEPS, "converged": False}]}
    I.check_springs_bound(full)
    over = {"attempts": [{"method": "springs", "status": "ok", "steps": I.STEPS + 1, "converged": False}]}
    I.check_springs_bound(over)
    cut = {"attempts": [{"method": "springs", "status": "ok", "steps": 40, "converged": False}]}
    with pytest.raises(RuntimeError):
        I.check_springs_bound(cut)


# ---------------------------------------------------------------- normalization

def test_round_floats_and_negative_zero():
    assert I.round_floats({"a": [1.0000000049, -0.0, True, 3]}) == {"a": [1.0, 0.0, True, 3]}
    assert repr(I.round_floats(-1e-12)) == "0.0"


def test_paths_are_stripped():
    table = [("/w/run/work", "@WORK@"), ("/w/repo", "@REPO@")]
    got = I.normalize_json({"p": "/w/run/work/out/a.cif", "q": ["/w/repo/mace_cli"]}, table)
    assert got == {"p": "@WORK@/out/a.cif", "q": ["@REPO@/mace_cli"]}


def test_only_the_listed_keys_are_masked_or_dropped():
    data = {k: 1 for k in I.MASKED_KEYS}
    data.update({k: {"x": 1} for k in I.PROVENANCE_ADDITIONS})
    data.update({"energy_eV": 1.5, "pbc": [True, True, False], "cell": [1, 2, 3], "charges": [0.1],
                 "nested": {"seconds": 2.0, "forces": [0.2], "method": "uff4mof"}})
    out = I.normalize_json(data)
    assert set(I.PROVENANCE_ADDITIONS).isdisjoint(out)
    assert all(out[k] == I.MASK_TOKEN for k in I.MASKED_KEYS)
    assert out["nested"] == {"seconds": I.MASK_TOKEN, "forces": [0.2], "method": "uff4mof"}
    assert {k for k in out if k not in I.MASKED_KEYS and k != "nested"} == {"energy_eV", "pbc", "cell", "charges"}
    assert set(I.MASKED_KEYS) == {"seconds", "utc", "mace_version", "threads"}
    assert I.PROVENANCE_ADDITIONS == ("method_descriptor", "method_fingerprint", "calculation")


def test_child_env_sets_pythonpath_to_the_repo():
    class Ctx:
        repo = Path("/fake/repo")
        env = {"HOME": "/h"}
    env = I.child_env(Ctx)
    assert env["PYTHONPATH"] == "/fake/repo" and env["HOME"] == "/h"
    assert "PYTHONPATH" not in Ctx.env
