"""Golden item 16, the custom sequences (spec `sequence` and `steps`) aimed at
the engine's type lists that no template reaches, plus the item's pure
checks: the spec literals validate, the stand-in table matches the example
suite, and the case ids are complete. See test_item_16.py."""
import json

import pytest

from corpus_golden import item_16 as I
from corpus_golden.run import CASE_ID_RE, REPO_ROOT, Context, golden_params, read_manifest, manifest_path


@pytest.mark.parametrize("case_id", [p for p in golden_params(16)
                                     if I.file_kind(str(p.values[0] or "")) == "custom"])
def test_item_16_custom(case_id, golden):
    golden.check(16, case_id)


@pytest.mark.parametrize("name", sorted(I.CUSTOM))
def test_custom_specs_validate(name, tmp_path):
    """Each custom sequence, with its step entries, passes validate_spec for
    every material it runs on, and resolves to the literal (tau: the TAU step
    is inserted before TRANSPORT)."""
    from mace.workflow.spec import validate_spec
    seq, steps, mats = I.CUSTOM[name]
    want = ["OPT", "SP", "TAU", "TRANSPORT"] if name == "tau" else list(seq)
    for m in mats:
        src = REPO_ROOT / I.SUITE / I.MATERIALS[m][1]
        base = tmp_path / m
        (base / "in").mkdir(parents=True)
        (base / "in" / src.name).write_bytes(src.read_bytes())
        raw = {"version": 1, "inputs": {"type": "d12", "files": ["in/" + src.name]}, "sequence": list(seq)}
        if steps:
            raw["steps"] = json.loads(json.dumps(steps))
        spec = validate_spec(raw, base)
        assert spec["sequence"] == want, (name, m)


def test_custom_step_entries():
    """The step entries the brief names, on the steps they belong to."""
    assert set(I.CUSTOM["d3-after-opt"][1]) == {"ORBITALS_6"}
    assert set(I.CUSTOM["modules"][1]) == {"ELASTIC_2"}
    assert set(I.CUSTOM["tau"][1]) == {"TRANSPORT_3"}
    assert I.CUSTOM["tau"][2] == ("diamond",)
    assert all(I.CUSTOM[n][2] == tuple(I.MATERIALS) for n in I.CUSTOM if n != "tau")


def test_standin_table_matches_suite():
    """Every stand-in exists for its material; every "none" entry is absent."""
    for m, (folder, _, _) in I.MATERIALS.items():
        for t in I.STANDIN_TYPES:
            rel = I.standin_rel(m, t)
            pattern = "%s_%s.out*" % (m, t.lower())
            present = sorted((REPO_ROOT / I.SUITE / folder / t).glob(pattern))
            if t in I.NO_STANDIN[m]:
                assert rel is None and not present, (m, t, present)
            else:
                assert rel and (REPO_ROOT / I.SUITE / rel).is_file(), (m, t, rel)
                assert [p.name for p in present] == [rel.rsplit("/", 1)[1]], (m, t, present)
        assert I.standin_rel(m, "OPT3") == I.standin_rel(m, "OPT")
        assert I.standin_rel(m, "TAU") == I.standin_rel(m, "SP")
        if "ORBITALS" not in I.NO_STANDIN[m]:
            assert I.standin_data(REPO_ROOT, m, "ORBITALS"), m


def test_case_ids():
    cases = I.cases(Context(REPO_ROOT, None))
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)) == 73
    assert all(CASE_ID_RE.fullmatch(i) for i in ids)
    kinds = [I.file_kind(i) for i in ids]
    assert (kinds.count("template"), kinds.count("cif"), kinds.count("custom")) == (36, 16, 21)
    assert all(c.source == "repo" for c in cases)
    assert all(c.requires == (("ase",) if I.file_kind(c.id) == "cif" else ()) for c in cases)


def test_every_manifest_id_in_one_file():
    """The three test files' filters split the manifest's ids exactly."""
    path = manifest_path(16)
    if not path.exists():
        pytest.skip("no golden manifest %s" % path)
    ids = sorted(read_manifest(path))
    assert ids == sorted(c.id for c in I.cases(Context(REPO_ROOT, None)))
    split = {k: [i for i in ids if I.file_kind(i) == k] for k in ("template", "cif", "custom")}
    assert sorted(sum(split.values(), [])) == ids
