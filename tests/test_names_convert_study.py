"""A magnetic study written from another source structure into a taken folder (NAMES-d2 row 4; N-32).

Before (MAG-SPEC §5.2 as MAG-b built it): `A/NiO.cif` written as a study into `setup/` made `setup/NiO/`; `B/NiO.cif`,
another structure, written into the same target made `setup/NiO-2/` with its files on the stem `NiO` and the study's
material `NiO`: two structures, one material. Now a study from another source (another sha256) takes the name
`mace.core.names` gives the two sources (`NiO_B`): its folder and its files' stem, and the study's material. The
same source written for another code, or with other moment sizes, is still `NiO-2/` on the stem `NiO` (one material).

In process, as MAG-b's own tests write studies (`tests/test_mag_b_study.py`).
"""
import json
from pathlib import Path

import pytest

from test_mag_b_study import NIO_CIF, nio_file, read

pytest.importorskip("spglib", reason="the orderings are searched with spglib")


def _two(tmp_path):
    (tmp_path / "A").mkdir()
    a = nio_file(tmp_path / "A")
    b = tmp_path / "B" / "NiO.cif"
    b.parent.mkdir(parents=True)
    b.write_text(NIO_CIF.replace("4.17", "4.20"), encoding="utf-8")
    return a, b


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


def test_another_source_structure_is_another_folder_stem_and_material(tmp_path):
    from mace.database.materials import create_material_id_from_file
    from mace.magnetic import study
    a, b = _two(tmp_path)
    target = tmp_path / "setup"
    for src in (a, b):
        st = study.plan(read(src), study.Request(order="ferromagnetic"), code="crystal", source=src)
        study.write(st, study.pick(st), target, name="NiO")
    assert _tree(target) == ["NiO/FM/NiO.mcif", "NiO/magnetic_orderings.json",
                             "NiO_B/FM/NiO_B.mcif", "NiO_B/magnetic_orderings.json"]
    second = json.loads((target / "NiO_B" / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert second["material"] == "NiO_B" and second["orderings"][0]["structure"] == "FM/NiO_B.mcif"
    assert create_material_id_from_file(str(target / "NiO_B" / "FM" / "NiO_B.mcif")) == "NiO_B"
    found = {p.parent.parent.name: study.find(str(p))[0]["material"] for p in target.rglob("*.mcif")}
    assert found == {"NiO": "NiO", "NiO_B": "NiO_B"}
    # the second source written again: its own study, nothing new
    st = study.plan(read(b), study.Request(order="ferromagnetic"), code="crystal", source=b)
    with pytest.raises(study.Exists):
        study.write(st, study.pick(st), target, name="NiO")
    assert len(_tree(target)) == 4


def test_the_same_source_for_another_code_keeps_the_name(tmp_path):
    from mace.magnetic import study
    a, _ = _two(tmp_path)
    target = tmp_path / "setup"
    for code in ("crystal", "qe"):
        st = study.plan(read(a), study.Request(order="ferromagnetic"), code=code, source=a)
        study.write(st, study.pick(st), target, name="NiO")
    assert _tree(target) == ["NiO-2/FM/NiO.mcif", "NiO-2/magnetic_orderings.json",
                             "NiO/FM/NiO.mcif", "NiO/magnetic_orderings.json"]
    assert {json.loads((target / f / study.STUDY_FILE).read_text(encoding="utf-8"))["material"]
            for f in ("NiO", "NiO-2")} == {"NiO"}
