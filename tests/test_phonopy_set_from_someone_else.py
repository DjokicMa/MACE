"""A phonopy displacement set can come with a folder from anyone: its YAML file is read as plain data only, and the
analysis writes through no symbolic link. (Needs phonopy.)"""
import shutil

import pytest

pytest.importorskip("phonopy")

from mace.phonopy_bridge import cli  # noqa: E402
from mace.phonopy_bridge import collect as C  # noqa: E402
from conftest import phonopy_set  # noqa: E402
from test_phonopy_collect import _setup  # noqa: E402

CALLED = []


def mark(*_):
    """What the file names: phonopy's own loader calls it."""
    CALLED.append(1)
    return 1


ROUTES = ["mace analyze phonopy", "--check", "the last job's end"]


def analyze(route, d, man):
    if route == "the last job's end":
        return cli.analyze_when_complete(str(d), man["jobs"][-1])
    from mace.analysis.cli import main
    return main(["phonopy", str(d), "--band", "none", *(["--check"] if route == "--check" else [])])


@pytest.mark.parametrize("route", ROUTES)
def test_a_set_that_is_more_than_plain_data_is_refused(tmp_path, monkeypatch, capsys, route):
    d, man = _setup(tmp_path, monkeypatch)
    f = d / C.DISP_YAML
    f.write_text(f.read_text() + f"\nmore: !!python/object/apply:{__name__}.mark []\n")
    CALLED.clear()
    assert analyze(route, d, man) == 1
    said = capsys.readouterr().err
    assert not CALLED and "phonopy_disp.yaml is not plain data" in said and not (d / "FORCE_SETS").exists(), said


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("holds", ["displacements", "forces", "NAC data"])
def test_a_set_that_phonopy_wrote_is_read(tmp_path, monkeypatch, holds, route):
    """Also one that phonopy saved with the forces, or with Born charges and a dielectric tensor, in the file."""
    import numpy as np
    d, man = _setup(tmp_path, monkeypatch)
    if holds != "displacements":
        ph = C.load_set(d)
        if holds == "forces":
            assert C.collect(d, band=None, log=lambda *a: None).files
            shutil.copy(d / "phonopy_params.yaml", d / C.DISP_YAML)
            (d / "FORCE_SETS").unlink()
            assert "forces:" in (d / C.DISP_YAML).read_text()
        else:
            n = len(ph.primitive)
            ph.nac_params = {"born": np.array([np.eye(3) * (-1) ** i for i in range(n)]), "dielectric": np.eye(3) * 2,
                             "factor": 14.4}
            ph.save(d / C.DISP_YAML)
            assert "born" in (d / C.DISP_YAML).read_text()
    assert analyze(route, d, man) == 0
    assert (d / "FORCE_SETS").exists() == (route != "--check")


@pytest.mark.parametrize("route", ["mace analyze phonopy", "the last job's end"])
@pytest.mark.parametrize("name", C.RESULT_FILES)
def test_the_analysis_writes_through_no_link(tmp_path, monkeypatch, capsys, name, route):
    d, man = _setup(tmp_path, monkeypatch)
    other = tmp_path / "other"
    other.write_text("mine\n")
    (d / name).symlink_to(other)
    before = sorted(p.name for p in d.iterdir())
    if name == "FORCE_SETS" and route == "the last job's end":
        assert analyze(route, d, man) is None               # (an analyzed set is left alone)
    else:
        assert analyze(route, d, man) == 1
        assert f"{name} is a symbolic link; not overwritten" in capsys.readouterr().err
    assert other.read_text() == "mine\n" and sorted(p.name for p in d.iterdir()) == before


@pytest.mark.parametrize("name", ["", "phonopy_disp.yaml", "mace_phonopy.json", "CRY_SYM", ".ext", ".d12"])
def test_a_set_is_written_through_no_link(tmp_path, monkeypatch, capsys, name):
    d, man = _setup(tmp_path, monkeypatch, outputs=False)
    shutil.rmtree(d)
    other = tmp_path / "other"
    if name:
        d.mkdir()
        other.write_text("mine\n")
        (d / (man["jobs"][-1] + name if name[0] == "." else name)).symlink_to(other)
    else:
        other.mkdir()
        d.symlink_to(other)
    capsys.readouterr()
    ok, _ = phonopy_set(tmp_path, dim="4 4 4", force=True)
    said = capsys.readouterr()
    assert not ok and "is a symbolic link; not overwritten" in said.out + said.err, said
    assert (other.read_text() == "mine\n" and len(list(d.iterdir())) == 1) if name else not list(other.iterdir())
