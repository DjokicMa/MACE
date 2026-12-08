"""mace.codes.qe.pseudo_files: the user-folder rule, the UPF header read and the manifest check.

No UPF file is committed: every file is synthetic text written into ``tmp_path``. The header lines
copy the PseudoDojo standard file ``Si/Si_std.upf`` of ``PseudoDojo/ONCVPSP-PBE-SR`` at commit
823b18f7701b6303e0e69114eaa645173f706600 (sha256 39822757f53f...c45282, the value in
``PQ_H0_REPORT.md`` §4), lines 69-92, which read (excerpt)::

    <PP_HEADER
    ...
    element="Si"
    pseudo_type="NC"
    ...
    z_valence="    4.00"
    ...
    number_of_proj="6"/>

so the attribute names ``z_valence`` and ``pseudo_type`` and the padded value are the real format.
"""
import ast
import hashlib
import json
import sys

import pytest

from conftest import REPO_ROOT
from mace.codes.base import lint_reason
from mace.codes.qe import pseudo_files as pf
from mace.core.refusal import Refusal, RefusedError

MODULE = REPO_ROOT / "mace" / "codes" / "qe" / "pseudo_files.py"

# Si_std.upf lines 69-92 (see the module docstring), verbatim.
SI_HEADER = """<PP_HEADER
generated="Generated using ONCVPSP code by D. R. Hamann"
author="anonymous"
date="171031"
comment=""
element="Si"
pseudo_type="NC"
relativistic="scalar"
is_ultrasoft="F"
is_paw="F"
is_coulomb="F"
has_so="F"
has_wfc="F"
has_gipaw="F"
core_correction="T"
functional="PBE"
z_valence="    4.00"
total_psenergy="  -7.52024617228E+00"
rho_cutoff="   1.50900000000E+01"
l_max="2"
l_local="-1"
mesh_size="  1510"
number_of_wfc="2"
number_of_proj="6"/>
"""


def _upf(header, element="Si"):
    return '<UPF version="2.0.1">\n<PP_INFO>\n synthetic %s\n</PP_INFO>\n%s<PP_MESH>\n</PP_MESH>\n</UPF>\n' % (
        element, header)


def _write(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_text(text)
    return p


# --------------------------------------------------------------------------------------------- find
def test_find_one_file_per_element(tmp_path):
    _write(tmp_path, "Si_std.upf", _upf(SI_HEADER))
    _write(tmp_path, "O.pbe-n-kjpaw_psl.1.0.0.UPF", _upf(SI_HEADER.replace('"Si"', '"O"'), "O"))
    _write(tmp_path, "Fe-sp.upf", "x")
    _write(tmp_path, "README.txt", "not a pseudopotential")
    found, refusals = pf.find(tmp_path, ["Si", "O", "Fe"])
    assert refusals == ()
    assert found == {"Si": tmp_path / "Si_std.upf", "O": tmp_path / "O.pbe-n-kjpaw_psl.1.0.0.UPF",
                     "Fe": tmp_path / "Fe-sp.upf"}


def test_find_names_every_missing_and_doubled_element_in_one_pass(tmp_path):
    _write(tmp_path, "Si.upf", "a")
    _write(tmp_path, "Si_std.UPF", "b")
    _write(tmp_path, "Ni.upf", "c")
    found, refusals = pf.find(tmp_path, ["Si", "Fe", "Ni", "O", "Fe"])
    assert found == {"Ni": tmp_path / "Ni.upf"}
    assert [r.reason for r in refusals] == [
        "the user pseudopotential folder holds more than one file for Si: keep one",
        "the user pseudopotential folder has no pseudopotential for Fe",
        "the user pseudopotential folder has no pseudopotential for O",
    ]
    assert [r.value for r in refusals] == ["Si", "Fe", "O"]
    assert all(isinstance(r, Refusal) and r.code == "qe" and r.category == "model" for r in refusals)


def test_find_rule_edges(tmp_path):
    # the suffix is upf or UPF only; the element is case-sensitive and must end at . _ - or the suffix
    for name in ("F.Upf", "F.upf.bak", "f.upf", "Fe.upf", "FX.upf"):
        _write(tmp_path, name, "x")
    (tmp_path / "F_dir.upf").mkdir()                     # a folder is not a file
    found, refusals = pf.find(tmp_path, ["F"])
    assert found == {} and [r.value for r in refusals] == ["F"]
    _write(tmp_path, "F.UPF", "x")
    found, refusals = pf.find(tmp_path, ["F", "Fe"])
    assert found == {"F": tmp_path / "F.UPF", "Fe": tmp_path / "Fe.upf"} and refusals == ()


def test_find_missing_folder_and_bad_elements(tmp_path):
    found, refusals = pf.find(tmp_path / "absent", ["Si", "O"], label="PseudoDojo NC SR PBE v0.4")
    assert found == {}
    assert [r.reason for r in refusals] == ["PseudoDojo NC SR PBE v0.4 has no pseudopotential for Si",
                                            "PseudoDojo NC SR PBE v0.4 has no pseudopotential for O"]
    for bad in ("si", "", "Sii4", 14, None):
        with pytest.raises(ValueError):
            pf.find(tmp_path, [bad])


# ----------------------------------------------------------------------------------------- describe
def test_describe_reads_sha256_z_valence_and_pseudo_type(tmp_path):
    p = _write(tmp_path, "Si_std.upf", _upf(SI_HEADER))
    us = _write(tmp_path, "O.us.UPF", _upf(SI_HEADER.replace('pseudo_type="NC"', "pseudo_type='US'")
                                           .replace('"    4.00"', '"6.000000000000000E+00"'), "O"))
    got = pf.describe({"Si": p, "O": us}, source="user")
    si = got["Si"]
    assert si == pf.PseudoFile(element="Si", file="Si_std.upf", path=p,
                               sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                               z_valence=4.0,           # z_valence="    4.00" (Si_std.upf:85)
                               pseudo_type="NC",        # pseudo_type="NC" (Si_std.upf:75)
                               source="user")
    assert got["O"].z_valence == 6.0 and got["O"].pseudo_type == "US"
    with pytest.raises(AttributeError):
        si.z_valence = 3.0                               # frozen


def test_describe_without_pseudo_type_records_none(tmp_path):
    p = _write(tmp_path, "Si.upf", _upf(SI_HEADER.replace('pseudo_type="NC"\n', "")))
    assert pf.describe({"Si": p}, source="user")["Si"].pseudo_type is None


def test_describe_refuses_every_unreadable_z_valence_r26(tmp_path):
    files = {
        "Si": _write(tmp_path, "Si.upf", _upf(SI_HEADER.replace('z_valence="    4.00"\n', ""))),
        "O": _write(tmp_path, "O.upf", _upf(SI_HEADER.replace('"    4.00"', '"four"'), "O")),
        "C": _write(tmp_path, "C.upf", _upf(SI_HEADER.replace('"    4.00"', '"0.0"'), "C")),
        # UPF v1: the valence is a text line, not an attribute; not read, refused
        "N": _write(tmp_path, "N.UPF", "<PP_HEADER>\n   0                   Version Number\n"
                                       "  5.00000000000      Z valence\n</PP_HEADER>\n"),
    }
    files["Ni"] = _write(tmp_path, "Ni.upf", _upf(SI_HEADER.replace('"Si"', '"Ni"')))
    with pytest.raises(RefusedError) as exc:
        pf.describe(files, source="user")
    assert [r.reason for r in exc.value.refusals] == [
        "the pseudopotential file Si.upf gives no z_valence in its PP_HEADER",
        "the pseudopotential file O.upf gives no z_valence in its PP_HEADER",
        "the pseudopotential file C.upf gives no z_valence in its PP_HEADER",
        "the pseudopotential file N.UPF gives no z_valence in its PP_HEADER",
    ]
    with pytest.raises(ValueError):
        pf.describe({"Ni": files["Ni"]}, source="")


# ------------------------------------------------------------------------------------ from_manifest
def _family(tmp_path, elements=("Si", "O")):
    root = tmp_path / "pseudodojo-nc-sr-pbe-0.4" / "0.4.1"
    table = {}
    for el in elements:
        p = _write(root, "%s_std.upf" % el, _upf(SI_HEADER.replace('"Si"', '"%s"' % el), el))
        table[el] = {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "z_valence": 4.0,
                     "hints": [37, 41, 45]}
    manifest = tmp_path / "pseudodojo-nc-sr-pbe-0.4.json"
    manifest.write_text(json.dumps({"family": "pseudodojo-nc-sr-pbe-0.4", "version": "0.4.1", "xc": "PBE",
                                    "elements": table}))
    return manifest, root, table


def test_from_manifest_checks_and_describes(tmp_path):
    manifest, root, table = _family(tmp_path)
    got = pf.from_manifest(manifest, root, ["Si", "O"])
    assert set(got) == {"Si", "O"}
    assert got["O"].source == "pseudodojo-nc-sr-pbe-0.4" and got["O"].file == "O_std.upf"
    assert got["O"].sha256 == table["O"]["sha256"] and got["O"].z_valence == 4.0
    assert got["O"].pseudo_type == "NC"


def test_from_manifest_refuses_a_sha256_mismatch_and_a_missing_element(tmp_path):
    manifest, root, _ = _family(tmp_path)
    with open(root / "O_std.upf", "a") as fh:
        fh.write("tampered\n")
    with pytest.raises(RefusedError) as exc:
        pf.from_manifest(manifest, root, ["Si", "O", "Fe"])
    assert [r.reason for r in exc.value.refusals] == [pf.R10, "pseudodojo-nc-sr-pbe-0.4 has no pseudopotential for Fe"]
    assert [r.value for r in exc.value.refusals] == ["O", "Fe"]


def test_from_manifest_refuses_a_missing_file_and_a_path_outside_the_root(tmp_path):
    manifest, root, table = _family(tmp_path)
    (root / "Si_std.upf").unlink()
    outside = _write(tmp_path, "evil.upf", _upf(SI_HEADER))
    data = json.loads(manifest.read_text())
    data["elements"]["O"] = {"file": "../../evil.upf", "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                             "z_valence": 4.0}
    manifest.write_text(json.dumps(data))
    with pytest.raises(RefusedError) as exc:
        pf.from_manifest(manifest, root, ["Si", "O"], label="PseudoDojo NC SR PBE v0.4")
    assert [r.reason for r in exc.value.refusals] == [pf.R10, pf.R10]


def test_from_manifest_without_a_manifest_is_r10(tmp_path):
    for manifest in (tmp_path / "absent.json", _write(tmp_path, "broken.json", "{not json"),
                     _write(tmp_path, "nofamily.json", json.dumps({"elements": {}}))):
        with pytest.raises(RefusedError) as exc:
            pf.from_manifest(manifest, tmp_path, ["Si"])
        assert [r.reason for r in exc.value.refusals] == [
            "no Quantum ESPRESSO pseudopotential family is available: MACE's bundled families failed their checksum; "
            "reinstall MACE, or set pseudo_dir in the qe table of site.toml"]


def test_from_manifest_takes_z_valence_from_the_header_when_the_manifest_has_none(tmp_path):
    manifest, root, _ = _family(tmp_path, ("Si",))
    data = json.loads(manifest.read_text())
    del data["elements"]["Si"]["z_valence"]
    manifest.write_text(json.dumps(data))
    assert pf.from_manifest(manifest, root, ["Si"])["Si"].z_valence == 4.0


# -------------------------------------------------------------------------------------- R-1, imports
def test_every_reason_passes_lint_reason():
    long_label = "PseudoDojo NC SR PBEsol v0.4 (default, standard accuracy)"
    texts = [pf.R10, pf.R11.format(label=pf.USER_LABEL, element="Uuo"),
             pf.R11.format(label=long_label, element="Fe"), pf.R12.format(element="Fe"),
             pf.R26.format(file="Fe.pbe-spn-kjpaw_psl.1.0.0-rrkjus-standard-accuracy-0.4.1.UPF")]
    for text in texts:
        assert lint_reason(text) == [], (text, lint_reason(text))


def test_module_imports_stdlib_and_core_refusal_only():
    tree = ast.parse(MODULE.read_text())
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative import (mace.codes.qe has no __init__ at this base)"
            names = [node.module]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in stdlib or name == "mace.core.refusal", name
