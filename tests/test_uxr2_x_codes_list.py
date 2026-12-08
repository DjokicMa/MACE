"""``mace codes``: each code in a user's words, and ``--json`` with typed values (``mace.codes.list/2``).

The text said "CRYSTAL23 (crystal): available", "calculation kinds", "method classes", "domain" and "facets" (registry
words), and wrapped at a fixed 100 columns. Each code now reads, under its category heading,

    CRYSTAL23 (crystal): DFT, Hartree-Fock
      Installed: ...
      Reference: 23 v1.0.1
      Runs: OPT, SP, ... on 0D to 3D structures

wrapped for the terminal only (``ui.wrap``; a pipe gets the lines whole). ``--json`` keeps every key of
``mace.codes.list/1`` with its string value (the readers of today) and adds the typed values under new keys: lists
for lists, ``null`` for none.
"""
import json

from mace import codes

from test_cli_code_qe import child_env, mace

OLD_KEYS = ("name", "label", "status", "reference", "installed", "calc_kinds", "method_classes", "periodicity",
            "domain", "facets", "product_name", "category", "category_label", "scope")


def _env(tmp_path, **extra):
    return child_env(tmp_path, MACE_VERSION_PROBE="0", MACE_MODULES_NO_PROFILE="1", **extra)


def test_text_in_a_users_words(tmp_path):
    from mace.codes import listing, versions
    r = mace(_env(tmp_path), "codes", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "Calculation codes in this installation"
    heads = {"crystal": "  CRYSTAL23 (crystal): DFT, Hartree-Fock",
             "qe": "  Quantum ESPRESSO (qe): DFT",
             "lammps": "  LAMMPS (lammps): force fields"}
    for name, head in heads.items():
        i = lines.index(head)
        assert lines[i - 1] == codes.category_label(codes.entry(name).category)     # under its category heading
        backend = codes.get(name)
        kinds = listing.calc_kinds(backend)
        assert lines[i + 1] == "    Installed: " + versions.installed_text(name), lines[i:i + 4]
        assert lines[i + 2] == "    Reference: " + backend.capabilities.versions.reference
        assert lines[i + 3].startswith("    Runs: " + kinds[0] + ", ") and \
            lines[i + 3].endswith(" on 0D to 3D structures"), lines[i + 3]
    assert lines.index(heads["crystal"]) < lines.index(heads["qe"]) < lines.index(heads["lammps"])
    text = r.stdout
    for word in ("available", "facets", "domain", "method classes", "calculation kinds", "periodicity", "yet"):
        assert word not in text, word


def test_piped_lines_are_not_cut(tmp_path):
    out = [mace(_env(tmp_path, COLUMNS=c), "codes", cwd=tmp_path).stdout for c in ("40", "200")]
    assert out[0] == out[1]
    runs = [ln for ln in out[0].splitlines() if ln.startswith("    Runs: OPT, SP, FREQ")]
    assert len(runs) == 1 and len(runs[0]) > 100, runs        # CRYSTAL's whole list on one line


def test_json_keeps_the_old_keys_and_adds_typed_ones(tmp_path):
    from mace.codes import listing
    r = mace(_env(tmp_path), "codes", "--json", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["schema"] == "mace.codes.list/2"
    rows = {c["name"]: c for c in data["codes"]}
    for name, row in rows.items():
        for k in OLD_KEYS:                                   # the keys of /1, strings as before
            assert isinstance(row[k], str) and row[k], (name, k)
    cry = rows["crystal"]
    backend = codes.get("crystal")
    assert cry["calc_types"] == listing.calc_kinds(backend) and cry["calc_kinds"] == ", ".join(cry["calc_types"])
    assert cry["methods"] == ["dft", "hf"] and cry["method_classes"] == "dft, hf"
    assert cry["dimensions"] == [0, 1, 2, 3]
    assert cry["reference_version"] == "23 v1.0.1" == cry["reference"]
    assert cry["installed_version"] is None                  # no record: null, the text form says why
    assert cry["loads"] is True and cry["unavailable_reason"] is None
    assert cry["scopes"] == [] and cry["scope"] == "—"
    assert cry["category_heading"] == "Gaussian-type orbitals (DFT/HF)"
    assert rows["lammps"]["methods"] == ["forcefield"]
