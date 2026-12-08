"""UX-5 §1.1-§1.2: the registry's code categories and product names in ``mace codes`` and ``setup/codes``.

1. ``mace codes --json`` rows end with ``product_name``, ``category``, ``category_label`` and ``scope``
   (appended columns; strings, ``—`` when empty, as every other column).
2. The text form prints one heading per category with a listed code, in ``CATEGORIES`` order, and each
   code under it as ``<product name> (<name>[, <scope>]): <status>``; categories without a listed code
   (machine-learned potentials, semiempirical: hidden codes) print no heading; development fakes come
   last under ``Other codes``.
3. The same through ``mace_cli codes`` (a subprocess with its own cwd and site file).
4. ``setup/codes`` rows carry the same four keys (``scope`` as a list).
5. ``mace site`` (show) prints QE's and LAMMPS's site keys after CRYSTAL's lines (UX-5 §1.8).

Every expected text is copied from the UX-5 brief §1.1-§1.2 (round 52 Q1 (a) headings, Q2 (a) full names).
"""
import json
import subprocess
import sys

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import MACE_CLI, REPO_ROOT, mace_env
from mace import codes

DASH = "—"
# UX-5 §1.1: (name, product name, category, heading, scope as listed)
EXPECTED = [
    ("crystal", "CRYSTAL23", "gto", "Gaussian-type orbitals (DFT/HF)", DASH),     # FIX-W20 b41 (provisional)
    ("qe", "Quantum ESPRESSO", "pw", "Plane waves (DFT)", DASH),
    ("lammps", "LAMMPS", "ff", "Classical force fields (MD)", DASH),
]
# UX-5 §1.2: the head line of each code (its methods in words since UXR2-x row 4)
HEAD_LINES = {"crystal": "  CRYSTAL23 (crystal): DFT, Hartree-Fock", "qe": "  Quantum ESPRESSO (qe): DFT",
              "lammps": "  LAMMPS (lammps): force fields"}
HIDDEN_HEADINGS = ("Machine-learned potentials", "Semiempirical (xTB)")


@pytest.fixture
def own_site(monkeypatch, tmp_path):
    monkeypatch.setenv("MACE_SITE_CONFIG", str(tmp_path / "site.toml"))
    return tmp_path


def test_json_rows_end_with_the_four_category_keys(own_site, capsys):
    from mace.codes import listing
    keys = [c.key for c in listing.COLUMNS]
    assert keys[-4:] == ["product_name", "category", "category_label", "scope"]
    listed = {r["name"]: r for r in listing.rows()}
    for name, product, category, heading, scope in EXPECTED:
        row = listed[name]
        assert (row["product_name"], row["category"], row["category_label"], row["scope"]) == \
            (product, category, heading, scope), row
        assert row["label"] == codes.entry(name).label             # the short name is unchanged
    assert listing.main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [r["category_label"] for r in data["codes"] if r["name"] in listed] == [r["category_label"]
                                                                                 for r in listed.values()]


def _lines(out):
    return out.splitlines()


def test_text_is_grouped_by_category(own_site):
    from mace.codes import listing
    listed = listing.rows()
    lines = _lines(listing.text(listed))
    assert lines[0] == "Calculation codes in this installation"
    headings = [h for _, _, _, h, _ in EXPECTED]
    at = [lines.index(h) for h in headings]
    assert at == sorted(at), lines                                # CATEGORIES order
    for (name, _, _, heading, _), i in zip(EXPECTED, at):
        assert lines[i - 1] == "" and lines[i + 1] == HEAD_LINES[name], lines[i - 1:i + 2]
    for h in HIDDEN_HEADINGS + ("Other codes",):
        assert h not in lines
    # the reference version printed once per code, under its head line
    assert sum(ln.startswith("    Reference: ") for ln in lines) == len(listed)
    for word in ("product name", "category heading", "    scope", "    label"):
        assert not any(ln.startswith("    " + word.strip()) for ln in lines), word


def test_development_fakes_come_last_under_other_codes(own_site, dev_fakes):
    from mace.codes import listing
    lines = _lines(listing.text(listing.rows()))
    other = lines.index("Other codes")
    assert other > lines.index("Classical force fields (MD)")
    assert lines[other + 1] == "  FAKE (fake): " + listing.DEV_STATUS
    row = next(r for r in listing.rows() if r["name"] == "fake")
    assert (row["product_name"], row["category"], row["category_label"], row["scope"]) == ("FAKE", DASH, DASH, DASH)


def test_mace_cli_codes_prints_the_grouped_text_and_json(tmp_path):
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_VERSION_PROBE="0")
    env.pop("MACE_DEV_FAKE_CODES", None)

    def run(*args):
        p = subprocess.run([sys.executable, str(MACE_CLI), *args], cwd=str(tmp_path), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        assert p.returncode == 0, p.stderr
        return p.stdout

    data = json.loads(run("codes", "--json"))
    rows = {r["name"]: r for r in data["codes"]}
    assert [n for n in rows if n in HEAD_LINES] == [n for n, *_ in EXPECTED]
    for name, product, category, heading, scope in EXPECTED:
        assert (rows[name]["product_name"], rows[name]["category"], rows[name]["category_label"],
                rows[name]["scope"]) == (product, category, heading, scope)
    lines = _lines(run("codes"))
    for name, _, _, heading, _ in EXPECTED:
        i = lines.index(heading)
        assert lines[i + 1] == HEAD_LINES[name], lines[i:i + 2]
    assert not set(HIDDEN_HEADINGS) & set(lines)


def test_setup_codes_rows_carry_the_category_keys():
    from mace.gui import server
    r = server._setup_codes()
    rows = {c["name"]: c for c in r["codes"]}
    for name, product, category, heading, scope in EXPECTED:
        assert (rows[name]["product_name"], rows[name]["category"], rows[name]["category_label"],
                rows[name]["scope"]) == (product, category, heading, [] if scope == DASH else [scope]), rows[name]
        assert rows[name]["label"] == codes.entry(name).label


# --- 5: mace site show (UX-5 §1.8): QE's and LAMMPS's keys after CRYSTAL's, in the same format -------------
def test_site_show_lists_qe_and_lammps_keys_after_crystal(tmp_path):
    pp = tmp_path / "pp"
    cfg = tmp_path / "site.toml"
    cfg.write_text('[qe]\npseudo_dir = "%s"\n\n[lammps]\nthreads = 2\n' % pp)
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(cfg), PATH="/usr/bin:/bin")

    def site(*args):
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "site", *args], cwd=str(tmp_path), env=env,
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180)
        assert p.returncode == 0, p.stdout + p.stderr
        return p.stdout

    lines = _lines(site())
    crystal = next(i for i, ln in enumerate(lines) if ln.startswith("  CRYSTAL:     "))
    qe = next(i for i, ln in enumerate(lines) if ln.startswith("  QE:          "))
    lammps = next(i for i, ln in enumerate(lines) if ln.startswith("  LAMMPS:      "))
    assert crystal < qe < lammps, lines
    assert lines[qe].startswith("  QE:          pw.x from "), lines[qe]
    qe_keys = lines[qe + 1:lammps]
    assert all(ln.startswith("               [") for ln in qe_keys), qe_keys
    # every key of QE's own table and its [modules] key, once (mace/codes/qe/runtime.py SITE_KEYS)
    assert sorted(ln.split()[0] + " " + ln.split()[1] for ln in qe_keys) == sorted(
        ["[modules] qe"] + ["[qe] " + k for k in ("pw", "bin_dir", "pseudo_root", "pseudo_dir", "default_pseudo_family",
                                                  "threads", "pools")])
    mine = next(ln for ln in qe_keys if "[qe] pseudo_dir" in ln)
    assert mine.split() == ["[qe]", "pseudo_dir", str(pp), "(site.toml:", "%s)" % cfg], mine
    assert next(ln for ln in qe_keys if "[qe] pools" in ln).split()[2:] == ["auto", "(built-in)"]
    lammps_keys = [ln for ln in lines[lammps + 1:] if ln.startswith("               [")]
    assert next(ln for ln in lammps_keys if "[lammps] threads" in ln).split()[2:] == ["2", "(site.toml:", "%s)" % cfg]
    data = json.loads(site("--json"))
    assert [c["code"] for c in data["codes"]] == ["qe", "lammps"]
    assert {k["key"]: k["value"] for k in data["codes"][0]["keys"]}["[qe] pseudo_dir"] == str(pp)
