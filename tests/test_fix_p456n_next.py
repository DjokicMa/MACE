"""FIX-P456n part 2, decision 5 (F456-173): ``mace next --code crystal`` after a QE or LAMMPS run reads the deck's
settings from ``--options-file`` (mace convert's options) or ``--config-file`` (an opt2d12 configuration, as a
workflow step's ``settings_file``) through the one mapping (``handoff_in.step_settings``), and refuses every word it
does not read (rc 2), never ignoring it.

Every case runs ``mace_cli next`` as a subprocess on the dev-node smoke's recorded runs
(``tests/data/mixed/smoke-water``: the QE water relaxation, the LAMMPS water MD) and on the example suite's diamond OPT
for the CRYSTAL-after-CRYSTAL route (``mace next`` hands it to opt2d12). Values asserted are the CRYSTAL23 manual's
keyword forms (page beside each; V2); the opt2d12 deck is the parity guard.
"""
import json
import shutil

from helpers import REPO_ROOT, run_mace
from test_fix_p456k_routes import SMOKE, SUITE, _ase, _env, _folder, _next, _water

LAMMPS_MD = "water_md_lmp_nvt298p15K_UFF4MOF"
CFG_SP = {"calculation_type": "SP", "functional": "PBE0", "basis_set": "STO-3G", "basis_set_type": "INTERNAL",
          "dft_grid": "XXLGRID", "scf_modifications": {"MAXCYCLE": 345}}


def _lines(deck):
    return [ln.strip() for ln in deck.read_text().splitlines()]


def _after(lines, keyword, n=1):
    i = lines.index(keyword)
    return lines[i + 1:i + 1 + n]


def _dft(lines):
    i = lines.index("DFT")
    return lines[i + 1:lines.index("ENDDFT", i)]


def _lammps(tmp_path):
    d = tmp_path / "md"
    d.mkdir()
    for f in SMOKE.glob(LAMMPS_MD + "*"):
        shutil.copyfile(f, d / f.name)
    return d / (LAMMPS_MD + ".log")


def _file(tmp_path, name, doc):
    (tmp_path / name).write_text(json.dumps(doc))
    return tmp_path / name


def test_the_options_file_sets_the_basis_set(tmp_path):
    # the case k1's refusal stood for (N2-OPTIONS-FILE-KEYS): mace convert's basis_set reaches the deck, manual p. 29
    _ase()
    r, (deck,) = _next(tmp_path, "--options-file", _file(tmp_path, "b.json", {"basis_set": "STO-3G"}), _water(tmp_path))
    assert r.returncode == 0, r.stderr
    assert _after(_lines(deck), "BASISSET") == ["STO-3G"]


def test_the_options_file_in_the_converters_names(tmp_path):
    # cif2d12's own names, as mace convert --options-file reads them: PBE0 as written (no D3, manual p. 135),
    # XXLGRID (p. 145), MAXCYCLE 345 (p. 119), TOLINTEG / TOLDEE (p. 130)
    _ase()
    doc = {"dft_functional": "PBE0", "dft_grid": "XXLGRID", "scf_maxcycle": 345,
           "tolerances": {"TOLINTEG": "9 9 9 9 30", "TOLDEE": 11}}
    r, (deck,) = _next(tmp_path, "--options-file", _file(tmp_path, "o.json", doc), _water(tmp_path))
    assert r.returncode == 0, r.stderr
    lines = _lines(deck)
    assert "PBE0" in _dft(lines) and "XXLGRID" in _dft(lines) and "DFTD3" not in lines
    assert _after(lines, "MAXCYCLE") == ["345"]
    assert _after(lines, "TOLINTEG") == ["9 9 9 9 30"] and _after(lines, "TOLDEE") == ["11"]


def test_a_flag_wins_over_the_options_file(tmp_path):
    # k1's rule kept: the file's AUTO, the flag's NONE (every atom: the committed run deck's geometry lines 2-7)
    _ase()
    doc = {"low_dim_symmetry": "AUTO", "basis_set": "STO-3G"}
    r, (deck,) = _next(tmp_path, "--options-file", _file(tmp_path, "f.json", doc), "--low-dim-symmetry", "none",
                       _water(tmp_path))
    assert r.returncode == 0, r.stderr
    assert deck.read_text().splitlines()[1:7] == (SMOKE / "water_sp.d12").read_text().splitlines()[1:7]
    assert _after(_lines(deck), "BASISSET") == ["STO-3G"]


def test_the_config_file_after_qe_and_after_lammps(tmp_path):
    # an opt2d12 configuration (the workflow's settings_file form): the file's PBE0 as written, STO-3G, XXLGRID, 345;
    # the banner names the method the deck writes (the check and the run agree)
    _ase()
    cfg = _file(tmp_path, "c.json", CFG_SP)
    for parent, out in ((_water(tmp_path), "q"), (_lammps(tmp_path), "l")):
        r, (deck,) = _next(tmp_path, "--config-file", cfg, parent, out=out)
        assert r.returncode == 0, r.stderr
        lines = _lines(deck)
        assert "PBE0" in _dft(lines) and "XXLGRID" in _dft(lines) and "DFTD3" not in lines
        assert _after(lines, "BASISSET") == ["STO-3G"] and _after(lines, "MAXCYCLE") == ["345"]
        if out == "q":                      # a LAMMPS run has no method to match ("not carried: method")
            assert "PBE0" in r.stdout


def test_one_settings_file(tmp_path):
    _ase()
    r, decks = _next(tmp_path, "--config-file", _file(tmp_path, "c.json", CFG_SP), "--options-file",
                     _file(tmp_path, "o.json", {"basis_set": "STO-3G"}), _water(tmp_path))
    assert r.returncode == 2 and not decks, r.stderr
    from mace.codes.next import TWO_SETTINGS_FILES
    assert TWO_SETTINGS_FILES in r.stderr


def test_an_unknown_flag_is_refused_after_qe_and_after_lammps(tmp_path):
    _ase()
    for parent, label, out in ((_water(tmp_path), "QE", "q"), (_lammps(tmp_path), "LAMMPS", "l")):
        r, decks = _next(tmp_path, "--no-such-flag", "7", parent, out=out)
        assert r.returncode == 2 and not decks, r.stderr
        from mace.codes.next import NOT_READ_HERE
        assert NOT_READ_HERE.format(parent=label, words="--no-such-flag 7") in r.stderr


def test_a_config_file_setting_the_deck_cannot_take_is_refused(tmp_path):
    _ase()
    r, decks = _next(tmp_path, "--config-file", _file(tmp_path, "c.json", dict(CFG_SP, calculation_type="OPT")),
                     _water(tmp_path))
    assert r.returncode == 2 and not decks, r.stderr
    from mace.codes.crystal.handoff_in import FILE_KIND
    assert "--config-file c.json: calculation_type: " + FILE_KIND.format(a="an OPT", kind="SP") in r.stderr


def test_the_crystal_after_crystal_route_is_unchanged(tmp_path):
    # handed to opt2d12 as before: its --config-file reaches the deck (BASISSET STO-3G, PBE0, XXLGRID, 345), an
    # unknown flag is opt2d12's own error
    _ase()
    run = _folder(SUITE / "2-dense-3d" / "diamond" / "OPT", tmp_path / "d") / "diamond_opt.out"
    cfg = _file(tmp_path, "c.json", CFG_SP)
    r = run_mace("next", str(run), "--calc-type", "SP", "--batch", "--config-file", str(cfg), cwd=run.parent,
                 env=_env(tmp_path), timeout=600)
    assert r.returncode == 0, r.stderr
    (deck,) = [d for d in run.parent.glob("*.d12") if d.name != "diamond_opt.d12"]
    lines = _lines(deck)
    assert "PBE0" in _dft(lines) and "XXLGRID" in _dft(lines)
    assert _after(lines, "BASISSET") == ["STO-3G"] and _after(lines, "MAXCYCLE") == ["345"]
    r = run_mace("next", str(run), "--calc-type", "SP", "--batch", "--no-such-flag", "7", cwd=run.parent,
                 env=_env(tmp_path), timeout=600)
    assert r.returncode == 2 and "unrecognized arguments: --no-such-flag 7" in r.stderr
