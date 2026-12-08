"""Results views by property kind (SPEC §5.8; CODES §3 property_kinds vocabulary): the derived-property
registry's ``codes=`` filter, ``PROPERTY_KINDS``, ``VIEWS``/``views_for``, ``mace plotting``'s
``plot_kinds_for`` and the Properties tab's routes (``_code_of``, ``run_of``, ``run_view``). For CRYSTAL
nothing changes: its record declares no property kinds, so the tab and ``mace plotting`` choose by file
kind as before, and every definition keeps the default codes.

The recorded lists and the digest below were taken at the W12 base (refactor oracle): a new derived
property, or a new file in the example suite, updates them in the same commit."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fake_code import dev_fakes  # noqa: F401 (a fixture)
from helpers import REPO_ROOT
from mace import codes
from mace.gui import properties_routes as PR
from mace.plotting import registry as plot_registry
from mace.properties import registry

# properties_for(calc_type) of every calculation type at the W12 base (non-interactive); CRY-PROP-a's and -b's
# definitions added (V1-P456: COOP, XFAC, SPOLBP and CHARGE+POTENTIAL's two)
FOR = {
    "BAND": ["band_gap_character", "band_spin_splitting", "band_widths", "effective_masses", "energy_per_atom",
             "fermi_velocity", "run_info"],
    "CHARGE": ["energy_per_atom", "run_info"],
    "CHARGE+POTENTIAL": ["bader_charges", "cell_dipole", "difference_density", "energy_per_atom", "map_extrema",
                         "potential_profile", "run_info"],
    "COOP": ["bond_integrals", "energy_per_atom", "run_info"],
    "CPHF": ["adsorption_energy", "cohesive_energy", "dipole_moment", "energy_per_atom", "formation_energy",
             "mechanics_derived", "mulliken_summary", "packing_fraction", "reaction_energy", "run_info",
             "surface_energy"],
    "DOSS": ["band_edge_character", "carrier_concentration", "carrier_concentration_custom", "d_band_center",
             "dos_effective_mass", "energy_per_atom", "run_info", "sommerfeld_coefficient"],
    "ELASTIC": ["energy_per_atom", "mechanics_derived", "run_info"],
    "EOS": ["energy_per_atom", "mechanics_derived", "run_info"],
    "FREQ": ["adsorption_energy", "cohesive_energy", "dipole_moment", "energy_per_atom", "formation_energy",
             "mean_square_displacement", "mechanics_derived", "mulliken_summary", "packing_fraction",
             "phonon_debye_temperature", "phonon_sound_velocities", "reaction_energy", "run_info", "surface_energy",
             "thermodynamics_vs_temperature"],
    "MD": ["energy_per_atom", "run_info"],
    "OPT": ["adsorption_energy", "cohesive_energy", "dipole_moment", "energy_per_atom", "formation_energy",
            "magnetic_energy_vs_fm", "magnetic_order", "mulliken_summary", "packing_fraction", "reaction_energy",
            "run_info", "surface_energy"],
    "ORBITALS": ["energy_per_atom", "orbital_composition", "run_info"],
    "PHONOPY": ["energy_per_atom", "run_info"],
    "POTENTIAL": ["energy_per_atom", "run_info"],
    "QHA": ["energy_per_atom", "mechanics_derived", "run_info"],
    "SP": ["adsorption_energy", "cohesive_energy", "dipole_moment", "energy_per_atom", "formation_energy",
           "magnetic_energy_vs_fm", "magnetic_order", "mulliken_summary", "packing_fraction", "reaction_energy",
           "run_info", "surface_energy"],
    "SPOLBP": ["energy_per_atom", "polarization", "run_info"],
    "TAU": ["energy_per_atom", "run_info"],
    "TRANSPORT": ["energy_per_atom", "run_info"],
    "XFAC": ["diffraction", "energy_per_atom", "run_info"],
}
# properties_for(calc_type, interactive=True) at the W12 base (the other types: none)
FOR_INTERACTIVE = {"CPHF": ["reference_runs"], "FREQ": ["reference_runs"], "OPT": ["reference_runs"],
                   "SP": ["reference_runs", "relaxation_time_dpt"]}
# properties() at the W12 base, with CRY-PROP-a's and -b's five definitions (V1-P456)
ALL = ["adsorption_energy", "bader_charges", "band_edge_character", "band_gap_character", "band_spin_splitting",
       "band_widths", "bond_integrals", "carrier_concentration", "carrier_concentration_custom", "cell_dipole",
       "cohesive_energy", "d_band_center", "difference_density", "diffraction", "dipole_moment", "dos_effective_mass",
       "effective_masses", "energy_per_atom", "fermi_velocity", "formation_energy", "magnetic_energy_vs_fm",
       "magnetic_order", "map_extrema",
       "mean_square_displacement", "mechanics_derived", "mulliken_summary", "orbital_composition", "packing_fraction",
       "phonon_debye_temperature", "phonon_sound_velocities", "polarization", "potential_profile", "reaction_energy",
       "reference_runs", "relaxation_time_dpt", "run_info", "sommerfeld_coefficient", "surface_energy", "thermo",
       "thermodynamics_vs_temperature"]
# the definitions of another code's runs (PL-G: LAMMPS's MD averages): {name: (codes, calc types)}
# (MAG-g's two magnetic definitions are CRYSTAL's and Quantum ESPRESSO's: in FOR and here)
OTHER_CODES = {"thermo": (("lammps",), ("MD",)), "magnetic_energy_vs_fm": (("crystal", "qe"), ("SP", "OPT")),
               "magnetic_order": (("crystal", "qe"), ("SP", "OPT"))}
# detect.classify_file of every file of the example suite: sha256 of the JSON {"suite/<path>": kind value or null}
# (sort_keys). 229 files at the W12 base; 641 at the P456 fix round (class QX-RV, V1-FIX2-P456: the 229 with no kind
# changed, the 412 new by the registry's rules: the CRYSTAL property runs' outputs none, their fort.25 files coop or
# map, CUBE files cube, every CIF structure, QE, LAMMPS and Builder files otherwise none); 645 after fix round 2's
# recipe regenerations (four job.run.json files, water's H2Mg4O5_adsorbate.* for Mg4O5_adsorbate.*: all none)
CLASSIFY_SHA256 = "a0a558a14827f1ead92dd2252ff23e3d17b741c2976256858aa77437fa2e02ed"
CLASSIFY_FILES = 717


def _names(props):
    return [p.name for p in props]


class St:
    """The server state the routes use: the served folder and its path rules."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root_gen = 0
        self.test_hooks = False

    def resolve(self, rel, must_exist=True):
        t = (self.root / rel).resolve()
        if t != self.root and self.root not in t.parents:
            raise PermissionError("outside the served directory")
        if must_exist and not t.exists():
            raise FileNotFoundError(rel)
        return t

    def rel(self, p):
        return Path(p).resolve().relative_to(self.root).as_posix()


# --- fake runs in a temporary database ------------------------------------------------------------
THERMO = {"time_ps": [0.0, 0.01, 0.02, 0.03], "series": {"potential_energy_ev": [-2.0, -2.2, -2.3, -2.35],
                                                         "temperature_k": [150.0, 220.0, 280.0, 300.0]}}
LOADING = [2.0, 2.4, 2.7, 2.9, 3.0, 3.05]


def fake_run(folder: Path, code: str) -> Path:
    """A completed fake_md MD or fake_mc MC output (``<stem>.out.json``, as the fakes write it)."""
    doc = {"mace_fake_output": code, "status": "completed", "calc": {"calc_type": "MD" if code == "fake_md" else "MC"}}
    if code == "fake_md":
        doc.update(thermo=THERMO, energy_ev=-2.35)
    else:
        doc.update(loading_count=LOADING, average_loading_count=2.95)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}_run.out.json"
    path.write_text(json.dumps(doc, sort_keys=True))
    return path


def fake_db(db: Path, runs) -> None:
    """A materials database holding each fake run with its stored rows (the series as a property_blobs
    row, the single values as properties rows)."""
    from mace.database.materials import MaterialDatabase
    m = MaterialDatabase(str(db), ase_db_path=str(db.with_name("structures.db")))
    for path, code in runs:
        mid = f"{code}_run"
        m.create_material(mid, "C2")
        cid = m.create_calculation(mid, "MD" if code == "fake_md" else "MC")
        m.update_calculation_status(cid, "completed", output_file=str(path.resolve()))
        if code == "fake_md":
            m.store_material_property(mid, "md_thermo_series", THERMO, "energy", calc_id=cid, blob=True)
            m.store_material_property(mid, "energy_ev", -2.35, "energy", calc_id=cid, property_unit="eV")
        else:
            m.store_material_property(mid, "mc_loading_series", LOADING, "energy", calc_id=cid, blob=True)
            m.store_material_property(mid, "mc_average_loading_count", 2.95, "energy", calc_id=cid)


# --- 1: the vocabulary ----------------------------------------------------------------------------
def test_every_code_declares_kinds_of_the_vocabulary(dev_fakes):
    seen = []
    for name in codes.names(include_hidden=True):
        try:
            kinds = codes.get(name).capabilities.property_kinds
        except codes.CodeUnavailable:
            continue
        assert kinds <= registry.PROPERTY_KINDS, (name, sorted(kinds - registry.PROPERTY_KINDS))
        seen.append(name)
    assert {"crystal", "fake", "fake_md", "fake_mc"} <= set(seen), seen


# --- 2: codes= and the code filter ----------------------------------------------------------------
def test_definitions_keep_the_default_codes_and_the_lists_are_unchanged():
    assert registry.DEFAULT_CODES == ("crystal",)
    assert registry.DEFAULT_CODES == (codes.code_or_default(None),)
    for p in registry.properties():
        assert p.codes == OTHER_CODES.get(p.name, (registry.DEFAULT_CODES,))[0], p.name
    assert _names(registry.properties()) == ALL
    for t, want in FOR.items():
        inter = FOR_INTERACTIVE.get(t, [])
        # the definitions of the other codes only (a CRYSTAL one is in FOR already), and LAMMPS's
        other = [n for n, (cs, kinds) in OTHER_CODES.items() if t in kinds and registry.DEFAULT_CODES[0] not in cs]
        lammps = [n for n, (cs, kinds) in OTHER_CODES.items() if t in kinds and "lammps" in cs]
        assert _names(registry.properties_for(t)) == want, t
        assert _names(registry.properties_for(t, code="crystal")) == want, t
        assert _names(registry.properties_for(t, interactive=True)) == inter, t
        assert _names(registry.properties(t)) == sorted(want + inter + other), t
        assert _names(registry.properties(t, code="lammps")) == lammps, t
        assert _names(registry.properties(t, code="crystal")) == sorted(want + inter), t
        assert registry.properties_for(t, code="fake_md") == [] and registry.properties(t, code="fake_md") == [], t
    assert registry.properties(code="fake_md") == []


def test_a_definition_for_another_code_applies_only_to_its_runs():
    name = "t_result_views_md_only"
    registry.derived(name, calc_types=("*",), category="energy", codes=("fake_md",),
                     outputs=(registry.Output(name + "_ev", "eV"),))(lambda ctx: {})
    try:
        p = registry.get(name)
        assert p.codes == ("fake_md",)
        assert _names(registry.properties_for("MD", code="fake_md")) == [name]
        assert _names(registry.properties(code="fake_md")) == [name]
        for t in ("MD", "SP", None):
            assert name not in _names(registry.properties_for(t)), t
            assert name not in _names(registry.properties_for(t, code="crystal")), t
        assert name not in _names(registry.properties(code="crystal"))
        assert name in _names(registry.properties())          # the listing of every code's definitions
        derived, missing = PR._derived_summary(None, "MD")
        assert name not in [d["name"] for d in derived] and name not in missing
        derived, missing = PR._derived_summary(None, "MD", code="fake_md")
        assert [d["name"] for d in derived] == [name] and missing == [name]
    finally:
        registry.unregister(name)
    assert registry.get(name) is None


def test_a_definition_needs_a_code():
    with pytest.raises(registry.RegistryError, match="no codes"):
        registry.derived("t_result_views_none", calc_types=("*",), category="energy", codes=(),
                         outputs=(registry.Output("t_result_views_none_ev", "eV"),))(lambda ctx: {})
    assert registry.get("t_result_views_none") is None


def test_the_run_context_carries_the_code():
    ctx = registry.RunContext(Path("x.out"), "", {}, "SP")
    assert ctx.code is None
    assert registry.RunContext(Path("x.out.json"), "", {}, "MD", code="fake_md").code == "fake_md"


# --- 3: views_for ---------------------------------------------------------------------------------
def test_views_for(dev_fakes):
    assert registry.views_for(frozenset()) is None
    assert registry.views_for(codes.get("crystal").capabilities.property_kinds) is None
    # fake_md declares thermo_series (mace/codes/devfakes/fake_md.py): the Thermo view too (PL-I)
    want = {"fake": ["properties"], "fake_md": ["properties", "series", "thermo"],
            "fake_mc": ["properties", "series", "isotherm"]}
    for name, views in want.items():
        assert registry.views_for(dev_fakes[name].capabilities.property_kinds) == views, name
    for _, _, needs in registry.VIEWS:
        assert needs <= registry.PROPERTY_KINDS


# --- 5: mace plotting -----------------------------------------------------------------------------
def test_plot_kinds_and_classification(dev_fakes, tmp_path):
    from mace import examples_suite
    from mace.plotting import detect, handlers  # noqa: F401 (registration)
    assert set(plot_registry.VIEW_PLOTS) == {v for v, _, _ in registry.VIEWS}
    # the Thermo view is drawn by mace plotting --thermo (PL-I): fake_md declares thermo_series, the others do not
    for name, kinds in (("fake", []), ("fake_md", [plot_registry.PlotKind.THERMO]), ("fake_mc", [])):
        assert plot_registry.plot_kinds_for(registry.views_for(dev_fakes[name].capabilities.property_kinds)) == kinds
    assert plot_registry.plot_kinds_for(None) == []
    examples_suite.copy_suite(tmp_path / "suite")
    got = {p.relative_to(tmp_path).as_posix(): (lambda k: k.value if k else None)(detect.classify_file(str(p)))
           for p in sorted((tmp_path / "suite").rglob("*")) if p.is_file()}
    text = json.dumps(got, sort_keys=True)
    assert len(got) == CLASSIFY_FILES and hashlib.sha256(text.encode()).hexdigest() == CLASSIFY_SHA256, text[:3000]


# --- 4: run_view ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def crystal_run(tmp_path_factory):
    """diamond_sp.out of the example suite, extracted into a temporary materials.db by the CLI."""
    from mace import examples_suite
    root = tmp_path_factory.mktemp("views") / "root"
    examples_suite.copy_suite(root / "suite")
    out = next((root / "suite").rglob("diamond_sp.out"))
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH")}
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "analyze", "--extract-properties",
                        "--output-file", str(out), "--db-path", str(root / "suite" / "materials.db"), "--register",
                        "--register-output-only"], capture_output=True, text=True, env=env, cwd=str(root), timeout=900)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    return root, out


def test_run_view_of_a_crystal_run_is_unchanged(crystal_run):
    root, out = crystal_run
    view = PR.run_view(St(root), out)
    assert view["state"] == "db" and view["code"] is None and view["views"] is None
    from mace.gui import db as gui_db
    db = root / "suite" / "materials.db"

    def look(conn):
        calc = PR._calc_of(conn, out.resolve(), db)
        return calc, PR._rows_of(conn, calc)
    calc, (rows, prov, _) = gui_db.read(db, look)
    # the rows as _rows_of reads them (units.annotate adds each row's unit facts beside them)
    assert view["calc"] == calc and len(view["rows"]) == len(rows)
    assert [{k: v[k] for k in r} for v, r in zip(view["rows"], rows)] == rows
    # the summary as the W12 base built it: every non-interactive definition of the calculation type
    known = (prov or {}).get("derived") or {}
    want = [p.name for p in registry.properties(None) if p.applies_to(calc["calc_type"]) and not p.interactive]
    assert [d["name"] for d in view["derived"]] == want == FOR[calc["calc_type"]]
    assert view["missing"] == [n for n in want if n not in known or
                               (known[n].get("status") == "stored" and str(known[n].get("version")) != registry.get(n).version)]
    assert PR.run_of(out, St(root).root) == out
    assert PR._code_of(out) is None


def test_run_view_of_fake_runs(dev_fakes, tmp_path):
    root = tmp_path / "root"
    md, mc = fake_run(root / "md", "fake_md"), fake_run(root / "mc", "fake_mc")
    fake_db(root / "materials.db", [(md, "fake_md"), (mc, "fake_mc")])
    st = St(root)
    # fake_md declares thermo_series: the Thermo view too (PL-I)
    for path, code, views, series, points in ((md, "fake_md", ["properties", "series", "thermo"],
                                               {"md_thermo_series": THERMO}, {"energy_ev": -2.35}),
                                              (mc, "fake_mc", ["properties", "series", "isotherm"],
                                               {"mc_loading_series": LOADING}, {"mc_average_loading_count": 2.95})):
        assert PR._code_of(path) == code and PR.run_of(path, st.root) == path
        view = PR.run_view(st, path)
        assert view["state"] == "db" and view["code"] == code and view["views"] == views, view
        rows = {r["name"]: r for r in view["rows"]}
        assert sorted(rows) == sorted([*series, *points])
        for k, v in series.items():
            # a key the extractor does not know comes as its stored JSON text (registry.decode)
            got = rows[k]["value"]
            assert rows[k]["json"] and rows[k]["blob"] and (json.loads(got) if isinstance(got, str) else got) == v
        for k, v in points.items():
            assert not rows[k]["json"] and rows[k]["value"] == v
        # none of CRYSTAL's definitions is listed (nor reported missing) for a fake run
        assert view["derived"] == [] and view["missing"] == []
    # without a database: the run, its code and views, no rows
    alone = fake_run(tmp_path / "alone", "fake_md")
    view = PR.run_view(St(tmp_path / "alone"), alone)
    assert view["state"] == "no-db" and view["code"] == "fake_md" and view["views"] == ["properties", "series", "thermo"]


def test_an_out_json_no_code_claims_is_not_a_run(tmp_path, dev_fakes):
    other = tmp_path / "notes.out.json"
    other.write_text(json.dumps({"hello": "world"}))
    assert PR._code_of(other) is None and PR.run_of(other, tmp_path) is None


def test_without_the_fakes_an_out_json_is_not_a_run(tmp_path):
    path = fake_run(tmp_path, "fake_md")
    assert "fake_md" not in codes.names()
    assert PR._code_of(path) is None and PR.run_of(path, tmp_path) is None


# --- 6: the default code's backend is never built -------------------------------------------------
def test_code_of_never_builds_the_default_code(dev_fakes, crystal_run, tmp_path, monkeypatch):
    real = codes.get
    default = codes.code_or_default(None)

    def guarded(name=default):
        if name == default:
            raise AssertionError("_code_of built the default code's backend")
        return real(name)
    monkeypatch.setattr(codes, "get", guarded)
    _, out = crystal_run
    assert PR._code_of(out) is None
    assert PR._code_of(fake_run(tmp_path, "fake_mc")) == "fake_mc"
    assert PR._code_of(tmp_path / "missing.out.json") is None
