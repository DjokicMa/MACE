"""Mixed-code workflows end to end: LAMMPS MD → Quantum ESPRESSO OPT → CRYSTAL, as a user runs them (decision 30:
mixed-code workflows ship in 1.1.7; round 78 R1 (a)).

Every step is a child process, as in ``tests/test_qe_e2e.py`` and ``tests/test_engine_codes.py``'s legs: a P1 CIF →
``mace workflow --spec chain.json`` (a version 2 spec: ``MD_1`` in LAMMPS, ``OPT_2`` in QE, the rest CRYSTAL) with the
hand-off flags → ``--write-plan`` → the printed launch command, which writes the LAMMPS input and submits it with the
fake SLURM of ``tests/fake_slurm.py`` first on ``PATH`` (an isolated site file, no real queue or code) → each job's run
replayed into its folder with an mtime after the submission → the job script's last line, ``manager.py
--callback-mode completion``, with the fake's ``sacct`` saying COMPLETED; that callback stores the run and the engine
writes and submits the next step from it (``_write_edge`` → ``_edge`` → ``check_handoff`` → ``_make_child``). At the
end the rows of ``materials.db`` are compared with ``mace workflow --status --json``, ``mace database --action
properties --calc-id`` and ``--action calculations --tree``, and with the GUI's payloads (``properties/run`` by
calculation and the Calculation page ``db/x/calc``, in process).

Cases: 1 the 3D chain (diamond); 2 the CRYSTAL FREQ step after QE, both answers of ``--freq-geometry``; 3 sampled
frames (one branch per frame, round 38 Q1 (2) "2a"); 4 the refusals, each with its reason and fix on the parent;
5 1D (polyacetylene), 5b 2D (hBN), 6 0D (EC; round 98 item 1: QE offers 0D since QE-DIM); 7 the dev-node smoke's
real LAMMPS → QE → CRYSTAL runs of one water molecule (``tests/data/mixed/smoke-water/``) replayed through the
workflow, which writes the inputs those runs ran; 8 the database, the GUI and the CLI agree for every row of every
chain; 9 the GUI builder's spec gives the hand-written spec's plan.

The replays, and why each was chosen (all real runs through MACE on HPCC or the example suite's own records):
- LAMMPS: PL-HP1's ``h5-<structure>-md`` rows (``tests/data/lammps/MANIFEST.json``), the NVT runs of PL-B's goldens of
  the same four structures; ``same_lammps_input`` (``tests/test_lammps_e2e.py``) checks per chain that the workflow
  wrote the input the replayed run ran. Case 3 replays ``h5-EC-md-whole``, the one unthinned trajectory: a thinned
  one has no thermo row per frame, and ``sample:K`` is refused on it (the strict xfail of case 3b).
- QE: the atoms-only relaxations with their XML, so that the final structure the CRYSTAL step starts from is the
  replayed run's own (``read.final_structure`` takes the XML first; without it, the input's cell): diamond
  ``F04_diamond_relax`` (PQ-H0; ``hpcc/d_relax`` has no XML), polyacetylene ``hpcc/pa_relax``, hBN
  ``F08a_hbn_relax_2d`` (PQ-H0; a ``relax``, where ``hpcc/hbn_vcrelax_2dxy`` is a ``vc-relax``), EC
  ``hpcc_dim/ec_mt_relax`` (QE-DIM's D3 run).
- CRYSTAL: the example suite's outputs of the same materials (``examples/suite/<n>/<material>/<TYPE>/*.out.xz``),
  with a stand-in wavefunction (the engine checks only that one exists).

How each replayed run differs from the input MACE wrote for it (checked or printed per chain):
- QE ``nat``: a periodic LAMMPS MD runs on a supercell (the force field's bonded terms; ``lammps.supercell`` is
  refused below the rule), so the QE step after it runs on the MD frame: diamond 5 × 5 × 5 × 2 = 250 atoms, hBN
  5 × 5 × 1 × 2 = 50, polyacetylene 4 × 1 × 1 × 4 = 16 (the goldens' ``job.mace.json`` "supercell"); the replayed
  relaxations have 2, 2 and 4 (``number of atoms/cell``, ``.pwo:48-49``). EC (0D) has no supercell: 10 and 10. No QE
  relaxation of an MD supercell frame is recorded, so the 0D chain (case 6) and the dev-node smoke (case 7) are the
  ones whose QE input and output describe the same system; the species and ``calculation = 'relax'`` are equal in all.
- QE method: the steps run QE's HSE06 + D3(BJ) (typed for diamond, QE's default elsewhere: X-M3, written atoms
  only); the replays ran PBE (F04, no dispersion) or PBE-D3 (the other three; ``.pwo:59-60`` "Exchange-correlation=
  PBE"). The k mesh is MACE's own for the frame; the cutoff is the replay's (typed: the test site's pseudopotentials
  are synthetic and give no cutoff hint).
- CRYSTAL: the decks are HSE06-D3 on the QE geometry; the suite's runs are B3LYP-D3 (diamond) and HSEsol-3c (hBN,
  polyacetylene, EC) on the suite's own geometry. The row records the deck's method (the run's input), as every
  CRYSTAL row does.

V2: every refusal and note text is read from ``mace.codes.handoff``, ``mace.codes.qe.capabilities`` and
``mace.codes.crystal.handoff_in`` at run time; atom counts are hand counts (above); energies are the fixtures' printed
lines (file and line beside each, Ry → Ha by hand, ÷ 2); every other value is compared between the database, the CLI
and the GUI (differential).
"""
import dataclasses
import gzip
import json
import lzma
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from test_engine_codes import STANDIN_F9, Leg, _db_rows, _fresh, settings_of

DATA = REPO_ROOT / "tests" / "data"
QE = DATA / "qe"
SUITE = REPO_ROOT / "examples" / "suite"
MIXED = DATA / "mixed"
LAMMPS_VERSION = "2Aug2023_update2"      # every PL-HP1 log's line 1, "LAMMPS (2 Aug 2023 - Update 2)"
QE_VERSION = "7.4.1"                     # every replayed .pwo's line 2, "Program PWSCF v.7.4.1 starts on ..."
CRYSTAL_VERSION = "23 v1.0.1"            # the suite's outputs' banner: "CRYSTAL23", "public : 1.0.1 - October 2022"


def _ase():
    pytest.importorskip("ase", reason="mace workflow reads the CIF with ASE, and the hand-offs read structures with it")


@dataclasses.dataclass(frozen=True)
class Dim:
    sid: str            # PL-B's golden structure (tests/test_codes_lammps_write.py STRUCTURES), the CIF's name
    golden: str         # its MD golden (tests/data/lammps/golden_inputs/<golden>)
    md: str             # the replayed LAMMPS run (MANIFEST row)
    qe: Path            # the replayed QE relaxation (its path without a suffix)
    sp: Path            # the replayed CRYSTAL single point
    qe_options: dict    # the QE step's options
    copies: int         # the MD supercell's copies of the cell (the golden's "multiplicity")
    frame_atoms: int    # the MD frame's atoms, by hand (the module docstring)
    replay_atoms: int   # the replayed relaxation's "number of atoms/cell"
    keyword: str        # the CRYSTAL deck's geometry keyword (line 2)
    qe_final_ry: float  # the replay's "Final energy" (Ry; its line beside DIMS), the stored anchor's Ha × 2
    cif: Path = None    # the start's CIF (default: PL-B's golden structure as a P1 CIF)
    md_options: tuple = (("md.seed", 777),)       # the MD step's options (PL-B's golden seed, golden_inputs/*-md)


HSE06_D3 = {"method.functional": "HSE06", "method.dispersion": "D3BJ", "opt.cell_relax": False}
DIMS = {
    # F04_diamond_relax.pwi:16 ecutwfc = 90; .pwo:523 "Final energy = -24.0758130570 Ry"
    "3D": Dim("diamond", "diamond-md", "h5-diamond-md", QE / "F04_diamond_relax" / "F04_diamond_relax",
              SUITE / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz", {**HSE06_D3, "qe.ecutwfc": 90.0},
              125, 250, 2, "CRYSTAL", -24.0758130570),
    # F08a_hbn_relax_2d.pwi ecutwfc = 96; .pwo:768 "Final energy = -26.8280533275 Ry"
    "2D": Dim("hBN", "hBN-md", "h5-hBN-md", QE / "F08a_hbn_relax_2d" / "F08a_hbn_relax_2d",
              SUITE / "3-slab-2d" / "hBN" / "SP" / "hBN_sp.out.xz", {"qe.ecutwfc": 96.0}, 25, 50, 2, "SLAB",
              -26.8280533275),
    # pa_relax .pwi ecutwfc = 90; .pwo:947 "Final energy = -26.4322793420 Ry"
    "1D": Dim("polyacetylene", "polyacetylene-md", "h5-polyacetylene-md",
              QE / "hpcc" / "pa_relax" / "polyacetylene_dft_qe_opt_PBE-D3_pdnc04_atomonly",
              SUITE / "4-polymer-1d" / "polyacetylene" / "SP" / "polyacetylene_sp.out.xz", {"qe.ecutwfc": 90.0},
              4, 16, 4, "POLYMER", -26.4322793420),
    # ec_mt_relax .pwi ecutwfc = 96; .pwo:1393 "Final energy = -139.9869747532 Ry"
    "0D": Dim("EC", "EC-md", "h5-EC-md", QE / "hpcc_dim" / "ec_mt_relax" / "EC_dft_qe_opt_PBE-D3_pdnc04",
              SUITE / "5-molecule-0d" / "EC" / "SP" / "EC_sp.out.xz", {"qe.ecutwfc": 96.0}, 1, 10, 10, "MOLECULE",
              -139.9869747532),
}
#: the CRYSTAL outputs replayed for the other CRYSTAL steps of the diamond chains (case 2)
DIAMOND_CRYSTAL = {"OPT": SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.out.xz",
                   "FREQ": SUITE / "2-dense-3d" / "diamond" / "FREQ" / "diamond_freq.out.xz"}


# --- the harness ---------------------------------------------------------------------------------------------------

class Chain(Leg):
    """One mixed-code workflow, from its spec to its last callback (``Leg``: the child processes and the callback)."""

    def __init__(self, root, dim, md=None, crystal=None):
        super().__init__(root)
        self.dim = dim
        self.md = md or dim.md
        self.crystal = {"SP": dim.sp, **(crystal or {})}
        self.inherited = {}
        self.wid = self.plan_file = self.db = None
        self.check = None
        self.snapshots = []
        self.execution = None

    # the spec and its launch
    def start(self, sequence, steps, *flags):
        """The CIF and ``chain.json`` in ``root``; the spec's check (``--json``), ``--write-plan --json`` and the
        launch it prints. The first step is then submitted: its row is returned."""
        import test_codes_lammps_write as plb
        from test_cli_code_qe import p1_cif
        (self.root / "in").mkdir(exist_ok=True)
        if self.dim.cif is not None:
            shutil.copyfile(self.dim.cif, self.root / "in" / (self.dim.sid + ".cif"))
        else:
            p1_cif(plb.STRUCTURES[self.dim.sid](), self.root / "in" / (self.dim.sid + ".cif"))
        spec = {"version": 2, "inputs": {"type": "cif", "files": ["in/%s.cif" % self.dim.sid]},
                "sequence": list(sequence), "steps": steps}
        if self.execution:
            spec["execution"] = dict(self.execution)
        (self.root / "chain.json").write_text(json.dumps(spec, indent=1))
        self.check = json.loads(self.mace("workflow", "--spec", "chain.json", *flags, "--json", cwd=self.root).stdout)
        doc = json.loads(self.mace("workflow", "--spec", "chain.json", *flags, "--write-plan", "--json",
                                   cwd=self.root).stdout)
        self.wid, self.plan_file = doc["workflow_id"], Path(doc["plan_file"])
        self.mace(*[str(a) for a in doc["launch"][1:]], cwd=self.root, stdin="y\n" * 20)
        (self.db,) = [d for d in self.root.rglob("materials.db") if _db_rows(d)]
        self.inherited = {"MACE_WORKFLOW_ID": self.wid}
        (first,) = _db_rows(self.db)
        return first

    def rows(self):
        return _db_rows(self.db)

    def row(self, calc_id):
        return next(r for r in self.rows() if r["calc_id"] == calc_id)

    # one job's run, then its callback
    def finish(self, row):
        """The job of ``row`` ran: its code's replayed run under the job's names, then the job's callback."""
        inp = Path(row["input_file"])
        if row["code"] == "lammps":
            if isinstance(self.md, Path):          # a recorded run of its own: <its stem>.* (case 7)
                stem, files = self.md.name, sorted(self.md.parent.glob(self.md.name + "*"))
            else:                                  # a PL-HP1 row, assembled under job.*
                from test_codes_lammps_read import assemble
                staged = assemble(self.md, self.root / "replay" / (inp.stem + "-" + self.md)).parent
                stem, files = "job", sorted(staged.iterdir())
            for f in files:
                tail = f.name[len(stem):]
                if f.name.startswith(stem) and tail not in (".lmp", ".data", ".mace.json"):
                    data = f.read_bytes()
                    if tail.endswith(".gz"):
                        data, tail = gzip.decompress(data), tail[:-3]
                    _fresh(inp.parent / (inp.stem + tail), data)
        elif row["code"] == "qe":
            _fresh(inp.with_suffix(".pwo"), self.dim.qe.with_suffix(".pwo").read_bytes())
            xml = self.dim.qe.with_suffix(".xml.gz")
            if xml.is_file():
                _fresh(inp.with_suffix(".xml"), gzip.decompress(xml.read_bytes()))
        else:
            kind = settings_of(row).get("workflow_calc_type") or row["calc_type"]
            src = self.crystal[kind.rstrip("0123456789")]
            _fresh(inp.with_suffix(".out"), lzma.decompress(src.read_bytes()))
            _fresh(inp.with_suffix(".f9"), STANDIN_F9)
        text, inherited = self.callback(row, inherited=self.inherited)
        self.inherited = {**self.inherited, **inherited}
        self.snapshots.append({r["calc_id"]: r for r in self.rows()})
        return text

    def as_made(self, calc_id):
        """The row as the callback that made it left it (before its own job ran)."""
        return next(s[calc_id] for s in self.snapshots if calc_id in s)

    def run_all(self, limit=12):
        """Every submitted job finishes, in submission order, until none is left; the callback texts."""
        texts = []
        for _ in range(limit):
            todo = [r for r in self.rows() if r["status"] == "submitted"]
            if not todo:
                return texts
            texts.append(self.finish(todo[0]))
        raise AssertionError("more than %d jobs: %s" % (limit, [(r["calc_id"], r["status"]) for r in self.rows()]))

    def of_step(self, step):
        """The rows of the plan step ``step`` (CRYSTAL's own generators record no ``workflow_calc_type`` outside a
        branch: their calc type is the step's)."""
        return [r for r in self.rows() if (settings_of(r).get("workflow_calc_type") or r["calc_type"]) == step]

    def status(self):
        proc = self.mace("workflow", "--status", self.wid, "--json", cwd=self.plan_file.parent.parent)
        return json.loads(proc.stdout)

    def status_text(self):
        return self.mace("workflow", "--status", self.wid, cwd=self.plan_file.parent.parent).stdout

    def database(self, *args):
        proc = self.mace("database", *args, "--json", "--db-path", str(self.db), cwd=self.plan_file.parent.parent)
        return json.loads(proc.stdout)


def chain_spec(dim, sp_step="SP", extra=None):
    """The chain's sequence and steps: MD in LAMMPS (PL-B's golden seed), OPT in QE, the rest CRYSTAL."""
    steps = {"MD_1": {"code": "lammps", "options": dict(dim.md_options)},
             "OPT_2": {"code": "qe", "options": dict(dim.qe_options)}}
    steps.update(extra or {})
    return ["MD", "OPT", sp_step], steps


def pseudo_root(factory):
    """conftest's one QE pseudopotential root of this process (a module fixture runs before its autouse fixture)."""
    import conftest
    if not conftest._QE_PSEUDO_ROOT:
        conftest._QE_PSEUDO_ROOT.append(factory.mktemp("qe_pseudo_root"))
    return str(conftest._QE_PSEUDO_ROOT[0])


def run_chain(root, dim, *flags, sp_step="SP", extra=None, crystal=None, md=None):
    """A whole chain: (chain, the MD row as submitted)."""
    _ase()
    c = Chain(root, dim, md=md, crystal=crystal)
    sequence, steps = chain_spec(dim, sp_step, extra)
    md = c.start(sequence, steps, "--frame", "last", "--md-supercell", "use", *flags)
    c.run_all()
    return c, md


def qe_keys(pwi):
    """``nat``, the species labels, ``calculation``, ``input_dft``, ``vdw_corr`` and ``assume_isolated`` of a pw.x
    input (its own text, read here)."""
    text = Path(pwi).read_text()

    def key(name, quoted=True):
        m = re.search(r"(?mi)^\s*%s\s*=\s*%s" % (name, r"'([^']*)'" if quoted else r"(\S+)"), text)
        return m.group(1) if m else None
    species = []
    for line in text.split("ATOMIC_SPECIES", 1)[1].splitlines()[1:]:
        words = line.split()
        if len(words) < 3 or not re.match(r"^[A-Z][a-z]?\d*$", words[0]):
            break
        species.append(words[0])
    return {"nat": int(key("nat", False)), "species": sorted(species), "calculation": key("calculation"),
            "input_dft": key("input_dft"), "vdw_corr": key("vdw_corr"), "assume_isolated": key("assume_isolated")}


def reduced(atoms):
    """The composition of ``atoms`` divided by its greatest common divisor."""
    from collections import Counter
    from math import gcd
    n = Counter(atoms.get_chemical_symbols())
    g = 0
    for v in n.values():
        g = gcd(g, v)
    return {k: v // g for k, v in n.items()}


def stored(db, calc_id):
    with sqlite3.connect(str(db)) as conn:
        got = {r[0]: r[1] for r in conn.execute(
            "SELECT property_name, property_value FROM properties WHERE calc_id = ?", (calc_id,))}
        got.update({r[0]: None for r in conn.execute(
            "SELECT property_name FROM property_blobs WHERE calc_id = ?", (calc_id,))})
    return got


def status_nodes(doc):
    """(calc id, step) of every run node of a ``--status --json`` document, the branch nodes inside their step's."""
    out = []
    if isinstance(doc, dict):
        if doc.get("calc_id") and "state" in doc and "step" in doc:
            out.append((doc["calc_id"], doc["step"]))
        for v in doc.values():
            out += status_nodes(v)
    elif isinstance(doc, list):
        for v in doc:
            out += status_nodes(v)
    return out


def gui_state(c):
    from test_property_parity import St
    return St(c.root)


def assert_db_gui_cli(c, calc_id, parent):
    """Case 8 for one row: the GUI's Results of the calculation (``properties/run?db=&calc=``) name exactly its
    stored rows and equal ``mace database --action properties --calc-id``'s; the Calculation page (``db/x/calc``)
    gives the row's code, version, method and parent."""
    from mace.gui import db_routes, properties_routes
    from mace.utils import property_keys
    st = gui_state(c)
    row = c.row(calc_id)
    view = properties_routes.run_view(st, None, st.rel(c.db), "run", calc_id=calc_id)
    assert view["state"] == "db" and view["calc"]["calc_id"] == calc_id
    with sqlite3.connect(str(c.db)) as conn:
        conn.row_factory = sqlite3.Row
        names = [dict(r) for r in conn.execute(
            "SELECT property_name, calc_id, material_id FROM properties WHERE calc_id = ? UNION ALL "
            "SELECT property_name, calc_id, material_id FROM property_blobs WHERE calc_id = ?", (calc_id, calc_id))]
    want = {r["property_name"] for r in property_keys.normalize_rows(names)}
    assert want and {r["name"] for r in view["rows"]} == want, calc_id
    values = stored(c.db, calc_id)
    for r in view["rows"]:
        if r["name"] in values and values[r["name"]] is not None:
            assert r["value"] == values[r["name"]], (calc_id, r["name"])
    cli = c.database("--action", "properties", "--calc-id", calc_id)
    assert cli["rows"] == view["rows"], calc_id
    page = db_routes.calc_doc(st, c.db, calc_id)
    assert (page["calc"]["code"], page["calc"]["code_version"], page["calc"]["status"]) == \
        (row["code"], row["code_version"], "completed"), page["calc"]
    method = json.loads(row["method_json"] or "{}")
    assert page["calc"]["method"].split("-")[0] == method["name"], (page["calc"]["method"], method)
    assert (page["parent"] or {}).get("calc_id") == parent
    return view, page


# --- cases 1, 5, 5b, 6 and 8: the chain of each dimensionality ----------------------------------------------------

@pytest.fixture(scope="module", params=list(DIMS))
def chain(request, tmp_path_factory):
    dim = DIMS[request.param]
    root = tmp_path_factory.mktemp("chain_" + request.param)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MACE_QE_PSEUDO_ROOT", pseudo_root(tmp_path_factory))
        c, md = run_chain(root, dim)
    c.dump("chain_" + request.param)
    return request.param, c, md


def test_the_md_step_is_the_golden_run_and_completes(chain):
    from test_lammps_e2e import same_lammps_input
    name, c, md = chain
    lmp = Path(md["input_file"])
    same_lammps_input(lmp.parent, lmp.stem, c.dim.golden, json.loads(lmp.with_suffix(".mace.json").read_text()))
    row = c.row(md["calc_id"])
    s = settings_of(row)
    assert (row["code"], row["calc_type"], row["status"], row["code_version"]) == \
        ("lammps", "MD", "completed", LAMMPS_VERSION)
    assert (s["workflow_id"], s["workflow_calc_type"], s["workflow_step"]) == (c.wid, "MD", 1)
    assert stored(c.db, md["calc_id"])


def test_the_qe_step_is_written_from_the_md_frame(chain):
    """The QE OPT: the MD run's last frame (``flags_json``, ``geometry_source_calc_id``, ``settings_json.handoff``),
    the frame's atoms, QE's HSE06 + D3(BJ) written atoms only, the dimensionality's own QE keys."""
    from mace import codes
    from mace.codes.handoff import MD_SUPERCELL_USE, parent_structure
    from mace.codes.qe import capabilities as qcaps
    from mace.core.run import RunHandle
    from mace.core.trajectory import FrameRule
    name, c, md = chain
    (qe,) = c.of_step("OPT")
    s = settings_of(qe)
    assert (qe["code"], qe["calc_type"], qe["status"], qe["code_version"]) == ("qe", "OPT", "completed", QE_VERSION)
    assert (s["workflow_calc_type"], s["workflow_step"], s["parent_calc_id"]) == ("OPT", 2, md["calc_id"])
    assert qe["geometry_source_calc_id"] == md["calc_id"] and qe["material_id"] == md["material_id"]
    lmp = Path(md["input_file"])
    handle = RunHandle(material_id=md["material_id"], code="lammps", work_dir=str(lmp.parent), job_name=lmp.stem,
                       calc_id=md["calc_id"])
    frame_structure, frame, _ = parent_structure(handle, frame=FrameRule("last"))
    assert len(frame_structure.numbers) == c.dim.frame_atoms
    made = c.as_made(qe["calc_id"])
    assert made["status"] == "submitted"
    assert json.loads(made["flags_json"]) == {"from_trajectory_frame": {"rule": "last", "index": frame.indices[0]}}
    handoff = s["handoff"]
    assert "substitutions" not in handoff                     # HSE06 + D3(BJ) is QE's own HSE: nothing substituted
    assert handoff["frame"]["indices"] == list(frame.indices)
    if c.dim.copies > 1:
        assert MD_SUPERCELL_USE.format(child=codes.entry("qe").label, m=c.dim.copies, n=c.dim.frame_atoms) in \
            handoff["notes"]
        assert handoff["answers"] == {"md_supercell": "use"}
    keys = qe_keys(qe["input_file"])
    replay = qe_keys(c.dim.qe.with_suffix(".pwi"))
    assert keys["nat"] == c.dim.frame_atoms and replay["nat"] == c.dim.replay_atoms
    assert keys["species"] == replay["species"] and keys["calculation"] == replay["calculation"] == "relax"
    assert (keys["input_dft"], keys["vdw_corr"]) == ("HSE", "dft-d3")
    isolated = {"3D": None, "2D": "2D", "1D": None, "0D": "martyna-tuckerman"}[name]
    assert keys["assume_isolated"] == isolated == replay["assume_isolated"]
    notes = (s.get("qe") or {}).get("notes") or []
    if name == "1D":
        assert any(n.startswith(qcaps.N2.split("{")[0]) for n in notes), notes
    method = json.loads(qe["method_json"])
    assert (method["name"], method["dispersion"]) == ("HSE06", "D3BJ")
    # the stored anchor: the replayed run's final energy, Ry / 2 (the Dim's line)
    values = stored(c.db, qe["calc_id"])
    anchor = values.get("total_energy_plus_d3_au", values.get("total_energy_au"))
    assert anchor == pytest.approx(c.dim.qe_final_ry / 2, abs=5e-9), sorted(values)


def test_the_crystal_step_is_written_from_the_qe_run(chain):
    """The CRYSTAL SP: the QE run's final structure (the XML's), the ladder's HSE06-D3, no ATOMSPIN (no moments on
    a closed-shell parent), the deck's periodicity keyword with no vacuum axis, the hand-off's CIF kept."""
    from mace import codes
    from mace.core.handoff import KMESH_NOT_CARRIED
    from mace.codes.handoff import _NOT_CARRIED_FROM
    name, c, md = chain
    (qe,) = c.of_step("OPT")
    (sp,) = c.of_step("SP")
    s = settings_of(sp)
    assert (sp["code"], sp["calc_type"], sp["status"], sp["code_version"]) == \
        ("crystal", "SP", "completed", CRYSTAL_VERSION)
    assert (s["generation_method"], s["workflow_calc_type"], s["workflow_step"], s["parent_calc_id"]) == \
        ("handoff", "SP", 3, qe["calc_id"])
    assert sp["geometry_source_calc_id"] == qe["calc_id"] and sp["material_id"] == md["material_id"]
    assert sp["flags_json"] is None                               # not from a frame, not a FREQ
    handoff = s["handoff"]
    assert handoff["not_carried"] == list(_NOT_CARRIED_FROM["qe"]) and "substitutions" not in handoff
    deck = Path(sp["input_file"])
    lines = deck.read_text().splitlines()
    assert lines[1] == c.dim.keyword
    assert "HSE06-D3" in lines and "ATOMSPIN" not in lines
    assert KMESH_NOT_CARRIED.format(child=codes.entry("crystal").label) in handoff["notes"] or \
        any("k mesh" in n for n in handoff["notes"]), handoff["notes"]
    cif = deck.parent / (deck.stem + ".handoff") / (deck.stem + ".cif")     # named by the deck (R456-E-2)
    assert cif.is_file() and lines[0].startswith(deck.stem + "_")
    final = codes.get("qe").final_structure(Path(qe["output_file"])).to_ase()
    from ase.io import read
    atoms = read(str(cif))
    assert reduced(atoms) == reduced(final)
    if name == "3D":                       # the same crystal: its volume per atom
        assert atoms.get_volume() / len(atoms) == pytest.approx(final.get_volume() / len(final), rel=1e-6)
    method = json.loads(sp["method_json"])
    assert (method["name"], method["dispersion"]) == ("HSE06", "D3BJ")


def test_one_material_three_rows_and_their_lineage(chain):
    """Case 8: the database, ``mace workflow --status --json``, ``mace database --action calculations --tree`` and
    the GUI agree on every row (code, version, method, energy rows) and on the lineage MD → OPT → SP."""
    name, c, md = chain
    (qe,) = c.of_step("OPT")
    (sp,) = c.of_step("SP")
    rows = c.rows()
    assert [r["calc_id"] for r in rows] == [md["calc_id"], qe["calc_id"], sp["calc_id"]]
    assert {r["material_id"] for r in rows} == {md["material_id"]} and all(r["status"] == "completed" for r in rows)
    tree = c.database("--action", "calculations", "--material-id", md["material_id"], "--tree")
    assert [(t["calc_id"], t["code"], t["parent"]) for t in tree["calculations"]] == \
        [(md["calc_id"], "lammps", None), (qe["calc_id"], "qe", md["calc_id"]),
         (sp["calc_id"], "crystal", qe["calc_id"])]
    status = c.status()
    (mat,) = status["materials"]
    assert [(n["calc_id"], n["step"], n["code"], n["state"]) for n in mat["nodes"]] == \
        [(md["calc_id"], "MD_1", "lammps", "completed"), (qe["calc_id"], "OPT_2", "qe", "completed"),
         (sp["calc_id"], "SP_3", "crystal", "completed")]
    for r, parent in ((md, None), (qe, md["calc_id"]), (sp, qe["calc_id"])):
        view, page = assert_db_gui_cli(c, r["calc_id"], parent)
        method = next(t["method"] for t in tree["calculations"] if t["calc_id"] == r["calc_id"])
        assert page["calc"]["method"] == method


def test_a_completed_qe_row_keeps_its_frame_flags(chain):
    name, c, md = chain
    (qe,) = c.of_step("OPT")
    assert json.loads(qe["flags_json"] or "{}") == json.loads(c.as_made(qe["calc_id"])["flags_json"])


def test_the_qe_input_records_its_lammps_parent_run(chain):
    name, c, md = chain
    (qe,) = c.of_step("OPT")
    side = json.loads(Path(qe["input_file"]).with_suffix(".mace.json").read_text())
    parent = side["run"]["parent"]
    log = Path(c.row(md["calc_id"])["output_file"])
    from mace.core.trajectory import sha256_file
    assert parent["calc_id"] == md["calc_id"]
    assert (Path(qe["input_file"]).parent / parent["path"]).resolve() == log.resolve()
    assert parent["sha256"] == sha256_file(log)


def test_the_crystal_steps_hand_off_lines_by_id_and_by_file(chain):
    from mace.gui import properties_routes
    name, c, md = chain
    (sp,) = c.of_step("SP")
    st = gui_state(c)
    by_file = properties_routes.run_view(st, Path(sp["output_file"]))
    assert by_file["run_info"]["handoff"]                            # the row's record, as --status prints it
    by_id = properties_routes.run_view(st, None, st.rel(c.db), "run", calc_id=sp["calc_id"])
    assert by_id.get("run_info") == by_file["run_info"]


# --- case 2: a CRYSTAL FREQ after the QE OPT, both answers -------------------------------------------------------

def _chain_with(tmp_path, dim, *flags, sp_step="SP", extra=None, crystal=None, start_only=False,
                execution=None):
    """A chain run inside a test (the conftest pseudopotential root is set); ``start_only``: up to the launch."""
    _ase()
    c = Chain(tmp_path, dim, crystal=crystal)
    sequence, steps = chain_spec(dim, sp_step, extra)
    if execution:
        c.execution = execution
    md = c.start(sequence, steps, *flags)
    if not start_only:
        c.run_all()
    return c, md


def test_freq_on_the_qe_geometry_as_it_is(tmp_path):
    """``--freq-geometry direct``: the CRYSTAL FREQ deck on the QE run's geometry, the row flagged nonstationary,
    FREQ_DIRECT among its hand-off notes and in ``--status``."""
    from mace.codes.handoff import FREQ_DIRECT
    c, md = _chain_with(tmp_path, DIMS["3D"], "--frame", "last", "--md-supercell", "use",
                        "--freq-geometry", "direct", sp_step="FREQ", crystal=DIAMOND_CRYSTAL)
    assert c.check["steps"]["FREQ_3"]["handoff"]["asks"][0]["answered"] == "direct"
    (qe,) = c.of_step("OPT")
    (freq,) = c.of_step("FREQ")
    s = settings_of(freq)
    assert (freq["code"], freq["calc_type"], freq["status"]) == ("crystal", "FREQ", "completed")
    assert freq["geometry_source_calc_id"] == qe["calc_id"] and s["parent_calc_id"] == qe["calc_id"]
    made = c.as_made(freq["calc_id"])
    assert json.loads(made["flags_json"]) == {"nonstationary": True}
    assert FREQ_DIRECT in s["handoff"]["notes"] and s["handoff"]["answers"]["freq_geometry"] == "direct"
    assert Path(freq["input_file"]).read_text().splitlines()[1] == "CRYSTAL"
    assert [r["calc_type"] for r in c.rows()] == ["MD", "OPT", "FREQ"]
    node = c.status()["materials"][0]["nodes"][-1]
    assert node["calc_id"] == freq["calc_id"] and FREQ_DIRECT in node["handoff"]
    assert FREQ_DIRECT in c.status_text()
    c.dump("freq_direct")


def test_freq_after_a_crystal_reoptimization(tmp_path):
    """``--freq-geometry reoptimize``: the spec puts a CRYSTAL OPT before the FREQ (FREQ_REOPTIMIZE; the plan's
    sequence and ``--status`` show it); the OPT is written from the QE run, the FREQ by CRYSTAL's own generator from
    that OPT, and neither is flagged."""
    from mace.codes.handoff import FREQ_REOPTIMIZE
    from mace import codes
    c, md = _chain_with(tmp_path, DIMS["3D"], "--frame", "last", "--md-supercell", "use",
                        "--freq-geometry", "reoptimize", sp_step="FREQ", crystal=DIAMOND_CRYSTAL)
    plan = json.loads(c.plan_file.read_text())
    assert plan["workflow_sequence"] == ["MD", "OPT", "OPT2", "FREQ"] == c.check["sequence"]
    note = FREQ_REOPTIMIZE.format(child=codes.entry("crystal").label)
    assert note in json.dumps(c.check) or note in "\n".join(c.texts), c.check
    (qe,) = c.of_step("OPT")
    (opt2,) = c.of_step("OPT2")
    (freq,) = c.of_step("FREQ")
    assert (opt2["code"], opt2["calc_type"], settings_of(opt2)["generation_method"]) == ("crystal", "OPT2", "handoff")
    assert opt2["geometry_source_calc_id"] == qe["calc_id"]
    assert (freq["code"], freq["calc_type"], freq["status"]) == ("crystal", "FREQ", "completed")
    assert settings_of(freq).get("parent_calc_id", settings_of(freq).get("generated_from")) == opt2["calc_id"]
    assert not json.loads(c.as_made(freq["calc_id"])["flags_json"] or "{}").get("nonstationary")
    assert "MD -> OPT -> OPT2 -> FREQ" in c.status_text()
    c.dump("freq_reoptimize")


# --- case 3: sampled frames, one branch per frame ----------------------------------------------------------------

def _sampled(c, md, count):
    from mace import codes
    from mace.core.run import RunHandle
    from mace.core.trajectory import FrameRule, select_frames
    lmp = Path(md["input_file"])
    handle = RunHandle(material_id=md["material_id"], code="lammps", work_dir=str(lmp.parent), job_name=lmp.stem)
    backend = codes.get("lammps")
    return tuple(select_frames(backend.trajectory_of(handle), backend.thermo_series(handle),
                               FrameRule("sample", count=count)).indices)


def test_sampled_frames_make_one_branch_each(tmp_path):
    """``--frame sample:2`` on the QE step (the unthinned EC run): two QE OPT rows, one per sampled frame
    (``frame_branch`` = its index, names ``_f<i>``), each with its own CRYSTAL SP in its branch (the QE row of the
    branch its parent); ``--status`` lists every row with its branch."""
    c = Chain(tmp_path, DIMS["0D"])
    c.md = "h5-EC-md-whole"
    _ase()
    sequence, steps = chain_spec(DIMS["0D"])
    md = c.start(sequence, steps, "--frame", "sample:2", "--md-supercell", "use")
    c.run_all()
    want = _sampled(c, md, 2)
    assert len(set(want)) == 2
    opts = sorted(c.of_step("OPT"), key=lambda r: settings_of(r)["frame_branch"])
    sps = sorted(c.of_step("SP"), key=lambda r: settings_of(r)["frame_branch"])
    assert [settings_of(r)["frame_branch"] for r in opts] == sorted(want) == \
        [settings_of(r)["frame_branch"] for r in sps]
    for qe, sp in zip(opts, sps):
        b = settings_of(qe)["frame_branch"]
        assert qe["code"] == "qe" and sp["code"] == "crystal" and qe["status"] == sp["status"] == "completed"
        assert json.loads(c.as_made(qe["calc_id"])["flags_json"])["from_trajectory_frame"] == \
            {"rule": "sample:2", "index": b}
        assert Path(qe["input_file"]).parent.name.endswith("_f%d" % b)
        assert settings_of(sp)["parent_calc_id"] == qe["calc_id"] == sp["geometry_source_calc_id"]
        deck = Path(sp["input_file"])
        assert deck.stem.endswith("_f%d" % b) and deck.parent.name.endswith("_f%d" % b)
    steps = dict(status_nodes(c.status()))
    assert sorted(steps) == sorted(r["calc_id"] for r in c.rows())
    for qe, sp in zip(opts, sps):
        b = settings_of(qe)["frame_branch"]
        assert (steps[qe["calc_id"]], steps[sp["calc_id"]]) == ("OPT_2#f%d" % b, "SP_3#f%d" % b)
    text = c.status_text()
    assert re.search(r"(?m)^\s+EC\s+completed\s+completed 2/2\s+completed 2/2\s*$", text), text
    c.dump("sampled")
    (tmp_path / "transcripts" / "sampled_status.txt").write_text(c.status_text(), encoding="utf-8")


@pytest.mark.xfail(strict=True, reason="the LAMMPS reader takes a dump's frame stride from its dump command, not from "
                                       "the dump's own timesteps, so a thinned trajectory's frames have no thermo row "
                                       "and every frame rule but last is refused")
def test_sampled_frames_of_a_thinned_periodic_trajectory(tmp_path):
    """The 3D chain with ``--frame sample:2`` on PL-HP1's (thinned) diamond run: two QE branches."""
    c, md = _chain_with(tmp_path, DIMS["3D"], "--frame", "sample:2", "--md-supercell", "use",
                        start_only=True)
    c.finish(md)
    assert len(c.of_step("OPT")) == 2, settings_of(c.row(md["calc_id"])).get("handoff_refused")


# --- case 4: the refusals --------------------------------------------------------------------------------------

def test_a_properties_step_after_qe_is_refused_by_the_check(tmp_path):
    """QE OPT → CRYSTAL BAND: the spec's check refuses it with RESTART_NEEDS_SAME_CODE and its fix (exit 2), and
    ``--write-plan`` writes nothing."""
    import subprocess
    import sys
    from mace import codes
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    _ase()
    c = Chain(tmp_path, DIMS["3D"])
    sequence, steps = chain_spec(DIMS["3D"], "BAND")
    import test_codes_lammps_write as plb
    from test_cli_code_qe import p1_cif
    (tmp_path / "in").mkdir()
    p1_cif(plb.STRUCTURES["diamond"](), tmp_path / "in" / "diamond.cif")
    spec = {"version": 2, "inputs": {"type": "cif", "files": ["in/diamond.cif"]}, "sequence": sequence,
            "steps": steps}
    (tmp_path / "chain.json").write_text(json.dumps(spec))
    reason = RESTART_NEEDS_SAME_CODE.format(kind="BAND", child=codes.entry("crystal").label,
                                            parent=codes.entry("qe").label)
    for extra in ([], ["--write-plan"]):
        p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--spec",
                            "chain.json", "--frame", "last", "--md-supercell", "use", *extra, "--json"],
                           cwd=str(tmp_path), env=c.env, capture_output=True, text=True, timeout=300)
        c.texts.append(p.stdout + p.stderr)
        assert p.returncode == 2, p.stdout + p.stderr
        doc = json.loads(p.stdout)
        assert doc["ok"] is False and doc["error"] == "steps.BAND_3: %s. Fix: add SP@crystal before BAND_3" % reason
    assert not (tmp_path / "workflow_configs").exists() or not list((tmp_path / "workflow_configs").glob("*.json"))
    c.dump("refused_band")


def test_an_md_supercell_set_to_stop_is_refused_on_the_md_row(tmp_path):
    """``--md-supercell stop`` on a supercell frame: no QE row; MD_SUPERCELL_STOP on the MD row
    (``handoff_refused``, no fix), in ``--status`` (text and JSON) and in the GUI's workflow view."""
    from mace import codes
    from mace.codes.handoff import MD_SUPERCELL_STOP
    c, md = _chain_with(tmp_path, DIMS["3D"], "--frame", "last", "--md-supercell", "stop")
    reason = MD_SUPERCELL_STOP.format(m=DIMS["3D"].copies, child=codes.entry("qe").label)
    assert [r["calc_id"] for r in c.rows()] == [md["calc_id"]]
    assert settings_of(c.row(md["calc_id"]))["handoff_refused"] == [{"step": "OPT_2", "reason": reason, "fix": None}]
    text = c.status_text()
    assert reason in text, text
    doc = c.status()
    assert reason in json.dumps(doc["materials"])
    from mace.gui import workflow as wf
    view = wf.status_view(c.plan_file.parent.parent, "", c.wid, None)
    assert reason in json.dumps(view)
    c.dump("refused_supercell")


def test_a_restart_across_codes(tmp_path):
    """``execution.guessp_restart`` on: a CRYSTAL SP after the QE OPT starts from no wavefunction (a foreign parent
    never stages GUESSP: MIXED §2.6), and CRYSTAL's ``stage_restart`` for that parent is RESTART_NEEDS_SAME_CODE
    (MIXED §3's restart row: no ``mace_cli`` route stages a restart from a step of another code)."""
    from mace import codes
    from mace.codes.handoff import RESTART_NEEDS_SAME_CODE
    from mace.core.calculation import CalculationSpec
    from mace.core.refusal import RefusedError
    from mace.core.run import RunHandle
    c, md = _chain_with(tmp_path, DIMS["3D"], "--frame", "last", "--md-supercell", "use",
                        execution={"guessp_restart": True})
    assert json.loads(c.plan_file.read_text())["execution_settings"]["guessp_restart"] is True
    (qe,) = c.of_step("OPT")
    (sp,) = c.of_step("SP")
    deck = Path(sp["input_file"])
    assert "GUESSP" not in deck.read_text().split() and not list(deck.parent.glob("*.f20"))
    parent = RunHandle(material_id=qe["material_id"], code="qe", work_dir=str(Path(qe["input_file"]).parent),
                       job_name=Path(qe["input_file"]).stem, calc_id=qe["calc_id"])
    from mace.methods import dft
    child = CalculationSpec(method=dft.descriptor("HSE06-D3"), calc_type="SP", code="crystal")
    with pytest.raises(RefusedError) as e:
        codes.get("crystal").stage_restart(child, parent, deck.parent, deck.stem)
    assert e.value.refusals[0].reason == RESTART_NEEDS_SAME_CODE.format(
        kind="SP", child=codes.entry("crystal").label, parent=codes.entry("qe").label)


# --- case 9: the GUI builder's spec ------------------------------------------------------------------------------

def _plan_of(c, spec_doc, *flags, name="spec.json"):
    """``--write-plan --json`` of ``spec_doc`` in ``c.root``: the written plan."""
    (c.root / name).write_text(json.dumps(spec_doc))
    doc = json.loads(c.mace("workflow", "--spec", name, *flags, "--write-plan", "--json", cwd=c.root).stdout)
    return json.loads(Path(doc["plan_file"]).read_text())


def test_the_gui_builders_spec(tmp_path):
    """The New Workflow builder's version 2 spec (``tests/data/mixed/gui_spec_v2.json``: CRYSTAL OPT → QE SP →
    CRYSTAL BAND, written by the GUI; README) gets the check the GUI showed for it (``gui_check_refused.json``: BAND
    after the QE SP refused with RESTART_NEEDS_SAME_CODE and its fix, the verdicts of both edges), through
    ``mace_cli`` and through ``spec.validate_spec``; without the refused step its plan is the plan the CLI's own
    form writes (``--step-code SP_2=qe`` on a spec that names no code): one plan from either route (round 67)."""
    import subprocess
    import sys
    import test_codes_lammps_write as plb
    from test_cli_code_qe import p1_cif
    from mace.workflow import spec as wspec
    _ase()
    c = Chain(tmp_path, DIMS["3D"])
    (tmp_path / "in").mkdir()
    p1_cif(plb.STRUCTURES["diamond"](), tmp_path / "in" / "diamond.cif")
    gui = json.loads((MIXED / "gui_spec_v2.json").read_text())
    want = json.loads((MIXED / "gui_check_refused.json").read_text())
    shutil.copyfile(MIXED / "gui_spec_v2.json", tmp_path / "gui_spec_v2.json")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "workflow", "--spec",
                        "gui_spec_v2.json", "--json"], cwd=str(tmp_path), env=c.env, capture_output=True, text=True,
                       timeout=300)
    c.texts.append(p.stdout + p.stderr)
    assert p.returncode == 2, p.stdout + p.stderr
    got = json.loads(p.stdout)
    assert (got["ok"], got["error"]) == (want["ok"], want["error"])
    # the verdicts the builder shows beside the error: spec.validate_spec + spec.edge_verdicts, the GUI's function
    from mace.gui import workflow_build
    checked = wspec.validate_spec(gui, tmp_path)
    assert sorted(wspec.edge_verdicts(checked)) == sorted(want["verdicts"]) == ["BAND_3", "SP_2"]
    verdicts = workflow_build.edge_verdicts_of({"spec.json": json.dumps(gui)}, tmp_path)
    assert verdicts == want["verdicts"]
    band = verdicts["BAND_3"]
    assert (band["status"], band["refusals"][0]["fix"], band["inserts"]) == ("refused", "SP@crystal", ["SP@crystal"])
    kept = dict(gui, sequence=["OPT", "SP"])
    by_gui = _plan_of(c, kept, name="gui_kept.json")
    by_flag = _plan_of(c, {k: v for k, v in kept.items() if k != "steps"}, "--step-code", "SP_2=qe",
                       name="flag.json")
    assert by_gui["plan_version"] == by_flag["plan_version"] == 2
    assert by_gui["workflow_sequence"] == by_flag["workflow_sequence"] == ["OPT", "SP"]
    assert by_gui["step_configurations"] == by_flag["step_configurations"]
    assert by_gui["step_configurations"]["SP_2"]["code"] == "qe"
    c.dump("gui_spec")


def test_the_fixture_folder_is_its_manifest():
    """``tests/data/mixed/``: every file but the README and the manifest is in ``MANIFEST.json`` with its size and
    sha256; at most 64 KiB a file and 1 MB in all."""
    import hashlib
    man = json.loads((MIXED / "MANIFEST.json").read_text())
    listed = {}
    for entry, doc in man.items():
        for name, rec in doc["files"].items():
            listed[str(Path(doc.get("folder", "")) / name)] = rec
    here = sorted(str(p.relative_to(MIXED)) for p in MIXED.rglob("*")
                  if p.is_file() and p.name not in ("README.md", "MANIFEST.json"))
    assert sorted(listed) == here
    total = 0
    for rel, rec in listed.items():
        data = (MIXED / rel).read_bytes()
        assert (len(data), hashlib.sha256(data).hexdigest()) == (rec["bytes"], rec["sha256"]), rel
        assert len(data) <= 64 * 1024, rel
        total += len(data)
    assert total <= 1024 * 1024


# --- case 7: the dev-node smoke's own runs, replayed through the workflow ----------------------------------------

SMOKE = MIXED / "smoke-water"
SMOKE_MD = "water_md_lmp_nvt298p15K_UFF4MOF"
SMOKE_QE = "water_dft_qe_opt_PBE-D3_pdnc04"
#: the smoke's chain (tests/data/mixed/README.md): the water CIF, LAMMPS NVT of 400 steps (seed 20261116), a PBE-D3
#: QE relaxation of its last frame, the ladder's CRYSTAL SP; .pwo:1262 "Final energy = -35.4346829213 Ry"
WATER = Dim("water", None, SMOKE / SMOKE_MD, SMOKE / SMOKE_QE, SMOKE / "water_sp.out.xz",
            {"method.functional": "PBE", "method.dispersion": "D3BJ", "qe.ecutwfc": 96.0},   # .pwi: ecutwfc = 96
            1, 3, 3, "MOLECULE", -35.4346829213,
            cif=SMOKE / "water.cif", md_options=(("md.steps", 400), ("md.seed", 20261116)))


#: the run's CRYSTAL deck was written before the point groups (PB-SYM-c, L7): every atom in point group 1, so the replay
#: asks for it by the converter's own option (R456-E-7, R456-A-4); the default deck is checked beside it
RUN_DECK = {"SP_3": {"code": "crystal", "overrides": {"low_dim_symmetry": "NONE"}}}
#: the committed deck's title is the hand-off CIF's old name; R456-E-2 titles the deck by the job (``water_sp``), the
#: one line that differs (a title enters no calculation); written by hand here, so the rule is pinned once
RUN_TITLE = ("structure_MOLECULE_SP_symm_PBE-D3_POB-TZVP-REV2", "water_sp_MOLECULE_SP_symm_PBE-D3_POB-TZVP-REV2")


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke_water")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MACE_QE_PSEUDO_ROOT", pseudo_root(tmp_path_factory))
        c, md = run_chain(root, WATER, md=SMOKE / SMOKE_MD, extra=RUN_DECK)
    c.dump("smoke_water")
    return c, md


def test_the_smoke_replayed_through_the_workflow(smoke):
    """The first real three-code run, kept for CI: the workflow writes the inputs the dev-node runs ran (the MD
    input ``mace convert`` wrote; the QE input and the CRYSTAL deck QL-NEXT's ``mace next`` wrote from the same
    parents: one cross-code hand-off on both routes), and stores the three runs with their lineage."""
    c, md = smoke
    lmp = Path(md["input_file"])
    from test_lammps_e2e import _unversioned          # the stored run keeps the version it was written with
    for tail in (".lmp", ".data"):
        written, ran = lmp.with_suffix(tail).read_text(), (SMOKE / (SMOKE_MD + tail)).read_text()
        assert _unversioned(written) == _unversioned(ran), tail
    (qe,) = c.of_step("OPT")
    (sp,) = c.of_step("SP")
    assert Path(qe["input_file"]).read_text() == (SMOKE / (SMOKE_QE + ".pwi")).read_text()
    run, got = (SMOKE / "water_sp.d12").read_text().split("\n"), Path(sp["input_file"]).read_text().split("\n")
    assert (run[0], got[0]) == RUN_TITLE
    assert [(i, a, b) for i, (a, b) in enumerate(zip(run, got)) if a != b] == [(0,) + RUN_TITLE]
    assert len(run) == len(got)
    assert [(r["code"], r["status"]) for r in c.rows()] == [("lammps", "completed"), ("qe", "completed"),
                                                            ("crystal", "completed")]
    values = stored(c.db, qe["calc_id"])
    assert values["total_energy_plus_d3_au"] == pytest.approx(WATER.qe_final_ry / 2, abs=5e-9)
    # water_sp.out (xz):561 "TOTAL ENERGY + DISP (AU)        -7.6366394747131E+01"
    assert stored(c.db, sp["calc_id"])["total_energy_plus_d3_au"] == pytest.approx(-76.366394747131, abs=1e-12)
    assert (qe["geometry_source_calc_id"], sp["geometry_source_calc_id"]) == (md["calc_id"], qe["calc_id"])
    for r, parent in ((md, None), (qe, md["calc_id"]), (sp, qe["calc_id"])):
        assert_db_gui_cli(c, r["calc_id"], parent)


@pytest.fixture(scope="module")
def smoke_default(tmp_path_factory):
    """The same chain with the CRYSTAL step at its defaults (no override)."""
    root = tmp_path_factory.mktemp("smoke_water_default")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MACE_QE_PSEUDO_ROOT", pseudo_root(tmp_path_factory))
        c, _ = run_chain(root, WATER, md=SMOKE / SMOKE_MD)
    return c


def test_the_smoke_default_deck_is_mace_next_s(smoke, smoke_default, tmp_path):
    """At its defaults the workflow's CRYSTAL step writes the deck ``mace next --code crystal`` writes from the same QE
    run (byte for byte): point group 8, m(z) (CRYSTAL23 manual Appendix A.4), with the three atoms on the plane; the
    replayed chain's own deck (``low_dim_symmetry: NONE``) is ``mace next --low-dim-symmetry none``'s."""
    c, _ = smoke
    (qe,) = smoke_default.of_step("OPT")
    (sp,) = smoke_default.of_step("SP")
    default = Path(sp["input_file"]).read_text()
    assert default.split("\n")[1:4] == ["MOLECULE", "8", "3"]
    for flags, want in (((), default), (("--low-dim-symmetry", "none"), Path(c.of_step("SP")[0]["input_file"]))):
        out = tmp_path / ("o%d" % len(flags))
        r = c.mace("next", "--code", "crystal", "--calc-type", "SP", "--batch", *flags, "--output-dir", str(out),
                   qe["output_file"], cwd=tmp_path)
        text = (out / "water_sp.d12").read_text()
        assert text == (want if isinstance(want, str) else want.read_text()), r.stdout[-2000:]
