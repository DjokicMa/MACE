"""FIX-P456a1: the merged tree's regressions with new cases. A broken ASE refuses the four multi-element nanostructure
kinds as BK82 says (F456-01b: PB-N4's plain ASE imports through ``deps.load``, as FIX-P3f did for PB-N2's kinds); a
cross-code follow-up shows one banner in the GUI and the CLI (F456-11); a CRYSTAL output into LAMMPS without ASE is
the writer's refusal, rc 1 (F456-12).

Independent sources (V2):
- the refusal: BK81's ``MISSING_PACKAGE`` sentence, typed in ``test_fix_p3f_builder.MISSING`` from
  ``contracts/BUILDER.md``, with each kind's title from its manifest (``mace/builder/kinds/nano_multi.py``); the
  broken package: ``tests/data/import_break/sitecustomize.py`` (every import of ``ase`` raises ``ImportError``);
- MgO: rock salt, a = 4.212 Å (``test_fix_p3f_builder``'s cell); graphene: a = √3 × 1.42 Å, atoms at (1/3, 1/3) and
  (2/3, 2/3) of the 60° cell (``test_bld_nano_multi._graphene60``); the 0D source: MgO's eight cell atoms as a cluster;
- the banner: the CLI's ``--explain-defaults`` lines of the follow-up (decision 43's banner first, ``cli.py``
  ``run.follow_up().banner``); the CRYSTAL OPT output: ``tests/data/crystal17/2-dense-3d/diamond/OPT``
  (``test_cli_code_lammps.test_convert_of_another_codes_run``'s parent);
- the no-ASE refusal: ``mace.codes.cli.NO_ASE_WRITER`` with ``ASE_PURPOSE["lammps"]``, the text INT-P456 R1 quotes
  from CI's job without ASE.
"""
import lzma

import pytest

from test_cli_code_lammps import NO_ASE_SITE
from test_cli_code_qe import DIAMOND_CIF, child_env, mace
from test_fix_p3f_builder import MISSING, child, title

NANO_MULTI = """
import json, math, sys
from mace import builder
from mace.builder import jobs
from mace.builder.base import NOCTX
from mace.core.refusal import RefusedError
from mace.core.structure import Structure
a = 4.212
cube = [(0, 0, 0), (0, a / 2, a / 2), (a / 2, 0, a / 2), (a / 2, a / 2, 0), (a / 2, 0, 0), (0, a / 2, 0), (0, 0, a / 2),
        (a / 2, a / 2, a / 2)]
mgo = Structure.from_cell([12] * 4 + [8] * 4, cube, [(a, 0, 0), (0, a, 0), (0, 0, a)], pbc=(True,) * 3)
cluster = Structure.from_cell([12] * 4 + [8] * 4, cube, None, pbc=(False,) * 3)
g = 1.42 * math.sqrt(3.0)
c = [(g, 0.0), (g / 2, g * math.sqrt(3.0) / 2)]
xy = [(f[0] * c[0][0] + f[1] * c[1][0], f[0] * c[0][1] + f[1] * c[1][1]) for f in ((1 / 3, 1 / 3), (2 / 3, 2 / 3))]
sheet = Structure.from_cell([6, 6], [(x, y, 0.0) for x, y in xy], ((*c[0], 0.0), (*c[1], 0.0), None),
                            pbc=(True, True, False))
sources = {"nano.carve": mgo, "nano.roll": sheet, "nano.compose": cluster, "nano.orderings": cluster}
values = {"nano.carve": {}, "nano.roll": {"roll.n": 6, "roll.m": 6},
          "nano.compose": {"compose.mode": "random", "compose.ratio": "Mg=0.5 Ca=0.5"},
          "nano.orderings": {"orderings.elements": ("Mg", "Ca")}}
kind = builder.get(sys.argv[1])
registry = builder.default_registry()
try:
    # Registry.run's and the job's checks, then the kind itself (an enumerating kind's candidates read too)
    _, _, vals, seed = jobs._validated(registry, kind, sources[kind.id], values[kind.id], "plan")
    out = registry.resolve(kind.fn)(sources[kind.id], vals, ctx=NOCTX, seed=seed)
    if kind.enumerates:
        list(out)
    got = None
except RefusedError as exc:
    got = [r.reason for r in exc.refusals]
print(json.dumps({"refused": got}))
"""


@pytest.mark.parametrize("kind_id", ["nano.carve", "nano.roll", "nano.compose", "nano.orderings"])
def test_a_broken_ase_refuses_the_multi_element_nano_kinds(tmp_path, kind_id):
    """F456-01b (BK82 for PB-N4's kinds): the kind's first ASE import is its refusal, never a traceback."""
    out = child(tmp_path, NANO_MULTI, "ase", kind_id)
    assert out == {"refused": [MISSING.format(kind=title(kind_id), package="ase")]}


def _crystal_opt(tmp_path):
    out = tmp_path / "diamond.out"
    out.write_bytes(lzma.decompress((DIAMOND_CIF.parent / "diamond_opt.out.xz").read_bytes()))
    return out


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_cross_code_follow_shows_the_clis_banner_in_the_gui(tmp_path, code):
    """F456-11: the GUI's follow-up banner (``layout.follow.banner``) of a CRYSTAL OPT run is the CLI's: the first
    lines ``mace convert --code <code> --explain-defaults <run>`` prints."""
    from test_code_follow import _form
    out = _crystal_opt(tmp_path)
    proc = mace(child_env(tmp_path), "convert", "--code", code, "--explain-defaults", out.name, cwd=tmp_path)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    status, form = _form(tmp_path, {"selection": {"code": code, "calc_type": "SP"}, "values": {}, "path": out.name,
                                    "host": "setup"})
    assert status == 200, form
    banner = form["layout"]["follow"]["banner"]
    assert banner and banner[0].endswith("from the CRYSTAL run diamond (a cross-code follow-up):"), banner
    assert proc.stdout.splitlines()[:len(banner)] == banner, (banner, proc.stdout[:2000])


def test_a_crystal_output_into_lammps_without_ase_is_the_writers_refusal(tmp_path):
    """F456-12: the cross-code route of ``test_convert_of_another_codes_run`` on a machine without ASE (CI's pytest
    job): the writer's refusal, rc 1, nothing written."""
    from mace.codes import cli
    site = tmp_path / "noase"
    site.mkdir()
    (site / "sitecustomize.py").write_text(NO_ASE_SITE, encoding="utf-8")
    work = tmp_path / "w"
    work.mkdir()
    out = _crystal_opt(work)
    proc = mace(child_env(tmp_path, PYTHONPATH=str(site)), "convert", "--code", "lammps", "--batch", out.name, cwd=work)
    assert proc.returncode == 1 and "Traceback" not in proc.stderr, proc.stderr[-3000:]
    # its last line (the database module's own "ASE not available" warning may come first on this route)
    assert proc.stderr.splitlines()[-1] == cli.NO_ASE_WRITER.format(code="lammps", purpose=cli.ASE_PURPOSE["lammps"])
    assert sorted(p.name for p in work.iterdir()) == [out.name]


@pytest.mark.parametrize("folder, want", [("COOP/diamond_coop.out.xz", ["NEWK", "COOP", "COHP"]),
                                          ("DOSS/diamond_doss.out.xz", ["NEWK", "DOSS"])])
def test_the_progress_plan_of_a_properties_output_without_its_deck(folder, want):
    """F456-16 (``mace/cluster/progress.py`` reads ``is_coop_output`` from ``mace.codes.crystal.detect``): a COOP/COHP
    run, whose output prints DOSS's banner too, is still told apart from a DOSS run. The example suite's CRYSTAL23
    diamond runs; the blocks are each run's own deck (``diamond_coop.d3``: NEWK, COOP, COHP; ``diamond_doss.d3``)."""
    from helpers import REPO_ROOT
    from mace.cluster import progress
    out = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / folder
    text = lzma.decompress(out.read_bytes()).decode("utf-8", "replace")
    deck = (out.parent / out.name.replace(".out.xz", ".d3")).read_text(encoding="utf-8")
    assert [b for b in want if b in deck.upper().split()] == want          # the deck's own blocks
    assert progress.properties_plan("", text) == want


GRAPHENE_XYZ = ('2\nLattice="2.459512 0.000000 0.000000 1.229756 2.130000 0.000000 0.000000 0.000000 20.000000" '
                'Properties=species:S:1:pos:R:3 pbc="T T F"\nC 1.229756 0.710000 10.000000\nC 2.459512 1.420000 '
                '10.000000\n')
CLI_CASES = [("nano.carve", "mgo.cif", ["--out", "p2.extxyz"]),
             ("nano.roll", "g.extxyz", ["--roll-n", "6", "--roll-m", "6", "--out", "t.extxyz"]),
             ("nano.compose", "p.extxyz", ["--compose-mode", "random", "--compose-ratio", "Mg=0.5 Ca=0.5", "--out",
                                           "q.extxyz"]),
             ("nano.orderings", "p.extxyz", ["--orderings-elements", "Mg,Ca", "--jobs-max-candidates", "2", "--out",
                                             "job"])]


@pytest.mark.parametrize("kind_id, source, args", CLI_CASES, ids=[c[0] for c in CLI_CASES])
def test_the_cli_of_the_multi_element_nano_kinds_never_prints_a_traceback(tmp_path, kind_id, source, args):
    """F456-01 through ``mace_cli`` (the Builder review's sweep: the CLI printed a traceback for these four kinds):
    with ASE a result (rc 0, the "Wrote" line or the job), with a broken ASE a refusal (rc 2, the reader's BK81
    sentence), never a stack trace. Sources: MgO (``test_fix_p3f_builder.MGO_CIF``), a graphene sheet (a = √3 ×
    1.42 Å, atoms at (1/3, 1/3) and (2/3, 2/3) of the 60° cell), the particle nano.carve writes from MgO."""
    pytest.importorskip("ase", reason="mace build run reads its --input with ASE")
    from test_fix_p3f_builder import MGO_CIF, mace as build_cli
    (tmp_path / "mgo.cif").write_text(MGO_CIF, encoding="utf-8")
    (tmp_path / "g.extxyz").write_text(GRAPHENE_XYZ, encoding="utf-8")
    made = build_cli(tmp_path, "build", "run", "nano.carve", "--input", "mgo.cif", "--no-input", "--out", "p.extxyz")
    assert made.returncode == 0 and "Traceback" not in made.stdout + made.stderr, made.stderr[-3000:]
    ok = build_cli(tmp_path, "build", "run", kind_id, "--input", source, "--no-input", *args)
    assert ok.returncode == 0 and "Traceback" not in ok.stdout + ok.stderr, (ok.stdout[-3000:], ok.stderr[-3000:])
    broken = build_cli(tmp_path, "build", "run", kind_id, "--input", source, "--no-input", *args[:-1], "x-" + args[-1],
                       broken="ase")
    out = broken.stdout + broken.stderr
    assert broken.returncode == 2 and "Traceback" not in out, out[-3000:]
    assert out.splitlines()[-1].startswith("mace build run: ") and "needs the Python package ase" in out, out[-3000:]
