#!/usr/bin/env python3
"""Build the Builder section of examples/suite: recipes made with `mace build run`, each with its build record.

    python examples/gui/build_recipes.py --dest DIR [--only ID ...] [--manifest PATH]

Every file a recipe ships is what `mace build run` writes today: each step of the table below runs through
mace_cli as a child process, in the recipe's own folder ``<dest>/builder/<family>/<recipe>/``, with
``--no-input`` and relative inputs, so ``mace build rebuild <file> --root <recipe folder>`` replays it from any
copy of the suite. Nothing is edited by hand. A structure step writes ``<stem>.cif`` (3D) or ``<stem>.extxyz``
(0D-2D) under the name `mace build run` gives by default, with its ``<stem>.build.json``; a report step writes
``X.json`` and ``X.build.json``; an enumerating step writes its job folder (``job.json``, ``index.jsonl``,
``candidates/``; a candidate's record is the job's).

Inputs are MACE's own or CC0: the files of tests/data/builder_recipes/inputs/ (MgO.extxyz is the rock-salt cell
of examples/gui/structures/MgO.cif, a = 4.2120 Å, as its primitive cell; graphene.extxyz is the suite's own
graphene layer, the lattice constant of 3-slab-2d/graphene/SP/graphene_sp.d12 and the fractional coordinates
of its output; hBN.extxyz is the suite's h-BN layer the same way, from 3-slab-2d/hBN/SP/hBN_sp.d12), and COD
entry 1000053 (public domain), fetched. The framework is built with PORMAKE from the blocks named in its
PROVENANCE.txt. The other recipes build from numbers in their commands: diamond's a = 3.54481120 Å is the suite's
(2-dense-3d/diamond/CPHF/diamond_cphf.d12), rock salt's a = 5.64 Å and copper's a = 3.61 Å are textbook values
(copper's is ASE's reference state).

``add_to_manifest`` adds the recipes to a copy of the committed manifest (the families of
``sections.builder``, one file record per file, stored ``.xz`` over 32 KiB as the rest of the suite) and the
README and .gitignore are written again from it (examples/gui/build_suite.py). This script never rebuilds the
CRYSTAL part of the suite.
"""
from __future__ import annotations

import argparse
import copy
import json
import lzma
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITE = REPO / "examples" / "suite"
INPUTS = REPO / "tests" / "data" / "builder_recipes" / "inputs"
MACE_CLI = REPO / "mace_cli"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: the suite's storage rule (examples/gui/build_suite.py COMPRESS_OVER): a file over 32 KiB is stored .xz
COMPRESS_OVER = 32 * 1024
#: the replay classes from the strictest to the loosest (a recipe's class is its loosest step's)
REPLAY_ORDER = ("exact", "tolerance", "stored")
SEED = "1"
#: the flat benzene molfile of tests/test_bld_sketch.py (BENZENE): what a user draws in the sketcher
BENZENE_MOLFILE = """
  test          2D

  6  6  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.4000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124   -0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2124    0.7000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  2  3  1  0
  3  4  2  0
  4  5  1  0
  5  6  2  0
  6  1  1  0
M  END
"""
#: Build Crystal's sites of the three crystals the recipes start from (setting 1)
DIAMOND = ["crystal.build", "--crystal-group", "227", "--crystal-a", "3.54481120", "--crystal-sites", "C 0 0 0"]
ROCK_SALT = ["crystal.build", "--crystal-group", "225", "--crystal-a", "5.64", "--crystal-sites",
             "Na 0 0 0; Cl 0.5 0.5 0.5"]
COPPER = ["crystal.build", "--crystal-group", "225", "--crystal-a", "3.61", "--crystal-sites", "Cu 0 0 0"]

# The framework's provenance note (round 120, text B of the PORMAKE license research, with the blocks of this
# framework and the structure's first report).
HKUST1_PROVENANCE = """HKUST-1, Cu3(BTC)2, built by MACE's Builder (mace build run framework.build) with PORMAKE.

The framework: the RCSR net tbo; the nodes N10 (the benzene-1,3,5-triyl core of BTC; source: ToBaCCo) and N409
(the copper paddle-wheel; source: CoRE MOF 2019, public set, entry ACUFEK_clean); no edge block.

Built with PORMAKE (MIT License). Cite: Lee et al., ACS Appl. Mater. Interfaces 13, 23647 (2021),
doi:10.1021/acsami.1c02471. PORMAKE's block library draws on ToBaCCo (Colón, Gómez-Gualdrón, Snurr, Cryst.
Growth Des. 17, 5801 (2017)) and CoRE MOF 2019 (Chung et al., J. Chem. Eng. Data 64, 5985 (2019)); net
topologies from RCSR (O'Keeffe et al., Acc. Chem. Res. 41, 1782 (2008)).

MACE asserts no license on the generated structure. Upstream terms for reference: PORMAKE MIT; ToBaCCo code
LGPL-3.0 / GPL-3.0; CoRE MOF 2019 dataset CC BY 4.0; some PORMAKE blocks originate from Cambridge Structural
Database entries.

HKUST-1 was first reported by S.S.Y. Chui, S.M.F. Lo, J.P.H. Charmant, A.G. Orpen and I.D. Williams, Science 283,
1148 (1999).
"""

# The recipe table. A step is the argv of one `mace build run` after "run"; "{1}", "{2}", … stand for the file the
# first, second, … step wrote (a chain: a later step builds from it). Structure steps take the default file name; a
# report or a job step names its --out. "family" is the group of the recipe's main kind (``main_kind``);
# "dimensionality" is the periodicity of the final structure, or of a job's candidates (None for a report
# recipe); "network" and "environment" mark what the build and its rebuild need besides Python packages.
RECIPES: List[Dict[str, Any]] = [
    {"family": "cell", "id": "mgo-supercell", "title": "MgO 2 × 2 × 2 supercell", "dimensionality": 3,
     "inputs": ["MgO.extxyz"],
     "steps": [["cell.supercell", "--input", "MgO.extxyz", "--supercell-matrix", "2 0 0 0 2 0 0 0 2"]]},
    {"family": "cell", "id": "mgo-001-slab", "title": "MgO (001) slab, four layers, from the conventional cell",
     "dimensionality": 2, "inputs": ["MgO.extxyz"],
     "steps": [["cell.standardize", "--input", "MgO.extxyz", "--standardize-kind", "conventional"],
               ["cell.slab", "--input", "{1}", "--slab-hkl", "0", "0", "1", "--slab-layers", "4"]]},
    {"family": "molecule", "id": "ethylene-carbonate", "title": "Ethylene carbonate from its SMILES",
     "dimensionality": 0,
     "steps": [["molecule.from_smiles", "--smiles-text", "O=C1OCCO1", "--seed", SEED]]},
    {"family": "fetch", "id": "cod-mgo", "title": "MgO from COD entry 1000053 (CC0)", "dimensionality": 3,
     "network": True, "provenance": "COD entry 1000053 (CC0-1.0, public domain), fetched by fetch.cod",
     "steps": [["fetch.cod", "--cod-id", "1000053"]]},
    {"family": "fragments", "id": "toluene-from-benzene", "title": "Toluene: a methyl group on benzene",
     "dimensionality": 0,
     "steps": [["molecule.from_smiles", "--smiles-text", "c1ccccc1", "--seed", SEED],
               ["fragment.attach", "--input", "{1}", "--attach-atom", "7", "--attach-with", "library",
                "--attach-group", "CH3", "--seed", SEED]]},
    {"family": "frameworks", "id": "hkust-1", "title": "HKUST-1 from the tbo net (PORMAKE)", "dimensionality": 3,
     "environment": "pormake", "notice": ("PROVENANCE.txt", HKUST1_PROVENANCE),
     "provenance": "Built with PORMAKE (MIT License) from the RCSR net tbo and the blocks N10 (ToBaCCo) and N409 "
                   "(CoRE MOF 2019, CC BY 4.0); PROVENANCE.txt holds the citations",
     "steps": [["framework.build", "--framework-topology", "tbo", "--framework-nodes", "N10,N409"]]},
    {"family": "enumerate", "id": "toluene-groups",
     "title": "Fluorotoluenes: one F on each hydrogen site of toluene, duplicates removed", "dimensionality": 0,
     "steps": [["molecule.from_smiles", "--smiles-text", "Cc1ccccc1", "--seed", SEED],
               ["enumerate.groups", "--input", "{1}", "--groups-sites", "8,9,10,11,12,13,14,15", "--groups-set", "F",
                "--groups-max-per-cell", "1", "--jobs-max-candidates", "8", "--seed", SEED, "--out", "groups"],
               ["screen.dedupe", "--dedupe-job", "groups/job.json", "--out", "dedupe.json"]]},
    {"family": "surfaces", "id": "twisted-bilayer-graphene", "title": "Twisted bilayer graphene at 21.787°",
     "dimensionality": 2, "inputs": ["graphene.extxyz"],
     "steps": [["surface.moire", "--input", "graphene.extxyz", "--moire-angle", "21.787"]]},
    {"family": "nano", "id": "carbon-nanotube-6-6", "title": "(6, 6) armchair carbon nanotube", "dimensionality": 1,
     "steps": [["nano.tube", "--tube-n", "6"]]},
    {"family": "nano", "id": "copper-cluster", "title": "Cu13 icosahedral cluster", "dimensionality": 0,
     "steps": [["nano.cluster", "--cluster-element", "Cu", "--cluster-shape", "icosahedron", "--cluster-shells",
                "2"]]},
    {"family": "packing", "id": "water-box", "title": "16 water molecules in an 8 Å periodic box", "dimensionality": 3,
     "steps": [["pack.box", "--box-guest", "O", "--box-amount-by", "count", "--box-count", "16", "--box-size", "8",
                "8", "8", "--seed", SEED]]},
    # part b: the kinds of P4-B, P5-A and P5-B
    {"family": "cell", "id": "strained-diamond",
     "title": "Diamond from its space group, strained 2 % in every direction", "dimensionality": 3,
     "steps": [DIAMOND, ["cell.strain", "--input", "{1}", "--strain-mode", "hydrostatic", "--strain-percent", "2"]]},
    {"family": "frameworks", "id": "rock-salt-net", "title": "Rock salt from its space group, and its net (pcu)",
     "dimensionality": 3,
     "steps": [ROCK_SALT, ["topology.identify", "--input", "{1}", "--topology-mode", "atoms",
                           "--out", "topology.json"]]},
    {"family": "enumerate", "id": "silicon-in-diamond",
     "title": "Diamond with a quarter of its carbon atoms replaced by silicon, every distinct arrangement",
     "dimensionality": 3,
     "steps": [DIAMOND, ["enumerate.substitute", "--input", "{1}", "--subst-site", "C", "--subst-with", "Si",
                         "--subst-fraction", "0.25", "--jobs-max-candidates", "8", "--out", "substitute"]]},
    {"family": "enumerate", "id": "copper-gold-sqs", "title": "Cu-Au random alloy, a special quasirandom structure",
     "dimensionality": 3,
     "steps": [COPPER, ["enumerate.sqs", "--input", "{1}", "--sqs-composition", "Cu=0.5, Au=0.5", "--sqs-supercell",
                        "2 0 0 0 2 0 0 0 2", "--jobs-max-candidates", "1", "--seed", SEED, "--out", "sqs"]]},
    {"family": "generate", "id": "rock-salt-pyxtal", "title": "Random NaCl crystals of space group 225 (PyXtal)",
     "dimensionality": 3,
     "steps": [["generate.pyxtal", "--pyxtal-dim", "3", "--pyxtal-group", "225", "--pyxtal-species", "Na=4",
                "--pyxtal-species", "Cl=4", "--pyxtal-count", "2", "--seed", SEED, "--out", "pyxtal"]]},
    {"family": "surfaces", "id": "water-on-mgo-001", "title": "A water molecule on MgO (001)", "dimensionality": 2,
     "inputs": ["MgO.extxyz"],
     "steps": [["cell.standardize", "--input", "MgO.extxyz", "--standardize-kind", "conventional"],
               ["cell.slab", "--input", "{1}", "--slab-hkl", "0", "0", "1", "--slab-layers", "2"],
               # the water's O on top of a surface Mg (ontop site 2; site 1 is a surface O), O-Mg 2.15 Å
               ["surface.adsorbate", "--input", "{2}", "--adsorbate-molecule", "O", "--adsorbate-hydrogens",
                "--adsorbate-site", "ontop", "--adsorbate-index", "2", "--adsorbate-height", "2.15", "--seed", SEED]]},
    {"family": "surfaces", "id": "graphene-hbn-interface", "title": "Graphene on h-BN, a strained interface",
     "dimensionality": 2, "inputs": ["graphene.extxyz", "hBN.extxyz"],
     "steps": [["surface.interface", "--input", "graphene.extxyz", "--interface-film", "hBN.extxyz"]]},
    {"family": "polymers", "id": "polyethylene-chain", "title": "Polyethylene, a periodic chain of two repeats",
     "dimensionality": 1,
     "steps": [["polymer.chain", "--polymer-monomer", "[*:1]CC[*:2]", "--polymer-repeats", "2", "--seed", SEED]]},
    {"family": "polymers", "id": "polyethylene-oligomer", "title": "Polyethylene oligomer of four monomers, H-capped",
     "dimensionality": 0,
     "steps": [["polymer.oligomer", "--polymer-monomer", "[*:1]CC[*:2]", "--polymer-length", "4", "--seed", SEED]]},
    {"family": "molecule", "id": "benzene-sketch", "title": "Benzene from a drawn molfile", "dimensionality": 0,
     "steps": [["molecule.sketch", "--sketch-molfile", BENZENE_MOLFILE, "--seed", SEED]]},
    {"family": "bio", "id": "alanine-peptide", "title": "Tri-alanine, an extended peptide from its sequence",
     "dimensionality": 0,
     "steps": [["bio.peptide", "--peptide-sequence", "AAA"]]},
    {"family": "bio", "id": "b-dna-helix", "title": "B-DNA double helix of four base pairs (GCGC)", "dimensionality": 0,
     "steps": [["bio.nucleic", "--nucleic-sequence", "GCGC", "--nucleic-form", "B-DNA", "--nucleic-double"]]},
]

# What does not work yet with a recipe's files, and what to do instead (the suite README prints these under the
# table). Each line goes when MACE's fix for it lands.
NOTE_SAVE = ("`mace build save` and the Build tab's Save… refuse the CIF as edited (the CIF writer turns its cell); "
             "use the file as it is")
NOTE_GUI_REBUILD = ("the Build tab's Rebuild cannot find the recipe's input file (it says \"changed since the build\"); "
                    "rebuild from the command line: `mace build rebuild <file> --root <its folder>`")
NOTE_REPORT = "the Build tab shows no record for a report; print it with `mace build show X.build.json`"
NOTE_CANDIDATE = ("the Build tab shows no record for a candidate file; print it with "
                  "`mace build show <job>/candidates/<file>`")
NOTE_RERUN = "running the commands again makes a new job with other times, so its report records another job file"
# UXR2-ad row 13: no longer true at its head, so no longer listed: mgo-supercell's NOTE_SAVE (mace build save takes
# the CIF), the candidate copper-gold-sqs' mace build save refused, the slabs' refused CRYSTAL deck (the hand-off
# moves the slab onto its layer group's origin, F456-178), toluene-groups' rooted rebuild that said different
NOTES: Dict[str, List[str]] = {
    "mgo-supercell": [NOTE_GUI_REBUILD], "mgo-001-slab": [NOTE_GUI_REBUILD],
    "strained-diamond": [NOTE_GUI_REBUILD], "toluene-from-benzene": [NOTE_GUI_REBUILD], "hkust-1": [NOTE_SAVE],
    "rock-salt-net": [NOTE_GUI_REBUILD, NOTE_REPORT],
    "toluene-groups": [NOTE_GUI_REBUILD, NOTE_REPORT, NOTE_CANDIDATE, NOTE_RERUN],
    "silicon-in-diamond": [NOTE_GUI_REBUILD, NOTE_CANDIDATE],
    "copper-gold-sqs": [NOTE_GUI_REBUILD, NOTE_CANDIDATE], "rock-salt-pyxtal": [NOTE_CANDIDATE],
    "twisted-bilayer-graphene": [NOTE_GUI_REBUILD], "water-on-mgo-001": [NOTE_GUI_REBUILD],
    "graphene-hbn-interface": [NOTE_GUI_REBUILD],
}

#: a step's placeholder for an earlier step's file: "{1}" is the first step's
_STEP_FILE = re.compile(r"\{(\d)\}")
_WROTE = re.compile(r"^Wrote (\S+) \((\d+) atoms?, (\d)D\) and its build record (\S+)$", re.M)
_REPORT = re.compile(r"^Wrote (\S+) \(the report\) and its build record (\S+)$", re.M)


def _registry():
    from mace.builder import default_registry
    return default_registry()


def by_id(recipe_id: str) -> Dict[str, Any]:
    return next(r for r in RECIPES if r["id"] == recipe_id)


def step_kind(reg, step: List[str]):
    return reg.get(step[0])


def shape_of(kind) -> str:
    """A step's shape from the registry (BK40, BK59): a report kind, an enumerating kind's job, else a structure."""
    if kind.enumerates:
        return "job"
    return "report" if not kind.produces else "structure"


def main_kind(reg, kinds: List[str]):
    """The kind a recipe is about, whose group names its family folder: the enumerating step's, else the last
    step's (a chain's first steps make its input)."""
    ks = [reg.get(k) for k in kinds]
    return next((k for k in ks if k.enumerates), ks[-1])


def recipe_shape(reg, recipe: Mapping[str, Any]) -> str:
    """"job" when a step enumerates, "report" when every step is a report, else "structure"."""
    shapes = [shape_of(step_kind(reg, s)) for s in recipe["steps"]]
    if "job" in shapes:
        return "job"
    return "report" if all(s == "report" for s in shapes) else "structure"


def replay_of(reg, recipe: Mapping[str, Any]) -> str:
    """The loosest replay class of the recipe's steps."""
    return max((step_kind(reg, s).replay for s in recipe["steps"]), key=REPLAY_ORDER.index)


def needs_of(reg, recipe: Mapping[str, Any]) -> List[str]:
    """Every component the recipe's kinds declare (the registry's own lists), sorted."""
    return sorted({c for s in recipe["steps"] for c in step_kind(reg, s).components})


def unavailable(reg, recipe: Mapping[str, Any]) -> List[str]:
    """The grayed reasons of the recipe's kinds in this interpreter ([] when every kind can run)."""
    out: List[str] = []
    for s in recipe["steps"]:
        for r in reg.availability(step_kind(reg, s)):
            text = getattr(r, "reason", str(r))
            if text not in out:
                out.append(text)
    return out


def _mace(argv: List[str], cwd: Path, env: Optional[Mapping[str, str]], python: str) -> subprocess.CompletedProcess:
    e = dict(os.environ if env is None else env)
    e.pop("PYTHONPATH", None)
    e.setdefault("MACE_NO_BANNER", "1")
    return subprocess.run([python, str(MACE_CLI), "--no-banner", *argv], cwd=str(cwd), env=e, text=True,
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=1800)


def build_one(recipe: Mapping[str, Any], folder: Path, *, env: Optional[Mapping[str, str]] = None,
              python: str = sys.executable) -> Dict[str, Any]:
    """Run one recipe in ``folder`` (made empty first). Returns {commands, steps, atoms, dimensionality}."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name in recipe.get("inputs", ()):
        shutil.copyfile(INPUTS / name, folder / name)
    if recipe.get("notice"):
        name, text = recipe["notice"]
        (folder / name).write_text(text, encoding="utf-8")
    reg = _registry()
    commands, outs, atoms, dim = [], [], None, None
    for argv in recipe["steps"]:
        argv = [outs[int(a[1:-1]) - 1] if _STEP_FILE.fullmatch(a) else a for a in argv]
        kind = step_kind(reg, argv)
        if kind.seeded and "--seed" not in argv:
            raise SystemExit(f"{recipe['id']}: {kind.id} is seeded: its step must pass --seed")
        run = ["build", "run", *argv, "--no-input"]
        r = _mace(run, folder, env, python)
        if r.returncode != 0:
            raise SystemExit(f"{recipe['id']}: mace {shlex.join(run)} exited {r.returncode}\n{r.stdout[-3000:]}\n"
                             f"{r.stderr[-3000:]}")
        commands.append("mace " + shlex.join(run))
        shape = shape_of(kind)
        if shape == "structure":
            m = _WROTE.search(r.stdout)
            if m is None:
                raise SystemExit(f"{recipe['id']}: no 'Wrote' line from {kind.id}:\n{r.stdout[-2000:]}")
            outs.append(m.group(1))
            atoms, dim = int(m.group(2)), int(m.group(3))
        elif shape == "report":
            m = _REPORT.search(r.stdout)
            if m is None:
                raise SystemExit(f"{recipe['id']}: no report line from {kind.id}:\n{r.stdout[-2000:]}")
            outs.append(m.group(1))
        else:
            out = argv[argv.index("--out") + 1]
            res = json.loads(r.stdout[r.stdout.index("{"):])
            if res.get("status") != "done" or not res.get("count"):
                raise SystemExit(f"{recipe['id']}: the job {out} ended {res}")
            outs.append(out)
            lines = [json.loads(x) for x in (folder / out / "index.jsonl").read_text(encoding="utf-8").splitlines()]
            dim = lines[0]["periodicity"]
    if dim != recipe.get("dimensionality") and recipe_shape(reg, recipe) != "report":
        raise SystemExit(f"{recipe['id']}: the result is {dim}D, the table says {recipe.get('dimensionality')}D")
    return {"commands": commands, "steps": outs, "atoms": atoms, "dimensionality": dim}


def build(dest: Path, only: Optional[Iterable[str]] = None, *, env: Optional[Mapping[str, str]] = None,
          python: str = sys.executable, folder: str = "builder") -> Dict[str, Dict[str, Any]]:
    """Build the recipes (all, or the ids in ``only``) under ``dest/<folder>/<family>/<recipe>/``. Returns
    {recipe id: what ``build_one`` returns}."""
    dest = Path(dest)
    wanted = None if only is None else set(only)
    out = {}
    for recipe in RECIPES:
        if wanted is not None and recipe["id"] not in wanted:
            continue
        out[recipe["id"]] = build_one(recipe, dest / folder / recipe["family"] / recipe["id"], env=env,
                                      python=python)
    return out


def family_ids(reg=None, recipes: Optional[Iterable[Mapping[str, Any]]] = None) -> List[str]:
    """The family folders of ``recipes`` (the table by default) in the registry's group order: the manifest's
    ``sections.builder.families`` order."""
    reg = reg or _registry()
    have = {r["family"] for r in (RECIPES if recipes is None else recipes)}
    return [g["id"] for g in sorted(reg.manifest()["groups"], key=lambda g: g["order"]) if g["id"] in have]


def _sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _source(recipe: Mapping[str, Any], rel_in_recipe: str, kinds: Mapping[str, str]) -> str:
    """A file record's ``source``: what wrote the file, and for third-party data its entry and license."""
    if rel_in_recipe in recipe.get("inputs", ()):
        return f"MACE's own input, a copy of tests/data/builder_recipes/inputs/{rel_in_recipe}"
    if recipe.get("notice") and rel_in_recipe == recipe["notice"][0]:
        return "the recipe's provenance note, written by examples/gui/build_recipes.py"
    kind = kinds.get(rel_in_recipe.split("/")[0]) or kinds.get(rel_in_recipe)
    if kind == "fetch.cod":
        return "COD entry 1000053 (CC0-1.0, public domain), written by mace build run fetch.cod"
    if kind == "framework.build":
        return "written by mace build run framework.build with PORMAKE (see PROVENANCE.txt)"
    return f"written by mace build run {kind}" if kind else "written by mace build run"


def _file_owner(steps: List[str], kinds: List[str]) -> Dict[str, str]:
    """{file name in the recipe folder: the kind that wrote it} for each step's file and its record."""
    owner = {}
    for out, kind in zip(steps, kinds):
        owner[out] = kind
        if out.endswith(".json"):
            owner[out[:-len(".json")] + ".build.json"] = kind
        else:
            owner[Path(out).stem + ".build.json"] = kind
    return owner


def add_to_manifest(manifest: Dict[str, Any], dest: Path, built: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The manifest with the built recipes: the Builder section's families (in the registry's group order) and
    one file record per file under ``dest/<section folder>/``; a file over 32 KiB is written ``.xz`` beside
    itself and the plain copy removed (the suite's storage rule; ``mace examples hydrate`` restores it).
    The file records of an earlier Builder section are replaced. Writes MANIFEST.json, README.md and .gitignore
    into ``dest``."""
    from mace import examples_suite as ES
    sys.path.insert(0, str(HERE))
    import build_suite as BS
    reg = _registry()
    man = copy.deepcopy(manifest)
    sec = man["sections"]["builder"]
    base = sec["folder"]
    man["files"] = [f for f in man["files"] if not f["path"].startswith(base + "/")]
    groups = {g["id"]: g for g in reg.manifest()["groups"]}
    families: Dict[str, Dict[str, Any]] = {}
    for recipe in RECIPES:
        if recipe["id"] not in built:
            continue
        b = built[recipe["id"]]
        folder = Path(dest) / base / recipe["family"] / recipe["id"]
        kinds = [s[0] for s in recipe["steps"]]
        owner = _file_owner(b["steps"], kinds)
        files = []
        for p in sorted(x for x in folder.rglob("*") if x.is_file()):
            rel_in = p.relative_to(folder).as_posix()
            rel = f"{base}/{recipe['family']}/{recipe['id']}/{rel_in}"
            data = p.read_bytes()
            rec = {"path": rel, "bytes": len(data), "sha256": _sha256(data), "source": _source(recipe, rel_in, owner)}
            if len(data) > COMPRESS_OVER:
                blob = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
                p.with_name(p.name + ".xz").write_bytes(blob)
                p.unlink()
                rec["stored"] = rel + ".xz"
                rec["stored_bytes"] = len(blob)
            man["files"].append(rec)
            files.append(rel)
        row = {"id": recipe["id"], "title": recipe["title"], "shape": recipe_shape(reg, recipe),
               "dimensionality": None if recipe_shape(reg, recipe) == "report" else b["dimensionality"],
               "kinds": kinds, "steps": b["steps"], "commands": b["commands"], "replay": replay_of(reg, recipe),
               "needs": needs_of(reg, recipe), "inputs": list(recipe.get("inputs", ())),
               "network": bool(recipe.get("network")), "environment": recipe.get("environment"), "files": files}
        if recipe.get("provenance"):
            row["provenance"] = recipe["provenance"]
        if NOTES.get(recipe["id"]):
            row["notes"] = list(NOTES[recipe["id"]])
        fam = families.setdefault(recipe["family"], {"id": recipe["family"], "title": groups[recipe["family"]]["label"],
                                                     "recipes": []})
        fam["recipes"].append(row)
    sec["families"] = [families[g] for g in family_ids(reg, [r for r in RECIPES if r["id"] in built])]
    man["files"].sort(key=lambda f: f["path"])
    bad = ES.problems(man)
    if bad:
        raise SystemExit("the manifest with the recipes breaks the suite's rules:\n  " + "\n  ".join(bad))
    dest = Path(dest)
    (dest / ES.MANIFEST).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    (dest / "README.md").write_text(BS.readme(man), encoding="utf-8")
    (dest / ".gitignore").write_text(BS.ignore_text(man), encoding="utf-8")
    return man


def refresh(manifest: Dict[str, Any], dest: Path) -> Dict[str, Any]:
    """The manifest with each built recipe's ``title`` and ``notes`` taken from the table again (nothing is built:
    the files and their records stay), and README.md written again from it, into ``dest``."""
    sys.path.insert(0, str(HERE))
    import build_suite as BS
    man = copy.deepcopy(manifest)
    for fam in man["sections"]["builder"]["families"]:
        for row in fam["recipes"]:
            recipe = by_id(row["id"])
            row["title"] = recipe["title"]
            row.pop("notes", None)
            if NOTES.get(row["id"]):
                row["notes"] = list(NOTES[row["id"]])
    dest = Path(dest)
    from mace import examples_suite as ES
    (dest / ES.MANIFEST).write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    (dest / "README.md").write_text(BS.readme(man), encoding="utf-8")
    return man


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", required=True, help="the suite folder to write builder/ and the manifest into "
                                                  "(examples/suite for the committed suite)")
    ap.add_argument("--only", nargs="+", default=None, help="build only these recipe ids")
    ap.add_argument("--manifest", default=str(SUITE / "MANIFEST.json"), help="the manifest to add the recipes to "
                                                                             "(default: the committed one)")
    ap.add_argument("--refresh", action="store_true", help="only take the titles and notes from the table again "
                                                               "(no build)")
    a = ap.parse_args(argv)
    dest = Path(a.dest).resolve()
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    if a.refresh:
        refresh(manifest, dest)
        print(f"titles and notes refreshed in {dest / 'MANIFEST.json'}")
        return 0
    folder = manifest["sections"]["builder"]["folder"]
    if a.only is None and (dest / folder).exists():
        shutil.rmtree(dest / folder)
    built = build(dest, a.only, folder=folder)
    man = add_to_manifest(manifest, dest, built)
    n = sum(len(f["recipes"]) for f in man["sections"]["builder"]["families"])
    print(f"{n} recipes written to {dest / folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
