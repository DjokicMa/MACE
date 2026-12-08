"""The Builder's kinds through ``builder_run`` and ``builder_report`` answer as the per-kind tools did: the parity proof
of the change from one MCP tool per kind to four tools (UXR2-MB row 3), through the real ``mace mcp`` over stdio.

One call per group of kinds (a structure written, a kind that builds on a structure, a report, an enumeration's
refusal, a fetch, the screens and the funnel, the refusals of a setting's bound, an unknown setting, a missing
``path``). The expected values were recorded once from the per-kind tools (``builder_<area>_<name>``) at the commit
before the change, ``bcce3f3b4``, by this file's ``record`` run on that tree (``python tests/test_uxr2_MB_parity.py``,
Python 3.12, no scheduler): each call's answer with the served folder written as ``<root>``, and every file the call
added, a structure file by its SHA-256 and a ``.build.json`` by its record. Fields that differ by design:

- the refusals of the server's argument check name the tool (``builder_run`` or ``builder_report`` for
  ``builder_<area>_<name>``) and a setting as ``settings.<name>`` (``settings: unknown argument ...``, whose list of
  known names is the kind's settings without the shared arguments);
- the build record's time stamp and the Python and package versions are left out on both sides (the run's, not the
  kind's);
- File History's reason (outside the served folder) names ``builder_run <kind id>``.
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

import test_mcp_server as M

REPO = Path(__file__).resolve().parents[1]
ETHANOL = ("9\nethanol\nC -0.0014 -0.0041 0.0020\nC 1.5133 0.0023 -0.0122\nO 1.9613 1.3456 0.0080\n"
           "H -0.3824 1.0187 0.0151\nH -0.3767 -0.5203 -0.8862\nH -0.3858 -0.5100 0.8965\n"
           "H 1.8823 -0.5186 0.8743\nH 1.8920 -0.5072 -0.8994\nH 2.9286 1.3191 -0.0046\n")

#: (label, kind id, settings, the shared arguments); "{job}", "{mlip}" and "{ranked}" are the screened fixtures
CALLS = [
    ("crystal.build", "crystal.build",
     {"crystal_group": 225, "crystal_a": 5.64, "crystal_sites": "Na 0 0 0\nCl 0.5 0.5 0.5"}, {"output": "nacl.cif"}),
    ("crystal.reduce", "crystal.reduce", {"reduce_group": "123"}, {"path": "MgO.cif", "output": "sub.cif"}),
    ("crystal.positions", "crystal.positions", {"crystal_group": 194}, {}),
    ("nano.tube default", "nano.tube", {}, {}),
    ("nano.tube refused", "nano.tube", {"tube_n": 4, "tube_m": 4}, {}),
    ("nano.tube bound", "nano.tube", {"tube_n": 100000}, {}),
    ("nano.tube unknown setting", "nano.tube", {"tube_q": 1}, {}),
    ("nano.wulff no energy", "nano.wulff", {}, {}),
    ("bio.secondary", "bio.secondary", {}, {"path": "1P9I.pdb"}),
    ("bio.nucleic", "bio.nucleic", {"nucleic_sequence": "ACGT"}, {"output": "h.extxyz"}),
    ("topology.identify", "topology.identify", {"topology_mode": "atoms"}, {"path": "SOD.cif"}),
    ("topology.identify no path", "topology.identify", {}, {}),
    ("molecule.from_smiles", "molecule.from_smiles", {"smiles_text": "CCO", "seed": 1}, {"output": "eth.extxyz"}),
    ("molecule.depict", "molecule.depict", {}, {"path": "ethanol.xyz"}),
    ("polymer.chain no monomer", "polymer.chain", {}, {}),
    ("fetch.cod no setting", "fetch.cod", {}, {}),
    ("framework.build", "framework.build",
     {"framework_topology": "cds", "framework_nodes": "N448", "framework_edges": "E19"}, {"output": "fw.cif"}),
    ("enumerate.sqs", "enumerate.sqs", {"sqs_composition": {"Mg": {"Mg": 0.5, "Ca": 0.5}}, "seed": 1},
     {"path": "MgO.cif", "out": "Q"}),
    ("surface.adsorbate", "surface.adsorbate", {}, {"path": "MgO.cif"}),
    ("pack.box", "pack.box", {"box_guest": "O", "box_count": 3, "box_size": [12.0, 12.0, 12.0], "seed": 1},
     {"output": "w.extxyz"}),
    ("screen.dedupe", "screen.dedupe", {"dedupe_job": {"path": "{job}"}}, {}),
    ("screen.rank", "screen.rank", {"rank_screen": {"path": "{mlip}"}, "rank_top_k": 2}, {}),
    ("funnel.to_workflow", "funnel.to_workflow", {"funnel_screen": {"path": "{ranked}"}, "funnel_top_k": 2}, {}),
    ("screen.mlip refused", "screen.mlip", {"screen_job": {"path": "nope"}}, {}),
]
#: the record's fields of the run, not of the kind (left out on both sides)
VOLATILE = re.compile(r"^(created|created_at|time|timestamp|date|elapsed.*)$")
#: the packages and programs whose presence or version changes an answer: the recording's key
SIGNATURE = ("ase", "numpy", "spglib", "rdkit", "pymatgen", "icet", "pyxtal", "pdbfixer", "openmm", "PeptideBuilder",
             "biopython", "pdb2pqr", "propka", "bsym")
SHARED = ("path", "frame", "output", "out", "db", "confirm_large", "confirm")


def signature() -> str:
    """Python's minor version, the versions of SIGNATURE's packages and whether packmol is on PATH."""
    from importlib import metadata
    parts = ["py%d.%d" % sys.version_info[:2]]
    for name in SIGNATURE:
        try:
            parts.append(f"{name}={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            parts.append(f"{name}=-")
    parts.append("packmol=" + ("yes" if shutil.which("packmol") else "no"))
    return " ".join(parts)


def served(root: Path) -> dict:
    """The served folder's inputs: MgO, SOD, a PDB file, an ethanol molecule and a screened job (the funnel tests'
    own ``screened``); the job's paths relative to ``root``."""
    sys.path.insert(0, str(REPO / "tests"))
    import test_bld_funnel as F
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / "examples" / "gui" / "structures" / "MgO.cif", root / "MgO.cif")
    shutil.copyfile(REPO / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif", root / "SOD.cif")
    shutil.copyfile(REPO / "tests" / "data" / "builder_bio" / "1P9I.pdb", root / "1P9I.pdb")
    (root / "ethanol.xyz").write_text(ETHANOL)
    job, mlip, ranked = F.screened(root, 3, "job")
    rel = lambda p: Path(p).relative_to(root).as_posix()                       # noqa: E731
    return {"job": rel(Path(job) / "job.json"), "mlip": rel(mlip), "ranked": rel(ranked)}


def _fill(value, paths):
    if isinstance(value, str):
        return value.format(**paths) if "{" in value and "}" in value and value.strip("{}") in paths else value
    if isinstance(value, dict):
        return {k: _fill(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, paths) for v in value]
    return value


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not VOLATILE.match(str(k))}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _recipe(obj):
    """A record's ``recipe`` string without its ``components`` (the versions of the run's packages)."""
    if isinstance(obj, dict):
        out = {k: _recipe(v) for k, v in obj.items()}
        if isinstance(out.get("recipe"), str) and out["recipe"].startswith("{"):
            out["recipe"] = {k: v for k, v in json.loads(out["recipe"]).items() if k != "components"}
        if isinstance(out.get("sidecar"), dict):
            out["sidecar"] = {k: v for k, v in out["sidecar"].items() if k != "bytes"}     # holds the versions
        return out
    if isinstance(obj, list):
        return [_recipe(v) for v in obj]
    return obj


def normal(obj, root: Path):
    """``obj`` as JSON with the served folder written as ``<root>``, the run's fields and versions left out."""
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True).replace(str(root), "<root>")
    return _recipe(_clean(json.loads(text)))


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


def added(before: dict, root: Path) -> dict:
    out = {}
    for name, p in _files(root).items():
        if name in before:
            continue
        if name.endswith(".build.json"):
            out[name] = digest(normal(json.loads(p.read_text()), root))
        elif name.endswith((".json", ".jsonl", ".txt")):
            out[name] = hashlib.sha256(p.read_text().replace(str(root), "<root>").encode()).hexdigest()
        else:
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def run_all(client, root: Path, paths: dict, route) -> dict:
    """Every call of CALLS through ``route(label, kind, settings, shared) -> (tool, arguments)``: the answer (its text
    for an error, else its structured content) and the files it added."""
    out = {}
    for label, kind, settings, shared in CALLS:
        before = _files(root)
        tool, args = route(label, kind, _fill(settings, paths), _fill(shared, paths))
        res = client.call(tool, args, timeout=600)
        if res.get("isError"):
            answer = {"error": res["content"][0]["text"].replace(str(root), "<root>")}
        else:
            answer = normal(res.get("structuredContent"), root)
        out[label] = {"answer": answer, "files": added(before, root)}
    return out


def per_kind(label, kind, settings, shared):
    """The route of the commit before the change: one tool per kind, settings and shared arguments side by side."""
    return "builder_" + kind.replace(".", "_"), {**settings, **shared}


def entries(got: dict) -> dict:
    """The recorded form of ``run_all``'s answers: a refusal's text, or the answer's and each file's digest."""
    return {label: ({"error": v["answer"]["error"]} if "error" in v["answer"] else
                    {"digest": digest(v["answer"]), "files": v["files"]}) for label, v in got.items()}


def record(tmp: Path) -> dict:
    root = tmp / "served"
    paths = served(root)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    try:
        return {signature(): entries(run_all(c, root, paths, per_kind))}
    finally:
        c.close()


def expected_error(text: str, tool: str) -> str:
    """A refusal of the commit before the change as builder_run gives it: the server's argument check names the tool,
    and a setting is ``settings.<name>`` (the known names are the kind's settings only); every other text is the
    kind's own, unchanged."""
    m = re.match(r"^Invalid arguments for builder_[a-z0-9_]+: (.*)$", text, re.S)
    if not m:
        return text
    why = m.group(1)
    u = re.match(r"^arguments: unknown arguments? (.*?); known: (.*)$", why, re.S)
    r = re.match(r"^arguments: (\w+) is required$", why)
    if u:
        known = ", ".join(n for n in u.group(2).split(", ") if n not in SHARED)
        why = f"settings: unknown argument{'s' if ', ' in u.group(1) else ''} {u.group(1)}; known: {known}"
    elif r and r.group(1) != "path":
        why = f"settings: {r.group(1)} is required"
    elif not why.startswith("arguments:"):
        why = "settings." + why
    return f"Invalid arguments for {tool}: {why}"


def via_builder_run(label, kind, settings, shared):
    return "builder_run", {"kind": kind, "settings": settings, **shared}


def test_builder_run_answers_as_the_per_kind_tools(tmp_path):
    pytest.importorskip("ase")                         # the screened job's files are written with ASE
    sig = signature()
    if sig not in RECORDED:
        pytest.skip(f"the per-kind answers were recorded in two environments, not this one ({sig})")
    root = tmp_path / "served"
    paths = served(root)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    try:
        got = run_all(c, root, paths, via_builder_run)
    finally:
        assert c.close() == 0
    want = RECORDED[sig]
    assert sorted(got) == sorted(want)
    for label, w in want.items():
        g = got[label]
        if "error" in w:
            assert "error" in g["answer"], (label, g)
            assert g["answer"]["error"] == expected_error(w["error"], "builder_run"), (label, g["answer"]["error"])
            assert not g["files"], (label, g["files"])
        else:
            assert "error" not in g["answer"], (label, g["answer"])
            assert digest(g["answer"]) == w["digest"], (label, json.dumps(g["answer"], ensure_ascii=False)[:3000])
            assert g["files"] == w["files"], (label, g["files"])


#: the per-kind answers at bcce3f3b4 (``record`` on that tree), by environment
RECORDED = json.loads(r"""
{
 "py3.12 ase=3.25.0 numpy=1.26.4 spglib=2.6.0 rdkit=2026.9.1 pymatgen=- icet=- pyxtal=- pdbfixer=- openmm=- PeptideBuilder=- biopython=- pdb2pqr=- propka=- bsym=- packmol=no": {
  "bio.nucleic": {
   "digest": "28b0e5656d09be3a0096815d75f47c3d544765612efd14d8706ee7c0b7a81af4",
   "files": {
    "h.build.json": "c4bd8188ce8beef8ff202859060c625f1243f8aa010fcb8bd38d6c04df4cfe44",
    "h.extxyz": "35008bb57fd086f65d6c7e5361f8ac42c4c3e6d49273a635d2ab11763aa86ea6"
   }
  },
  "bio.secondary": {
   "digest": "a524dfe8a761dd93e525261e81c3d214fac3d95e3bae85462a64bfe83fc4a664",
   "files": {}
  },
  "crystal.build": {
   "digest": "d5c4a58ac2bbf15587c424e7a7249cbce3dbb0a02bb8cc30c1e83424b2ec5d9d",
   "files": {
    "nacl.build.json": "c94a5380f648ce141c05b1a1751136dd750843ffc63c18a277bb9a9c0f2c1cce",
    "nacl.cif": "6e452b64f6a99e23a3b29c91606c1b0e07b4790d7a345bb9a26bdd81f6a69db1"
   }
  },
  "crystal.positions": {
   "digest": "37918889ca9617f293fa7dc2e65cfffa943351fe7097735c940d5b0e9c5bc0ee",
   "files": {}
  },
  "crystal.reduce": {
   "digest": "b99f7dde944af48a0383b593cfd50b60f28456e8ba2541d8c62c8c503d6b1ac7",
   "files": {
    "sub.build.json": "837abe10e5ccf681451870c01a503febb08a65e5dc128cb320b28ba1ecbab6f0",
    "sub.cif": "b87899419bf2d87c8d5033d76ec43dedbce8209a4481ae1cfe1673515bc7ca05"
   }
  },
  "enumerate.sqs": {
   "error": "Invalid arguments for builder_enumerate_sqs: arguments: sqs_supercell is required"
  },
  "fetch.cod no setting": {
   "error": "Invalid arguments for builder_fetch_cod: arguments: cod_id is required"
  },
  "framework.build": {
   "error": "Framework from a topology runs in its own environment: run mace build setup pormake first; framework_topology must be one of none\n{\n \"refusals\": [\n  \"Framework from a topology runs in its own environment: run mace build setup pormake first\",\n  \"framework_topology must be one of none\"\n ]\n}"
  },
  "funnel.to_workflow": {
   "digest": "a1f65fa60c2348be438d7c39b3c248008723631204f6c3b8b9bd508c3de2d334",
   "files": {
    "job/screen-979a536d/workflow-7f9ea60a/README.txt": "d77e6daac55daf7e8f478d559026f4c2f94e94f29dc60a3873644336d2c26a0d",
    "job/screen-979a536d/workflow-7f9ea60a/inputs/v177159.cif": "b2dd24ad8f7ad599f8212be1a574f71ce702f3ba18321c73968037ef34fa7f18",
    "job/screen-979a536d/workflow-7f9ea60a/inputs/vca356a.cif": "559db0fbf2eab337691d78e5b08df5f91cecbf1aca4adcb939a86a1c1dc747a1",
    "job/screen-979a536d/workflow-7f9ea60a/workflow_spec.json": "a3969bb2a32a22ce25b92c7cd74822e7660fce6d6cfd9898dc6de6f9e0bf3215"
   }
  },
  "molecule.depict": {
   "digest": "c24a6b2e9a70a924fb210629e44d11b7a8515136a669db3ef3c8780883df62ec",
   "files": {}
  },
  "molecule.from_smiles": {
   "digest": "7bf911670562d9d5e6fdca32414f5110b88c409e446cb15c25c4ad9dcb8e5bb8",
   "files": {
    "eth.build.json": "ffce4c909aa0656b76a9801d2ef26518827f9622da6d9e8e368ad2137ff5a4c6",
    "eth.extxyz": "da1f90328809d6bc841db4437d57eddc6b405d4c9f042fd50a553d53872595e0"
   }
  },
  "nano.tube bound": {
   "error": "Invalid arguments for builder_nano_tube: tube_n: at most 50"
  },
  "nano.tube default": {
   "digest": "70fff944ac4343dca19331c31afaaa61c0ed36b9709e0caee373d45369cd665f",
   "files": {
    "C24_tube_6-6.build.json": "2c36d12ee2e15d3f1a5bc5189fe58a98e9c816e1e02ae252eab20db05f9c59ce",
    "C24_tube_6-6.extxyz": "85718440c0e0e7e474e4f9f719cb4140b7b6f7959ef953755459eaac7e568f8e"
   }
  },
  "nano.tube refused": {
   "error": "tube_m is not used with tube_kind armchair\n{\n \"refusals\": [\n  \"tube_m is not used with tube_kind armchair\"\n ]\n}"
  },
  "nano.tube unknown setting": {
   "error": "Invalid arguments for builder_nano_tube: arguments: unknown argument tube_q; known: tube_element, tube_kind, tube_n, tube_m, tube_length, tube_bond, output, confirm"
  },
  "nano.wulff no energy": {
   "error": "Invalid arguments for builder_nano_wulff: arguments: wulff_element is required"
  },
  "pack.box": {
   "error": "Box of molecules needs the program packmol on PATH (pip install packmol)\n{\n \"refusals\": [\n  \"Box of molecules needs the program packmol on PATH (pip install packmol)\"\n ]\n}"
  },
  "polymer.chain no monomer": {
   "error": "Invalid arguments for builder_polymer_chain: arguments: polymer_monomer is required"
  },
  "screen.dedupe": {
   "digest": "2adac645213877602d6c99cfd924b58ae6efb324bf83983bf14309585b143f02",
   "files": {
    "job/screen-68635a50/index.jsonl": "3cfed316ecae213911242120cee76be22542e384cdf7458197bf6d2a95de56a6",
    "job/screen-68635a50/screen.json": "32c0eb753db2656952415844ac87bf2e02daadf9ff8d324d5f503c3f3b72a1f2"
   }
  },
  "screen.mlip refused": {
   "error": "screen_job: cannot read nope\n{\n \"refusals\": [\n  \"screen_job: cannot read nope\"\n ]\n}"
  },
  "screen.rank": {
   "digest": "0a9e218d73cf2fbdb8d179cc6190dfa7ed93178b95e8cb1fc9947ecff32af1f8",
   "files": {
    "job/screen-deacf617/index.jsonl": "272d70f1d42eb7a6149675578cdd2c1aa2499df27b0965502b3e51885bb69d4d",
    "job/screen-deacf617/screen.json": "02a9f65e5cad7f86cbd02887f913afee1c1fec665a110f982d922ccb932a309e"
   }
  },
  "surface.adsorbate": {
   "error": "Invalid arguments for builder_surface_adsorbate: arguments: adsorbate_molecule is required"
  },
  "topology.identify": {
   "digest": "f44d0a0e53c93f785613772e7879d18f13a0b1ee745f6a9e1423687626af13c4",
   "files": {}
  },
  "topology.identify no path": {
   "error": "Invalid arguments for builder_topology_identify: arguments: path is required"
  }
 },
 "py3.12 ase=3.29.0 numpy=2.5.4 spglib=2.8.0 rdkit=- pymatgen=- icet=- pyxtal=- pdbfixer=- openmm=- PeptideBuilder=- biopython=- pdb2pqr=- propka=- bsym=- packmol=no": {
  "bio.nucleic": {
   "digest": "28b0e5656d09be3a0096815d75f47c3d544765612efd14d8706ee7c0b7a81af4",
   "files": {
    "h.build.json": "c4bd8188ce8beef8ff202859060c625f1243f8aa010fcb8bd38d6c04df4cfe44",
    "h.extxyz": "35008bb57fd086f65d6c7e5361f8ac42c4c3e6d49273a635d2ab11763aa86ea6"
   }
  },
  "bio.secondary": {
   "digest": "a524dfe8a761dd93e525261e81c3d214fac3d95e3bae85462a64bfe83fc4a664",
   "files": {}
  },
  "crystal.build": {
   "digest": "d5c4a58ac2bbf15587c424e7a7249cbce3dbb0a02bb8cc30c1e83424b2ec5d9d",
   "files": {
    "nacl.build.json": "c94a5380f648ce141c05b1a1751136dd750843ffc63c18a277bb9a9c0f2c1cce",
    "nacl.cif": "6e452b64f6a99e23a3b29c91606c1b0e07b4790d7a345bb9a26bdd81f6a69db1"
   }
  },
  "crystal.positions": {
   "digest": "37918889ca9617f293fa7dc2e65cfffa943351fe7097735c940d5b0e9c5bc0ee",
   "files": {}
  },
  "crystal.reduce": {
   "digest": "b99f7dde944af48a0383b593cfd50b60f28456e8ba2541d8c62c8c503d6b1ac7",
   "files": {
    "sub.build.json": "837abe10e5ccf681451870c01a503febb08a65e5dc128cb320b28ba1ecbab6f0",
    "sub.cif": "b87899419bf2d87c8d5033d76ec43dedbce8209a4481ae1cfe1673515bc7ca05"
   }
  },
  "enumerate.sqs": {
   "error": "Invalid arguments for builder_enumerate_sqs: arguments: sqs_supercell is required"
  },
  "fetch.cod no setting": {
   "error": "Invalid arguments for builder_fetch_cod: arguments: cod_id is required"
  },
  "framework.build": {
   "error": "Framework from a topology runs in its own environment: run mace build setup pormake first; framework_topology must be one of none\n{\n \"refusals\": [\n  \"Framework from a topology runs in its own environment: run mace build setup pormake first\",\n  \"framework_topology must be one of none\"\n ]\n}"
  },
  "funnel.to_workflow": {
   "digest": "a1f65fa60c2348be438d7c39b3c248008723631204f6c3b8b9bd508c3de2d334",
   "files": {
    "job/screen-979a536d/workflow-7f9ea60a/README.txt": "d77e6daac55daf7e8f478d559026f4c2f94e94f29dc60a3873644336d2c26a0d",
    "job/screen-979a536d/workflow-7f9ea60a/inputs/v177159.cif": "b2dd24ad8f7ad599f8212be1a574f71ce702f3ba18321c73968037ef34fa7f18",
    "job/screen-979a536d/workflow-7f9ea60a/inputs/vca356a.cif": "559db0fbf2eab337691d78e5b08df5f91cecbf1aca4adcb939a86a1c1dc747a1",
    "job/screen-979a536d/workflow-7f9ea60a/workflow_spec.json": "a3969bb2a32a22ce25b92c7cd74822e7660fce6d6cfd9898dc6de6f9e0bf3215"
   }
  },
  "molecule.depict": {
   "error": "2D depiction and SMILES needs the Python package rdkit (pip install rdkit)\n{\n \"refusals\": [\n  \"2D depiction and SMILES needs the Python package rdkit (pip install rdkit)\"\n ]\n}"
  },
  "molecule.from_smiles": {
   "error": "Molecule from SMILES needs the Python package rdkit (pip install rdkit)\n{\n \"refusals\": [\n  \"Molecule from SMILES needs the Python package rdkit (pip install rdkit)\"\n ]\n}"
  },
  "nano.tube bound": {
   "error": "Invalid arguments for builder_nano_tube: tube_n: at most 50"
  },
  "nano.tube default": {
   "digest": "70fff944ac4343dca19331c31afaaa61c0ed36b9709e0caee373d45369cd665f",
   "files": {
    "C24_tube_6-6.build.json": "2c36d12ee2e15d3f1a5bc5189fe58a98e9c816e1e02ae252eab20db05f9c59ce",
    "C24_tube_6-6.extxyz": "85718440c0e0e7e474e4f9f719cb4140b7b6f7959ef953755459eaac7e568f8e"
   }
  },
  "nano.tube refused": {
   "error": "tube_m is not used with tube_kind armchair\n{\n \"refusals\": [\n  \"tube_m is not used with tube_kind armchair\"\n ]\n}"
  },
  "nano.tube unknown setting": {
   "error": "Invalid arguments for builder_nano_tube: arguments: unknown argument tube_q; known: tube_element, tube_kind, tube_n, tube_m, tube_length, tube_bond, output, confirm"
  },
  "nano.wulff no energy": {
   "error": "Invalid arguments for builder_nano_wulff: arguments: wulff_element is required"
  },
  "pack.box": {
   "error": "Box of molecules needs the program packmol on PATH (pip install packmol); Box of molecules needs the Python package rdkit (pip install rdkit)\n{\n \"refusals\": [\n  \"Box of molecules needs the program packmol on PATH (pip install packmol)\",\n  \"Box of molecules needs the Python package rdkit (pip install rdkit)\"\n ]\n}"
  },
  "polymer.chain no monomer": {
   "error": "Invalid arguments for builder_polymer_chain: arguments: polymer_monomer is required"
  },
  "screen.dedupe": {
   "digest": "fc4bc7b58556bf28d37d73c0968d4bd4af11f0c84671ff46e051efffdafaca88",
   "files": {
    "job/screen-68635a50/index.jsonl": "3cfed316ecae213911242120cee76be22542e384cdf7458197bf6d2a95de56a6",
    "job/screen-68635a50/screen.json": "32c0eb753db2656952415844ac87bf2e02daadf9ff8d324d5f503c3f3b72a1f2"
   }
  },
  "screen.mlip refused": {
   "error": "screen_job: cannot read nope\n{\n \"refusals\": [\n  \"screen_job: cannot read nope\"\n ]\n}"
  },
  "screen.rank": {
   "digest": "0a9e218d73cf2fbdb8d179cc6190dfa7ed93178b95e8cb1fc9947ecff32af1f8",
   "files": {
    "job/screen-deacf617/index.jsonl": "272d70f1d42eb7a6149675578cdd2c1aa2499df27b0965502b3e51885bb69d4d",
    "job/screen-deacf617/screen.json": "02a9f65e5cad7f86cbd02887f913afee1c1fec665a110f982d922ccb932a309e"
   }
  },
  "surface.adsorbate": {
   "error": "Invalid arguments for builder_surface_adsorbate: arguments: adsorbate_molecule is required"
  },
  "topology.identify": {
   "digest": "f44d0a0e53c93f785613772e7879d18f13a0b1ee745f6a9e1423687626af13c4",
   "files": {}
  },
  "topology.identify no path": {
   "error": "Invalid arguments for builder_topology_identify: arguments: path is required"
  }
 }
}
""")


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        print(json.dumps(record(Path(t)), ensure_ascii=False, sort_keys=True, indent=1))
