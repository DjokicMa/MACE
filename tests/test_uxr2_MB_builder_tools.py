"""The Builder's kinds through builder_describe, builder_run and builder_report (UXR2-MB rows 1 and 2), through the
real ``mace mcp`` over stdio.

- ``builder_describe`` answers one kind: its index entry (``builder_list(kind=...)``'s and ``mace build list
  --json``'s entry without the form), ``settings_schema`` (the per-kind tool's ``inputSchema`` of the commit before the
  change, bcce3f3b4, without the shared arguments; recorded below from that commit's ``mace mcp --list-tools --json``),
  ``takes``, ``writes``, ``network`` and ``run_with`` as the kind's flags say; the cell kinds name their own tool;
  ``academic`` lists the academic-only models of a model setting; an unknown kind is refused with the registry's
  sentence.
- ``builder_run`` takes ``kind``, ``settings`` and the shared arguments: the audit's calls (UXR-CLI-132 and -136)
  through it; the property names of ``settings_schema`` are accepted; a wrong setting is refused as the server refuses
  an argument, with ``settings.<name>``; an argument the kind does not use is refused; ``builder_report`` refuses a
  kind that writes; a cell kind is sent to its own tool; an existing output is replaced only with ``confirm``.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import test_mcp_server as M

REPO = Path(__file__).resolve().parents[1]
MGO = REPO / "examples" / "gui" / "structures" / "MgO.cif"
SOD = REPO / "examples" / "suite" / "1-porous" / "SOD" / "structure" / "SOD.cif"
SHARED = ("path", "frame", "output", "out", "db", "confirm_large")


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "MgO.cif").write_bytes(MGO.read_bytes())
    (root / "SOD.cif").write_bytes(SOD.read_bytes())
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def _text(res):
    return res["content"][0]["text"]


def _json(res):
    assert not res.get("isError"), res
    return res.get("structuredContent") or json.loads(_text(res))


def _error(res):
    assert res.get("isError"), res
    return _text(res).split("\n")[0]


@pytest.fixture(scope="module")
def listed(tmp_path_factory):
    """``mace build list --json``'s kinds by id."""
    root = tmp_path_factory.mktemp("list")
    p = subprocess.run([sys.executable, str(M.MACE_CLI), "--no-banner", "build", "list", "--json"], cwd=root,
                       env=M._env(), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return {k["id"]: k for k in json.loads(p.stdout)["kinds"]}


def _entry(k):
    return {key: value for key, value in k.items() if key != "form"}


# ------------------------------------------------------------------------------------------- builder_describe (row 1)

#: (kind, takes, writes, network, run_with): one kind that writes a structure, one that enumerates, one report
DESCRIBED = [
    ("nano.tube", ["output"], "a structure file and its build record", False, "builder_run"),
    ("enumerate.sqs", ["path", "frame", "out", "confirm_large"], "a job folder", False, "builder_run"),
    ("topology.identify", ["path", "frame"], "nothing: it returns a report", False, "builder_report"),
]


@pytest.mark.parametrize("kind,takes,writes,network,run_with", DESCRIBED)
def test_describe_answers_the_kind_and_its_settings(client, listed, kind, takes, writes, network, run_with):
    got = _json(client.call("builder_describe", {"kind": kind}))
    one = _json(client.call("builder_list", {"kind": kind}))["kinds"][0]
    entry = {k: v for k, v in got.items() if k not in ("settings_schema", "takes", "writes", "network", "run_with")}
    assert entry == _entry(one) == _entry(listed[kind])
    assert got["settings_schema"] == BASE_SCHEMAS[kind]
    flags = listed[kind]
    assert bool(flags["accepts"]) == ("path" in got["takes"]) and flags["enumerates"] == ("out" in got["takes"])
    assert (got["takes"], got["writes"], got["network"], got["run_with"]) == (takes, writes, network, run_with)


def test_describe_sends_the_cell_kinds_to_their_own_tools(client, listed):
    want = {"cell.supercell": "structure_supercell", "cell.slab": "structure_slab",
            "cell.standardize": "structure_standardize", "cell.symmetrize": "structure_standardize"}
    for kind, tool in want.items():
        assert kind in listed
        got = _json(client.call("builder_describe", {"kind": kind}))
        assert (got["run_with"], got["takes"], got["settings_schema"]) == (tool, [], None), (kind, got)


def test_describe_lists_the_academic_models_only_when_asked(client):
    from mace.builder import cli, licenses
    plain = _json(client.call("builder_describe", {"kind": "screen.mlip"}))["settings_schema"]
    asked = _json(client.call("builder_describe", {"kind": "screen.mlip", "academic": True}))["settings_schema"]
    listed = [c.value for c in cli.listed_model_choices({}, None)]
    every = [c.value for c in licenses.model_choices({}, None)]
    p, a = plain["properties"]["screen_model"], asked["properties"]["screen_model"]
    assert "enum" not in p and "enum" not in a
    assert p["description"].endswith("models: " + ", ".join(listed) + "; builder_list(academic=true) lists the "
                                     "academic-only ones (one you acknowledged runs)"), p["description"]
    assert "models: " + ", ".join(every) + "; academic-only" in a["description"], a["description"]
    assert plain["required"] == asked["required"] == ["screen_job"]


def test_describe_and_run_refuse_an_unknown_kind_with_the_registrys_sentence(client):
    from mace.builder import default_registry
    with pytest.raises(KeyError) as exc:
        default_registry().get("nano.tub")
    for tool in ("builder_describe", "builder_run", "builder_report"):
        assert _error(client.call(tool, {"kind": "nano.tub"})) == str(exc.value)
    assert str(exc.value).startswith("unknown kind 'nano.tub'. Nearest: ")


# ------------------------------------------------------------------------------------------- builder_run (row 2)

def test_the_run_tools_have_one_small_schema(client):
    tools = {t["name"]: t for t in client.request("tools/list", {}, timeout=300)["result"]["tools"]}
    run, rep = tools["builder_run"]["inputSchema"], tools["builder_report"]["inputSchema"]
    assert list(run["properties"]) == ["kind", "settings", *SHARED, "confirm"] and run["required"] == ["kind"]
    assert list(rep["properties"]) == ["kind", "settings", "path", "frame"] and rep["required"] == ["kind"]
    assert run["properties"]["kind"]["description"] == "a kind id from builder_list"
    assert rep["properties"]["settings"] == run["properties"]["settings"]
    assert tools["builder_report"]["annotations"]["readOnlyHint"] is True
    assert tools["builder_run"]["annotations"]["readOnlyHint"] is False
    assert {n for n in tools if n.startswith("builder_")} == {"builder_list", "builder_describe", "builder_run",
                                                              "builder_report", "builder_show", "builder_rebuild",
                                                              "builder_save"}


def test_the_audits_calls_through_builder_run(client):
    """UXR-CLI-132 (the index by default) and -136 (c), (d), (h): the refusals in the tool's words."""
    assert set(_json(client.call("builder_list", {}))["kinds"][0]) == {"id", "title", "group", "available", "reason",
                                                                       "license"}
    assert _error(client.call("builder_run", {"kind": "topology.identify"})) == (
        "Invalid arguments for builder_run: arguments: path is required")
    res = client.call("builder_run", {"kind": "nano.tube", "settings": {"tube_n": 4, "tube_m": 4}})
    assert "tube_m is not used with tube_kind armchair" in res["structuredContent"]["refusals"], res
    res = client.call("builder_run", {"kind": "screen.mlip", "settings": {"screen_job": {"path": "nope"}}})
    # one of the refusals (without ase the kind's own "needs the Python package ase" comes first)
    assert res.get("isError") and "screen_job: cannot read nope" in res["structuredContent"]["refusals"], res
    assert _error(client.call("builder_show", {"target": "nope.cif"})).startswith("nope.cif does not exist")


#: (kind, the settings a run cannot leave out, the shared arguments)
NAMED = [("nano.tube", {}, {}),
         ("enumerate.sqs", {"sqs_composition": {"Mg": 0.5, "Ca": 0.5}, "sqs_supercell": [[2, 0, 0], [0, 2, 0],
                                                                                       [0, 0, 2]]},
          {"path": "MgO.cif", "out": "Q"}),
         ("topology.identify", {}, {"path": "SOD.cif"})]


@pytest.mark.parametrize("kind,needed,shared", NAMED)
def test_the_names_builder_describe_gives_are_the_names_builder_run_takes(client, kind, needed, shared):
    props = _json(client.call("builder_describe", {"kind": kind}))["settings_schema"]["properties"]
    settings = {name: p["default"] for name, p in props.items() if "default" in p}
    settings.update(needed)
    assert set(settings) <= set(props)
    res = client.call("builder_run", {"kind": kind, "settings": settings, **shared})
    assert not _text(res).startswith("Invalid arguments"), (kind, _text(res)[:600])


def test_a_wrong_setting_is_refused_as_the_server_refuses_an_argument(client):
    assert _error(client.call("builder_run", {"kind": "nano.tube", "settings": {"tube_n": 100000}})) == (
        "Invalid arguments for builder_run: settings.tube_n: at most 50")
    assert _error(client.call("builder_run", {"kind": "nano.tube", "settings": {"tube_q": 1}})) == (
        "Invalid arguments for builder_run: settings: unknown argument tube_q; known: tube_element, tube_kind, "
        "tube_n, tube_m, tube_length, tube_bond")
    assert _error(client.call("builder_report", {"kind": "topology.identify", "path": "SOD.cif",
                                                 "settings": {"topology_mode": "x"}})) == (
        "Invalid arguments for builder_report: settings.topology_mode: one of auto, atoms, sbu")
    assert _error(client.call("builder_run", {"kind": "fetch.cod"})) == (
        "Invalid arguments for builder_run: settings: cod_id is required")


def test_an_argument_the_kind_does_not_use_is_refused(client, listed):
    tube, topo = listed["nano.tube"]["title"], listed["topology.identify"]["title"]
    assert _error(client.call("builder_run", {"kind": "topology.identify", "path": "SOD.cif", "output": "t.cif"})) == (
        f"output is not used by {topo}")
    assert _error(client.call("builder_run", {"kind": "nano.tube", "out": "T"})) == f"out is not used by {tube}"
    assert _error(client.call("builder_run", {"kind": "nano.tube", "path": "MgO.cif"})) == f"path is not used by {tube}"
    assert not (client.root / "t.cif").exists() and not (client.root / "T").exists()


def test_builder_report_runs_only_a_kind_that_writes_nothing(client, listed):
    tube, rank = listed["nano.tube"]["title"], listed["screen.rank"]["title"]
    assert _error(client.call("builder_report", {"kind": "nano.tube"})) == (
        f"{tube} writes a structure file and its build record: use builder_run")
    assert _error(client.call("builder_report", {"kind": "screen.rank"})) == (
        f"{rank} writes a results folder beside its input: use builder_run")
    pytest.importorskip("ase")                         # special positions are read with ASE and spglib
    pytest.importorskip("spglib")
    res = _json(client.call("builder_report", {"kind": "crystal.positions", "settings": {"crystal_group": 194}}))
    assert res["report"]["group"] == 194 and set(res) == {"report", "summary", "record"}


def test_a_cell_kind_is_sent_to_its_own_tool(client, listed):
    for kind, tool in (("cell.supercell", "structure_supercell"), ("cell.slab", "structure_slab"),
                       ("cell.symmetrize", "structure_standardize")):
        assert _error(client.call("builder_run", {"kind": kind, "path": "MgO.cif"})) == (
            f"Use {tool} for {listed[kind]['title']}.")


def test_an_existing_output_is_replaced_only_with_confirm(client):
    pytest.importorskip("ase")
    first = _json(client.call("builder_run", {"kind": "nano.tube", "output": "t.extxyz"}))
    assert first["written"]["path"] == "t.extxyz"
    before = (client.root / "t.extxyz").read_bytes()
    res = client.call("builder_run", {"kind": "nano.tube", "settings": {"tube_n": 5}, "output": "t.extxyz"})
    assert _error(res) == ('Not done: replace the existing file t.extxyz. Ask the user, then call again with '
                           '"confirm": true.')
    assert (client.root / "t.extxyz").read_bytes() == before
    again = _json(client.call("builder_run", {"kind": "nano.tube", "settings": {"tube_n": 5}, "output": "t.extxyz",
                                              "confirm": True}))
    assert again["written"]["replaced"] is True and (client.root / "t.extxyz").read_bytes() != before


def test_the_wulff_kind_asks_for_an_energy(client):
    res = client.call("builder_run", {"kind": "nano.wulff", "settings": {"wulff_element": ["Au"]}})
    assert res.get("isError") and "Enter at least one surface energy" in _text(res), res


#: the per-kind tools' ``inputSchema`` at bcce3f3b4 without the shared arguments (path, frame, output, out, db,
#: confirm_large, confirm) and without ``path`` in ``required``
BASE_SCHEMAS = json.loads(r"""
{
 "enumerate.sqs": {
  "additionalProperties": false,
  "properties": {
   "jobs_max_candidates": {
    "default": 10000,
    "description": "Stop after this many candidates",
    "minimum": 1,
    "title": "Maximum candidates",
    "type": "integer"
   },
   "seed": {
    "description": "Random seed; empty draws one and records it",
    "maximum": 2147483647,
    "minimum": 0,
    "title": "Seed",
    "type": "integer"
   },
   "sqs_composition": {
    "description": "Each element's fraction on the mixed sites, adding up to 1, as Cu=0.5, Au=0.5; the mixed sites are the structure's sites of these elements",
    "title": "Fractions",
    "type": [
     "object",
     "string"
    ]
   },
   "sqs_cutoffs": {
    "default": "6.0",
    "description": "The pair, triplet, … cluster cutoffs, comma-separated; the correlations inside them are matched to the random alloy's",
    "title": "Cluster cutoffs",
    "type": "string"
   },
   "sqs_steps": {
    "default": 10000,
    "description": "The annealing's trial swaps. One seed gives the same structure again on the same machine; another processor may give a different structure of the same quality",
    "minimum": 100,
    "title": "Monte Carlo steps",
    "type": "integer"
   },
   "sqs_supercell": {
    "description": "The cell of the quasirandom structure, as new vectors in the old ones; each fraction must be a whole number of its sites",
    "items": {
     "items": {
      "type": "integer"
     },
     "maxItems": 3,
     "minItems": 3,
     "type": "array"
    },
    "maxItems": 3,
    "minItems": 3,
    "title": "Supercell",
    "type": "array"
   }
  },
  "required": [
   "sqs_composition",
   "sqs_supercell"
  ],
  "type": "object"
 },
 "nano.tube": {
  "additionalProperties": false,
  "properties": {
   "tube_bond": {
    "default": 1.42,
    "description": "Distance between neighboring atoms",
    "maximum": 4.0,
    "minimum": 0.5,
    "title": "Bond length",
    "type": "number"
   },
   "tube_element": {
    "default": [
     "C"
    ],
    "description": "The element of the tube",
    "items": {
     "type": "string"
    },
    "maxItems": 1,
    "title": "Element",
    "type": "array"
   },
   "tube_kind": {
    "default": "armchair",
    "description": "Armchair uses m = n, zigzag m = 0, chiral the m given",
    "enum": [
     "armchair",
     "zigzag",
     "chiral"
    ],
    "title": "Type",
    "type": "string"
   },
   "tube_length": {
    "default": 1,
    "description": "Unit cells along the tube axis",
    "maximum": 100,
    "minimum": 1,
    "title": "Length",
    "type": "integer"
   },
   "tube_m": {
    "default": 0,
    "description": "m of the chiral vector (n, m)",
    "maximum": 50,
    "minimum": 0,
    "title": "m",
    "type": "integer"
   },
   "tube_n": {
    "default": 6,
    "description": "n of the chiral vector (n, m)",
    "maximum": 50,
    "minimum": 1,
    "title": "n",
    "type": "integer"
   }
  },
  "type": "object"
 },
 "topology.identify": {
  "additionalProperties": false,
  "properties": {
   "topology_mode": {
    "default": "auto",
    "description": "Automatic: building units (MOFs) when the structure has metals and carbon, else atoms (zeolites, inorganic solids)",
    "enum": [
     "auto",
     "atoms",
     "sbu"
    ],
    "title": "Simplification",
    "type": "string"
   },
   "topology_tolerance": {
    "default": 1.15,
    "description": "Two atoms are bonded within this multiple of their bond radii",
    "maximum": 1.5,
    "minimum": 1.0,
    "title": "Bond tolerance",
    "type": "number"
   }
  },
  "type": "object"
 }
}
""")
