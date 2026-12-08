"""U-400 a, e, f, g (UXR-CLI-136): refusals of the real ``mace mcp`` over stdio in the words of the tool's own
arguments, not of a command line, a GUI or a class:

- (a) a CRYSTAL deck after a LAMMPS MD run whose frame is a supercell: "... (set md_supercell to "use" to run on it)";
- (e) ``job_submit``: a file that is no input names the inputs the tool takes; two codes' inputs in one call:
  "Submit the inputs of one code per call";
- (f) ``setup_d3_preview`` without the run's wavefunction: "No wavefunction file beside the output: no deck was
  written.";
- (g) an unknown ensemble: "ensemble must be one of nve, nvt, npt, nph, muvt, osmotic (lower case)", built from
  ``mace.core.dynamics.ENSEMBLES``.

Sources: the brief's sentences; the example suite's LAMMPS MD run of diamond (27 copies in its frame); the corpus's
``OPT/1_dia_opt_rev1.out`` (its ``.f9`` not copied)."""
import shutil

import pytest

import test_mcp_server as M

SUITE = M.REPO_ROOT / "examples" / "suite"
MD = SUITE / "lammps" / "2-dense-3d" / "diamond" / "MD"
MD_LOG = "diamond_md_lmp_nvt298p15K_UFF4MOF.log"
DECK = "mat\nCRYSTAL\n0 0 0\n225\n5.64\n2\n11 0 0 0\n17 .5 .5 .5\nEND\n"


@pytest.fixture
def client(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "NaCl.cif").write_text(M.NACL_CIF)
    c = M.Client(root, "--transport", "builtin")
    c.initialize()
    c.root = root
    yield c
    assert c.close() == 0


def _error(r):
    assert r["isError"] is True, r
    return r["content"][0]["text"]


def _md(root):
    if not (MD / MD_LOG).is_file():
        pytest.skip("the example suite's LAMMPS MD run is not here")
    shutil.copytree(MD, root / "md")
    return "md/" + MD_LOG


def test_a_deck_after_an_md_supercell_names_the_argument(client):
    text = _error(client.call("setup_d12_preview", {"structure": _md(client.root), "calc_type": "OPT"}))
    assert text.endswith('no CRYSTAL run is made (set md_supercell to "use" to run on it)'), text
    assert "--md-supercell" not in text


def test_job_submit_names_the_inputs_it_takes(client):
    assert _error(client.call("job_submit", {"paths": ["NaCl.cif"]})) == "NaCl.cif is not an input (.d12, .d3, .pwi, .lmp)"


def test_job_submit_takes_one_code_per_call(client):
    lmp = _md(client.root).replace(".log", ".lmp")
    (client.root / "md" / "mat.d12").write_text(DECK)
    text = _error(client.call("job_submit", {"paths": ["md/mat.d12", lmp]}))
    assert text == "Submit the inputs of one code per call"


def test_d3_preview_without_a_wavefunction(client):
    out = M._corpus("OPT", "1_dia_opt_rev1.out")
    shutil.copyfile(out, client.root / out.name)
    text = _error(client.call("setup_d3_preview", {"output_file": out.name, "template": "band_auto_everything"}))
    assert text == "No wavefunction file beside the output: no deck was written."
    assert sorted(p.name for p in client.root.iterdir()) == ["1_dia_opt_rev1.out", "NaCl.cif"]


@pytest.mark.parametrize("tool", ["setup_code_preview", "setup_code_options"])
def test_an_unknown_ensemble_lists_the_ensembles(client, tool):
    from mace.core.dynamics import ENSEMBLES
    text = _error(client.call(tool, {"code": "lammps", "calc_type": "MD", "structure": "NaCl.cif", "ensemble": "NPT"}))
    assert text == "ensemble must be one of %s (lower case)" % ", ".join(ENSEMBLES)
    assert text == "ensemble must be one of nve, nvt, npt, nph, muvt, osmotic (lower case)"


def test_the_md_intent_twin_reads_alike():
    """``MDIntent``'s own ensemble check (``mace/core/dynamics.py``) says the same sentence, without its rule label."""
    from mace.core.dynamics import MDIntent
    with pytest.raises(ValueError) as got:
        MDIntent(ensemble="NPT")
    assert str(got.value) == "ensemble must be one of nve, nvt, npt, nph, muvt, osmotic (lower case)"
