"""UXR2-SF3a: Batch Setup's one Setup form, the server half, through the real `mace gui` (no browser).

* Row 2 (U-051): an answer whose choice the file's form does not offer ("Post-HF"; D2 with HSE06; gCP with
  POB-TZVP-REV2: the form of the suite's MgO.cif draws them grayed) is refused when the batch is planned, in the
  template or in one file's override, with the row's label, the choice and the form's reason; nothing is written.
* Row 1 (U-022): Batch Setup's Spin-orbit ECP list takes STUTSC's entry for the whole batch from batch/stutsc (set
  server side): named for the refused elements, grayed only when every file holds one, with the CLI's reason."""
import json
import shutil

import pytest

import submit_util as SU

pytest.importorskip("ase")          # mace convert reads the CIFs with ase

from test_setup_soc_api import HFO_CIF, PBTE_CIF  # noqa: E402

SIX = ("diamond", "hBN", "LiF", "MgO", "NaCl", "Si")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = SU.Served(tmp_path_factory.mktemp("sf3a"))
    d = s.root / "cifs"
    d.mkdir()
    for n in SIX:
        shutil.copy2(SU.H.EXAMPLES / "structures" / f"{n}.cif", d)
    soc = s.root / "soc"
    soc.mkdir()
    (soc / "PbTe.cif").write_text(PBTE_CIF)
    (soc / "HfO.cif").write_text(HFO_CIF)
    yield s
    s.stop()


def _plan(s, files, template, overrides=None, calc="OPT"):
    return s.task_result(s.req("api/batch/plan", {"folder": "cifs", "files": files, "calc": calc,
                                                    "template_answers": template, "overrides": overrides or {},
                                                    "wait": 1}), timeout=900)


def _written(s):
    st, _, r = s.req("api/tasks")
    tasks = r.get("tasks", r) if isinstance(r, dict) else r
    return [t for t in tasks if isinstance(t, dict) and t.get("kind") == "batch-write"], \
        sorted(p.name for p in (s.root / "cifs").iterdir() if p.is_dir())


# (template answer, the row's label, the choice, words of the form's reason)
GRAYED = [({"method": "Post-HF"}, "Method type", "Post-HF", "not available yet"),
          ({"dispersion_form": "D2"}, "D3 form", "D2", "CRYSTAL23 does not run D2 with HSE06"),
          ({"gcp": "gCP (automatic, GCPAUTO)"}, "gCP correction", "gCP (automatic, GCPAUTO)",
           "CRYSTAL23 has no gCP parameters for POB-TZVP-REV2")]


@pytest.mark.parametrize("answer,label,choice,why", GRAYED, ids=["post-hf", "d2-hse06", "gcp-pob-tzvp-rev2"])
def test_a_template_answer_the_form_grays_is_refused_before_anything_is_written(srv, answer, label, choice, why):
    st, r = _plan(srv, ["cifs/MgO.cif", "cifs/NaCl.cif"], answer)
    text = json.dumps(r)
    assert st != 200, text[:600]
    assert (f"{label}: {choice} is not available yet." if why == "not available yet" else f"{label}: {choice} is not available here: ") in text and why in text, text[:800]
    assert "did not ask what Setup expected" not in text
    assert _written(srv) == ([], [])


def test_one_files_override_is_checked_against_that_files_form(srv):
    st, r = _plan(srv, ["cifs/LiF.cif", "cifs/MgO.cif"], {}, {"cifs/MgO.cif": {"dispersion_form": "D2"}})
    text = json.dumps(r)
    assert st != 200, text[:600]
    assert "MgO.cif: D3 form: D2 is not available here: CRYSTAL23 does not run D2 with HSE06" in text, text[:800]
    assert _written(srv) == ([], [])


def test_an_offered_answer_plans_as_before(srv):
    st, r = _plan(srv, ["cifs/MgO.cif"], {"functional": "PBE0"})
    assert st == 200 and [f["status"] for f in r["files"]] == ["ok"], r


def _stutsc(s, files):
    st, r = s.task_result(s.req("api/batch/stutsc", {"files": files, "wait": 1}), timeout=300)
    assert st == 200, r
    return r


def test_stutscs_entry_for_the_batch_is_set_server_side(srv):
    r = _stutsc(srv, ["soc/PbTe.cif", "soc/HfO.cif"])
    c = r["choice"]
    assert (c["value"], c["label"], c["offered"]) == ("stutsc", "STUTSC (refused for Hf in 1 of 2 files)", True), c
    assert c["note"].startswith("Hf: CRYSTAL's internal STUTSC for Hf is not the published ECP60MDF"), c
    assert r["note"].endswith("(HfO.cif)"), r["note"]
    r = _stutsc(srv, ["soc/HfO.cif"])
    c = r["choice"]
    assert (c["label"], c["offered"]) == ("STUTSC (refused for Hf)", False), c
    assert c["reason"].startswith("Hf: CRYSTAL's internal STUTSC for Hf"), c
    c = _stutsc(srv, ["soc/PbTe.cif"])["choice"]
    assert c == {"value": "stutsc", "label": "STUTSC", "offered": True}, c
