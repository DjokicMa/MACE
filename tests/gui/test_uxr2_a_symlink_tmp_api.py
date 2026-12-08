"""U-002 (UXR-G1 G1-01, UXR-G1b G1b-02): the GUI works when the temporary folder is reached through a symbolic link.

On a machine whose TMPDIR is a link (a cluster's ``/mnt/scratch`` to ``/mnt/gs21/scratch``, a home folder that is a
link), the server's cache folder (``mkdtemp`` under TMPDIR) was kept in its unresolved form while the children it runs
print resolved paths: ``_unmirror`` replaced the mirror's text and missed, and the workflow builder's Review answered
"... is not in the subpath of ..." for every chain. The cache folder is now resolved when it is made.

The server here runs with TMPDIR set to a link to a real folder. (a) The route the builder's Review calls
(``workflow/preview``) plans a one-step chain on a CIF and its answer holds no "is not in the subpath" and no temp
path; (b) ``submit/preview`` of a deck answers without a temp path. (c) A Quantum ESPRESSO input preview
(``setup/code/write`` with preview) and (d) a Quantum ESPRESSO Batch plan (``batch/plan``) under the same TMPDIR:
no text of the answer holds the temp path, linked or resolved. (b), (c) and (d) answered so before this change too
(UXR2-a's probe at e1dea1418); (c) and (d) make their folders straight under TMPDIR, not under the cache folder
(``mace/gui/code_setup.py:1417``, ``mace/gui/batch.py:534``), and are kept here as guards of those sites."""
import json
import os
import shutil

import pytest

import guiharness as H
import submit_util as SU

pytest.importorskip("ase")

STRUCT = H.EXAMPLES / "structures"
SUITE = H.REPO_ROOT / "examples" / "suite"
DIAMOND = SUITE / "2-dense-3d" / "diamond" / "OPT" / "diamond_opt.cif"


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("uxr2a_symtmp")
    real = tmp / "real_tmp"
    real.mkdir()
    link = tmp / "tmp_link"
    link.symlink_to(real, target_is_directory=True)
    site = tmp / "site.toml"
    site.write_text("", encoding="utf-8")
    pseudo = tmp / "pseudo"
    pseudo.mkdir()
    s = SU.Served(tmp, MACE_SITE_CONFIG=str(site), MACE_QE_PSEUDO_ROOT=str(pseudo), TMPDIR=str(link))
    s.link, s.real, s.pseudo = link, real, pseudo
    (s.root / "cifs").mkdir()
    shutil.copyfile(STRUCT / "MgO.cif", s.root / "cifs" / "MgO.cif")
    shutil.copyfile(DIAMOND, s.root / "cifs" / "diamond_opt.cif")
    try:
        yield s
    finally:
        s.stop()
        for d, _, names in os.walk(pseudo):
            os.chmod(d, 0o755)
            for n in names:
                os.chmod(os.path.join(d, n), 0o644)


def _clean(s, answer):
    text = json.dumps(answer)
    for p in (str(s.link), str(s.real), str(s.link.resolve()), str(s.real.resolve())):
        assert p not in text, (p, text[:3000])
    assert "is not in the subpath" not in text, text[:3000]
    return text


def _api(s, route, body, timeout=900):
    r = s.req(route, {**body, "wait": 1})
    if r[0] in (400, 403, 404, 409):
        return r[0], r[2]
    return s.task_result(r, timeout=timeout)


def test_a_the_workflow_builder_s_review_plans_a_chain(srv):
    gen = srv.req("api/info")[2]["root_gen"]
    draft = {"inputs": {"type": "cif", "files": ["cifs/MgO.cif"]}, "label": "symtmp", "template": "full_electronic",
             "sequence": ["OPT"], "steps": {}, "execution": {}}
    st, r = _api(srv, "api/workflow/preview", {"root_gen": gen, "draft": draft}, timeout=600)
    _clean(srv, r)
    assert st == 200 and r.get("preview_id"), r


def test_b_submit_preview_of_a_deck(srv):
    srv.decks("decks", ["x"])
    st, r = srv.preview(["decks/x.d12"])
    _clean(srv, r)
    assert st == 200 and r.get("preview_id"), r


def test_c_a_quantum_espresso_input_preview(srv):
    sel = {"code": "qe", "calc_type": "SP"}
    st, r = _api(srv, "api/setup/code/write", {"selection": sel, "values": {}, "path": "cifs/diamond_opt.cif",
                                               "preview": True}, timeout=300)
    assert st == 200 and r.get("code") == 0 and r.get("preview"), r
    _clean(srv, r)


def test_d_a_quantum_espresso_batch_plan(srv):
    st, r = _api(srv, "api/batch/plan", {"folder": "cifs", "files": ["cifs/diamond_opt.cif"], "calc": "SP", "code": "qe",
                                         "selection": {}, "values": {}, "representative": "cifs/diamond_opt.cif"})
    assert st == 200 and r.get("files"), r
    _clean(srv, r)
