"""Golden item 9, the route, other, special and exclusive cases (the batch and
builder cases are in test_item_09_builder.py), and the pure tests of the
item's literal tables and case list."""
import ast
import types
from pathlib import Path

import pytest

from corpus_golden import item_09 as I
from corpus_golden.run import ARTIFACT_RE, CASE_ID_RE, REPO_ROOT, Context, golden_params

BUILDER_PREFIXES = ("builder__", "builder-custom__", "batch@")
PROMPTS_TEST = REPO_ROOT / "tests" / "gui" / "test_setup_prompts.py"


def _mine(params):
    return [p for p in params if not str(p.values[0] or "").startswith(BUILDER_PREFIXES)]


@pytest.mark.parametrize("case_id", _mine(golden_params(9)))
def test_item_09(case_id, golden):
    golden.check(9, case_id)


# ---------------------------------------------------------------- the copied tables
def _test_namespace():
    """_CIF_HEAD, CIFS, _cif_text, _flows and _other_flows of test_setup_prompts.py, run on the
    item's literal MODES/CALC_TYPES (no pytest or GUI-harness import)."""
    tree = ast.parse(PROMPTS_TEST.read_text(encoding="utf-8"))
    want_assign, want_def = {"_CIF_HEAD", "CIFS"}, {"_cif_text", "_flows", "_other_flows"}
    body = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in want_assign for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in want_def)]
    assert len(body) == 5, [getattr(n, "name", None) for n in body]
    ns = {"S": types.SimpleNamespace(MODES=I.MODES, CALC_TYPES=I.CALC_TYPES)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PROMPTS_TEST), "exec"), ns)
    return ns


def test_the_flow_tables_equal_the_tests():
    ns = _test_namespace()
    assert ns["_flows"]() == I._flows()
    assert len(I._flows()) == 98                     # 92, and opt2d3's COOP, XFAC, SPOLBP, with the defaults and the survey
    assert ns["_other_flows"]() == I._other_flows()
    assert ns["CIFS"] == I.CIFS and ns["_CIF_HEAD"] == I._CIF_HEAD
    for name in I.CIFS:
        assert ns["_cif_text"](name) == I._cif_text(name)


def test_the_dedicated_scenarios_are_the_tests():
    src = PROMPTS_TEST.read_text(encoding="utf-8")
    for piece in ('"La1 La 0.000000 0.000000 0.000000 1.0\\nO1 O 0.500000 0.500000 0.500000 1.0\\n"',
                  'name="lao", a=5.1, b=5.1, c=5.1', '{"band_path": "Custom labels"}',
                  '{"q:2: POTC - Potential at specific points": "2",', '"q:Select option (1-3) [1]": "2"}',
                  '"B2PLYP" if ln.strip() == "PBE0"', 'S.answer_rules("opt2d12", {"spin": False})',
                  '"outputs/graphene_slab_sp.out")', 'r = S.ask(st, work, [], "fermi")'):
        assert piece in src, piece
    e2e = (REPO_ROOT / "tests" / "gui" / "test_workflow_builder_e2e.py").read_text(encoding="utf-8")
    assert I.NTH_KEY in e2e


def test_the_literals_equal_the_product():
    from mace.gui import setup as G
    from mace.workflow.common import constants as WC
    assert I.MODES == G.MODES and I.CALC_TYPES == G.CALC_TYPES and I.DEFAULT_CALC == G.DEFAULT_CALC
    assert I.WORKFLOW_TEMPLATES == {k: list(v) for k, v in WC.WORKFLOW_TEMPLATES.items()}
    assert list(I.WORKFLOW_TEMPLATES) == list(WC.WORKFLOW_TEMPLATES)
    assert I.MODULE_STEP_TYPES == tuple(WC.MODULE_STEP_TYPES)
    assert sum(len(v) for v in I.WORKFLOW_TEMPLATES.values()) == 29
    # the reason the opt2d3 survey ids are left out: its survey asks exactly its defaults' rules
    assert G.survey_rules("opt2d3") == G.DEFAULT_RULES["opt2d3"]


# ---------------------------------------------------------------- the case list
def _kind(c):
    k = c.params["kind"]
    if k == "builder" and c.params["template"] is None:
        return "builder-custom"
    return k


def test_the_repo_cases():
    cs = I.cases(Context(REPO_ROOT, None))
    ids = [c.id for c in cs]
    assert len(ids) == len(set(ids))
    assert all(CASE_ID_RE.fullmatch(i) for i in ids), [i for i in ids if not CASE_ID_RE.fullmatch(i)]
    counts = {}
    for c in cs:
        counts[_kind(c)] = counts.get(_kind(c), 0) + 1
        assert c.source == "repo"
    # CRY-PROP-a (V1 class CPa-9): one more route case and one more "other" case, COOP's defaults
    # (opt2d3-COOP@defaults, other__graphene_slab_sp.out__opt2d3-COOP@defaults); CRY-PROP-b (CPb-9): XFAC's and SPOLBP's
    assert counts == {"route": 88, "other": 34, "special": 13, "batch": 2, "builder": 18, "builder-custom": 5,
                      "exclusive": 3}
    assert len(cs) == 163
    for i in ("opt2d12-SP@defaults", "cif2d12-OPT@a-functional=PBE0", "other__graphene_slab_sp.out__opt2d3-BAND@defaults",
              "special__deck-parent@defaults", "special__nth-ask@ask", "batch@cif", "builder__complete__cif",
              "builder-custom__OPT-ELASTIC__d12", "known__cif2d12@exclusive"):
        assert i in ids, i
    assert not any("opt2d3" in i and i.endswith("@survey") for i in ids)
    # "@" would put the builder's structure on a path the job alphabet refuses
    assert not any("@" in c.id for c in cs if c.params["kind"] == "builder")
    assert {c.requires for c in cs if c.params.get("mode") == "cif2d12" and c.params["kind"] != "exclusive"} == {("ase",)}


def test_the_corpus_cases(tmp_path):
    corpus = tmp_path / "corpus"
    for _, _, _, src in I._other_flows():
        if src.startswith("corpus:"):
            p = corpus / src[len("corpus:"):]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
    cs = I.cases(Context(REPO_ROOT, corpus))
    extra = [c for c in cs if c.source == "corpus"]
    # 26 and 183, and COOP, then XFAC and SPOLBP (CRY-PROP-b), on the corpus's diamond and EC parents
    assert len(extra) == 32 and len(cs) == 195
    assert all(c.params["kind"] == "other" for c in extra)


def test_the_artifact_names():
    names = ["rules.json", "result.json", "questions.json", "questions.txt", "answers.json", "plan.json",
             "cache.json", "calls.json", "prompts.json", "known.json"]
    names += [f"deck_{n:02d}{s}" for n in (1, 12) for s in (".d12", ".d3")] + [f"step{n}.json" for n in (1, 5)]
    assert all(ARTIFACT_RE.fullmatch(n) for n in names)


def test_a_cut_question_does_not_depend_on_the_work_path(tmp_path):
    """The driver keeps a question's last 1500 characters: a longer work path cuts earlier."""
    def ctx(work):
        return types.SimpleNamespace(corpus=None, workdir=work, repo=REPO_ROOT, home=work / "home")
    body = "".join(f"line {n}: some menu text\n" for n in range(52))      # cut in "b...", not in "a"
    out = []
    for work in (tmp_path / "a", tmp_path / ("b" * 120)):
        raw = (f"[i] Input file: {work}/src_0/Si_sp.out\n" + body + "Select (1-3): ")[-I.DRIVER_CUT:]
        out.append(I._Text(ctx(work)).question({"question": raw}))
    assert out[0] == out[1] and out[0].startswith("[cut]\nline ") and out[0].endswith("Select (1-3): ")
