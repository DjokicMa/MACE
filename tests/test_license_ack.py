"""The one dated-acknowledgment helper (BUILDER §10.3, BK74-BK79) and the
Builder's component table (BK74, BK76, BK76a, K1b-C11) and model choices (BK70).

Sources of the expected values (VERIFY_RULES V2):
- the preopt prompts, outputs and ACADEMIC.json bytes: the fixtures in
  tests/data/license_ack/, captured by running the UNREFACTORED
  mace/preopt/fetch.py at the PB-A1 base (BK78); INT-W15 re-captures them;
- the config location: the live ``mace.analysis.rcsr.config_dir()`` (BK79);
- the Component field names: ``mace.codes.base.LicenseRecord`` read here;
- the EPINET row: BUILDER.md BK76a (the researchdata.edu.au record read
  2026-10-30: CC BY-NC-SA 4.0 and the two related-work DOIs);
- the Materials Project rows: BUILDER.md BK76 and BUILDER_LICENSES.md
  (PB-X1b fix X1b-05), the key name MP_API_KEY: GMB-Q3 (a), round 19;
- the key refusal: ``deps.NEEDS_KEY`` itself (one copy, O2);
- model choices: fake registry entries and a fake ACADEMIC.json, so the
  answer is known by construction.
"""
import dataclasses
import json
from pathlib import Path

import pytest

from mace.core.refusal import Choice
from mace.utils import license_ack

DATA = Path(__file__).parent / "data" / "license_ack"
FIXTURE = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
MODELS = FIXTURE["models"]
CONSENT = json.loads((DATA / "consent.json").read_text(encoding="utf-8"))


@pytest.fixture
def frozen(monkeypatch):
    """The fixtures were written with the clock frozen at this value."""
    monkeypatch.setattr(license_ack, "now_utc", lambda: FIXTURE["frozen_utc"])
    return FIXTURE["frozen_utc"]


# --- BK78: byte identity of the preopt consent and record ---------------------------------------

@pytest.mark.parametrize("row", CONSENT, ids=lambda r: f"{r['model']}-{r['case']}")
def test_preopt_consent_byte_identical(row):
    from mace.preopt import fetch
    asked, outs = [], []

    def ask(prompt):
        asked.append(prompt)
        return row["answer"]

    rv = fetch._academic_consent(MODELS[row["model"]], accept_academic=row["accept_academic"], yes=row["yes"],
                                 ask=ask, tty=row["tty"], out=outs.append)
    assert (asked, outs, rv) == (row["asked"], row["out"], row["returns"])


def test_consent_covers_every_path():
    # the four paths of fetch._academic_consent (no flag, TTY typed, TTY wrong word, non-TTY with and
    # without --yes) are in the captured fixture for every model
    cases = {r["case"] for r in CONSENT}
    assert {"no_flag", "tty_typed", "tty_wrong_word", "nontty_no_yes", "nontty_yes"} <= cases
    assert {r["returns"] for r in CONSENT} == {None, "typed", "flag"}


@pytest.mark.parametrize("i", range(len(MODELS)))
@pytest.mark.parametrize("how", ("typed", "flag", "gui"))
def test_preopt_record_byte_identical(tmp_path, frozen, i, how):
    from mace.preopt import fetch
    p = fetch.record_academic(MODELS[i], how, tmp_path / "rec")
    assert p == tmp_path / "rec" / "ACADEMIC.json"
    assert p.read_bytes() == (DATA / f"ACADEMIC.{i}.{how}.json").read_bytes()


def test_preopt_record_default_location_unchanged(tmp_path, monkeypatch, frozen):
    from mace.preopt import detect, fetch
    monkeypatch.setenv("MACE_MLIP_DIR", str(tmp_path / "w"))
    p = fetch.record_academic(MODELS[0], "gui")
    assert p == detect.record_dir(MODELS[0]) / "ACADEMIC.json"
    assert detect.academic_ack(MODELS[0])["how"] == "gui"


def test_preopt_names_still_importable():
    from mace.preopt import fetch
    assert fetch.ACADEMIC_WORD == license_ack.ACADEMIC_WORD == "ACADEMIC"
    assert fetch.ACADEMIC_STATEMENT is license_ack.ACADEMIC_STATEMENT
    # the statement the fixture records is the default text, byte for byte
    rec = json.loads((DATA / "ACADEMIC.0.typed.json").read_text())
    assert rec["statement"] == license_ack.ACADEMIC_STATEMENT.format(license=MODELS[0]["weights"]["license"])
    assert callable(fetch.record_academic) and callable(fetch._academic_consent)
    assert fetch._now is license_ack.now_utc


def test_now_utc_format():
    import datetime
    s = license_ack.now_utc()
    assert datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


# --- BK79: location, texts, record/read ----------------------------------------------------------

@pytest.mark.parametrize("env", [{"MACE_CONFIG_DIR": "cfg"}, {"XDG_CONFIG_HOME": "xdg"}, {}])
def test_ack_dir_follows_rcsr_config_dir(tmp_path, monkeypatch, env):
    from mace.analysis import rcsr
    for k in ("MACE_CONFIG_DIR", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for k, v in env.items():
        monkeypatch.setenv(k, str(tmp_path / v))
    assert license_ack.config_dir() == rcsr.config_dir()       # the live function is the oracle
    assert license_ack.ack_dir() == rcsr.config_dir() / "licenses"


def test_texts_carry_the_tag_and_the_noun(frozen, tmp_path):
    texts = license_ack.component_texts("data", "(non-commercial)")
    statement = texts["statement"].format(license="CC-BY-NC-SA-4.0")
    assert "this data" in statement and "(non-commercial)" in statement
    assert "this model" not in statement and "(academic license)" not in statement
    # the preopt default is unchanged byte for byte
    assert license_ack.DEFAULT_TEXTS["statement"] == license_ack.ACADEMIC_STATEMENT
    outs = []
    how = license_ack.consent(label="EPINET", license="CC-BY-NC-SA-4.0", url="u", accept=True, yes=True,
                              ask=None, tty=False, out=outs.append, texts=texts)
    assert how == "flag" and "(non-commercial)" in outs[0] and "(academic license)" not in outs[0]
    p = license_ack.record("epinet", how, license="CC-BY-NC-SA-4.0", statement=statement, directory=tmp_path,
                           filename="epinet.json")
    rec = license_ack.read("epinet", directory=tmp_path, filename="epinet.json")
    assert p.name == "epinet.json" and rec["statement"] == statement and rec["acknowledged_utc"] == frozen
    assert license_ack.read("other", directory=tmp_path, filename="epinet.json") is None
    assert license_ack.read("epinet", directory=tmp_path / "missing") is None


# --- BK74: Component mirrors LicenseRecord ------------------------------------------------------

def test_component_has_every_license_record_field():
    from mace.builder import licenses
    from mace.codes.base import LicenseRecord
    have = {f.name for f in dataclasses.fields(licenses.Component)}
    assert {f.name for f in dataclasses.fields(LicenseRecord)} <= have
    assert "component" in have and "name" not in have


def test_licenses_module_does_not_import_codes():
    import ast
    import mace.builder.licenses as mod
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    names = [n.module for n in tree.body if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names]
    assert not any(str(x).startswith("mace.codes") for x in names)


# --- BK76a, BK76, X1b-05: the opt-in rows ---------------------------------------------------------

def test_epinet_row():
    from mace.builder import licenses
    c = licenses.COMPONENTS["epinet"]
    # BK76a: license, verdict, commercial, ack, source, tag and the two related-work DOIs
    assert (c.component, c.license, c.verdict, c.commercial, c.ack_required, c.source, c.tag) == (
        "epinet", "CC-BY-NC-SA-4.0", "opt-in", False, True, "upstream", "(non-commercial)")
    assert set(c.citation) == {"10.1107/S0108767308040592", "10.1016/j.solidstatesciences.2006.04.001"}


def test_materials_project_rows():
    from mace.builder import licenses
    mp, nc = licenses.COMPONENTS["materials-project"], licenses.COMPONENTS["materials-project-nc"]
    assert (mp.verdict, mp.key_required, mp.ack_required, mp.tag) == ("opt-in", "MP_API_KEY", False, "")
    assert (nc.verdict, nc.key_required, nc.ack_required, nc.tag, nc.commercial) == (
        "opt-in", None, True, "(non-commercial)", False)


def test_3dna_and_dssr_rows():
    from mace.builder import licenses
    assert licenses.COMPONENTS["3dna"].verdict == "default"           # ruling C4: citation-ware
    d = licenses.COMPONENTS["dssr"]
    assert (d.verdict, d.ack_required, d.commercial) == ("opt-in", True, False)


def test_every_probe_has_a_license_row_and_excluded_have_no_probe():
    from mace.builder import deps, licenses
    assert set(deps.COMPONENTS) <= set(licenses.COMPONENTS)
    excluded = {k for k, c in licenses.COMPONENTS.items() if c.verdict == "excluded"}
    # BK75: the excluded programs of BUILDER_LICENSES.md (Open Babel, ToBaCCo, AuToGraFS, mBuild,
    # polyply, mp-api); none has a probe, so no kind can name it
    assert len(excluded) == 6 and not excluded & set(deps.COMPONENTS)
    for c in licenses.COMPONENTS.values():
        assert c.verdict in licenses.VERDICTS
        assert not (c.verdict == "default" and (c.ack_required or c.key_required))
        assert bool(c.tag) == c.ack_required


# --- §10.2 gate, O2/Q3 NEEDS_KEY reuse -----------------------------------------------------------

def _kind(**kw):
    from mace.builder.base import BuilderKind
    base = dict(id="fetch.fake", title="Fake fetch", group="fetch", fn="x.y:z", placement=None, hidden=True)
    base.update(kw)
    return BuilderKind(**base)


def test_gate_key_uses_deps_needs_key(monkeypatch):
    from mace.builder import deps, licenses
    k = _kind(components=("materials-project",), pool=True)
    monkeypatch.delenv("MP_API_KEY", raising=False)
    (r,) = licenses.gate(k)
    assert r.reason == deps.NEEDS_KEY.format(kind=k.title) and r.category == "license"
    monkeypatch.setenv("MP_API_KEY", "  ")
    assert licenses.gate(k)
    monkeypatch.setenv("MP_API_KEY", "sentinel-key")
    assert licenses.gate(k) == []
    src = Path(licenses.__file__).read_text(encoding="utf-8")
    assert "Materials Project API key" not in src                         # one copy of the text (O2)


def test_gate_ack_and_result_pairs(monkeypatch, tmp_path, frozen):
    from mace.builder import licenses
    from mace.core.refusal import NEEDS_ACK
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path))
    k = _kind(id="topology.fake", group="frameworks", components=("epinet",), pool=True)
    (r,) = licenses.gate(k)
    assert r.category == "license"
    assert r.reason == NEEDS_ACK.format(what=k.title, how=licenses.ACK_HOW.format(tool="epinet"))
    assert licenses.result_pairs(k) == []
    licenses.acknowledge("epinet", "flag")
    assert licenses.gate(k) == []
    assert licenses.result_pairs(k) == [("license_tag", "(non-commercial)"),
                                        ("acknowledged", "epinet " + frozen[:10])]
    rec = json.loads((tmp_path / "licenses" / "epinet.json").read_text())
    assert "this data" in rec["statement"] and "(non-commercial)" in rec["statement"]


# --- BK70, X1b-02, X1b-13: model_choices ----------------------------------------------------------

def test_model_choices(monkeypatch, tmp_path):
    from mace.builder import licenses
    from mace.preopt import detect, registry
    safe = {"id": "fake-safe", "label": "Fake Safe", "weights": {"license": "MIT"}}
    acad = {"id": "fake-acad", "label": "Fake Acad", "academic": True, "weights": {"license": "ASL"}}
    monkeypatch.setattr(registry, "load", lambda path=None, scope="preopt", include_academic=False:
                        [safe] + ([acad] if include_academic else []))
    monkeypatch.setattr(detect, "mlip_status", lambda m, **kw: {"reason": "needs an acknowledgment",
                                                                "hint": "mace mlip fetch fake-acad"})
    monkeypatch.setenv("MACE_MLIP_DIR", str(tmp_path))
    got = licenses.model_choices({}, None)
    assert [c.value for c in got] == ["fake-safe", "fake-acad"]             # academic models always returned
    assert got[0].offered and not got[1].offered
    assert got[1].reason == "needs an acknowledgment (mace mlip fetch fake-acad)"
    d = tmp_path / "fake-acad"
    d.mkdir()
    (d / "ACADEMIC.json").write_text(json.dumps({"id": "fake-acad", "acknowledged_utc": "2026-01-01T00:00:00Z"}))
    got = licenses.model_choices({"academic": False}, None)                # the flag never filters here
    assert all(isinstance(c, Choice) and c.offered for c in got) and len(got) == 2
    assert "(academic license)" in got[1].label
    src = Path(licenses.__file__).read_text(encoding="utf-8")
    assert "descriptors(" not in src                                        # never mace.methods.descriptors()
