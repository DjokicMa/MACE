"""FIX-P3e: what a PORMAKE-built framework's record says about citation and license (FIX-P3 ledger F3-41), as
Marcus chose it (round 120, "Id pick B btw": the second candidate text of the license research): built with PORMAKE
(MIT), cite Lee et al.; ToBaCCo, CoRE MOF 2019 and RCSR cited as courtesy; MACE asserts no license on the generated
structure, the upstream terms given for reference, and one sentence that some blocks come from CSD entries. No
per-block line; the two old stamps ("LGPL-3.0 / GPL-3.0 (ToBaCCo building blocks)", "CC-BY-4.0 (CoRE MOF 2019
building blocks)") are gone. No block is excluded (round 99 item 2).

Independent sources (V2):
- the license sentence: text B of the research, verbatim;
- each citation (authors, journal, volume, first page, year, DOI): the research's text A references, each DOI's
  Crossref record (read 2026-11-16: Lee, Kim, Cho, Lee, Lee, Cho, Kim, ACS Appl. Mater. Interfaces 13, 23647 (2021);
  Colón, Gómez-Gualdrón, Snurr, Cryst. Growth Des. 17, 5801 (2017); Chung et al., J. Chem. Eng. Data 64, 5985 (2019);
  O'Keeffe, Peskov, Ramsden, Yaghi, Acc. Chem. Res. 41, 1782 (2008); Chui, Lo, Charmant, Orpen, Williams, Science
  283, 1148 (1999));
- the N102 + E67 framework on ``acs`` is the one REV-P3-B built live; its answer was not recorded, so the replayed
  answer is the recorded ``pcu``/N105/E19 one renamed (the record's pairs do not depend on the blocks any more).
"""
import json
import os
import subprocess
import sys

import pytest

from test_bld_frameworks import DATA, HKUST, REPLAY, TRANSCRIPT, replayed  # noqa: F401  (replayed: the fixture)

LICENSE_B = ("MACE asserts no license on the generated structure. Upstream terms for reference: PORMAKE MIT; ToBaCCo "
             "code LGPL-3.0 / GPL-3.0; CoRE MOF 2019 dataset CC BY 4.0; some PORMAKE blocks originate from Cambridge "
             "Structural Database entries.")
DOIS = ("10.1021/acsami.1c02471", "10.1021/acs.cgd.7b00848", "10.1021/acs.jced.9b00835", "10.1021/ar800124u")
CITED = (("ACS Appl. Mater. Interfaces 13, 23647 (2021)", "S. Lee", "J. Kim"),
         ("Cryst. Growth Des. 17, 5801 (2017)", "Y. J. Colón", "R. Q. Snurr"),
         ("J. Chem. Eng. Data 64, 5985 (2019)", "Y. G. Chung", "et al."),
         ("Acc. Chem. Res. 41, 1782 (2008)", "M. O'Keeffe", "O. M. Yaghi"))
OLD = ("LGPL-3.0 / GPL-3.0 (ToBaCCo building blocks)", "CC-BY-4.0 (CoRE MOF 2019 building blocks)")
ACS = {"framework.topology": "acs", "framework.nodes": "N102", "framework.edges": "E67"}


def test_the_pairs_are_text_b():
    from mace.builder import frameworks as fw
    att = [v for k, v in fw.ATTRIBUTION_PAIRS if k == "attribution"]
    assert att[0].startswith("Built with PORMAKE (MIT License). Cite: ")
    assert len(att) == 4
    for text, doi, (ref, first, last) in zip(att, DOIS, CITED):
        assert text.endswith("doi:" + doi) and ref in text and first in text and last in text
    assert [v for k, v in fw.ATTRIBUTION_PAIRS if k == "source_license"] == [LICENSE_B]
    assert not any(v in OLD for _, v in fw.ATTRIBUTION_PAIRS)
    assert "MACE asserts no license on the generated structure" in fw.SUMMARY


def test_the_citations_are_the_four_in_text_b_order():
    from mace.builder import frameworks as fw
    from mace.builder.kinds import frameworks as kf
    assert fw.CITATIONS == DOIS
    assert all(k.citations == DOIS for k in kf.KINDS)


def _pairs(rec):
    return [p for p in rec.provenance if p[0] in ("attribution", "source_license")]


def test_hkust1_record_carries_text_b(replayed):
    from mace import builder
    from mace.builder import frameworks as fw, record
    built = builder.run(builder.get("framework.build"), values=HKUST)
    rec = built.structure.origin
    assert _pairs(rec) == list(fw.ATTRIBUTION_PAIRS)
    rows = dict(record.display_rows(rec))               # the Build tab, mace build show and MCP builder_show
    assert LICENSE_B in json.dumps(record.display_rows(rec), ensure_ascii=False)
    assert rows and built.summary.endswith(fw.SUMMARY)


@pytest.fixture
def acs_replayed(tmp_path, monkeypatch, replayed):
    """The CSD-derived blocks N102 + E67 (the subject: the record's texts do not depend on the blocks) built on
    ``pcu``, whose RCSR check (the worker's ``describe`` request, EPI-R0') has a recorded answer: the recorded
    pcu/N105/E19 build answer with the blocks renamed. ``acs`` itself has no recorded ``describe`` answer, and none is
    made up here."""
    from mace.builder import frameworks as fw
    monkeypatch.setitem(ACS, "framework.topology", "pcu")
    lines = [json.loads(x) for x in TRANSCRIPT.read_text(encoding="utf-8").splitlines() if x.strip()]
    src = next(x for x in lines if x.get("request", {}).get("topology") == "pcu"
               and x["request"].get("nodes") == ["N105"] and x["request"].get("edges") == ["E19"])
    ans = json.loads(json.dumps(src["answer"]).replace('"N105"', '"N102"').replace('"E19"', '"E67"'))
    path = tmp_path / "acs.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines + [{"request": fw._request(ACS, "pcu", ["N102"],
                                                                                          ["E67"]), "answer": ans}]),
                    encoding="utf-8")
    monkeypatch.setattr(fw, "WORKER_ARGV", [sys.executable, str(REPLAY), str(path)])
    return path


def test_a_framework_of_csd_blocks_carries_the_same_text(acs_replayed):
    from mace import builder
    from mace.builder import frameworks as fw
    rec = builder.run(builder.get("framework.build"), values=ACS).structure.origin
    assert _pairs(rec) == list(fw.ATTRIBUTION_PAIRS)


def test_mcp_builder_show_reads_the_same_text(replayed, tmp_path):
    from mace import builder
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig, ToolContext
    rec = builder.run(builder.get("framework.build"), values=HKUST).structure.origin
    (tmp_path / "hkust1.json").write_text(json.dumps(rec.to_dict()), encoding="utf-8")
    rows = mcp.builder_show(ToolContext(ServerConfig(root=tmp_path)), "hkust1.json")["rows"]
    assert LICENSE_B in [v for _, v in rows]


def test_setup_pormake_states_no_license_on_the_output():
    from mace.builder import envs
    doc = " ".join(envs.setup_pormake.__doc__.split())
    assert "permit commercial use, so" not in doc and "asserts no license" in doc


def test_the_transcript_readme_cites_hkust1():
    text = " ".join((DATA / "README.md").read_text(encoding="utf-8").split())
    assert "Science 283, 1148 (1999)" in text and "doi:10.1126/science.283.5405.1148" in text
    assert "S. S.-Y. Chui" in text


# --- FIX-P3r-c: the setup notice and the summary line say text B too (EFG-1 to EFG-3) -------------------------------

#: the record's five texts as FIX-P3e made them (``git show d4a36d8d0:mace/builder/frameworks.py``), written out: they
#: must not move, but for the third row's first words, which now read as a sentence of their own (EFG-3)
P3E_TEXTS = (
    "Built with PORMAKE (MIT License). Cite: S. Lee, B. Kim, H. Cho, H. Lee, S. Y. Lee, E. S. Cho and J. Kim, ACS "
    "Appl. Mater. Interfaces 13, 23647 (2021), doi:10.1021/acsami.1c02471",
    "PORMAKE's block library draws on ToBaCCo: Y. J. Colón, D. A. Gómez-Gualdrón and R. Q. Snurr, Cryst. Growth Des. "
    "17, 5801 (2017), doi:10.1021/acs.cgd.7b00848",
    "and on CoRE MOF 2019: Y. G. Chung et al., J. Chem. Eng. Data 64, 5985 (2019), doi:10.1021/acs.jced.9b00835",
    "Net topologies from RCSR: M. O'Keeffe, M. A. Peskov, S. J. Ramsden and O. M. Yaghi, Acc. Chem. Res. 41, 1782 "
    "(2008), doi:10.1021/ar800124u",
    LICENSE_B,
)
ROW3 = ("and on CoRE MOF 2019: ", "PORMAKE's block library also draws on CoRE MOF 2019: ")
#: the stamps the round 120 reading removes ("The fixed 'LGPL-3.0 / GPL-3.0' and 'CC-BY-4.0' stamps go") and the
#: Zenodo record that stood in for the CoRE MOF 2019 paper
STAMPS = ("(LGPL-3.0 / GPL-3.0)", "(CC BY 4.0)", "Building blocks from", "Zenodo", "zenodo", "3370144")


def test_the_record_texts_keep_fix_p3e_bytes():
    from mace.builder import frameworks as fw
    want = list(P3E_TEXTS)
    want[2] = want[2].replace(*ROW3)
    assert [v for _, v in fw.ATTRIBUTION_PAIRS] == want
    assert [k for k, _ in fw.ATTRIBUTION_PAIRS] == ["attribution"] * 4 + ["source_license"]


def test_the_setup_notice_is_text_b():
    from mace.builder import envs, frameworks as fw
    assert envs.ATTRIBUTION == tuple(v for _, v in fw.ATTRIBUTION_PAIRS)     # one definition, read by both
    assert envs.ENVS["pormake"].notice == envs.ATTRIBUTION
    text = "\n".join(envs.ATTRIBUTION)
    assert not [s for s in STAMPS + OLD if s in text], text
    # the upstream terms appear only in text B's reference sentence, stated of the upstream projects
    assert [line for line in envs.ATTRIBUTION if "LGPL" in line or "CC BY" in line] == [LICENSE_B]
    for line, doi, (ref, first, last) in zip(envs.ATTRIBUTION, DOIS, CITED):
        assert line.endswith("doi:" + doi) and ref in line and first in line and last in line, line


def test_setup_pormake_off_a_terminal_prints_text_b(tmp_path):
    """``mace build setup pormake`` without --yes off a terminal (the GUI's Set up calls the same
    ``envs.setup_pormake``): the notice first, then the refusal; nothing installed."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COLORTERM", "TERM", "NO_COLOR")}
    env.update(HOME=str(tmp_path), XDG_DATA_HOME=str(tmp_path / "d"), XDG_CONFIG_HOME=str(tmp_path / "c"),
               MACE_SITE_CONFIG="none")
    from test_bld_frameworks import MACE_CLI
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "setup", "pormake"], cwd=str(tmp_path),
                       env=env, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert r.returncode == 2, (r.stdout[-2000:], r.stderr[-2000:])
    lines = r.stdout.splitlines()
    assert lines[:5] == [P3E_TEXTS[0], P3E_TEXTS[1], P3E_TEXTS[2].replace(*ROW3), P3E_TEXTS[3], LICENSE_B], lines[:6]
    assert not [s for s in STAMPS if s in r.stdout], r.stdout
    assert not (tmp_path / "d" / "mace-tool" / "builder" / "envs" / "pormake").exists()


def test_the_summary_line_claims_no_blocks(replayed, acs_replayed):
    """The summary line (the result line and the record's Modifications row) is said of every framework, also of
    ``acs`` with N102 + E67 (CSD-derived blocks, not in CoRE MOF 2019's public release: the research's text C) and
    of a user's own block (``R_FW_5``): it names PORMAKE, its citation, RCSR and the license sentence, and no block
    source."""
    from mace import builder
    from mace.builder import frameworks as fw
    want = ("built with PORMAKE (MIT License; cite Lee et al. 2021) on an RCSR topology; MACE asserts no license on "
            "the generated structure")
    assert fw.SUMMARY == want
    for values in (HKUST, ACS):
        built = builder.run(builder.get("framework.build"), values=values)
        assert built.summary.endswith("; " + want), built.summary
        assert "ToBaCCo" not in built.summary and "CoRE MOF" not in built.summary, built.summary


def test_each_attribution_row_reads_alone():
    from mace.builder import frameworks as fw
    for _k, v in fw.ATTRIBUTION_PAIRS:
        assert v[0].isupper() or v.startswith("PORMAKE"), v
        assert not v.startswith(("and ", "or ", "but ")), v
