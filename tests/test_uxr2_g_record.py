"""The Build record's rows as sentences (U-061 e, U-063 e): ``record.display_rows``, which the Build tab, ``mace build
show`` and MCP ``builder_show`` print. Build Crystal: "Setting: 1", the Options row without "(yours)", the subgroup
rows only when a subgroup was used. A job candidate: "Input: <file>", "Variant: 2 substitutions (Si, Si), degeneracy
12", "Supercell: 1 × 1 × 1", the parent's fingerprint whole (the GUI shortens it, with the whole value as its tooltip).

Sources of the expected values: the crystals are built here through ``mace build run``; the candidate is the example
suite's committed substitution job (examples/suite/builder/enumerate/silicon-in-diamond), whose job.json and
index.jsonl give its input, variant, supercell and parent; the vacancy wording is the UI/UX audit's example."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MACE_CLI = REPO / "mace_cli"
JOB = REPO / "examples" / "suite" / "builder" / "enumerate" / "silicon-in-diamond" / "substitute"


def _cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    env.update(PYTHONDONTWRITEBYTECODE="1", COLUMNS="200")
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=600)


def _rows(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(\S.*?)\s{2,}(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _crystal(tmp_path, name, *extra):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    p = _cli(tmp_path, "build", "run", "crystal.build", "--crystal-group", "225", "--crystal-a", "4.21",
             "--crystal-sites", "Mg 0 0 0; O 0.5 0.5 0.5", *extra, "--out", name, "--no-input")
    assert p.returncode == 0, p.stderr
    s = _cli(tmp_path, "build", "show", name)
    assert s.returncode == 0, s.stderr
    return _rows(s.stdout)


def test_build_crystal_rows(tmp_path):
    rows = _crystal(tmp_path, "MgO.cif")
    assert rows["Setting"] == "1"
    assert not {"Subgroup row", "Subgroup orientation", "Subgroup setting"} & set(rows), rows
    assert rows["Options"] == "Space group 225 · Fm-3m; Length a (Å) 4.21; Sites Mg 0 0 0; O 0.5 0.5 0.5", rows
    assert "(yours)" not in "".join(rows.values())


def test_build_crystal_subgroup_rows_when_used(tmp_path):
    rows = _crystal(tmp_path, "MgO_sub.cif", "--crystal-as-group", "123")
    assert rows["Describe in subgroup"] == "123"
    assert rows["Subgroup row"] == "1" and rows["Subgroup orientation"] == "1" and rows["Subgroup setting"] == "1", rows


def test_a_candidates_rows_are_sentences(tmp_path):
    line = json.loads((JOB / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    cand = JOB / line["file"]
    s = _cli(tmp_path, "build", "show", str(cand))
    assert s.returncode == 0, s.stderr
    rows = _rows(s.stdout)
    v = line["variant"]
    assert rows["Variant"] == f"{len(v['elements'])} substitutions ({', '.join(v['elements'])}), degeneracy {v['degeneracy']}"
    from mace.builder import jobs
    (inp,) = jobs.candidate_record(cand).recipe_dict()["inputs"]
    assert "frame" not in inp and rows["Input"] == inp["path"], rows
    assert rows["Supercell"] == "1 × 1 × 1", rows
    assert re.fullmatch(r"[0-9a-f]{64}", rows["Parent"]), rows


def test_vacancy_variant_and_input_frame_texts():
    from mace.builder import record
    v = json.dumps({"degeneracy": 6, "elements": ["X", "X"], "label": "X2-1", "sites": [0, 1]})
    assert record._variant_text(v) == "2 vacancies (X, X), degeneracy 6"
    assert record._input_text({"frame": -1, "path": "MgO.out", "sha256": "0" * 64}) == "MgO.out, last frame"
    assert record._input_text({"path": "MgO.cif", "sha256": "0" * 64}) == "MgO.cif"
