"""The Builder's component licenses (BUILDER BK17, BK74-BK77): the license table against its source document, the
requirements files against the verdicts, excluded components never imported, run or fetched, opt-in kinds never a
default, the startup deny list covering every Builder package, and the license terms of every installed Builder
distribution and of what it pulls in (commercial-safe by default).

Module level: the standard library and ``mace.builder`` only, so the file runs in the main CI job (no ASE, no Builder
package); the installed-license walk skips there and runs in the optional-deps job.

Sources of the expected values (V2):
- the verdicts, commercial flags, key and acknowledgment rules: ``BUILDER_LICENSES.md`` (the programs table and the
  data-sources table, read here) against ``mace.builder.licenses.COMPONENTS``, compared both ways; the rows that are
  not components are read from the same document's "Rows that are not components" paragraph;
- a table row's component key: the row's own "component `x`", else its bold name with the case and punctuation
  dropped, else ``ALIAS`` (the contract's BK106 component table, which maps each row to its key);
- the distributions: ``mace.builder.deps.COMPONENTS[*].dist``, read from the module; the pip-installable Builder
  set is every probe whose install hint is ``pip install`` minus what ``requirements.txt`` already requires;
- the excluded import, process and URL names: the cited ``BUILDER_LICENSES.md`` rows (``EXCLUDED_*`` below);
- the deny additions: ``BUILDER_SCHEDULE.md`` §6 rule 6 (the startup guard's additions);
- license terms: each installed distribution's own metadata (``License-Expression``, ``License``, the
  ``License ::`` classifiers).
"""
import ast
import importlib.metadata as metadata
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from mace import builder
from mace.builder import deps, licenses
from mace.core.refusal import NEEDS_ACK

REPO = Path(__file__).resolve().parents[1]
MACE = REPO / "mace"
LICENSES_DOC = "BUILDER_LICENSES.md"

# ---------------------------------------------------------------------------------------------- helpers


def _planning_doc(name):
    """The planning document ``name`` (``MACE_PLANNING_DIR``, else the 1.1.7 planning folder beside the git common
    dir, as tests/test_option_schema.py finds DEFAULTS_DEVIATIONS.md); skips when absent (a CI clone has none)."""
    env = os.environ.get("MACE_PLANNING_DIR")
    if env:
        path = Path(env) / name
    else:
        try:
            proc = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                  capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            pytest.skip(f"git is not usable ({exc}); no planning document to compare")
        if proc.returncode != 0:
            pytest.skip(f"git rev-parse --git-common-dir failed ({proc.stderr.strip()}); no planning document")
        path = Path(proc.stdout.strip()).parent / ".planning" / "1.1.7" / name
    if not path.is_file():
        pytest.skip(f"{name} not found at {path} (a CI clone has no planning folder)")
    return path.read_text(encoding="utf-8")


def _norm(name):
    """A distribution or row name compared loosely: lower case, '-', '_' and '.' the same (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _package_lines(lines, label):
    """``(name, specifier, raw line)`` of every package line (comments and options dropped)."""
    out = []
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*([^;]*)", line)
        assert m, f"{label}: cannot read the package line {raw!r}"
        out.append((m.group(1), m.group(3).strip(), raw))
    return out


def _req_lines(path):
    return _package_lines(Path(path).read_text(encoding="utf-8").splitlines(), Path(path).name)


def _upper(spec):
    """The upper bound of a specifier: ``<X``, or ``==X`` for an exact pin ('' when none)."""
    m = re.search(r"(<|==)\s*([0-9][^,\s]*)", spec)
    return m.group(1) + m.group(2) if m else ""


def _requirement_files():
    return sorted(REPO.glob("requirements*.txt"))


def _dist_of_component():
    """normalized distribution -> component key, for every probe that names a distribution."""
    return {_norm(p.dist): name for name, p in deps.COMPONENTS.items() if p.dist}


def _pip_builder_set():
    """The pip-installable Builder components' distributions that requirements.txt does not already require."""
    required = {_norm(n) for n, _, _ in _req_lines(REPO / "requirements.txt")}
    return {_norm(p.dist) for p in deps.COMPONENTS.values()
            if p.dist and p.hint.startswith("pip install") and _norm(p.dist) not in required}


BLOCK_HEADER = "# The Builder ("


def _builder_block():
    """The Builder block of requirements-optional.txt: from its header comment to the end of the file."""
    text = (REPO / "requirements-optional.txt").read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(text) if line.startswith(BLOCK_HEADER)]
    return text[starts[0]:] if len(starts) == 1 else None


# ---------------------------------------------------------------------------------------------- (A) 1


#: BK106's component table: the row names whose key is not their bold name with case and punctuation dropped
ALIAS = {"crystalnets-jl": "crystalnets", "tobacco-3-0": "tobacco", "rcsb-pdb": "rcsb", "alphafold-db": "afdb",
         "mp-api": "mp-api"}


def _row_key(first_cell):
    m = re.search(r"component `([^`]+)`", first_cell)
    if m:
        return m.group(1)
    bold = re.search(r"\*\*(.+?)\*\*", first_cell).group(1)
    key = re.sub(r"[^a-z0-9]+", "-", bold.lower()).strip("-")
    return ALIAS.get(key, key.replace("-", ""))


def _doc_rows(doc):
    """{key: {name, commercial cell, verdict cell}} of the programs and data-sources tables, without the rows the
    document names as not components."""
    para = next(line for line in doc.splitlines() if line.startswith("**Rows that are not components**"))
    skip = {b.lower() for b in re.findall(r"\*\*(.+?)\*\*", para)[1:]}
    rows, sections = {}, ("## Programs and libraries", "## Data sources")
    section = None
    for line in doc.splitlines():
        if line.startswith("## "):
            section = line if line.startswith(sections) else None
            continue
        if section is None or not line.startswith("| **"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) == 6, f"a {LICENSES_DOC} row has {len(cells)} cells, not 6: {line[:80]}"
        name = re.search(r"\*\*(.+?)\*\*", cells[0]).group(1)
        if name.lower() in skip:
            continue
        key = _row_key(cells[0])
        assert key not in rows, f"two {LICENSES_DOC} rows map to the component {key!r}"
        rows[key] = {"name": name, "commercial": cells[3], "verdict": cells[5]}
    return rows


def test_license_table_equals_the_license_document():
    """BK74: every licenses.COMPONENTS row is one BUILDER_LICENSES.md row and back, with the same verdict, commercial
    flag, and key or acknowledgment rule (the parenthesis after an opt-in verdict decides which)."""
    rows = _doc_rows(_planning_doc(LICENSES_DOC))
    assert set(rows) == set(licenses.COMPONENTS), (sorted(set(rows) - set(licenses.COMPONENTS)),
                                                   sorted(set(licenses.COMPONENTS) - set(rows)))
    for key, row in rows.items():
        c = licenses.COMPONENTS[key]
        m = re.match(r"\*\*(default|opt-in|excluded)\*\*\s*(\([^)]*\))?", row["verdict"])
        assert m, f"{row['name']}: no verdict at the start of {row['verdict'][:60]!r}"
        assert c.verdict == m.group(1), (key, c.verdict, m.group(1))
        cell = row["commercial"]
        if cell.startswith(("yes", "not restricted")):
            want = True
        elif cell.startswith("**no**"):
            want = False
        else:
            raise AssertionError(f"{row['name']}: the commercial cell {cell!r} is neither yes nor no")
        assert c.commercial is want, (key, c.commercial, cell)
        if c.verdict == "opt-in":
            paren = m.group(2) or ""
            assert bool(c.key_required) is (paren == "(key)"), (key, paren, c.key_required)
            assert c.ack_required is paren.endswith("acknowledgment)"), (key, paren, c.ack_required)
        else:
            assert not c.key_required and not c.ack_required, key


# ---------------------------------------------------------------------------------------------- (A) 2

#: BK75: the excluded components' import names, process names and fetch URLs, each from its BUILDER_LICENSES.md row
EXCLUDED_IMPORTS = {
    "openbabel": "Open Babel row (the openbabel / openbabel-wheel bindings)",
    "pybel": "Open Babel row (its Python module)",
    "mp_api": "mp-api row (the Materials Project client)",
    "mbuild": "mBuild row",
    "polyply": "polyply row",
    "autografs": "AuToGraFS row",
    "indigo": "Indigo row (excluded as a separate dependency, plan consequence 6)",
}
EXCLUDED_PROGRAMS = {"obabel": "Open Babel row", "babel": "Open Babel row", "polyply": "polyply row"}
EXCLUDED_URLS = {
    "github.com/openbabel": "Open Babel row", "github.com/tobacco-mofs": "ToBaCCo row",
    "github.com/DCoupry/autografs": "AuToGraFS row", "github.com/mosdef-hub/mbuild": "mBuild row",
    "github.com/marrink-lab/polyply": "polyply row", "github.com/epam/Indigo": "Indigo row",
    "pypi.org/project/mp-api": "mp-api row", "github.com/materialsproject/api": "mp-api row",
}
#: vendored third-party code, never edited (the repository's rule), is not MACE's own use
SKIP_DIRS = ("mace/gui/static/vendor",)
#: BK75: "the Ketcher manifest in ketcher.py is allowlisted by path"
ALLOW_FILES = ("mace/builder/ketcher.py",)
_RUNNERS = {"run", "Popen", "call", "check_call", "check_output", "system", "which", "popen", "execv", "execvp",
            "spawnv", "spawnvp", "create_subprocess_exec", "create_subprocess_shell"}


def _command_word(node):
    """The program a process call names when it is a literal ('obabel', ['obabel', ...], 'obabel -i ...')."""
    if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
        node = node.elts[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.strip():
        return os.path.basename(node.value.split()[0])
    return None


def scan_python(text, rel):
    """BK75's hits in one module: imports, literal process or which() arguments, and URL strings."""
    hits = []
    for node in ast.walk(ast.parse(text, rel)):
        if isinstance(node, ast.Import):
            hits += [f"{rel}:{node.lineno}: import {a.name}" for a in node.names
                     if a.name.split(".")[0] in EXCLUDED_IMPORTS]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] in EXCLUDED_IMPORTS:
                hits.append(f"{rel}:{node.lineno}: from {node.module} import")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in ("import_module", "__import__", "find_spec") and node.args:
                word = _command_word(node.args[0])
                if word and word.split(".")[0] in EXCLUDED_IMPORTS:
                    hits.append(f"{rel}:{node.lineno}: {name}({word!r})")
            elif name in _RUNNERS and node.args:
                word = _command_word(node.args[0])
                if word in EXCLUDED_PROGRAMS:
                    hits.append(f"{rel}:{node.lineno}: {name}({word!r})")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "://" in node.value:
            hits += [f"{rel}:{node.lineno}: {frag}" for frag in EXCLUDED_URLS if frag.lower() in node.value.lower()]
    return hits


def scan_shell(text, rel):
    """BK75's hits in a shell script: an excluded program as a command word on a non-comment line."""
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0]
        for word in EXCLUDED_PROGRAMS:
            if re.search(rf"(^|[;&|(`]\s*|\$\(\s*)\s*{re.escape(word)}\b", code.strip()):
                hits.append(f"{rel}:{n}: {word}")
        hits += [f"{rel}:{n}: {frag}" for frag in EXCLUDED_URLS if frag.lower() in code.lower()]
    return hits


def scan_tree(root):
    hits = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root.parent).as_posix()
        if path.suffix not in (".py", ".sh") or rel.startswith(SKIP_DIRS) or rel in ALLOW_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits += scan_python(text, rel) if path.suffix == ".py" else scan_shell(text, rel)
    return hits


def test_excluded_components_are_never_imported_run_or_fetched():
    """BK75: no import, process call or fetch URL of an excluded component anywhere under mace/."""
    assert scan_tree(MACE) == []


def test_the_excluded_scan_flags_every_pattern(tmp_path):
    """The scan is never vacuous: one planted file per pattern is flagged."""
    root = tmp_path / "mace"
    root.mkdir()
    planted = {f"imp_{n}.py": f"import {n}.x\n" for n in EXCLUDED_IMPORTS}
    planted.update({f"from_{n}.py": f"from {n} import y\n" for n in EXCLUDED_IMPORTS})
    planted.update({f"dyn_{n}.py": f"import importlib\nimportlib.import_module({n!r})\n" for n in EXCLUDED_IMPORTS})
    for w in EXCLUDED_PROGRAMS:
        planted[f"run_{w}.py"] = f"import subprocess\nsubprocess.run([{w!r}, '-h'])\n"
        planted[f"which_{w}.py"] = f"import shutil\nshutil.which({w!r})\n"
        planted[f"sys_{w}.py"] = f"import os\nos.system('{w} in.smi')\n"
        planted[f"sh_{w}.sh"] = f"#!/bin/sh\nset -e\n{w} in.smi -O out.sdf\n"
    for i, frag in enumerate(EXCLUDED_URLS):
        planted[f"url_{i}.py"] = f"URL = 'https://{frag}/x'\n"
    for name, text in planted.items():
        (root / name).write_text(text)
        assert len(scan_tree(root)) == 1, (name, scan_tree(root))
        (root / name).unlink()
    (root / "ok.py").write_text("# obabel is excluded; see https://github.com/openbabel in a comment only\n"
                                "TEXT = 'Open Babel and mbuild are not used'\n")
    assert scan_tree(root) == []


# ---------------------------------------------------------------------------------------------- (A) 3

#: distributions no requirements file may name: the excluded components (their BUILDER_LICENSES.md rows) and the
#: tools that run in their own environment (plan consequence 3: "PORMAKE and MatterGen run in their own
#: environments (jax, pymatgen, torch stay out of MACE's process)"); pymatgen is a Builder default, not listed here
EXCLUDED_DISTS = {"openbabel", "openbabel-wheel", "pybel", "mp-api", "mbuild", "polyply", "autografs"}
OWN_ENV_DISTS = {"jax", "jaxlib", "torch"} | {_norm(p.target) for p in deps.COMPONENTS.values() if p.kind == "env"}


def test_requirements_files_name_only_commercial_safe_builder_packages():
    """Every Builder distribution a requirements file names has the default verdict and commercial use; no file names
    an excluded component, an own-environment tool or an extra (an extra could bring an excluded one: PyXtal's
    `molecules` extra is Open Babel)."""
    comp = _dist_of_component()
    for path in _requirement_files():
        for name, _, raw in _req_lines(path):
            assert "[" not in raw.split("#", 1)[0], f"{path.name}: an extra in {raw!r}"
            n = _norm(name)
            assert n not in EXCLUDED_DISTS, f"{path.name}: {name} is an excluded component"
            assert n not in OWN_ENV_DISTS, f"{path.name}: {name} runs in its own environment"
            if n in comp:
                c = licenses.COMPONENTS[comp[n]]
                assert c.verdict == "default" and c.commercial is True, (path.name, name, c.verdict, c.commercial)


def test_the_builder_block_lists_every_pip_builder_package():
    """requirements-optional.txt's Builder block names exactly the pip-installable Builder components that
    requirements.txt does not already require, each with its license in the comment above it; a line for a package
    requirements.txt requires (a constraint) carries requirements.txt's own upper bound."""
    block = _builder_block()
    assert block is not None, f"requirements-optional.txt has no single Builder block (a line starting {BLOCK_HEADER!r})"
    names = _package_lines(block, "the Builder block")
    required = {_norm(n): spec for n, spec, _ in _req_lines(REPO / "requirements.txt")}
    listed = {_norm(n) for n, _, _ in names if _norm(n) not in required}
    assert listed == _pip_builder_set(), (sorted(listed - _pip_builder_set()), sorted(_pip_builder_set() - listed))
    for n, spec, raw in names:
        assert _upper(spec), f"{raw!r}: no upper bound (the file's style)"
        if _norm(n) in required:
            assert _upper(spec) == _upper(required[_norm(n)]), (raw, required[_norm(n)])
    comment = None
    for line in block:
        if line.startswith("#"):
            comment = line
            continue
        if line.strip():
            assert comment is not None, f"{line!r} has no comment line above it"
            comp = _dist_of_component().get(_norm(re.split(r"[<>=!~;\s]", line, maxsplit=1)[0]))
            if comp is not None:
                lic = licenses.COMPONENTS[comp].license.split(" ")[0].split(";")[0]
                assert lic.lower() in comment.lower(), (line, comment, lic)
            comment = None



# ---------------------------------------------------------------------------------------------- (A) 4


def _opt_in(kind):
    return [n for n in kind.components if licenses.COMPONENTS.get(n) and licenses.COMPONENTS[n].verdict == "opt-in"]


def test_opt_in_kinds_are_gated_grayed_and_opened_by_the_acknowledgment(tmp_path, monkeypatch):
    """BK17, BK77 over the real registry: a kind with an opt-in component refuses with the license reasons (category
    "license") until the user acknowledges it or gives the key, the manifest grays it, and no other kind offers an
    opt-in component as a default or a choice."""
    monkeypatch.setenv("MACE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("MP_API_KEY", raising=False)
    reg = builder.default_registry()
    kinds = reg.kinds(include_hidden=True)
    found = [k for k in kinds if _opt_in(k)]
    print("opt-in kinds:", ", ".join(k.id for k in found))
    assert found, "no kind declares an opt-in component (BK76's fetch.mp and fetch.mp_all are expected)"
    entries = {e["id"]: e for e in reg.manifest(include_hidden=True)["kinds"]}
    for k in kinds:
        licenses.check_kind(k)                                   # discovery's BK17 check passes for every kind
    for k in found:
        refs = licenses.gate(k)
        want = set()
        for name in _opt_in(k):
            c = licenses.COMPONENTS[name]
            if c.ack_required:
                want.add(NEEDS_ACK.format(what=k.title, how=licenses.ACK_HOW.format(tool=name)))
            if c.key_required:
                want.add(deps.NEEDS_KEY.format(kind=k.title))
        assert refs and {r.reason for r in refs} == want, (k.id, [r.reason for r in refs])
        assert {r.category for r in refs} == {"license"}, k.id
        assert entries[k.id]["available"] is False, k.id
        assert entries[k.id]["license"]["verdict"] == "opt-in", k.id
    for k in found:
        for name in _opt_in(k):
            c = licenses.COMPONENTS[name]
            if c.ack_required:
                licenses.acknowledge(name, "flag")
            if c.key_required:
                monkeypatch.setenv(c.key_required, "not-a-real-key")
        assert licenses.gate(k) == [], k.id


# ---------------------------------------------------------------------------------------------- (A) 5


def test_examples_never_use_an_opt_in_kind_or_component():
    """BK77: the example suite's Builder families and recipes name no opt-in kind and no opt-in component."""
    reg = builder.default_registry()
    words = {k.id for k in reg.kinds(include_hidden=True) if _opt_in(k)}
    words |= {n for n, c in licenses.COMPONENTS.items() if c.verdict == "opt-in"}
    manifest = json.loads((REPO / "examples" / "suite" / "MANIFEST.json").read_text(encoding="utf-8"))

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from strings(v)
        elif isinstance(x, list):
            for v in x:
                yield from strings(v)

    section = manifest.get("sections", {}).get("builder")
    assert section is not None, "examples/suite/MANIFEST.json has no builder section"
    bad = sorted(set(strings(section.get("families", []))) & words)
    folder = REPO / "examples" / "suite" / section.get("folder", "builder")
    for path in sorted(folder.rglob("*")) if folder.is_dir() else ():
        if path.is_file() and path.suffix in (".json", ".yaml", ".yml", ".txt", ".toml"):
            text = path.read_text(encoding="utf-8", errors="replace")
            bad += [f"{path.relative_to(REPO)}: {w}" for w in sorted(words) if re.search(rf"\b{re.escape(w)}\b", text)]
    assert bad == []


# ---------------------------------------------------------------------------------------------- (A) 6

#: BUILDER_SCHEDULE.md §6 rule 6: the child-process-only heavy packages that are no Builder probe target
CHILD_ONLY = ("jax", "numba", "networkx", "mp_api")


def _deny():
    spec = importlib.util.spec_from_file_location("_bld_licenses_startup", REPO / "tests" / "test_startup_imports.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return set(mod.DENY)


def test_the_startup_deny_list_covers_every_builder_package():
    """BK1, rule 6: every Builder python probe's import name, every own-environment tool and the child-process-only
    heavy packages are on the startup guard's deny list, so `mace --help` can never load one."""
    need = {p.target for p in deps.COMPONENTS.values() if p.kind == "python"}
    need |= {p.target for p in deps.COMPONENTS.values() if p.kind == "env"}
    need |= set(CHILD_ONLY)
    assert sorted(need - _deny()) == []


# ---------------------------------------------------------------------------------------------- (A) 7

NONCOMMERCIAL = re.compile(r"non-?commercial|\bNC\b|CC-BY-NC|academic(?! free license)|research[- ]use[- ]only", re.I)
OPAQUE = re.compile(r"Other/Proprietary License|Proprietary|LicenseRef-|Commons Clause|BUSL|SSPL|Elastic-2\.0|PolyForm",
                    re.I)
STRONG = re.compile(r"\bA?GPL")
FAIL_OUTRIGHT = re.compile(r"\bAGPL|\bSSPL", re.I)
#: an opaque or use-restricted term read by hand from the upstream license (each row quotes where)
CHECKED_BY_HAND = {
    "biopython": ("LicenseRef-Biopython-License-Agreement",
                  "BUILDER_LICENSES.md, the Biopython row: the Biopython License Agreement, \"Permission to use, copy, "
                  "modify, and distribute this software and its documentation with or without modifications\""),
}


def license_terms(dist):
    """The license fields of one installed distribution: License-Expression, License's first line, classifiers."""
    md = dist.metadata
    first = (md.get("License") or "").strip().splitlines()
    return {"expression": (md.get("License-Expression") or "").strip(), "license": first[0].strip() if first else "",
            "classifiers": [c for c in (md.get_all("Classifier") or []) if c.startswith("License ::")]}


def judge(name, terms):
    """``(failure or None, strong-copyleft only, no metadata)`` of one distribution's terms."""
    text = " ; ".join([terms["expression"], terms["license"], *terms["classifiers"]])
    if not text.strip(" ;"):
        return None, False, True
    if NONCOMMERCIAL.search(text):
        return f"{name}: a non-commercial or academic term in {text!r}", False, False
    if FAIL_OUTRIGHT.search(text):
        return f"{name}: AGPL or SSPL in {text!r}", False, False
    hand = CHECKED_BY_HAND.get(_norm(name))
    if OPAQUE.search(text) and not (hand and hand[0] in text):
        return f"{name}: an opaque or use-restricted term in {text!r} (not checked by hand)", False, False
    strong = bool(STRONG.search(text)) and not re.search(r"LGPL| or ", text)
    return None, strong, False


def _requires(dist):
    for req in dist.metadata.get_all("Requires-Dist") or []:
        name, _, marker = req.partition(";")
        if "extra" in marker:
            continue
        m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", name)
        if m:
            yield m.group(1)


def walk(starts):
    """Every installed distribution reached from ``starts`` through Requires-Dist (no extras), with its terms."""
    seen, todo = {}, list(starts)
    while todo:
        name = todo.pop()
        if _norm(name) in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[_norm(name)] = (dist.metadata["Name"], dist.version, license_terms(dist))
        todo.extend(_requires(dist))
    return seen


def _installed(names):
    out = []
    for n in sorted(names):
        try:
            metadata.distribution(n)
            out.append(n)
        except metadata.PackageNotFoundError:
            pass
    return out


def test_installed_builder_packages_and_their_dependencies_are_commercial_safe():
    """The commercial-safe rule for what the Builder's packages pull in: no non-commercial or academic term, no
    AGPL/SSPL, no opaque term outside CHECKED_BY_HAND, no excluded component; strong-copyleft-only and
    metadata-less distributions are printed for a hand check."""
    starts = _installed(_pip_builder_set())
    if not starts:
        pytest.skip("no Builder package is installed here (the optional-deps job installs requirements-optional.txt)")
    seen = walk(starts)
    failures, strong, empty = [], [], []
    print(f"walked from {', '.join(starts)}: {len(seen)} distributions")
    for key in sorted(seen):
        name, version, terms = seen[key]
        fail, gpl, none = judge(name, terms)
        print(f"  {name} {version} | {terms['expression']} | {terms['license']} | {'; '.join(terms['classifiers'])}")
        if fail:
            failures.append(fail)
        if gpl:
            strong.append(f"{name} {version}")
        if none:
            empty.append(f"{name} {version}")
    print("strong copyleft only (hand check: never imported in process):", ", ".join(strong) or "none")
    print("no license metadata (hand check upstream):", ", ".join(empty) or "none")
    assert failures == []
    assert sorted(set(seen) & EXCLUDED_DISTS) == []


def test_the_license_judge_on_known_terms():
    """The walk's rules on fixed terms: AFL is permissive, CC-BY-NC fails, LicenseRef- needs a hand check, a GPL-only
    term is listed and an 'LGPLv3 or BSD' dual offer is not, AGPL fails."""
    t = lambda *c, e="", lic="": {"expression": e, "license": lic, "classifiers": list(c)}   # noqa: E731
    assert judge("x", t("License :: OSI Approved :: Academic Free License (AFL)")) == (None, False, False)
    assert judge("x", t(e="CC-BY-NC-4.0"))[0]
    assert judge("x", t(lic="Free for academic use"))[0]
    assert judge("x", t(e="LicenseRef-Something"))[0]
    assert judge("biopython", t(e="LicenseRef-Biopython-License-Agreement")) == (None, False, False)
    assert judge("x", t("License :: OSI Approved :: GNU General Public License v3 (GPLv3)")) == (None, True, False)
    assert judge("x", t(lic="LGPLv3 or BSD")) == (None, False, False)
    assert judge("x", t(e="LGPL-2.1-or-later")) == (None, False, False)
    assert judge("x", t(e="AGPL-3.0-only"))[0]
    assert judge("x", t()) == (None, False, True)
