"""Site literals live in one place (PLAN_submit D18/D34, shared with PLAN_F F14-b).

MSU HPCC's SLURM account and CRYSTAL module may appear only in the files of
ALLOWED, each with its reason; MACE's job scripts get them through
mace/submission/site.py. The new GUI submit/jobs/batch code and its tests
name no site at all. Other areas add their own patterns (storage system
names) to SITE_PATTERNS and their files to GENERIC_FILES."""
import re
import subprocess

import pytest

import _private_tokens
from conftest import REPO_ROOT

# the built-in account is checked by its digest (tests/_private_tokens.py: the guard names no account)
LITERALS = re.compile(r"CRYSTAL/23-intel-2023a")
ALLOWED = {
    "mace/submission/site.py": "DEFAULTS: the one Python home of the built-in site values",
    "mace/submission/submitcrystal23.sh": "the shipped template, never edited (site.py rewrites a copy)",
    "mace/submission/submit_prop.sh": "the shipped template, never edited (site.py rewrites a copy)",
    # 2026-11-04 (FIX-W16b): PQ-E's QE template carries CRYSTAL's own `-A <account>` line (:49)
    "mace/submission/submitqe.sh": "the shipped QE template, never edited (site.py rewrites a copy)",
    # 2026-11-05 (PL-E): the LAMMPS template carries the same `-A <account>` line (K2)
    "mace/submission/submitlammps.sh": "the shipped LAMMPS template, never edited (site.py rewrites a copy)",
    "mace/workflow/common/constants.py": "import-compatible constants; readers go through site.py",
    "mace/submission/local_run.py": "import-compatible CRYSTAL_MODULE; the probe uses site.py",
    "mace/submission/preflight.py": "import-compatible CRYSTAL_MODULE; the probe uses site.py",
    "mace/recovery/screened_hybrid.py": "docstring: the CRYSTAL build the numbers were measured with",
    "mace/codes/crystal/d12/ion_charges.py": "provenance: the CRYSTAL build the tables were measured with",
    "mace/codes/crystal/d12/d12_constants.py": "provenance comments: the CRYSTAL build that was measured",
    "mace/codes/crystal/d12/soc_ecp.py": "provenance comments: the CRYSTAL build the SOC checks were measured with",
    "mace/utils/envmodules.py": "docstring examples of module version parsing",
    "mace/codes/crystal/backend.py": "docstring examples of module version parsing (detect_version)",
    "mace_cli": "help text of mace run / mace preflight naming the built-in module",
}
ALLOWED_PREFIXES = {
    "tests/": "test fixtures and golden files copied from git",
}
DOC_SUFFIXES = (".md",)          # docs name MSU as the example the built-ins come from

SITE_PATTERNS = re.compile(r"mendoza|\bmsu\b|amd20|dev-amd|dev-intel|CRYSTAL/23", re.I)
GENERIC_FILES = ["mace/gui/submit.py", "mace/gui/jobs.py", "mace/gui/batch.py", "mace/gui/slurm_preview_shim.py",
                 "mace/gui/static/js/lazy/submit_dialog.js", "mace/gui/static/js/batch/panel.js",
                 "mace/gui/static/js/docs/jobs.js",
                 "tests/gui/test_submit_unit.py", "tests/gui/test_submit_api.py", "tests/gui/test_jobs_api.py",
                 "tests/gui/test_batch_api.py", "tests/gui/test_submit_env.py", "tests/gui/test_submit_batch_e2e.py",
                 "tests/gui/test_local_run_stop.py"]


def _tracked():
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-co", "--exclude-standard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    return [l for l in r.stdout.splitlines() if l and (REPO_ROOT / l).is_file()]


def test_site_literals_only_in_allowed_files():
    bad = []
    for rel in _tracked():
        if rel in ALLOWED or rel.endswith(DOC_SUFFIXES) or any(rel.startswith(p) for p in ALLOWED_PREFIXES):
            continue
        try:
            text = (REPO_ROOT / rel).read_text(errors="ignore")
        except OSError:
            continue
        if LITERALS.search(text) or _private_tokens.contains_private(text, _private_tokens.ACCOUNT_ONLY):
            bad.append(rel)
    assert not bad, f"site literals outside site.py's allowlist: {bad}"


def test_planner_names_no_site_value():
    text = (REPO_ROOT / "mace" / "workflow" / "planner.py").read_text()
    assert not LITERALS.search(text) and not _private_tokens.contains_private(text, _private_tokens.ACCOUNT_ONLY)


def test_generic_gui_files_name_no_site():
    bad = []
    for rel in GENERIC_FILES:
        p = REPO_ROOT / rel
        if p.is_file():
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if SITE_PATTERNS.search(line) or _private_tokens.contains_private(line, _private_tokens.LOGIN_ANY_CASE):
                    bad.append(f"{rel}:{i}: {line.strip()[:100]}")
    assert not bad, bad


def test_rewritten_literals_are_in_each_template_once():
    """Every line site.py rewrites is present exactly once in each template
    (a template edit that drops one would silently disable its key)."""
    from mace.submission import site
    for kind, path in site.TEMPLATES.items():
        lines = [l.rstrip() for l in path.read_text().split("\n")]
        wanted = list(site.RESOURCE_LINES[kind].values()) + [site.LAUNCH_LINES[kind], site.PURGE_LINE,
                                                               site.CRYSTAL_LINE, *site.SCRATCH_LINES]
        for w in wanted:
            n = lines.count(w)
            assert n == 1, (kind, w, n)


# One developer's or one machine's paths: never in code that runs for users.
# (The project's GitHub address is its home, not a path. The owner's login,
# as written, and the two home folders are checked by their digests:
# tests/_private_tokens.py.)
MACHINE_PATHS = re.compile(r"/mnt/iscsi|/mnt/research/")
MACHINE_PATHS_ALLOWED = {
    "mace/workflow/executor.py": "MSU group basis-set folder, tried only if it exists, after "
                                 "the bundled sets and MACE_*_BASIS_PATH",
}


def test_no_machine_specific_paths_in_runtime_code():
    # committed files only: a developer's untracked scratch is not shipped
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    bad = []
    for rel in [l for l in r.stdout.splitlines() if l and (REPO_ROOT / l).is_file()]:
        if (rel in MACHINE_PATHS_ALLOWED or rel.startswith("tests/") or rel.endswith(DOC_SUFFIXES)
                or rel in ("CITATION.cff", ".gitignore")):
            continue
        try:
            text = (REPO_ROOT / rel).read_text(errors="ignore")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if (MACHINE_PATHS.search(line) or _private_tokens.names_a_home(line)
                    or _private_tokens.contains_private(line, _private_tokens.LOGIN_ONLY)):
                bad.append(f"{rel}:{i}: {line.strip()[:100]}")
    assert not bad, f"machine-specific paths in runtime code: {bad}"


# MSU HPCC's paths, host names and node names (the forms site.MSU_HOST_RE matches, never a bare prefix such as
# "nel", which "panel" and "kernel" hold) in what runs: the Python strings and docstrings of mace/, Crystal_d12/,
# Crystal_d3/ and mace_cli, and the lines that are not comments of mace/'s shell scripts and of the GUI's
# JavaScript. Each file of MSU_ALLOWED holds at most its count of them, for its reason; a new file, a higher
# count or an entry with none left fails. Comments (where a fallback was measured) are notes, not settings.
MSU_LITERALS = re.compile(r"/mnt/scratch|dev-amd|dev-intel|msu\.edu|hpcc\.sh|mendozacortes"
                          r"|\b(?:amr|nvf|agg|agx|nfh|neh|nel|acm|nal|nif|skl|nvl)-\d+\b|\bdev-(?:amd|intel)\d+\b")
MSU_ALLOWED = {
    "mace/submission/site.py": (10, "the built-in site's values, MSU HPCC's detection (msu_hpcc) with the "
                                    "examples shown only where it holds, and the template lines the generator "
                                    "rewrites"),
    "mace/submission/submitcrystal23.sh": (2, "the template line the generator rewrites ([paths] scratch_fallback)"),
    "mace/submission/submit_prop.sh": (2, "the template line the generator rewrites ([paths] scratch_fallback)"),
    "mace/submission/prelude.sh": (2, "the template line the generator rewrites ([paths] scratch_fallback)"),
    "mace/gui/roots.py": (2, "a generic probe list of common scratch folder patterns, no site's own"),
    "mace/utils/node_exclusion.py": (30, "MSU HPCC's node-exclusion helper: its node lists, examples and "
                                         "self-test, offered where msu_menus() holds or asked for with "
                                         "--exclude-mendoza"),
    "mace/workflow/executor.py": (2, "the MSU group's legacy basis-set folders, tried only when they exist, "
                                     "after the bundled sets and MACE_*_BASIS_PATH"),
}


def msu_literal_problems(root=REPO_ROOT, rels=None, allowed=None):
    """The ratchet's failures (an empty list when it holds) over ``rels`` under ``root`` (default: the tracked
    files of mace/, Crystal_d12/, Crystal_d3/ and mace_cli)."""
    import io
    import tokenize
    from pathlib import Path
    allowed = MSU_ALLOWED if allowed is None else allowed
    if rels is None:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "mace", "Crystal_d12", "Crystal_d3", "mace_cli"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip("not a git checkout")
        rels = r.stdout.splitlines()
    strings = {getattr(tokenize, n) for n in ("STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE") if hasattr(tokenize, n)}
    hits = {}
    for rel in rels:
        p = Path(root) / rel
        if not p.is_file():
            continue
        text = p.read_text(errors="ignore")
        if rel.endswith(".py") or rel == "mace_cli":
            try:
                texts = [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type in strings]
            except (tokenize.TokenError, SyntaxError):
                texts = [l for l in text.splitlines() if not l.lstrip().startswith("#")]
        elif rel.startswith("mace/") and rel.endswith(".sh"):
            texts = [l for l in text.splitlines() if not l.lstrip().startswith("#")]
        elif rel.startswith("mace/gui/static/js/") and rel.endswith(".js"):
            texts = [l for l in text.splitlines() if not l.lstrip().startswith(("//", "/*", "*"))]
        else:
            continue
        n = sum(len(MSU_LITERALS.findall(t)) for t in texts)
        if n:
            hits[rel] = n
    out = [f"{rel}: {n} MSU literal(s) in a file the allowlist does not name" for rel, n in hits.items()
           if rel not in allowed]
    out += [f"{rel}: {n} MSU literal(s), more than its {allowed[rel][0]}" for rel, n in hits.items()
            if rel in allowed and n > allowed[rel][0]]
    out += [f"{rel}: no MSU literal left; remove its entry" for rel in allowed if rel not in hits]
    return out


def test_msu_literals_only_where_allowed():
    problems = msu_literal_problems()
    assert not problems, problems
