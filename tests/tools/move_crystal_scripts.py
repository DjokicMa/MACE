#!/usr/bin/env python3
"""Move Crystal_d12/ and Crystal_d3/ into mace/codes/crystal/{d12,d3}/ (decision 46). 1.1.7 P3M tool, not shipped,
not collected by pytest. Standard library only; deterministic (no timestamps, sorted keys).

    python tests/tools/move_crystal_scripts.py [--dry-run] --out DIR [--root DIR]
    python tests/tools/move_crystal_scripts.py --apply --i-am-p3m-a [--allow-blockers] [--out DIR] [--root DIR]

--dry-run (the default) changes nothing and writes plan.json, report.txt and inventory.md to --out:
  moves         `git mv` of every module and of every data entry (RCSR and both README.md included; bytes and
                line endings kept); `_mace_path.py` stays at both old paths
  removals      Crystal_d3/Archived (round 27 item 13 "c"): `git rm`, never moved
  new_files     the two package __init__.py files (empty)
  rewrites      file:line old -> new inside the moved modules (Import/ImportFrom nodes and classified path lines
                only; never deck text, a CRYSTAL keyword or a dictionary key) and mace_config.py's data paths
  stand_ins     the text written at each old module path
  references    every hit of the independent grep (the module stems and the two folder names), classified;
                unclassified hits are listed apart and fail the dry run (exit 1)
  blockers      references the move would break that need a decision; manual: edits P3M-A makes by hand
--apply is P3M-A's (W16): it refuses without --i-am-p3m-a, on a tree with tracked changes, and while the plan has
blockers unless --allow-blockers is given. Applying twice equals applying once.
"""
import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDERS = {"Crystal_d12": "mace/codes/crystal/d12", "Crystal_d3": "mace/codes/crystal/d3"}
KEEP = ("_mace_path.py",)               # PS-A's bootstrap stays at both old paths (brief §1.3)
# modules first written in a target folder after the move (no old path in 1.1.6, so no stand-in): none since
# CRY-PROP-a's COOP interactions moved to mace/codes/crystal/d3_coop.py (RF456-R1-9)
NEW = ()
REMOVE = ("Crystal_d3/Archived",)       # round 27 item 13 "c": removed in P3M-A, kept in git history
SELF = ("tests/tools/move_crystal_scripts.py", "tests/test_move_crystal_codemod.py")
DEPTH_UP = 4                            # mace/codes/crystal/<d12|d3>/x.py: four folders up is the repository root
STAND_IN_HEAD = '"""Stand-in for mace.codes.crystal.'
# module stems that are also settings, deck or flag key names (a string or identifier with one of these names is
# not a module reference unless its context loads a module): soc_ecp, ion_charges are opt2d12/cif2d12 settings
# keys (mace/gui/static/js/setup/model.js SOC_SUB, setup/charge.js), charge_records a deck field
# (mace/gui/server.py), d3_config/d12_config workflow step keys (mace/workflow/spec.py, engine.py)
KEY_NAMES = frozenset({"soc_ecp", "ion_charges", "charge_records", "d3_config", "d12_config"})
# test files W18/W19 WPs write (phases/*.md rows of SCHEDULE.md W18/W19): P3M-C1/C2 leave them to their owner
W18_W19_TESTS = {
    "tests/test_cli_code_lammps.py": "QL-H1b (W18)", "tests/test_cli_code_qe.py": "QL-H1b (W18)",
    "tests/test_codes_ask_gates.py": "QL-H1b (W18)", "tests/test_submitlammps_template.py": "PL-E (W18)",
    "tests/test_examples_suite.py": "QL-SUITE2 (W18)", "tests/test_bld_nano.py": "PB-N2 (W18)",
    "tests/test_bld_molecule.py": "PB-S1 (W18)", "tests/test_codes_qe_charged.py": "PQ-CHG (W18)",
    "tests/gui/test_setup_code_switch.py": "PQ-I (W19)", "tests/test_codes_lammps_read.py": "PL-C (W19)",
    "tests/gui/test_bld_dialog_e2e.py": "PB-A5a (W19)", "tests/test_bld_fragments.py": "PB-F1 (W19)",
    "tests/test_scheduler_slurm.py": "P5-E (W19)",
}
FUNCTIONAL = ("import", "module-use", "syspath", "dynamic-load", "module-name", "folder-path", "script-path",
              "code-string")
BREAKS_AT_MOVE = ("data-path", "source-read", "archived")
LOADER_RE = re.compile(r"(?:^|\.)(import_module|__import__|importorskip|find_spec|spec_from_file_location|reload|"
                       r"setattr|setitem|delitem|delattr|patch|object|getattr|run_module)$")
CODE_RE = re.compile(r"^\s*(?:import|from)\s+[\w.]+(?:\s+import\b|\s*[;,\n]|\s*$)|\n\s*(?:import|from)\s+[\w.]+|"
                     r"sys\.path\.(?:insert|append)\(|runpy\.")
READ_RE = re.compile(r"read_text|read_bytes|\bopen\(|getsource|ast\.parse|tokenize\.open|\.read\(\)")
LAUNCH_RE = re.compile(r"subprocess|sys\.executable|run_path|runpy|launch|_run\(|Popen|check_output|argv|cmd")
ROOT_PATTERNS = (
    (re.compile(r"Path\(__file__\)\.parent\.parent(?!\s*/)"), "Path(__file__).parents[%d]" % DEPTH_UP),
    (re.compile(r"Path\(__file__\)\.resolve\(\)\.parents\[1\]"), "Path(__file__).resolve().parents[%d]" % DEPTH_UP),
    (re.compile(r"os\.path\.dirname\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\)\)"),
     "os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__))%s))" % (', ".."' * DEPTH_UP)),
)
OWN_FOLDER_RE = re.compile(r"^(?:str\()?(?:Path\(__file__\)(?:\.resolve\(\))?\.parent|"
                           r"os\.path\.dirname\(os\.path\.abspath\(__file__\)\))\)?$")
ADD_PATH_COMMENT_RE = re.compile(r"^\s*#\s*Add .* to (?:sys\.)?path\b")


class Refused(Exception):
    pass


def pkg(folder):
    return FOLDERS[folder].replace("/", ".")


def short(folder):
    return FOLDERS[folder].rsplit("/", 1)[1]


# ---------------------------------------------------------------------------------------------- files

def is_git(root):
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(root), capture_output=True, text=True)
    return r.returncode == 0 and Path(r.stdout.strip()).resolve() == Path(root).resolve()


def git(root, *args):
    r = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True)
    if r.returncode:
        raise Refused("git %s failed: %s" % (" ".join(args), r.stderr.strip()))
    return r.stdout


def tracked(root):
    """Tracked files that exist (git), or every file under root (a copy without git)."""
    if is_git(root):
        names = [p for p in git(root, "ls-files", "-z").split("\0") if p]
        return sorted(p for p in names if (root / p).is_file())
    out = []
    for d, dirs, names in os.walk(str(root)):
        dirs[:] = sorted(x for x in dirs if x not in (".git", "__pycache__"))
        out += [os.path.relpath(os.path.join(d, n), str(root)).replace(os.sep, "/") for n in names]
    return sorted(out)


def eol_of(data):
    crlf = data.count(b"\r\n")
    lf = data.count(b"\n") - crlf
    if not crlf and not lf:
        return "none"
    return "crlf" if not lf else "lf" if not crlf else "mixed"


def split_lines(text):
    """[(content, eol)] split on \\n only (str.splitlines also splits on form feeds and other separators)."""
    out = []
    for part in re.split(r"(?<=\n)", text):
        if part:
            eol = "\r\n" if part.endswith("\r\n") else "\n" if part.endswith("\n") else ""
            out.append([part[:len(part) - len(eol)], eol])
    return out


def char_col(line, byte_col):
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))


def in_removed(path):
    return any(path == r or path.startswith(r + "/") for r in REMOVE)


# ---------------------------------------------------------------------------------------------- modules

def modules(root, files):
    """Every top-level .py of both folders (moved ones found in their target), with kind, state, line ending."""
    fs = set(files)
    out = []
    for folder, target in FOLDERS.items():
        names = {p.split("/", 1)[1] for p in fs if p.startswith(folder + "/") and p.count("/") == 1
                 and p.endswith(".py")}
        names |= {p.rsplit("/", 1)[1] for p in fs if p.startswith(target + "/")
                  and p.count("/") == target.count("/") + 1 and p.endswith(".py") and not p.endswith("/__init__.py")
                  and p not in NEW}
        for name in sorted(names):
            old, new = folder + "/" + name, target + "/" + name
            old_text = (root / old).read_bytes() if (root / old).is_file() else None
            if name in KEEP:
                state, src = "keep", old
            elif old_text is not None and not is_stand_in(old_text.decode("utf-8", "replace")):
                state, src = "pending", old
            elif (root / new).is_file():
                state, src = "moved", new
            else:
                raise Refused("%s is a stand-in but %s is missing" % (old, new))
            data = (root / src).read_bytes()
            text = data.decode("utf-8")
            tree = ast.parse(text)
            entry = any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in tree.body)
            out.append({"name": name, "stem": name[:-3], "folder": folder, "path": old,
                        "target": None if name in KEEP else new,
                        "module": None if name in KEEP else pkg(folder) + "." + name[:-3],
                        "kind": "keep" if name in KEEP else "entry" if entry else "library",
                        "state": state, "source": src, "eol": eol_of(data), "lines": text.count("\n"),
                        "imports_mace_path": any(isinstance(n, ast.Import) and any(a.name == "_mace_path"
                                                                                    for a in n.names)
                                                 for n in ast.walk(tree)),
                        # the stand-in keeps the module's #! line and executable bit, so an old path on PATH
                        # still runs (setup_mace.py and activate_mace.sh put both old folders on PATH)
                        "shebang": text.split("\n", 1)[0].rstrip("\r") if text.startswith("#!") else None,
                        "executable": bool((root / src).stat().st_mode & 0o111)})
    return out


def is_stand_in(text):
    """Whether a module's text is a stand-in (its docstring head, after an optional #! line)."""
    if text.startswith("#!"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    return text.startswith(STAND_IN_HEAD)


def stand_in_text(mod):
    target = mod["module"]
    head = '%s%s (moved by decision 46; this file keeps the old path until after MACE 1.2.0)."""\n' % (
        STAND_IN_HEAD, target[len("mace.codes.crystal."):])
    if mod.get("shebang"):
        head = mod["shebang"] + "\n" + head
    if mod["kind"] == "entry":
        return (head + "import _mace_path  # noqa: F401  (finds the MACE package first; see _mace_path.py)\n"
                "import importlib\nimport runpy\nimport sys\n\n"
                "if __name__ == \"__main__\":\n"
                "    runpy.run_module(\"%s\", run_name=\"__main__\", alter_sys=True)\n"
                "else:\n"
                "    sys.modules[__name__] = importlib.import_module(\"%s\")\n" % (target, target))
    return head + "import importlib\nimport sys\n\nsys.modules[__name__] = importlib.import_module(\"%s\")\n" % target


# ---------------------------------------------------------------------------------------------- rewrites

def _code_spans(text):
    """{line: [(start, end)]} of string and comment tokens (char columns), so path rewrites skip them."""
    spans = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in (tokenize.STRING, tokenize.COMMENT) or tok.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                (r0, c0), (r1, c1) = tok.start, tok.end
                for r in range(r0, r1 + 1):
                    spans.setdefault(r, []).append((c0 if r == r0 else 0, c1 if r == r1 else 10 ** 9))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return spans


def _bodies(tree):
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                yield block


def _mapped_module(parts, folder, stems):
    """The new dotted module for an absolute import of `parts` from a module of `folder`, or None."""
    if parts[0] in FOLDERS:
        other, rest = parts[0], parts[1:]
    elif parts[0] in stems and stems[parts[0]] is not None:
        other, rest = stems[parts[0]], parts
    else:
        return None
    if other == folder:
        return "." + ".".join(rest)
    return pkg(other) + ("." + ".".join(rest) if rest else "")


def rewrite_module(text, folder, stems, rel):
    """(new text, rewrites, manual, blockers) for one module of `folder` (rel: its path, for messages)."""
    lines = split_lines(text)
    tree = ast.parse(text)
    spans = _code_spans(text)
    edits = {}          # line index -> [(char start, char end, new text)]
    blank = set()       # line indexes emptied (line numbers are kept, so file:line citations stay valid)
    dropped = set()     # ids of statements removed
    rewrites, manual, blockers = [], [], []

    def line_of(i):
        return lines[i][0]

    def note(i, kind, new=None):
        rewrites.append({"file": rel, "line": i + 1, "kind": kind, "old": line_of(i).strip(),
                         "new": new})

    def whole_lines(node):
        first, last = line_of(node.lineno - 1), line_of(node.end_lineno - 1)
        head = first[:char_col(first, node.col_offset)]
        tail = last[char_col(last, node.end_col_offset):]
        return not head.strip() and (not tail.strip() or tail.strip().startswith("#"))

    def drop(node, kind):
        if not whole_lines(node):
            manual.append({"file": rel, "line": node.lineno, "why": kind + " shares its line",
                           "text": line_of(node.lineno - 1).strip()})
            return
        dropped.add(id(node))
        note(node.lineno - 1, kind)
        blank.update(range(node.lineno - 1, node.end_lineno))
        above = node.lineno - 2
        if above >= 0 and ADD_PATH_COMMENT_RE.match(line_of(above)):
            note(above, kind + " (its comment)")
            blank.add(above)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] == "_mace_path":
                manual.append({"file": rel, "line": node.lineno, "why": "from _mace_path import",
                               "text": line_of(node.lineno - 1).strip()})
                continue
            new = _mapped_module(parts, folder, stems)
            if new is None:
                continue
            i = node.lineno - 1
            line = line_of(i)
            c0 = char_col(line, node.col_offset)
            m = re.compile(r"from\s+(%s)\b" % re.escape(node.module)).match(line, c0)
            if not m:
                manual.append({"file": rel, "line": node.lineno, "why": "module name not on the first line",
                               "text": line.strip()})
                continue
            edits.setdefault(i, []).append((m.start(1), m.end(1), new))
            note(i, "import (%s)" % ("local" if node.col_offset else "top"), line[:m.start(1)] + new + line[m.end(1):])
        elif isinstance(node, ast.Import):
            hit = [a for a in node.names if a.name.split(".")[0] in FOLDERS or a.name.split(".")[0] in stems]
            if not hit:
                continue
            if [a.name for a in node.names] == ["_mace_path"]:
                drop(node, "import _mace_path (kept in the stand-ins)")
                continue
            if node.lineno != node.end_lineno:
                manual.append({"file": rel, "line": node.lineno, "why": "multi-line import",
                               "text": line_of(node.lineno - 1).strip()})
                continue
            stmts, ok = [], True
            for a in node.names:
                parts = a.name.split(".")
                alias = " as " + a.asname if a.asname else ""
                if parts[0] not in FOLDERS and parts[0] not in stems:
                    stmts.append("import " + a.name + alias)
                elif parts[0] in stems and stems[parts[0]] is not None and len(parts) == 1:
                    target = "." if stems[parts[0]] == folder else pkg(stems[parts[0]])
                    stmts.append("from %s import %s%s" % (target, parts[0], alias))
                elif parts[0] in FOLDERS and len(parts) == 2 and a.asname:
                    target = "." if parts[0] == folder else pkg(parts[0])
                    stmts.append("from %s import %s%s" % (target, parts[1], alias))
                else:
                    ok = False
            if not ok:
                manual.append({"file": rel, "line": node.lineno, "why": "import binds a folder or a dotted name",
                               "text": line_of(node.lineno - 1).strip()})
                continue
            i = node.lineno - 1
            line = line_of(i)
            c0, c1 = char_col(line, node.col_offset), char_col(line, node.end_col_offset)
            edits.setdefault(i, []).append((c0, c1, "; ".join(stmts)))
            note(i, "import (%s)" % ("local" if node.col_offset else "top"), line[:c0] + "; ".join(stmts) + line[c1:])
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and ast.unparse(node.value.func) in ("sys.path.insert", "sys.path.append") and node.value.args):
            arg = ast.unparse(node.value.args[-1])
            if any(f in arg for f in FOLDERS):
                drop(node, "sys.path line naming a folder (the imports are package imports now)")
            elif OWN_FOLDER_RE.match(arg):
                drop(node, "sys.path line adding the module's own folder (relative imports now)")
        elif isinstance(node, ast.Call) and ast.unparse(node.func) == "os.path.join":
            args = node.args
            for k, a in enumerate(args):
                if not (isinstance(a, ast.Constant) and a.value in FOLDERS):
                    continue
                nxt = args[k + 1].value if k + 1 < len(args) and isinstance(args[k + 1], ast.Constant) else None
                prev = args[k - 1].value if k and isinstance(args[k - 1], ast.Constant) else None
                i = a.lineno - 1
                if any(r == a.value + "/" + str(nxt) for r in REMOVE):
                    blockers.append({"file": rel, "line": a.lineno, "text": line_of(i).strip(),
                                     "why": "reads %s/%s, the removal group (round 27 item 13 \"c\")" % (a.value, nxt)})
                    continue
                line = line_of(i)
                c0, c1 = char_col(line, a.col_offset), char_col(line, a.end_col_offset)
                q = line[c0]
                new = (q + short(a.value) + q if prev == ".." else
                       ", ".join(q + c + q for c in FOLDERS[a.value].split("/")))
                edits.setdefault(i, []).append((c0, c1, new))
                note(i, "path string (%s)" % ("sibling folder" if prev == ".." else "folder under the install"),
                     line[:c0] + new + line[c1:])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value
            if re.fullmatch(r"(?:%s)\.py" % "|".join(map(re.escape, sorted(stems))), v):
                manual.append({"file": rel, "line": node.lineno, "text": line_of(node.lineno - 1).strip(),
                               "why": "names a module file: running the package file as a script breaks its "
                                      "relative imports (launch the stand-in at the old path, or -m)"})

    # a block whose every statement was dropped keeps one `pass`
    for block in _bodies(tree):
        if all(id(s) in dropped for s in block):
            i = block[0].lineno - 1
            blank.discard(i)
            indent = re.match(r"\s*", line_of(i)).group(0)
            lines[i][0] = indent + "pass"
            for r in rewrites:
                if r["line"] == i + 1:
                    r["new"] = lines[i][0].strip()
    # the repository root is now four folders up (only where the expression is code, not text)
    for i, (line, _) in enumerate(lines):
        if i in blank:
            continue
        for rx, repl in ROOT_PATTERNS:
            for m in reversed(list(rx.finditer(line))):
                if any(a <= m.start() < b for a, b in spans.get(i + 1, ())):
                    continue
                edits.setdefault(i, []).append((m.start(), m.end(), repl))
                note(i, "repository root (%d folders up)" % DEPTH_UP, line[:m.start()] + repl + line[m.end():])
    for i in sorted(edits):
        if i in blank:
            continue
        line = lines[i][0]
        for c0, c1, new in sorted(edits[i], reverse=True):
            line = line[:c0] + new + line[c1:]
        lines[i][0] = line
    for i in blank:
        lines[i][0] = ""
    new_text = "".join(c + e for c, e in lines)
    rewrites.sort(key=lambda r: (r["line"], r["kind"]))
    return new_text, rewrites, manual, blockers


def bare_sibling_imports(text, stems):
    """Absolute imports of a module stem or a folder left in a module (the --apply check)."""
    out = []
    for node in ast.walk(ast.parse(text)):
        names = ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else
                 [a.name for a in node.names] if isinstance(node, ast.Import) else [])
        if any(n.split(".")[0] in FOLDERS or n.split(".")[0] in stems for n in names):
            out.append(node.lineno)
    return out


def config_rewrites(root, data_entries):
    """mace_config.py: data paths under the old folders point into the package; Archived lines are blockers."""
    path = root / "mace_config.py"
    if not path.is_file():
        return [], [], None
    text = path.read_text(encoding="utf-8")
    consts = {"CRYSTAL_D12_DIR": "Crystal_d12", "CRYSTAL_D3_DIR": "Crystal_d3"}
    rewrites, blockers, lines = [], [], split_lines(text)
    rx = re.compile(r'^(\s*\w+\s*=\s*)(CRYSTAL_D12_DIR|CRYSTAL_D3_DIR)(\s*/\s*"([^"]+)")')
    for i, (line, _) in enumerate(lines):
        m = rx.match(line)
        if not m:
            continue
        folder, entry = consts[m.group(2)], m.group(4)
        if in_removed(folder + "/" + entry):
            blockers.append({"file": "mace_config.py", "line": i + 1, "text": line.strip(),
                             "why": "names the removal group; decide whether the constant (and get_template_path's "
                                    "template_type) goes or the folder stays"})
        elif entry in data_entries.get(folder, ()):
            new = m.group(1) + 'MACE_ROOT / ' + " / ".join('"%s"' % c for c in FOLDERS[folder].split("/")) + \
                m.group(3) + line[m.end():]
            rewrites.append({"file": "mace_config.py", "line": i + 1, "kind": "data path into the package",
                             "old": line.strip(), "new": new.strip()})
            lines[i][0] = new
    return rewrites, blockers, "".join(c + e for c, e in lines)


# ---------------------------------------------------------------------------------------------- the scan

def grep_hits(root, files, pattern):
    """(path, line) -> line text: the independent grep (git grep -P when git is there, else re line by line)."""
    hits = {}
    if is_git(root):
        r = subprocess.run(["git", "-c", "core.quotePath=false", "grep", "-nIP", "--no-color", pattern.pattern],
                           cwd=str(root),
                           capture_output=True, text=True, errors="replace")
        if r.returncode not in (0, 1):
            raise Refused("git grep failed: " + r.stderr.strip())
        for raw in r.stdout.splitlines():
            path, no, text = raw.split(":", 2)
            hits[(path, int(no))] = text
    else:
        for path in files:
            data = (root / path).read_bytes()
            if b"\0" in data:
                continue
            for no, text in enumerate(data.decode("utf-8", "replace").split("\n"), 1):
                if pattern.search(text):
                    hits[(path, no)] = text.rstrip("\r")
    return {k: v for k, v in hits.items() if k[0] in files and k[0] not in SELF}


def category(path):
    if any(path.startswith(f + "/") for f in FOLDERS):
        return "moved" if path.count("/") == 1 and path.endswith(".py") else "removed" if in_removed(path) \
            else "moved-data"
    if path.startswith("mace/gui/static/"):
        return "gui-js"
    if path.startswith("tests/"):
        return "test"
    if path.endswith((".md", ".rst", ".txt")) or path.startswith("docs/"):
        return "doc"
    if path.startswith(("mace/", "Plotting/", "scripts/")) or path in ("mace_cli", "setup_mace.py", "mace_config.py") \
            or ("/" not in path and path.endswith(".sh")):
        return "product"
    if path.startswith("code/"):
        return "legacy"
    return "data"


def is_python(path):
    return path.endswith(".py") or path == "mace_cli"


def _parents(tree):
    par = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            par[child] = node
    return par


def _stmt_text(node, par, lines):
    stmt = node
    while stmt in par and not isinstance(stmt, ast.stmt):
        stmt = par[stmt]
    if not isinstance(stmt, ast.stmt):
        return ""
    end = stmt.end_lineno
    body = getattr(stmt, "body", None)
    if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
        end = max(stmt.lineno, body[0].lineno - 1)
    return "\n".join(lines[stmt.lineno - 1:end])


def _context(node, par):
    """(innermost call name, docstring?, sys.modules?, dict key?) of a string node."""
    call, cur, smod = "", node, False
    while cur in par and not isinstance(cur, ast.stmt):
        p = par[cur]
        if isinstance(p, ast.Call) and not call:
            call = ast.unparse(p.func)
        if isinstance(p, ast.Subscript) and ast.unparse(p.value) == "sys.modules":
            smod = True
        if isinstance(p, ast.Call) and ast.unparse(p.func).startswith("sys.modules."):
            smod = True
        if isinstance(p, ast.Compare) and any(ast.unparse(c) == "sys.modules" for c in p.comparators):
            smod = True
        cur = p
    p = par.get(node)
    doc = isinstance(p, ast.Expr) or (isinstance(p, ast.JoinedStr) and isinstance(par.get(p), ast.Expr))
    key = isinstance(p, ast.Dict) and node in p.keys
    return call, doc, smod, key


def classify_string(value, stmt, call, doc, smod, key, mod_re, data_names, folder_names):
    if "sys.path" in stmt:
        return "syspath"
    if doc:
        return "text"
    if CODE_RE.search(value):
        return "code-string"
    if re.search(r"\b\w+\.py:\d", value):
        return "citation"
    if re.search(r"\s", value):
        return "text"
    if mod_re.fullmatch(value) and (smod or LOADER_RE.search(call)):
        return "dynamic-load"
    if "/" in value or value in folder_names or re.search(r"\.py\b", value):
        if "Archived" in stmt or "Archived" in value:
            return "archived"
        if any(re.search(r"\b%s\b" % re.escape(d), stmt) for d in data_names):
            return "data-path"
        if READ_RE.search(stmt):
            return "source-read"
        if re.search(r"\.py\b", value) and LAUNCH_RE.search(stmt):
            return "script-path"
        if LOADER_RE.search(call):
            return "dynamic-load"
        return "folder-path"
    if mod_re.fullmatch(value):
        bare = value.split(".")[0]
        if bare in KEY_NAMES and "." not in value:
            return "key"
        return "module-name"
    if any(re.search(r"(?<![\w])%s(?![\w])" % re.escape(k), value) for k in KEY_NAMES):
        return "key"        # a key name inside a selector or flag path ("#su-cf-ion_charges")
    return None


def scan_python(path, text, pattern, stems, mod_re, data_names):
    """[(line, token, kind, match)] for every pattern match in the file's tokens."""
    out = []
    try:
        tree = ast.parse(text)
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (SyntaxError, tokenize.TokenError, IndentationError, ValueError):
        return None
    lines = text.split("\n")
    lines = [ln.rstrip("\r") for ln in lines]
    par = _parents(tree)
    import_lines, bound = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_lines.update(range(node.lineno, node.end_lineno + 1))
            for a in node.names:
                bound.add(a.asname or a.name.split(".")[0])
        if isinstance(node, ast.Assign) and (
                any(isinstance(c, ast.Constant) and isinstance(c.value, str) and mod_re.fullmatch(c.value)
                    for c in ast.walk(node.value))
                or "sys.modules" in ast.unparse(node.value) or "import_module" in ast.unparse(node.value)):
            bound.update(t.id for t in node.targets if isinstance(t, ast.Name))
    strings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node)
    by_line = {}
    for node in strings:
        for ln in range(node.lineno, node.end_lineno + 1):
            by_line.setdefault(ln, []).append(node)
    fmid = getattr(tokenize, "FSTRING_MIDDLE", -1)
    folder_names = set(FOLDERS)
    prev = None
    for tok in toks:
        before, prev = prev, (tok if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT) else prev)
        if tok.type not in (tokenize.NAME, tokenize.STRING, tokenize.COMMENT, fmid):
            continue
        for m in pattern.finditer(tok.string):
            line = tok.start[0] + tok.string.count("\n", 0, m.start())
            word = m.group(0)
            if tok.type == tokenize.COMMENT:
                out.append((line, "comment", "comment", word))
                continue
            if tok.type == tokenize.NAME:
                if line in import_lines:
                    kind = "import"
                elif word in bound:
                    kind = "module-use"
                elif word in KEY_NAMES:
                    kind = "identifier"
                elif before is not None and before.string == ".":
                    kind = "module-use"     # a module reached as another module's attribute (M.basis_library)
                else:
                    kind = None
                out.append((line, "name", kind, word))
                continue
            # a string token: the Constant (or f-string) node holding it
            node = None
            pos = (tok.start[0], len(lines[tok.start[0] - 1][:tok.start[1]].encode("utf-8")))
            for cand in sorted(by_line.get(tok.start[0], ()), key=lambda c: (c.lineno, c.col_offset)):
                if (cand.lineno, cand.col_offset) <= pos <= (cand.end_lineno, cand.end_col_offset) \
                        and word in cand.value:
                    node = cand
            if node is None:   # an f-string piece (3.11 tokenizes the whole f-string as one STRING)
                for cand in ast.walk(tree):
                    if isinstance(cand, ast.JoinedStr) and cand.lineno <= tok.start[0] <= cand.end_lineno:
                        node = cand
                        break
                if node is None:
                    out.append((line, "string", None, word))
                    continue
                stmt = _stmt_text(node, par, lines)
                call, doc, smod, key = _context(node, par)
                value = "".join(v.value for v in node.values if isinstance(v, ast.Constant))
                out.append((line, "string", classify_string(value, stmt, call, doc, smod, key, mod_re,
                                                            data_names, folder_names), word))
                continue
            stmt = _stmt_text(node, par, lines)
            call, doc, smod, key = _context(node, par)
            out.append((line, "string", classify_string(node.value, stmt, call, doc, smod, key, mod_re,
                                                        data_names, folder_names), word))
    return out


def classify_other(path, text, word):
    cat = category(path)
    s = text.strip()
    if path.startswith("tests/gui/frozen/"):
        return "frozen-copy"
    if cat in ("doc", "legacy") and path.endswith((".md", ".rst", ".txt")):
        return "doc"
    if path.endswith((".js", ".mjs", ".css", ".html")):
        if s.startswith(("//", "*", "/*")):
            return "comment"
        return "key" if word in KEY_NAMES else None
    if path.endswith(".sh"):
        return "shell-path" if "PATH" in s else "shell-text" if s.startswith("echo") else None
    if path.endswith((".json", ".jsonl", ".lib", ".toml", ".cfg", ".ini", ".yml", ".yaml", ".csv")) \
            or os.path.basename(path) == ".gitignore":
        return "data"
    if path.endswith((".md", ".rst", ".txt")):
        return "doc"
    return None


def scan(root, files, mods, data_entries):
    stems = sorted({m["stem"] for m in mods})
    names = sorted(stems + list(FOLDERS), key=lambda s: (-len(s), s))
    pattern = re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, names)))
    mod_re = re.compile(r"(?:\.|(?:%s)\.|(?:%s)\.)?(?:%s)(?:\.[A-Za-z_]\w*)*|(?:%s)\." % (
        "|".join(FOLDERS), "|".join(re.escape(pkg(f)) for f in FOLDERS), "|".join(map(re.escape, stems)),
        "|".join(FOLDERS)))
    data_names = sorted({e for v in data_entries.values() for e in v})
    grep = grep_hits(root, files, pattern)
    refs, unclassified, mismatch = [], [], []
    by_file = {}
    for (path, no), text in grep.items():
        by_file.setdefault(path, {})[no] = text
    for path in sorted(by_file):
        lines = by_file[path]
        cat = category(path)
        if is_python(path) and not in_removed(path):
            raw = (root / path).read_bytes().decode("utf-8", "replace")
            found = scan_python(path, raw, pattern, stems, mod_re, data_names)
            if found is None:
                for no in sorted(lines):
                    unclassified.append({"file": path, "line": no, "why": "the file does not parse",
                                         "text": lines[no].strip()[:200]})
                continue
            seen = set()
            for no, token, kind, word in found:
                seen.add(no)
                rec = {"file": path, "line": no, "category": cat, "token": token, "kind": kind, "match": word,
                       "text": lines.get(no, "").strip()[:200]}
                (refs if kind else unclassified).append(rec)
            for no in sorted(set(lines) - seen):
                unclassified.append({"file": path, "line": no, "why": "a grep hit the token scan does not explain",
                                     "text": lines[no].strip()[:200]})
            for no in sorted(seen - set(lines)):
                mismatch.append({"file": path, "line": no, "why": "a token hit the grep does not have"})
        else:
            for no in sorted(lines):
                for m in pattern.finditer(lines[no]):
                    kind = "removed" if in_removed(path) else classify_other(path, lines[no], m.group(0))
                    rec = {"file": path, "line": no, "category": cat, "token": "line", "kind": kind,
                           "match": m.group(0), "text": lines[no].strip()[:200]}
                    (refs if kind else unclassified).append(rec)
    for r in unclassified:
        r.setdefault("why", "no rule classifies this hit")
    return {"pattern": pattern.pattern, "stems": stems, "grep_lines": len(grep), "grep_files": len(by_file),
            "references": refs, "unclassified": unclassified, "mismatch": mismatch}


def archived_refs(root, files):
    """Every line naming Archived outside the removal group (the second grep of brief §1.6)."""
    pattern = re.compile(r"\bArchived\b")
    out = []
    for (path, no), text in sorted(grep_hits(root, files, pattern).items()):
        if in_removed(path):
            continue
        out.append({"file": path, "line": no, "category": category(path), "text": text.strip()[:200]})
    return out


# ---------------------------------------------------------------------------------------------- plan

def build_plan(root):
    root = Path(root).resolve()
    files = tracked(root)
    mods = modules(root, files)
    stems = {}
    for m in mods:
        stems[m["stem"]] = None if m["kind"] == "keep" else m["folder"]
    data_entries, moves, data = {}, [], []
    eol_info = {}
    if is_git(root):
        for raw in git(root, "ls-files", "--eol", "--", *FOLDERS).splitlines():
            info, path = raw.split("\t", 1)
            eol_info[path] = info.split()[0]
    for folder, target in FOLDERS.items():
        entries = {}
        for p in files:
            if not p.startswith(folder + "/") or in_removed(p):
                continue
            rest = p[len(folder) + 1:]
            if "/" not in rest and rest.endswith(".py"):
                continue
            entries.setdefault(rest.split("/", 1)[0], []).append(p)
        data_entries[folder] = sorted(entries)
        for entry in sorted(entries):
            tally = {}
            for p in entries[entry]:
                key = eol_info.get(p, "?")
                tally[key] = tally.get(key, 0) + 1
            data.append({"path": folder + "/" + entry, "target": target + "/" + entry, "files": len(entries[entry]),
                         "py": sum(p.endswith(".py") for p in entries[entry]), "eol": tally})
            moves.append(["git", "mv", folder + "/" + entry, target + "/" + entry])
    removals = []
    for r in REMOVE:
        group = [p for p in files if p == r or p.startswith(r + "/")]
        if group:
            tally = {}
            for p in group:
                tally[eol_info.get(p, "?")] = tally.get(eol_info.get(p, "?"), 0) + 1
            removals.append({"path": r, "files": len(group), "py": sum(p.endswith(".py") for p in group),
                             "init_py": sum(p.endswith("/__init__.py") for p in group), "eol": tally,
                             "command": ["git", "rm", "-r", "-q", r]})
    module_moves = [["git", "mv", m["path"], m["target"]] for m in mods if m["state"] == "pending"]
    rewrites, manual, blockers, checks = [], [], [], []
    for m in mods:
        if m["kind"] == "keep":
            continue
        text = (root / m["source"]).read_bytes().decode("utf-8")
        new, rw, man, blk = rewrite_module(text, m["folder"], stems, m["path"])
        rewrites += rw
        manual += man
        blockers += blk
        left = bare_sibling_imports(new, stems)
        try:
            compile(new, m["target"], "exec")
            compiles = True
        except SyntaxError:
            compiles = False
        checks.append({"module": m["target"], "compiles": compiles, "bare_imports_left": left})
    cfg_rw, cfg_blk, _ = config_rewrites(root, data_entries)
    rewrites += cfg_rw
    blockers += cfg_blk
    for folder in FOLDERS:
        for script in [p for p in files if p.startswith(folder + "/") and p.count("/") == 2 and p.endswith(".py")
                       and not in_removed(p)]:
            text = (root / script).read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(text)):
                names = ([node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else
                         [a.name for a in node.names] if isinstance(node, ast.Import) else [])
                if any(n.split(".")[0] in stems for n in names):
                    manual.append({"file": script, "line": node.lineno, "text": text.split("\n")[node.lineno - 1]
                                   .strip(), "why": "a data-folder script imports a moved module by bare name: "
                                                    "switch to the package import and put the repository root on "
                                                    "sys.path"})
    found = scan(root, files, mods, data_entries)
    stand_ins = [{"path": m["path"], "kind": m["kind"], "text": stand_in_text(m), "executable": m["executable"]}
                 for m in mods if m["kind"] != "keep"]
    new_files = {FOLDERS[f] + "/__init__.py": "" for f in FOLDERS}
    plan = {
        "version": 1,
        "targets": dict(FOLDERS),
        "module_list": sorted(m["path"] for m in mods),
        "modules": mods,
        "moves": module_moves + [mv for mv in moves if not (root / mv[3]).exists()],
        "data": data,
        "removals": removals,
        "new_files": new_files,
        "rewrites": rewrites,
        "rewrite_checks": checks,
        "stand_ins": stand_ins,
        "blockers": blockers,
        "manual": manual,
        "archived_references": archived_refs(root, files),
        **found,
    }
    plan["summary"] = summarize(plan)
    return plan


def summarize(plan):
    kinds = {}
    for r in plan["references"]:
        key = "%s/%s" % (r["category"], r["kind"])
        kinds[key] = kinds.get(key, 0) + 1
    return {
        "modules": len(plan["module_list"]),
        "pending": sum(m["state"] == "pending" for m in plan["modules"]),
        "moves": len(plan["moves"]),
        "rewrites": len(plan["rewrites"]),
        "stand_ins": len(plan["stand_ins"]),
        "references": len(plan["references"]),
        "reference_files": len({r["file"] for r in plan["references"]}),
        "unclassified": len(plan["unclassified"]),
        "mismatch": len(plan["mismatch"]),
        "blockers": len(plan["blockers"]),
        "manual": len(plan["manual"]),
        "grep_lines": plan["grep_lines"],
        "grep_files": plan["grep_files"],
        "modules_not_compiling": [c["module"] for c in plan["rewrite_checks"] if not c["compiles"]],
        "bare_imports_left": sum(len(c["bare_imports_left"]) for c in plan["rewrite_checks"]),
        "kinds": dict(sorted(kinds.items())),
    }


# ---------------------------------------------------------------------------------------------- outputs

def report_text(plan):
    s = plan["summary"]
    out = ["move_crystal_scripts dry run", ""]
    out += ["%-22s %s" % (k, v) for k, v in s.items() if k != "kinds"]
    out += ["", "references by category/kind:"] + ["  %-34s %d" % kv for kv in s["kinds"].items()]
    out += ["", "moves (%d):" % len(plan["moves"])] + ["  " + " ".join(mv) for mv in plan["moves"]]
    out += ["", "removals:"] + ["  %s (%d files)" % (" ".join(r["command"]), r["files"]) for r in plan["removals"]]
    out += ["", "rewrites (%d):" % len(plan["rewrites"])]
    out += ["  %s:%d [%s]\n      %s\n   -> %s" % (r["file"], r["line"], r["kind"], r["old"], r["new"])
            for r in plan["rewrites"]]
    out += ["", "stand-ins (%d):" % len(plan["stand_ins"])] + ["  %s (%s)" % (x["path"], x["kind"])
                                                              for x in plan["stand_ins"]]
    for key in ("blockers", "manual", "unclassified", "mismatch"):
        out += ["", "%s (%d):" % (key, len(plan[key]))]
        out += ["  %s:%d %s :: %s" % (r["file"], r["line"], r.get("why", ""), r.get("text", "")) for r in plan[key]]
    return "\n".join(out) + "\n"


def write_outputs(plan, out, root):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                   encoding="utf-8")
    (out / "report.txt").write_text(report_text(plan), encoding="utf-8")
    (out / "inventory.md").write_text(inventory_markdown(plan, root), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- apply

def apply(root, plan, allow_blockers=False):
    root = Path(root).resolve()
    if not is_git(root):
        raise Refused("--apply needs a git work tree (it runs git mv)")
    if git(root, "status", "--porcelain", "--untracked-files=no").strip():
        raise Refused("--apply needs a tree without tracked changes (commit or stash first)")
    if plan["blockers"] and not allow_blockers:
        raise Refused("the plan has %d blockers (see report.txt); resolve them or pass --allow-blockers"
                      % len(plan["blockers"]))
    if plan["unclassified"]:
        raise Refused("the plan has %d unclassified hits" % len(plan["unclassified"]))
    for path, text in plan["new_files"].items():
        p = root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(text, encoding="utf-8")
            git(root, "add", path)
    for mv in plan["moves"]:
        (root / mv[3]).parent.mkdir(parents=True, exist_ok=True)
        git(root, *mv[1:])
    for r in plan["removals"]:
        if (root / r["path"]).exists():
            git(root, *r["command"][1:])
    stems = {m["stem"]: (None if m["kind"] == "keep" else m["folder"]) for m in plan["modules"]}
    for m in plan["modules"]:
        if m["kind"] == "keep":
            continue
        target = root / m["target"]
        text = target.read_bytes().decode("utf-8")
        new = rewrite_module(text, m["folder"], stems, m["target"])[0]
        if new != text:
            target.write_bytes(new.encode("utf-8"))
    _, _, cfg = config_rewrites(root, {f: [d["path"].split("/", 1)[1] for d in plan["data"]
                                           if d["path"].startswith(f + "/")] for f in FOLDERS})
    if cfg is not None and cfg != (root / "mace_config.py").read_text(encoding="utf-8"):
        (root / "mace_config.py").write_bytes(cfg.encode("utf-8"))
    for s in plan["stand_ins"]:
        p = root / s["path"]
        if not p.is_file() or p.read_text(encoding="utf-8") != s["text"]:
            p.write_bytes(s["text"].encode("utf-8"))
        mode = p.stat().st_mode
        p.chmod(mode | 0o111 if s["executable"] else mode & ~0o111)
        git(root, "add", s["path"])
        git(root, "update-index", "--chmod=%sx" % ("+" if s["executable"] else "-"), s["path"])
    git(root, "add", "-u")


# ---------------------------------------------------------------------------------------------- inventory

def _md_escape(s):
    return s.replace("|", "\\|")


def _owner(r, split):
    f, k = r["file"], r["kind"]
    if r["category"] in ("moved", "moved-data", "removed") or f == "mace_config.py":
        return "P3M-A"
    if k in BREAKS_AT_MOVE:
        return "P3M-A (breaks at the move)"
    if k not in FUNCTIONAL:
        return "-"
    if f == "tests/test_no_cross_contamination.py":
        return "P3M-B (rule 6, W20)"
    if r["category"] == "test":
        return W18_W19_TESTS.get(f) or split.get(f, "-")
    if r["category"] in ("product", "gui-js"):
        return "P3M-B"
    return "-"


def test_split(plan):
    files = sorted({r["file"] for r in plan["references"] if r["category"] == "test" and r["kind"] in FUNCTIONAL
                    and r["file"] != "tests/test_no_cross_contamination.py"})
    mine = [f for f in files if f not in W18_W19_TESTS]
    half = (len(mine) + 1) // 2
    split = {f: "P3M-C1" for f in mine[:half]}
    split.update({f: "P3M-C2" for f in mine[half:]})
    return split, [f for f in files if f in W18_W19_TESTS]


def _private_and_patches(plan, root=REPO):
    """Per module: private names the tests import or read, and monkeypatch/patch targets."""
    stems = set(plan["stems"])
    private, patches = {}, {}
    for f in sorted({r["file"] for r in plan["references"] if r["category"] == "test" and is_python(r["file"])}):
        try:
            tree = ast.parse((Path(root) / f).read_text(encoding="utf-8"))
        except (SyntaxError, OSError, UnicodeDecodeError):
            continue
        alias = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    base = a.name.split(".")[-1]
                    if base in stems:
                        alias[a.asname or a.name.split(".")[0]] = base
            elif isinstance(node, ast.ImportFrom) and node.module:
                base = node.module.split(".")[-1]
                if base in stems:
                    for a in node.names:
                        if a.name.startswith("_") and not a.name.startswith("__"):
                            private.setdefault(base, set()).add(a.name)
                elif node.module.split(".")[0] in FOLDERS:
                    for a in node.names:
                        if a.name in stems:
                            alias[a.asname or a.name] = a.name
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                for c in ast.walk(node.value):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value.split(".")[-1] in stems:
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                alias[t.id] = c.value.split(".")[-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias \
                    and node.attr.startswith("_") and not node.attr.startswith("__"):
                private.setdefault(alias[node.value.id], set()).add(node.attr)
            if isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if not re.search(r"(?:^|\.)(setattr|patch|object|delattr|setitem)$", fn) or not node.args:
                    continue
                a0 = node.args[0]
                if isinstance(a0, ast.Name) and a0.id in alias and len(node.args) > 1 \
                        and isinstance(node.args[1], ast.Constant):
                    patches.setdefault(alias[a0.id], set()).add("%s (object) %s" % (node.args[1].value, f))
                elif isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    head = a0.value.split(".")
                    hit = [h for h in head if h in stems]
                    if hit:
                        patches.setdefault(hit[-1], set()).add("%s (string) %s" % (a0.value, f))
    return ({k: sorted(v) for k, v in sorted(private.items())},
            {k: sorted(v) for k, v in sorted(patches.items())})


def inventory_markdown(plan, root=REPO):
    s = plan["summary"]
    split, excluded = test_split(plan)
    refs = plan["references"]
    o = ["## Generated by `tests/tools/move_crystal_scripts.py --dry-run` (regenerate; do not edit by hand)", ""]
    o += ["Summary: %d modules (%d pending), %d moves, %d rewrites, %d stand-ins; %d grep lines in %d files; "
          "%d references; **%d unclassified**; %d blockers; %d manual." % (
              s["modules"], s["pending"], s["moves"], s["rewrites"], s["stand_ins"], s["grep_lines"],
              s["grep_files"], s["references"], s["unclassified"], s["blockers"], s["manual"]), ""]
    o += ["### G1. Modules (target, entry or library, line ending)", "",
          "| Old path | Target | Kind | EOL | Lines | imports `_mace_path` |", "|---|---|---|---|---|---|"]
    o += ["| `%s` | `%s` | %s | %s | %d | %s |" % (m["path"], m["target"] or "stays (both folders)", m["kind"],
                                                  m["eol"], m["lines"], "yes" if m["imports_mace_path"] else "")
          for m in plan["modules"]]
    o += ["", "### G2. Data moves and the removal group", "", "| Entry | Target | Files | .py | Index EOL |",
          "|---|---|---|---|---|"]
    o += ["| `%s` | `%s` | %d | %d | %s |" % (d["path"], d["target"], d["files"], d["py"],
                                            ", ".join("%s %d" % kv for kv in sorted(d["eol"].items())))
          for d in plan["data"]]
    o += ["| `%s` | **removed** (`git rm`) | %d | %d (%d `__init__.py`) | %s |" % (
        r["path"], r["files"], r["py"], r["init_py"], ", ".join("%s %d" % kv for kv in sorted(r["eol"].items())))
        for r in plan["removals"]]
    o += ["", "### G3. Rewrites inside the moved modules and mace_config.py (P3M-A, by the codemod)", "",
          "Bare and dotted sibling imports (top-level and function-local), sys.path lines, path strings. Line numbers "
          "are kept (a dropped line becomes an empty line).", ""]
    o += ["- `%s:%d` [%s]: `%s` → `%s`" % (r["file"], r["line"], r["kind"], _md_escape(r["old"]),
                                          _md_escape(r["new"] or "(empty line)")) for r in plan["rewrites"]]
    o += ["", "### G4. Blockers (need a decision before `--apply`)", ""]
    o += ["- `%s:%d`: %s. `%s`" % (r["file"], r["line"], r["why"], _md_escape(r["text"])) for r in plan["blockers"]] \
        or ["none"]
    o += ["", "### G5. Manual edits for P3M-A (not done by the codemod)", ""]
    o += ["- `%s:%d`: %s. `%s`" % (r["file"], r["line"], r["why"], _md_escape(r["text"])) for r in plan["manual"]] \
        or ["none"]
    o += ["", "### G6. References that break at the move (no stand-in covers them; P3M-A keeps them green)", ""]
    o += ["- `%s:%d` [%s/%s]: `%s`" % (r["file"], r["line"], r["category"], r["kind"], _md_escape(r["text"]))
          for r in refs if r["kind"] in BREAKS_AT_MOVE and r["category"] not in ("moved", "moved-data")]
    o += ["", "### G7. `Crystal_d3/Archived` references (second grep, `\\bArchived\\b`)", ""]
    o += ["- `%s:%d` [%s]: `%s`" % (r["file"], r["line"], r["category"], _md_escape(r["text"]))
          for r in plan["archived_references"]]
    o += ["", "### G8. By-name module references (dynamic loads, module-name strings, code strings)", ""]
    for kind in ("dynamic-load", "module-name", "code-string"):
        sel = [r for r in refs if r["kind"] == kind]
        o += ["- **%s** (%d): " % (kind, len(sel)) + "; ".join(
            "`%s:%d` %s" % (r["file"], r["line"], r["match"]) for r in sel)]
    o += ["", "### G9. Path strings and sys.path lines per file (product and tests; owner)", ""]
    per = {}
    for r in refs:
        if r["kind"] in ("syspath", "folder-path", "script-path", "data-path", "source-read", "archived",
                         "shell-path") and r["category"] not in ("moved", "moved-data"):
            per.setdefault(r["file"], []).append(r)
    for f in sorted(per):
        o += ["- `%s` (%s): " % (f, _owner(per[f][0], split)) + "; ".join(
            ":%d %s" % (r["line"], r["kind"]) for r in per[f])]
    o += ["", "### G10. Private names the tests import or read, per module", ""]
    private, patches = _private_and_patches(plan, root)
    o += ["- `%s`: %s" % (k, ", ".join("`%s`" % n for n in v)) for k, v in private.items()] or ["none"]
    o += ["", "### G11. monkeypatch/patch targets per module (object and string form)", ""]
    o += ["- `%s` (%d): %s" % (k, len(v), "; ".join(v)) for k, v in patches.items()] or ["none"]
    o += ["", "### G12. Test files with a functional reference: P3M-C1 / P3M-C2 halves (regenerated by INT-W15)", ""]
    c1 = sorted(f for f, w in split.items() if w == "P3M-C1")
    c2 = sorted(f for f, w in split.items() if w == "P3M-C2")
    o += ["**P3M-C1 (W18, %d files):** " % len(c1) + ", ".join("`%s`" % f for f in c1), "",
          "**P3M-C2 (W19, %d files):** " % len(c2) + ", ".join("`%s`" % f for f in c2), "",
          "**Left to their W18/W19 owner (%d):** " % len(excluded) + (", ".join(
              "`%s` (%s)" % (f, W18_W19_TESTS[f]) for f in excluded) or "none"), "",
          "**P3M-B:** `tests/test_no_cross_contamination.py` (rule 6 prefixes). Test files with text-only mentions: %d."
          % len({r["file"] for r in refs if r["category"] == "test"} - set(split) - set(excluded)
                - {"tests/test_no_cross_contamination.py"})]
    o += ["", "### G13. P3M-B product list (functional references outside the moved folders)", ""]
    prod = {}
    for r in refs:
        if r["category"] in ("product", "gui-js") and r["kind"] in FUNCTIONAL + ("shell-path",) \
                and r["file"] != "mace_config.py":
            prod.setdefault(r["file"], set()).add(r["kind"])
    o += ["- `%s`: %s" % (f, ", ".join(sorted(k))) for f, k in sorted(prod.items())]
    o += ["", "### G14. Reference counts by category/kind", ""]
    o += ["- %s: %d" % kv for kv in s["kinds"].items()]
    return "\n".join(o) + "\n"


# ---------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the default: write the plan, change nothing")
    mode.add_argument("--apply", action="store_true", help="P3M-A only: do the move")
    ap.add_argument("--i-am-p3m-a", action="store_true", help="required with --apply")
    ap.add_argument("--allow-blockers", action="store_true", help="apply although the plan lists blockers")
    ap.add_argument("--out", help="folder for plan.json, report.txt, inventory.md (required for a dry run)")
    ap.add_argument("--root", default=str(REPO), help="the checkout (default: this one)")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        if args.apply and not args.i_am_p3m_a:
            raise Refused("--apply is P3M-A's (W16): pass --i-am-p3m-a")
        if not args.apply and not args.out:
            raise Refused("give --out DIR for the dry run")
        plan = build_plan(root)
        if args.out:
            write_outputs(plan, args.out, root)
        if args.apply:
            apply(root, plan, args.allow_blockers)
            print("applied: %d moves, %d stand-ins" % (len(plan["moves"]), len(plan["stand_ins"])))
            return 0
    except Refused as exc:
        print("refused: %s" % exc, file=sys.stderr)
        return 2
    s = plan["summary"]
    print("modules %d, moves %d, rewrites %d, references %d, unclassified %d, mismatch %d, blockers %d, manual %d"
          % (s["modules"], s["moves"], s["rewrites"], s["references"], s["unclassified"], s["mismatch"],
             s["blockers"], s["manual"]))
    return 1 if plan["unclassified"] or plan["mismatch"] else 0


if __name__ == "__main__":
    sys.exit(main())
