"""Adapter for the listed pins of UXR2 wave 6 (NAMES-d1a's S-64, S-61, S-67, S-56; NAMES-c1b's S-58 and S-56's case
clause; UXR2-p3's S-53; UXR2-t1's S-19, S-20a, S-21, S-38).

steps(text, then=(), copy=(), write=None, sub=(), database=False, look=(), glob=None, grep=None, rows=()): ``text``
and each command of ``then`` are `mace` command lines run through mace_cli one after another in one empty folder;
``copy`` lists [repo file, name in the folder] pairs (an ``.xz`` source is unpacked), ``write`` maps names to texts,
``sub`` lists [name, old, new] replacements made after the copies, ``database`` makes an empty materials.db first and
``rows`` stores [material, formula, property, value, unit] rows in it (each material made once). Returns
{"exit": the status of each command, "seen": whether each of ``look`` is in the output of any, "files": the sorted
folder-relative paths matching ``glob``, "grep": the matches of the regular expression ``grep`` in each of those
files (one group)}.

same(text, copy=(), source=None, name=None): ``text`` run as in steps; returns {"exit", "same": whether the file
``name`` is byte-equal to the repo file ``source`` afterwards}.

tracked(text, steps): tests/test_names_join_routes.py's Folder on the ``mace submit --track`` route (fake SLURM):
each step [repo deck, path in the folder, repo output or None] is recorded in order (with the output its job ends
with); ``text`` names the case. Returns {"ids": {path: material}, "notes": the lines that name a material a run was
recorded as}.

cif_export(text, mode="p1"): the real `mace gui` over a folder holding the structure ``text`` (repo path) under
structures/; the server's CIF export of it (``mode`` p1 or symmetrized). Returns {"block": the data_ line,
"labels": the _atom_site_label column}.
"""
import lzma
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MACE_CLI = REPO_ROOT / "mace_cli"


def _env(tmp):
    from helpers import mace_env
    sys_tmp = Path(tmp) / "systmp"
    sys_tmp.mkdir(exist_ok=True)
    return mace_env(Path(tmp) / "env", MACE_FOLDER_SETTINGS="none", MACE_SITE_CONFIG=str(Path(tmp) / "site.toml"),
                    TMPDIR=str(sys_tmp))


def _put(work, copy, write, sub):
    for item in copy:
        src, dst = REPO_ROOT / item[0], work / item[1]
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if src.name.endswith(".xz") and not dst.name.endswith(".xz"):
            data = lzma.decompress(data)
        dst.write_bytes(data)
    for name, body in (write or {}).items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(body, encoding="utf-8")
    for name, old, new in sub:
        text = (work / name).read_text()
        if old not in text:
            raise ValueError(f"{name}: {old!r} not found")
        (work / name).write_text(text.replace(old, new))


def steps(text, then=(), copy=(), write=None, sub=(), database=False, look=(), glob=None, grep=None, rows=()):
    import pytest
    pytest.importorskip("ase", reason="the CRYSTAL converters read structures with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        _put(work, copy, write, sub)
        if database or rows:
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from mace.database.materials import MaterialDatabase
            db = MaterialDatabase(str(work / "materials.db"))
            made = set()
            for material, formula, name, value, unit in rows:
                if material not in made:
                    db.create_material(material, formula)
                    made.add(material)
                db.store_material_property(material, name, value, property_unit=unit)
        said, codes = "", []
        for line in [text, *then]:
            p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *shlex.split(line)], cwd=str(work),
                               env=_env(tmp), capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
            codes.append(p.returncode)
            said += p.stdout + p.stderr
        result = {"exit": codes, "seen": [s in said for s in look]}
        if glob:
            found = sorted(q for q in work.glob(glob) if q.is_file())
            result["files"] = [q.relative_to(work).as_posix() for q in found]
            if grep:
                result["grep"] = {q.relative_to(work).as_posix(): re.findall(grep, q.read_text(errors="replace"))
                                  for q in found}
    return result


def same(text, copy=(), source=None, name=None):
    import pytest
    pytest.importorskip("ase", reason="the CRYSTAL converters read structures with ASE")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        _put(work, copy, None, ())
        p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *shlex.split(text)], cwd=str(work),
                           env=_env(tmp), capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
        target = work / name
        return {"exit": p.returncode,
                "same": target.is_file() and target.read_bytes() == (REPO_ROOT / source).read_bytes()}


def tracked(text, steps):
    import pytest
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    from test_names_join_routes import Folder, put
    with tempfile.TemporaryDirectory() as tmp:
        f = Folder(tmp, "submit")
        paths = []
        for deck, rel, out in steps:
            path = put(REPO_ROOT / deck, f.work / rel)
            f.record(path, None if out is None else put(REPO_ROOT / out, f.outputs / Path(out).name.replace(".xz", "")))
            paths.append(path)
        return {"ids": f.ids(*paths), "notes": f.notes()}


def cif_export(text, mode="p1"):
    import pytest
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    gui = str(REPO_ROOT / "tests" / "gui")
    if gui not in sys.path:
        sys.path.insert(0, gui)
    import guiharness as H
    import p4util as U
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root = tmp / "demo"
        (root / "structures").mkdir(parents=True)
        src = REPO_ROOT / text
        shutil.copy(src, root / "structures" / src.name)
        proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_TEST_HOOKS="1")
        try:
            st, _, body = U.req(base, "api/structure/export",
                                {"format": "cif", "cif_mode": mode, "source": {"path": "structures/" + src.name}})
        finally:
            proc.terminate()
            proc.wait(timeout=15)
        if st != 200:
            return {"status": st}
        cif = body if isinstance(body, str) else body.decode()
        lines = [ln.strip() for ln in (cif or "").splitlines()]
        block = next((ln for ln in lines if ln.startswith("data_")), None)
        labels = []
        if "_atom_site_label" in lines:
            i = lines.index("_atom_site_label")
            while lines[i - 1].startswith("_"):
                i -= 1
            head = []
            while lines[i].startswith("_"):
                head.append(lines[i])
                i += 1
            col = head.index("_atom_site_label")
            while i < len(lines) and lines[i] and not lines[i].startswith(("loop_", "_", "data_")):
                row = lines[i].split()
                if len(row) == len(head):
                    labels.append(row[col])
                i += 1
        return {"block": block, "labels": labels}
