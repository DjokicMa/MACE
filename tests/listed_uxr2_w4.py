"""Case adapters of the listed changes of the UI/UX step's wave 4 (tests/data/listed_changes/*.json, "call").

    mcp_call        the real ``mace mcp`` over stdio (builtin transport) in a folder holding NaCl.cif: one tool
                    call; its error flag, the named keys of its structured answer and the start of its text
                    (needs: the modules the tool reads structures with; without one the case skips)
    export_gap      the named outputs of the example suite extracted into a new materials.db through mace_cli, then
                    ``mace database --action export`` of ``band_gap``: each material's exported value
"""
import csv
import lzma
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MACE_CLI = REPO_ROOT / "mace_cli"


def mcp_call(text, arguments=None, keys=(), prefix=0, needs=()):
    import pytest
    for mod in needs:      # a tool that reads structures through it (CI 3.11 has no ASE)
        pytest.importorskip(mod, reason=f'{text} reads the structure with {mod}')
    import test_mcp_server as M
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        (root / "NaCl.cif").write_text(M.NACL_CIF)
        client = M.Client(root, "--transport", "builtin")
        client.initialize()
        try:
            r = client.call(text, arguments or {})
        finally:
            client.close()
    sc = r.get("structuredContent") or {}
    got = {"isError": bool(r.get("isError")), "keys": {k: sc.get(k) for k in keys}}
    if prefix:
        got["text"] = (r.get("content") or [{}])[0].get("text", "")[:prefix]
    return got


def export_gap(text, copy=(), digits=4):
    from listed_uxr2_w2 import _env
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        for item in copy:
            src, dst = REPO_ROOT / item[0], work / item[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = src.read_bytes()
            if src.name.endswith(".xz") and not dst.name.endswith(".xz"):
                data = lzma.decompress(data)
            dst.write_bytes(data)
        env = _env(tmp)
        db = work / "materials.db"
        for args in (("analyze", "--extract-properties", str(work), "--db-path", str(db), "--register"),
                     ("database", "--action", "export", "--format", "csv", "--include-property", "band_gap",
                      "--output", str(Path(tmp) / "gap.csv"), "--db-path", str(db))):
            p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=tmp, env=env,
                               capture_output=True, text=True, timeout=900)
            if p.returncode != 0:
                return {"exit": p.returncode, "tail": (p.stdout + p.stderr)[-300:]}
        with open(Path(tmp) / "gap.csv", encoding="utf-8") as f:
            cells = {r["material_id"]: r.get("band_gap") for r in csv.DictReader(f)}
    want = text.split()
    return {m: (round(float(cells[m]), digits) if cells.get(m) not in (None, "") else None) for m in want}
