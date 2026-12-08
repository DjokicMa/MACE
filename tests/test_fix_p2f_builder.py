"""The Builder's Packmol refusals on every surface and the work folder of every Builder context (REVIEW-P2-A minor 16,
nit 30).

Sources of the expected values (VERIFY_RULES V2):
- the texts: REVIEW-P2-A nit 30 ("the Supercell builder (Build › Supercell › Matrix, or mace build run
  cell.supercell)", "with matrix entries up to ±3"), typed here; the refusal the kind function gives in this process
  is the reference the CLI's stderr and MCP's answer must equal (one text on every surface, round 67);
- the work folders: minor 16 (the GUI pool worker's job folder, the CLI's current folder, MCP's served folder);
- R-1: ``mace.codes.base.lint_reason`` (CODES R-1), read, not copied;
- h-BN: a = 2.49485643 Å, B at (1/3, -1/3, 0), N at (-1/3, 1/3, 0) on 120° axes (``examples/suite/3-slab-2d/hBN/SP/
  hBN_sp.d12`` lines 4-7), as ``tests/test_bld_packing.py`` reads it.

Packmol itself never runs here: the refusals come before it, and the program the availability check looks for is a
stand-in script on PATH (``shutil.which`` is the check); a build through MCP stubs the Packmol call.
"""
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from mace.core.refusal import RefusedError
from mace.core.structure import Structure

from helpers import MACE_CLI, mace_env

SUPERCELL_TOOL = "the Supercell builder (Build › Supercell › Matrix, or mace build run cell.supercell)"


def _hbn():
    a = 2.49485643
    va, vb = (a, 0.0, 0.0), (-a / 2, a * math.sqrt(3) / 2, 0.0)
    pos = [(u * va[0] + v * vb[0], u * va[1] + v * vb[1], 0.0) for u, v in ((1 / 3, -1 / 3), (-1 / 3, 1 / 3))]
    return Structure.from_cell([5, 7], pos, [va, vb, None], pbc=(True, True, False))


def _square(a):
    return Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[a, 0.0, 0.0], [0.0, a, 0.0], None], pbc=(True, True, False))


def _oblique():
    """An oblique lattice (|a| = 3, |b| = 3.1, 77°): no rectangular supercell with entries up to ±3."""
    t = math.radians(77.0)
    return Structure.from_cell([6], [[0.0, 0.0, 0.0]], [[3.0, 0.0, 0.0], [3.1 * math.cos(t), 3.1 * math.sin(t), 0.0],
                                                       None], pbc=(True, True, False))


def _extxyz(path, s, box=15.0):
    """A 2D layer as the extended XYZ MACE's Builder writes for 2D results (pbc "T T F", a z box)."""
    a, b = s.lattice[0], s.lattice[1]
    lat = " ".join(str(x) for x in (*a, *b, 0.0, 0.0, box))
    sym = {5: "B", 6: "C", 7: "N"}
    lines = [str(len(s.numbers)), f'Lattice="{lat}" Properties=species:S:1:pos:R:3 pbc="T T F"']
    lines += [f"{sym[z]} {p[0]:.10f} {p[1]:.10f} {p[2] + box / 2:.10f}" for z, p in zip(s.numbers, s.positions)]
    Path(path).write_text("\n".join(lines) + "\n")
    return path


def _refusal(source):
    from mace.builder import packing
    with pytest.raises(RefusedError) as exc:
        packing.solvate_slab(source, {"solvate.guest": "O"}, seed=2)
    (r,) = exc.value.refusals
    return r


@pytest.fixture
def fake_packmol(tmp_path, monkeypatch):
    """A stand-in ``packmol`` on PATH for the availability check (the refusals come before it would run); the
    component cache is cleared before and after, so no other case sees it."""
    from mace.builder import deps
    folder = tmp_path / "bin"
    folder.mkdir()
    exe = folder / "packmol"
    exe.write_text("#!/bin/sh\nexit 3\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    path = str(folder) + os.pathsep + os.environ.get("PATH", "")
    monkeypatch.setenv("PATH", path)
    deps.reset()
    yield path
    deps.reset()


def test_supercell_refusal_texts_name_the_supercell_builder():
    """REVIEW-P2-A nit 30: the rectangular-cell, no-supercell and narrow-cell texts name the Supercell builder by
    its GUI path and its command, and each passes R-1."""
    pytest.importorskip("rdkit.Chem")
    from mace.builder import packing
    from mace.codes.base import lint_reason
    rect = _refusal(_hbn())
    assert rect.reason.startswith("Packmol needs a rectangular cell; make the supercell [[")
    assert rect.reason.endswith("] first with " + SUPERCELL_TOOL) and rect.axis == "source"
    none = _refusal(_oblique())
    assert none.reason == ("Packmol needs a rectangular cell, and no supercell with matrix entries up to ±3 is one; "
                           "make one with " + SUPERCELL_TOOL)
    narrow = _refusal(_square(3.0))
    assert narrow.reason.startswith("The cell is 3.0 Å across, one H2O needs ")
    assert narrow.reason.endswith("] first with " + SUPERCELL_TOOL)
    assert packing.SUPERCELL_TOOL == SUPERCELL_TOOL
    for r in (rect, none, narrow):
        assert lint_reason(r.reason) == [], r.reason


def test_supercell_refusals_read_the_same_on_the_cli_and_mcp(tmp_path, fake_packmol):
    """Round 67 (one text on every surface): ``mace build run pack.solvate_slab`` and MCP's builder_run of the kind
    print the kind's own refusal, word for word, for a hexagonal and a too-narrow layer."""
    pytest.importorskip("rdkit.Chem")
    pytest.importorskip("ase")
    from mace.builder import mcp
    from mace.mcp_server.context import ServerConfig, ToolContext, ToolError
    env = mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml"), MACE_CONFIG_DIR=str(tmp_path / "cfg"),
                   XDG_DATA_HOME=str(tmp_path / "xdgd"), PATH=fake_packmol)
    root = tmp_path / "served"
    root.mkdir()
    ctx = ToolContext(ServerConfig(root=root), confirmed=True)
    tool = mcp.builder_run
    for name, layer in (("hbn.extxyz", _hbn()), ("narrow.extxyz", _square(3.0))):
        want = _refusal(layer).reason
        assert want.endswith("] first with " + SUPERCELL_TOOL), want
        _extxyz(root / name, layer)
        proc = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", "run", "pack.solvate_slab",
                               "--input", name, "--seed", "2", "--no-input"], cwd=str(root), env=env,
                              capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
        assert proc.returncode == 2, (proc.stdout[-2000:], proc.stderr[-2000:])
        assert want in proc.stderr, (want, proc.stderr[-2000:])
        with pytest.raises(ToolError) as exc:
            tool(ctx, "pack.solvate_slab", settings={"seed": 2}, path=name)
        assert str(exc.value) == want


def test_each_context_carries_its_work_folder(tmp_path, monkeypatch):
    """REVIEW-P2-A minor 16: the CLI's context works in the current folder, the GUI pool worker's in the job's own
    folder (its payload's ``out``) or the folder ``mace gui`` runs in, and MCP's in the served folder."""
    from mace.builder.cli import CliCtx
    from mace.gui import pool_worker
    from mace.mcp_server.context import ServerConfig, ToolContext
    here = tmp_path / "here"
    job = tmp_path / "job"
    root = tmp_path / "served"
    for p in (here, job, root):
        p.mkdir()
    monkeypatch.chdir(here)
    assert Path(CliCtx().work_dir).resolve() == here.resolve()
    assert Path(ToolContext(ServerConfig(root=root)).work_dir) == root.resolve()
    seen = []
    monkeypatch.setitem(pool_worker.JOBS, "fix_p2f.probe", lambda ctx, **kw: seen.append(ctx.work_dir) or "done")
    assert pool_worker.run("fix_p2f.probe", {"out": str(job)}, -1) == "done"
    assert pool_worker.run("fix_p2f.probe", {}, -1) == "done"
    assert [Path(p).resolve() for p in seen] == [job.resolve(), here.resolve()]


def test_an_mcp_build_works_in_the_served_folder(tmp_path, monkeypatch, fake_packmol):
    """REVIEW-P2-A minor 16 through MCP: the tool passes its context to the build, so Packmol's folder (Packmol
    stubbed) is made in the served folder and removed, while the tool writes its result there."""
    pytest.importorskip("rdkit.Chem")
    pytest.importorskip("ase")
    from mace.builder import mcp, packing
    from mace.mcp_server.context import ServerConfig, ToolContext
    monkeypatch.setattr(packing, "_packmol", lambda title: "packmol")
    seen = []

    def run(exe, folder, ctx):
        folder = Path(folder)
        seen.append((folder, folder.is_dir()))
        rows = (folder / "guest.xyz").read_text().splitlines()[2:]
        out = [f"{r.split()[0]} {float(r.split()[1]) + 3.0 * k + 2.0:.6f} {float(r.split()[2]) + 6.0:.6f} "
               f"{float(r.split()[3]) + 6.0:.6f}" for k in range(3) for r in rows]
        (folder / "packed.xyz").write_text(f"{len(out)}\npacked\n" + "\n".join(out) + "\n")
        return 0, "Version 21.2.3\nSuccess!"
    monkeypatch.setattr(packing, "_run_packmol", run)
    root = tmp_path / "served"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    ctx = ToolContext(ServerConfig(root=root), confirmed=True)
    res = mcp.builder_run(ctx, "pack.box", settings={"box_guest": "O", "box_count": 3, "box_size": [12.0, 12.0, 12.0],
                                                     "seed": 1}, output="water.cif")
    assert "in a 12 × 12 × 12 Å box" in res["summary"] and (root / "water.cif").is_file()
    assert len(seen) == 1 and seen[0][0].parent == root.resolve() and seen[0][1] and not seen[0][0].exists()
    assert not [p.name for p in root.iterdir() if p.name.startswith(".mace-pack-")]
    assert not [p.name for p in tmp_path.iterdir() if p.name.startswith(".mace-pack-")]      # not the current folder
