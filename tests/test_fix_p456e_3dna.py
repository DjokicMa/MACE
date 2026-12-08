"""F456-146 part (1) (FIX-P456e): 3DNA's license row and install hint name the BSD-3-Clause release, and the build
record stores which 3DNA build ran (the version line of ``$X3DNA/config/version``). Part (2), Marcus's answer 13
"a": the forum's v2.4.8-2023nov10 build (CC-BY-NC-4.0) runs only after the dated academic acknowledgment (in this
test's scratch HOME, question 19 "19a"), and its record names that build like any other
(``tests/test_fix_p456e4_builder.py`` has the refusal and the tag).

Sources (VERIFY_RULES V2), read 2026-11-20 with a generic client:
- https://raw.githubusercontent.com/x3dna-dssr/x3dna-v2.4/v2.4.9/LICENSE and ``/v2.4.10/LICENSE`` (the same file,
  sha256 1222808c...49bc): first line "BSD 3-Clause License", "Copyright (c) 1999-2026, Xiang-Jun Lu and Wilma K.
  Olson"; the releases v2.4.9 (2026-10-21) and v2.4.10 (2026-11-01) of github.com/x3dna-dssr/x3dna-v2.4;
- the two tags' ``config/version``: "3DNA v2.4.9-2025dec09, created and maintained by ..." and
  "3DNA v2.4.10-2026nov01, created and maintained by ...";
- http://forum.x3dna.org/site-announcements/download-instructions/ (Last Edit: October 12, 2025): "3DNA
  v2.4.8-2023nov10 (with C source code, distributed under the CC-BY-NC-4.0 license; obsoleted by DSSR !)";
- v2.4.10 ``src/app_fncs.c`` ``get_3dna_version``: 3DNA reads the first line of ``$X3DNA/config/version`` that is
  not a comment, and ``src/fiber.c:969`` writes it into fiber's PDB.
3DNA is in no test environment: ``fiber`` is a stub that copies the recorded PDB of tests/test_bld_biobuild.py.
"""
import json
import os
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT

FIBER_PDB = REPO_ROOT / "tests" / "data" / "builder_bio" / "fiber_B-DNA_ACGT.pdb"
KIND = "bio.nucleic_3dna"
TITLE = "DNA or RNA helix (3DNA fiber)"
LICENSE = "BSD-3-Clause (3DNA v2.4.9 or later)"
SOURCE = "github.com/x3dna-dssr/x3dna-v2.4"
#: config/version's first line, by build: the version as the two tags' files and the forum page give it; the rest
#: stands for the files' "created and maintained by <the author's address>"
VERSION_LINES = {
    "3DNA v2.4.8-2023nov10": "3DNA v2.4.8-2023nov10, created and maintained by the 3DNA authors",
    "3DNA v2.4.9-2025dec09": "3DNA v2.4.9-2025dec09, created and maintained by the 3DNA authors",
    "3DNA v2.4.10-2026nov01": "3DNA v2.4.10-2026nov01, created and maintained by the 3DNA authors",
}


def _stub(folder):
    """A stand-in ``fiber`` on PATH that writes the recorded PDB to its last argument."""
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "fiber"
    f.write_text(f'#!/bin/sh\nfor a in "$@"; do last="$a"; done\ncp "{FIBER_PDB}" "$last"\n')
    f.chmod(0o755)
    return folder


def _x3dna(root, line, comment=True):
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "version").write_text(("# the 3DNA version file\n\n" if comment else "") + line + "\n")
    return root


def test_the_license_row_names_the_bsd_release():
    from mace.builder import licenses
    c = licenses.COMPONENTS["3dna"]
    assert c.license == LICENSE
    assert (c.verdict, c.commercial, c.source) == ("default", True, "user")        # ruling C4, unchanged
    assert c.url == "https://" + SOURCE


def test_the_hint_names_the_release_its_license_and_its_source():
    from mace.builder import deps
    hint = deps.COMPONENTS["3dna"].hint
    assert hint == f"install 3DNA v2.4.9 or later, BSD-3-Clause, from {SOURCE}"
    assert "x3dna.org" not in hint and "v2.x" not in hint


def _env(tmp_path, path, x3dna=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "X3DNA")}
    env.update(PYTHONPATH=str(REPO_ROOT), PATH=path, HOME=str(tmp_path / "home"),
               XDG_CONFIG_HOME=str(tmp_path / "xdgc"), XDG_DATA_HOME=str(tmp_path / "xdgd"),
               MACE_CONFIG_DIR=str(tmp_path / "macecfg"))
    if x3dna is not None:
        env["X3DNA"] = str(x3dna)
    return env


def _cli(tmp_path, env, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "build", *args], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)


def test_the_cli_refusal_without_fiber_names_the_bsd_release(tmp_path):
    from mace.builder import deps
    bare = tmp_path / "bare"
    bare.mkdir()
    path = os.pathsep.join([str(bare), os.path.dirname(sys.executable), "/usr/bin", "/bin"])
    r = _cli(tmp_path, _env(tmp_path, path), "run", KIND, "--fiber-sequence", "ACGT", "--no-input")
    assert r.returncode != 0
    want = deps.MISSING_PROGRAM.format(kind=TITLE, program="fiber",
                                       hint=f"install 3DNA v2.4.9 or later, BSD-3-Clause, from {SOURCE}")
    assert want in r.stdout + r.stderr, r.stdout + r.stderr


def test_the_manifest_component_row_shows_the_license(tmp_path):
    path = os.pathsep.join([str(_stub(tmp_path / "bin")), os.path.dirname(sys.executable), "/usr/bin", "/bin"])
    r = _cli(tmp_path, _env(tmp_path, path), "list", "--json")
    assert r.returncode == 0, r.stderr
    kinds = {k["id"]: k for k in json.loads(r.stdout)["kinds"]}
    row = next(c for c in kinds[KIND]["components"] if c["name"] == "3dna")
    assert (row["license"], row["verdict"], row["ok"]) == (LICENSE, "default", True)


@pytest.mark.parametrize("version", list(VERSION_LINES))
def test_the_record_stores_which_3dna_build_ran(tmp_path, version):
    pytest.importorskip("ase", reason="the CLI writes the built helix with ase")
    path = os.pathsep.join([str(_stub(tmp_path / "bin")), os.path.dirname(sys.executable), "/usr/bin", "/bin"])
    root = _x3dna(tmp_path / "x3dna", VERSION_LINES[version])
    if version.startswith("3DNA v2.4.8"):                   # academic-only: the acknowledgment first (answer 13 "a")
        ack = _cli(tmp_path, _env(tmp_path, path, root), "setup", "3dna-nc", "--accept-academic-license", "--yes")
        assert ack.returncode == 0, ack.stdout + ack.stderr
    r = _cli(tmp_path, _env(tmp_path, path, root), "run", KIND, "--fiber-sequence", "ACGT", "--no-input",
             "--out", "helix.extxyz")
    assert r.returncode == 0, r.stdout + r.stderr
    from mace.builder import record
    rec = record.read_sidecar(tmp_path / "helix.build.json")
    assert rec.recipe_dict()["components"]["3dna"] == version


def test_without_x3dna_or_its_file_the_build_is_unknown(tmp_path, monkeypatch):
    from mace.builder import deps, record
    monkeypatch.setenv("PATH", str(_stub(tmp_path / "bin")) + os.pathsep + os.environ["PATH"])
    monkeypatch.delenv("X3DNA", raising=False)
    deps.reset()
    assert record.component_version("3dna") == "unknown"
    monkeypatch.setenv("X3DNA", str(tmp_path / "nothing-here"))
    assert record.component_version("3dna") == "unknown"
    monkeypatch.setenv("X3DNA", str(_x3dna(tmp_path / "x3", "3DNA v2.4.10-2026nov01, by ...", comment=False)))
    assert record.component_version("3dna") == "3DNA v2.4.10-2026nov01"
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))                     # no fiber: nothing ran
    assert record.component_version("3dna") == "unknown"
    deps.reset()
