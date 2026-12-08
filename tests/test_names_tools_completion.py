"""mace completion and outputs that share a name (S-66).

--organize never moves a file onto a different file of the same name in
sorted/: the run is left where it is and listed. A file of equal bytes is
already there, so the source is removed as moved. With -r, outputs of one
name in different folders are listed with their folders, and each is read at
its own path.
"""
import lzma
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MACE_CLI = REPO / "mace_cli"
DIA = REPO / "examples" / "suite" / "2-dense-3d" / "diamond"


def _sp_text():
    with lzma.open(DIA / "SP" / "diamond_sp.out.xz") as fh:
        return fh.read()


def _env():
    env = dict(os.environ)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME"):
        env.pop(k, None)
    env["MACE_FOLDER_SETTINGS"] = "none"
    return env


def _completion(cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "completion", *args],
                          cwd=cwd, capture_output=True, text=True, timeout=180, env=_env())


def test_a_second_output_of_one_name_is_not_moved_onto_the_first(tmp_path):
    first = _sp_text()
    (tmp_path / "NiO.out").write_bytes(first)
    r = _completion(tmp_path, "--organize")
    assert r.returncode == 0, r.stdout + r.stderr
    kept = tmp_path / "sorted" / "completesp" / "NiO.out"
    assert kept.read_bytes() == first

    second = first + b"\n second run of the same name\n"
    (tmp_path / "NiO.out").write_bytes(second)
    r = _completion(tmp_path, "--organize")
    assert r.returncode == 0, r.stdout + r.stderr
    assert kept.read_bytes() == first                        # the first survives
    assert (tmp_path / "NiO.out").read_bytes() == second     # the second is left where it was
    assert "NiO: not moved, sorted/completesp/NiO.out is another file of that name" in r.stdout
    assert "Moved 0 file(s) to sorted/" in r.stdout
    assert "Not moved: 1 calculation (listed above)" in r.stdout


def test_an_output_of_equal_bytes_is_taken_as_moved(tmp_path):
    first = _sp_text()
    (tmp_path / "NiO.out").write_bytes(first)
    assert _completion(tmp_path, "--organize").returncode == 0
    (tmp_path / "NiO.out").write_bytes(first)
    r = _completion(tmp_path, "--organize")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / "NiO.out").exists()
    assert (tmp_path / "sorted" / "completesp" / "NiO.out").read_bytes() == first
    assert "Moved 1 file(s) to sorted/" in r.stdout
    assert "not moved" not in r.stdout.lower()


def _blocks(text):
    detail = text.split("DETAILED FILE LISTINGS", 1)[1]
    return [b.strip().splitlines() for b in detail.split("\n\n") if "•" in b]


def test_recursive_lists_two_outputs_of_one_name_with_their_folders(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "B").mkdir()
    (tmp_path / "A" / "NiO.out").write_text(" CRYSTAL23\nmace run: STOPPED DUE TO TIME LIMIT\n")
    (tmp_path / "B" / "NiO.out").write_bytes(_sp_text())
    r = _completion(tmp_path, "-r", "--detailed")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [line.strip() for line in r.stdout.splitlines() if "•" in line]
    assert sorted(rows) == ["• A/NiO", "• B/NiO"]
    failed = [b for b in _blocks(r.stdout) if any("• A/NiO" in line for line in b)]
    assert len(failed) == 1 and failed[0][0].startswith("TIME"), failed
    assert not any("• B/NiO" in line for line in failed[0])


def test_recursive_listing_of_names_of_their_own_is_unchanged(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "NiO.out").write_bytes(_sp_text())
    (tmp_path / "MgO.out").write_bytes(_sp_text())
    r = _completion(tmp_path, "-r", "--detailed")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = sorted(line.strip() for line in r.stdout.splitlines() if "•" in line)
    assert rows == ["• MgO", "• NiO"]


def test_the_zombie_check_reads_each_outputs_own_path(tmp_path, monkeypatch):
    from mace.codes.crystal import classify
    (tmp_path / "A").mkdir()
    (tmp_path / "B").mkdir()
    (tmp_path / "A" / "NiO.out").write_text(" CRYSTAL23\nmace run: STOPPED DUE TO TIME LIMIT\n")
    (tmp_path / "B" / "NiO.out").write_bytes(_sp_text())
    monkeypatch.chdir(tmp_path)
    buckets, paths = classify.scan_directory(".", recursive=True)
    read = []
    monkeypatch.setattr(classify, "get_running_jobs", lambda: {"1"})
    monkeypatch.setattr(classify, "find_slurm_job_id", lambda p: read.append(Path(p).as_posix()) or None)
    classify.detect_zombie_jobs(buckets, paths)
    assert sorted(read) == ["A/NiO.out", "B/NiO.out"]
