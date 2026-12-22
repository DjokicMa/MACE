"""An empty PYTHONPATH entry (a ":" at an end, as setup_mace.py once wrote it) is the folder at hand to Python, ahead
of its own library: MACE's programs drop it before they import anything, and the setup line has none."""
import ast
import os
import pty
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT

PLANTED = ("argparse", "json", "shutil", "sqlite3", "pathlib", "subprocess", "typing", "importlib", "runpy", "time",
           "platform", "tempfile", "logging")
OLD = 'export PYTHONPATH="$MACE_HOME:$PYTHONPATH"'
NEW = 'export PYTHONPATH="$MACE_HOME${PYTHONPATH:+:$PYTHONPATH}"'
# started with nothing of MACE before them, by: the user, an MCP client, the drain job, the GUI's SLURM session (mace_cli);
# a job script (manager.py); the user, for the converters (_mace_path.py). MACE starts every other file.
FIRST = ("mace_cli", "mace/queue/manager.py", "Crystal_d12/_mace_path.py", "Crystal_d3/_mace_path.py")


def environment(folder, value):
    home = folder.parent / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MACE_", "PYTHON", "XDG_", "SLURM"))}
    env.update(HOME=str(home), PYTHONPATH=value, MACE_SITE_CONFIG="none", MACE_NO_BANNER="1",
               MACE_QUEUE_STATE_DIR=str(folder.parent / "state"), PATH="/usr/bin:/bin")
    return env


def run(folder, argv, value):
    p = subprocess.run([sys.executable, *map(str, argv)], cwd=str(folder), env=environment(folder, value),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    ran = folder.parent / "ran"
    return p, ran.read_text() if ran.exists() else ""


def plant(folder):
    """Put a harmless dummy of each PLANTED name in folder; each notes that it was imported. A name that the
    interpreter imports at its own start (``python -c pass``: a .pth file of its site-packages can import importlib)
    is taken out again and returned: that is over before the first line of any program, so MACE cannot prevent it."""
    folder.mkdir()
    for m in PLANTED:
        (folder / f"{m}.py").write_text(f"open({str(folder.parent / 'ran')!r}, 'a').write('{m} ')\n")
    own = set()
    while True:                         # again without them: a dummy can end the start's other imports
        _, ran = run(folder, ["-c", "pass"], f"{REPO_ROOT}:")
        if not ran:
            return own
        (folder.parent / "ran").unlink()
        for m in set(ran.split()):
            (folder / f"{m}.py").unlink()
            own.add(m)


@pytest.fixture
def folder(tmp_path):
    """A project folder with a dummy of each PLANTED name that the interpreter does not import by itself."""
    own = plant(tmp_path / "proj")
    assert "argparse" not in own and len(own) < len(PLANTED) / 2, f"too few names left to test MACE with: {own}"
    return tmp_path / "proj"


def test_every_name_is_planted(tmp_path):
    own = plant(tmp_path / "proj")
    if own:
        pytest.skip(f"left out of the tests here: {', '.join(sorted(own))}: {sys.executable} imports it at its own "
                    "start (a .pth file in its site-packages), before any line of MACE")


COMMANDS = {"mace": ["mace_cli", "--no-banner", "queue", "status"], "gui": ["mace_cli", "--no-banner", "gui", "--help"],
            "mcp": ["mace_cli", "--no-banner", "mcp"], "callback": ["mace/queue/manager.py", "--callback-mode", "completion"],
            "converter": ["Crystal_d12/CRYSTALOptToD12.py", "--help"], "d3 converter": ["Crystal_d3/CRYSTALOptToD3.py", "--help"]}


@pytest.mark.parametrize("what", list(COMMANDS))
def test_no_file_of_the_folder_is_imported(folder, what):
    argv = [REPO_ROOT / COMMANDS[what][0], *COMMANDS[what][1:]]
    p, ran = run(folder, argv, f"{REPO_ROOT}:")
    assert not ran and p.returncode == 0, (ran, p.stdout[-1500:], p.stderr[-1500:])


@pytest.mark.parametrize("value", [":", "{r}:", ":{r}", "{r}::/usr", ".:", "."])
def test_only_the_empty_entry_goes(folder, value):
    """A folder the user names stays, "." too; a child gets the clean value."""
    value = value.format(r=REPO_ROOT)
    for f in folder.glob("*.py"):
        f.unlink()
    head = (REPO_ROOT / "mace_cli").read_text().split("\nimport argparse\n")[0]
    probe = folder.parent / "probe.py"
    probe.write_text(head + "\nprint(os.environ['PYTHONPATH'], *sys.path, sep='\\n')\n")
    p, _ = run(folder, [probe], value)
    got, *path = p.stdout.splitlines()
    assert got == ":".join(x for x in value.split(":") if x)
    assert (str(folder.resolve()) in path) == ("." in value.split(":")), path
    assert all(x in path for x in ("/usr", str(REPO_ROOT)) if x in value.split(":"))


# what mace_cli does before its other imports, as far as the environment a GUI submit gets
START = (REPO_ROOT / "mace_cli").read_text().split("\n# Job scripts generated from here")[0]


def test_programs_that_mace_starts_get_the_clean_environment(folder):
    """They have no such lines of their own: a program MACE starts imports nothing of the folder either."""
    child = REPO_ROOT / "mace" / "submission" / "scheduler" / "local.py"
    assert "An empty PYTHONPATH entry" not in child.read_text()
    probe = folder.parent / "probe.py"
    probe.write_text(START + f"""
import subprocess
print(MACE_LOGIN_ENV["PYTHONPATH"])
for env in (None, MACE_LOGIN_ENV):
    print(subprocess.run([sys.executable, {str(child)!r}, "list"], env=env, capture_output=True).returncode)
""")
    p, ran = run(folder, [probe], f"{REPO_ROOT}:")
    assert not ran and p.stdout.split() == [str(REPO_ROOT), "0", "0"], (ran, p.stdout, p.stderr)
    (folder.parent / "ran").unlink(missing_ok=True)
    _, ran = run(folder, [child, "list"], f"{REPO_ROOT}:")
    assert "json" in ran                    # the same program with the entry: the folder's files are imported


def test_the_four_copies_are_equal_and_come_before_other_imports():
    block = (REPO_ROOT / "mace_cli").read_text().split("import sys\n\n", 1)[1].split("\nimport argparse")[0].strip()
    assert block.startswith("# An empty PYTHONPATH entry") and block.endswith("p != os.getcwd()]")
    for name in FIRST:
        text = (REPO_ROOT / name).read_text()
        want = block.replace('__name__ == "__main__" and ', "") if "_mace_path" in name else block
        assert text.count(want) == 1, name
        above = [ast.unparse(n) for n in ast.parse(text.split(want)[0]).body if not isinstance(n, ast.Expr)]
        assert [ln for ln in above if "__future__" not in ln] == ["import os", "import sys"], name


def setup(tmp_path, *args):
    env = dict(os.environ, HOME=str(tmp_path), SHELL="/bin/bash", MACE_HOME=str(REPO_ROOT), PYTHONPATH="")
    code = ("import sys, setup_mace; m = setup_mace.MACESetup; m.create_activation_script = lambda s: None; "
            "m.create_example_commands = lambda s: None; setup_mace.main()")
    p = subprocess.run([sys.executable, "-c", code, "--shell", "bash", "--skip-deps", *args], cwd=str(REPO_ROOT), env=env,
                       input="", capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def test_setup_writes_a_line_without_an_empty_entry_and_corrects_its_old_one(tmp_path):
    rc = tmp_path / ".bashrc"
    setup(tmp_path, "--force")
    assert NEW in rc.read_text().splitlines() and OLD not in rc.read_text()
    for before, want in (("", str(REPO_ROOT)), ("/usr", f"{REPO_ROOT}:/usr")):
        p = subprocess.run(["bash", "-c", f". {rc}; printf %s \"$PYTHONPATH\""], capture_output=True, text=True,
                           env={"PYTHONPATH": before, "PATH": "/usr/bin:/bin"})
        assert p.stdout == want
    # an older setup's file: its own line only, byte for byte otherwise, also when MACE_HOME already points here
    old = f"# mine\r\nalias x='{OLD}'\n# {OLD}\nexport MACE_HOME=\"{REPO_ROOT}\"\n{OLD}\nexport A=\xe9".encode("latin-1")
    rc.write_bytes(old)
    out = setup(tmp_path)
    assert "Corrected the PYTHONPATH line" in out and "Setup already complete" in out
    assert rc.read_bytes() == old.replace(f"\n{OLD}\n".encode(), f"\n{NEW}\n".encode())
    assert "Corrected" not in setup(tmp_path)


@pytest.mark.parametrize("fails", ["", "fsync", "replace"])
def test_a_failed_write_leaves_the_startup_file_as_it_was(tmp_path, monkeypatch, capsys, fails):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    import setup_mace
    real = tmp_path / "dotfiles" / "bashrc"
    real.parent.mkdir()
    real.write_text(f"{OLD}\nexport A=1\n")
    real.chmod(0o640)
    rc = tmp_path / ".bashrc"
    rc.symlink_to(real)

    def full(*a):
        raise OSError(122, "Disk quota exceeded")
    if fails:
        monkeypatch.setattr(setup_mace.os, fails, full)
    me = setup_mace.MACESetup.__new__(setup_mace.MACESetup)
    me.shell_rc = rc
    me.repair_pythonpath_line()
    monkeypatch.undo()
    assert real.read_text() == f"{OLD if fails else NEW}\nexport A=1\n"
    assert rc.is_symlink() and real.stat().st_mode & 0o777 == 0o640 and list(real.parent.iterdir()) == [real]
    out = capsys.readouterr().out
    assert ("Disk quota exceeded" in out and OLD in out and NEW in out) if fails else "Corrected" in out


def test_a_terminal_is_told_once_a_day(folder):
    def ask(value):
        main, sub = pty.openpty()
        try:
            run_env = dict(environment(folder, value), XDG_CACHE_HOME=str(folder.parent / "cache"))
            p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "queue", "status"],
                               cwd=str(folder), env=run_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=sub, timeout=300)
            assert p.returncode == 0
            os.write(sub, b"END")
            return os.read(main, 65536).decode()
        finally:
            os.close(main)
            os.close(sub)
    assert "empty entry" not in ask(str(REPO_ROOT))
    assert "setup_mace.py again" in ask(f"{REPO_ROOT}:")
    assert "empty entry" not in ask(f"{REPO_ROOT}:")
    note = Path(folder.parent / "cache" / "mace" / "pythonpath_note")
    os.utime(note, (note.stat().st_mtime - 90000,) * 2)
    assert "empty entry" in ask(f"{REPO_ROOT}:")
