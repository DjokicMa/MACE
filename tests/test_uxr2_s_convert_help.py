"""y's row 14, the ``mace convert --help`` half (granted to UXR2-s in wave 4): ``--code`` is an option of the page.

- ``mace convert --help`` lists ``--code`` in its usage line and under its options, with each other registered
  code's category, name and scope and ``mace convert --code NAME --help``; nothing is printed after the Examples.
- NewCifToD12 run on its own with ``--code qe`` is refused (exit 2): ``mace convert --code qe`` is the way.
- ``mace convert --code qe --help`` is the Quantum ESPRESSO page, as before.

Every case runs ``mace_cli`` (or the script) as a subprocess.
"""
import json
import subprocess
import sys

from helpers import MACE_CLI, REPO_ROOT, mace_env

SCRIPT = REPO_ROOT / "Crystal_d12" / "NewCifToD12.py"          # the script path that runs it on its own


def _run(tmp_path, argv):
    return subprocess.run([sys.executable, *argv], cwd=str(tmp_path),
                          env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80",
                                       PYTHONPATH=str(REPO_ROOT)),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _others(tmp_path):
    code = ("import json\nfrom mace import codes\nd = codes.code_or_default(None)\n"
            "print(json.dumps([[n, codes.entry(n).display_name] for n in codes.names() if n != d]))\n")
    p = _run(tmp_path, ["-c", code])
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_convert_help_lists_code_as_an_option(tmp_path):
    others = _others(tmp_path)
    p = _run(tmp_path, [str(MACE_CLI), "--no-banner", "convert", "--help"])
    assert p.returncode == 0, p.stderr
    page = p.stdout
    usage = page[:page.index("\n\n")]
    assert "--code {%s}" % ",".join(n for n, _ in others) in " ".join(usage.split()), usage
    options = " ".join(page[:page.index("Examples:")].split())
    for name, product in others:
        assert f"{name} = {product}" in options, (name, options)
    assert "mace convert --code NAME --help" in options, options
    after = page[page.index("Examples:"):]
    assert "Other codes:" not in after and "--code" not in after, after


def test_the_script_run_alone_refuses_another_code(tmp_path):
    p = _run(tmp_path, [str(SCRIPT), "--code", "qe"])
    assert p.returncode == 2, (p.returncode, p.stderr[-2000:])
    assert "run mace convert --code qe" in p.stderr, p.stderr[-2000:]
    assert "Traceback" not in p.stderr


def test_convert_code_qe_help_is_the_qe_page(tmp_path):
    p = _run(tmp_path, [str(MACE_CLI), "--no-banner", "convert", "--code", "qe", "--help"])
    assert p.returncode == 0, p.stderr
    assert "Usage: mace convert --code qe" in p.stdout, p.stdout[:500]
