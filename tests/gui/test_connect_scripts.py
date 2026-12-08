"""The standalone connect scripts (scripts/mace-gui-connect.sh, .ps1): syntax,
shellcheck, profile parity with `mace gui connect` (same connect.toml, same
ssh argv for both hops), the unreadable-form note, --export-script, and the
PowerShell script's static parity with the bash one."""
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mace.gui import connect as C
from mace.gui import connect_scripts as CS

REPO = Path(__file__).resolve().parents[2]
SH = REPO / "scripts" / "mace-gui-connect.sh"
PS1 = REPO / "scripts" / "mace-gui-connect.ps1"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _env(tmp_path):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    e.update(XDG_CONFIG_HOME=str(tmp_path / "cfg"), HOME=str(tmp_path / "home"))
    (tmp_path / "home").mkdir(exist_ok=True)
    return e


def _argv_lines(stdout):
    """The scripts' --dry-run: one argument per line, after comment lines (# hop ...)."""
    lines = stdout.split("\n")        # not splitlines(): a value may hold \r or \f
    if lines and lines[-1] == "":
        lines.pop()
    return [ln for ln in lines if not ln.startswith("# ")]


def test_bash_syntax_and_shellcheck():
    subprocess.run(["bash", "-n", str(SH)], check=True)
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck is not installed")
    r = subprocess.run(["shellcheck", "-S", "warning", str(SH)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_bash_script_is_executable():
    assert os.access(SH, os.X_OK)


PROFILES = {
    "jump": {"gateway": "me@gw.example.edu", "node": "dev-node-01", "dir": "~/my runs", "hop": "jump",
             "setup": "module load Python; export X='a b'", "mace": "~/MACE/mace_cli", "local_port": 8800,
             "ssh_options": ["-o", "IdentityFile=~/.ssh/k"], "roots": ["~/proj", "/mnt/scratch/x"]},
    "nested": {"gateway": "gw", "jump": "bastion", "node": "dev-node-01", "dir": "/data/it's here",
               "hop": "nested", "conda": "mace env"},
    "nonode": {"gateway": "me@gw", "dir": "~"},
}


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_parity_with_mace_gui_connect(tmp_path, name):
    """A profile saved by mace gui connect is read by the bash script, whose
    ssh argv equals mace gui connect's for the same profile."""
    env = _env(tmp_path)
    data = {"defaults": {"profile": name}, "profiles": {name: PROFILES[name]}}
    path = Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml"
    C.save_profiles(data, path)
    # mace gui connect --dry-run, through mace_cli
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")]
    want = shlex.split(lines[0])
    got = _argv_lines(subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True,
                         timeout=60).stdout)
    # the script prints one argument per line; arguments holding newlines do not occur here
    assert got == want


def test_flags_override_the_profile(tmp_path):
    env = _env(tmp_path)
    C.save_profiles({"defaults": {"profile": "p"}, "profiles": {"p": PROFILES["jump"]}},
                    Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml")
    got = _argv_lines(subprocess.run(["bash", str(SH), "--dry-run", "--node", "other-node", "--local-port", "9000"], env=env,
                         capture_output=True, text=True, timeout=60).stdout)
    # the gateway's user (me@...) goes to the node too, as mace gui connect does
    assert "me@other-node" in got and "127.0.0.1:9000:127.0.0.1:40000" in got


def test_unreadable_form_is_named_with_its_line(tmp_path):
    env = _env(tmp_path)
    conf = Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml"
    conf.parent.mkdir(parents=True)
    conf.write_text('[defaults]\nprofile = "p"\n\n[profiles.p]\ngateway = "gw"\nssh_options = [\n  "-v",\n]\n'
                    "node = 'literal'\n")
    r = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert "connect.toml uses a form this script cannot read (line 6)" in r.stderr
    assert "(line 9)" in r.stderr
    assert r.stdout.splitlines()[-2] == "gw"


def test_export_fills_the_defaults_and_parses_back(tmp_path):
    prof = PROFILES["jump"]
    out = tmp_path / "c.sh"
    env = _env(tmp_path)
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--export-script",
                        "bash", "-o", str(out), "--gateway", prof["gateway"], "--node", prof["node"], "--dir",
                        prof["dir"], "--setup", prof["setup"], "--mace", prof["mace"], "--local-port", "8800",
                        "--ssh-option=-o", "--ssh-option=IdentityFile=~/.ssh/k", "--root", "~/proj", "--root",
                        "/mnt/scratch/x", "--hop", "jump"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    assert os.access(out, os.X_OK)
    # no profile file at all: the exported defaults alone give the same argv
    got = _argv_lines(subprocess.run(["bash", str(out), "--dry-run"], env=env, capture_output=True, text=True,
                         timeout=60).stdout)
    want = C.build_ssh_argv({**prof, "local_port": 8800}, 8800, 40000, 40001, "jump", user_for_node="me",
                            prompt=C.prompt_wait(C.jump_chain(prof, "jump", "me")))
    assert got == want and "ConnectTimeout=120" in want         # -J: the gateway's login may prompt
    ps = CS.export_script("powershell", prof)
    assert "$D_GATEWAY = 'me@gw.example.edu'" in ps and "$D_ROOTS = @('~/proj', '/mnt/scratch/x')" in ps
    assert "$D_LOCAL_PORT = 8800" in ps


def test_powershell_static_parity():
    ps, sh = PS1.read_text(), SH.read_text()
    params = set(re.findall(r"\[(?:string|int|string\[\]|switch)\]\$(\w+)", ps))
    assert {"Gateway", "Jump", "Node", "Hop", "Dir", "Mace", "Setup", "Conda", "LocalPort", "SshOption", "Root",
            "NoOpen", "DryRun", "Manual"} <= params
    sh_flags = set(re.findall(r"^\s+--([a-z-]+)\)", sh, re.M))
    for f in ("gateway", "jump", "node", "hop", "dir", "mace", "setup", "conda", "local-port", "ssh-option", "root",
              "no-open", "dry-run"):
        assert f in sh_flags, f
        assert f.replace("-", "") in {p.lower() for p in params}, f
    keys = lambda t: re.findall(r"\$?D_([A-Z_]+)\s*=", t.split(CS.BEGIN)[1].split(CS.END)[0])
    assert keys(ps) == keys(sh) == [k.upper() for k in CS.FIELDS]
    for word in ("MACE_GUI_READY", "MACE_GUI_LOGIN", "MACE_GUI_STOPPED", "MACE_GUI_ERROR", '"ping"', '"detach"',
                 "--managed", "ExitOnForwardFailure=yes", "BatchMode=yes", "Unblock-File"):
        assert word.strip('"') in ps, word
    for key in ("gateway", "jump", "node", "hop", "dir", "mace", "setup", "conda", "local_port", "ssh_options",
                "roots", "open"):
        assert f'"{key}"' in ps or f"{key})" in sh, key
    if shutil.which("pwsh"):
        r = subprocess.run(["pwsh", "-NoProfile", "-Command",
                            "$t = $null; $e = $null; "      # [ref] needs variables that exist
                            f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{PS1}', [ref]$t, "
                            "[ref]$e); if ($e) { $e; exit 1 }"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout


# the key-failure hint and the email-like gateway warning: the same words as mace gui connect
HINT_CORE = ('If the key has a passphrase, ssh cannot ask for it here: load it into an agent first, with '
             'eval "$(ssh-agent)" and ssh-add (on Windows: start the OpenSSH Authentication Agent service, then '
             'run ssh-add)')
HINT_TAIL = "A Host alias from ~/.ssh/config also works as the gateway."
WARN_PARTS = ("looks like an email address. It should be user@login-host (your cluster's login node, e.g. "
              "netid@login.example.edu) or a Host alias from ~/.ssh/config. Connecting anyway; to fix the profile in ",
              "--gateway <user@login-host> --save")


def test_key_hint_and_email_warning_parity():
    ps, sh = PS1.read_text(), SH.read_text()
    sh_hint = sh.replace('\\"\\$(ssh-agent)\\"', '"$(ssh-agent)"')    # the bash string's escapes
    for text in (C.KEY_HINT, sh_hint, ps):
        assert HINT_CORE in text and HINT_TAIL in text
    py_warn = C.email_gateway_warning("netid@university.edu", Path("connect.toml"), "p")
    for text in (py_warn, sh, ps):
        for part in WARN_PARTS:
            assert part in text, part
    # the same ssh messages and the same email heuristic
    for pat in C.KEY_FAILURE_RE.pattern.split("|"):
        assert pat in sh.replace("\\\\(", "\\("), pat
    assert "'^[a-z0-9-]+\\.[a-z]{2,}$'" in ps and "'^[a-z0-9-]+[.][a-z]{2,}$'" in sh
    assert r"[a-z0-9-]+\.[a-z]{2,}" in Path(C.__file__).read_text()
    assert "if ($code -eq 255)" in ps            # PowerShell leaves ssh's stderr to the console: the exit code only


def _stub_ssh(tmp_path, stderr_lines):
    """An "ssh" that logs its arguments, prints ssh's message and exits 255."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    ran = tmp_path / "ran"
    ssh = fakebin / "ssh"
    ssh.write_text("#!/bin/sh\n[ \"$1\" = -G ] && exit 0\necho \"$@\" >> %s\nprintf '%%s\\n' %s >&2\nsleep 0.2\n"
                   "exit 255\n" % (shlex.quote(str(ran)), " ".join(shlex.quote(x) for x in stderr_lines)))
    ssh.chmod(0o755)
    return fakebin, ran


@pytest.mark.parametrize("gateway,stderr_lines,hint,warn", [
    ("netid@login.example.edu", ["netid@login.example.edu: Permission denied (publickey)."], True, False),
    ("netid@login.example.edu", ["Enter passphrase for key '/home/netid/.ssh/id_ed25519': ",
                                 "netid@login.example.edu: Permission denied (publickey,password)."], True, False),
    ("netid@university.edu", ["ssh: connect to host university.edu port 22: Connection timed out"], False, True),
    ("netid@university.edu", ["netid@university.edu: Permission denied (publickey)."], True, True),
])
def test_bash_script_key_hint_and_email_warning(tmp_path, gateway, stderr_lines, hint, warn):
    if shutil.which("mkfifo") is None:
        pytest.skip("needs mkfifo")
    fakebin, ran = _stub_ssh(tmp_path, stderr_lines)
    env = _env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    env.pop("BROWSER", None)
    r = subprocess.run(["bash", str(SH), "--gateway", gateway, "--no-open"], env=env, capture_output=True,
                       text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 1
    assert gateway in ran.read_text()            # the warning does not stop the connection
    assert (HINT_CORE in r.stderr.replace("\n", " ")) is hint, r.stderr
    assert (WARN_PARTS[0] in r.stderr) is warn, r.stderr
    if warn:
        assert f"to fix the profile in {env['XDG_CONFIG_HOME']}/mace/connect.toml" in r.stderr


@pytest.mark.parametrize("config,warn", [("Host hpcc *.EDU\n  HostName login.university.edu\n", False),
                                         ("Host=university.edu\n", False),
                                         ("Host hpcc !university.edu\nHostName university.edu\n", True)])
def test_bash_script_email_warning_respects_ssh_config(tmp_path, config, warn):
    env = _env(tmp_path)
    (tmp_path / "home" / ".ssh").mkdir()
    (tmp_path / "home" / ".ssh" / "config").write_text(config)
    r = subprocess.run(["bash", str(SH), "p", "--gateway", "NetID@University.edu", "--dry-run"], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    assert (WARN_PARTS[0] in r.stderr) is warn, r.stderr
    assert C.gateway_looks_like_email("NetID@University.edu", C.ssh_config_hosts(
        tmp_path / "home" / ".ssh" / "config")) is warn
    if warn:
        assert "mace gui connect p --gateway <user@login-host> --save" in r.stderr


# ---- a ~ that the local shell expanded (--mace ~/x arrives as /home/you/x): the same rewrite and note

@pytest.mark.parametrize("hop", ["jump", "nested"])
def test_local_home_paths_rewrite_parity(tmp_path, hop):
    env = _env(tmp_path)
    home = env["HOME"]
    flags = ["--gateway", "me@gw.example.edu", "--node", "dev-node-01", "--hop", hop, "--mace",
             f"python3 {home}/mace-1.1.5-test/mace/mace_cli", "--dir", f"{home}/my runs", "--root", home,
             "--root", "/scratch/x", "--conda", f"{home}/envs/m", "--dry-run"]
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *flags],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    s = subprocess.run(["bash", str(SH), *flags], env=env, capture_output=True, text=True, timeout=60)
    assert s.returncode == 0, s.stderr
    assert _argv_lines(s.stdout) == want
    assert home not in "\n".join(want)
    note = lambda t: [ln for ln in t.splitlines() if ln.startswith("Note: treated")]
    assert note(s.stderr) == note(r.stderr) and len(note(r.stderr)) == 1
    assert f"{home}/mace-1.1.5-test/mace/mace_cli as ~/mace-1.1.5-test/mace/mace_cli" in note(r.stderr)[0]


@pytest.mark.parametrize("hop", ["jump", "nested"])
def test_double_slash_literal_path_parity(tmp_path, hop):
    """A leading // keeps a path under this computer's home literal (it exists at
    the same absolute path on the node): the bash script sends what mace gui
    connect sends, neither rewrites it to ~/... nor prints the note."""
    env = _env(tmp_path)
    home = env["HOME"]
    flags = ["--gateway", "me@gw.example.edu", "--node", "dev-node-01", "--hop", hop, "--mace",
             f"python3 //{home}/m/mace_cli", "--dir", f"//{home}/my runs", "--root", f"//{home}",
             "--root", f"{home}/r", "--conda", f"//{home}/envs/m", "--dry-run"]
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *flags],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    s = subprocess.run(["bash", str(SH), *flags], env=env, capture_output=True, text=True, timeout=60)
    assert s.returncode == 0, s.stderr
    assert _argv_lines(s.stdout) == want
    text = "\n".join(want)
    assert f"{home}/m/mace_cli" in text and f"{home}/my runs" in text and f"{home}/envs/m" in text
    assert "//" + home not in text and '"$HOME"/r' in text
    note = lambda t: [ln for ln in t.splitlines() if ln.startswith("Note: treated")]
    assert note(s.stderr) == note(r.stderr) == [f"Note: treated {home}/r as ~/r on the remote (your shell turned ~ "
                                                "into this computer's home folder; quote the ~, as '~/r', to avoid "
                                                "this)."]


def test_powershell_keeps_double_slash_paths_literal_like_bash():
    ps, sh = PS1.read_text(), SH.read_text()
    assert 'if ($s.StartsWith("//")) { return $s }' in ps                       # Localize-Home
    assert 'if ($s.StartsWith("//")) { return ShQuote $s.Substring(1) }' in ps  # HomePath
    assert '"//"*) return 0 ;;' in sh and '"//"*) shq "${1#/}" ;;' in sh


def test_bash_script_mace_not_found_names_the_rewritten_path(tmp_path):
    if shutil.which("mkfifo") is None:
        pytest.skip("needs mkfifo")
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "ssh").write_text("#!/bin/sh\n[ \"$1\" = -G ] && exit 0\necho 'mace_cli: not found' >&2\nexit 127\n")
    (fakebin / "ssh").chmod(0o755)
    env = _env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    home = env["HOME"]
    r = subprocess.run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--no-open", "--mace",
                        f"{home}/m/mace_cli"], env=env, capture_output=True, text=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 127
    assert (f"{home}/m/mace_cli as ~/m/mace_cli came from this computer's home folder (your shell expands an "
            "unquoted ~ here): check that it exists on n1. Quote the ~ ('~/...')") in r.stderr


def test_powershell_rewrites_local_home_paths_like_bash():
    ps, sh = PS1.read_text(), SH.read_text()
    py = C.localized_note([("/home/you/a", "~/a")])
    core = "on the remote (your shell turned ~ into this computer's home folder; quote the ~, as '"
    for text in (ps, sh, py):
        assert core in text and "to avoid this)." in text
    for name in ("$DirV = Localize-Home $DirV", "$CondaV = Localize-Home $CondaV", "Localize-Home $_ })",
                 '"conda activate " + (HomePath $CondaV)', "if ($code -eq 127)"):
        assert name in ps, name
    assert 'conda activate $(home_path "$CONDA")' in sh
    tail = "came from this computer's home folder (your shell expands an unquoted ~ here): check that it exists on"
    assert tail in ps and tail in sh


def _stub_ssh_g(tmp_path):
    """An "ssh" whose -G gives the gateway (gw...) its own key file, as a Host block would."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "ssh").write_text('#!/bin/sh\n[ "$1" = -G ] || exit 255\ncase "$2" in\n'
                                 '  *gw*) printf "user netid\\nidentityfile ~/.ssh/id_cluster\\n" ;;\n'
                                 '  *) printf "user netid\\nidentityfile ~/.ssh/id_ed25519\\n" ;;\nesac\n')
    (fakebin / "ssh").chmod(0o755)
    return fakebin


@pytest.mark.parametrize("hop", ["jump", "nested"])
def test_node_key_options_parity(tmp_path, hop):
    """The maintainer's case: gateway netid@gw with an IdentityFile in its Host block; the node hop of ssh -J
    gets it too, in mace gui connect and the bash script alike."""
    env = _env(tmp_path)
    (Path(env["HOME"]) / ".ssh").mkdir()
    (Path(env["HOME"]) / ".ssh" / "id_cluster").write_text("k")
    env["PATH"] = f"{_stub_ssh_g(tmp_path)}:{env.get('PATH', '/usr/bin:/bin')}"
    flags = ["--gateway", "netid@gw.example.edu", "--node", "dev-node", "--hop", hop, "--dry-run"]
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *flags],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    got = _argv_lines(subprocess.run(["bash", str(SH), *flags], env=env, capture_output=True, text=True,
                         timeout=60).stdout)
    assert got == want
    assert ("IdentityFile=~/.ssh/id_cluster" in want) is (hop == "jump")
    if hop == "jump":
        i = want.index("IdentityFile=~/.ssh/id_cluster")
        assert want[i - 1] == "-o" and want[i + 1:i + 3] == ["-L", "127.0.0.1:8765:127.0.0.1:40000"]
        assert want[-2] == "netid@dev-node"


def test_powershell_node_keys_like_bash():
    ps, sh = PS1.read_text(), SH.read_text()
    for word in ("IdentityFile=", "IdentityAgent=", "IdentitiesOnly=yes",
                 "mace-gui-connect-the-node-asks-for-a-password"):
        assert word in ps and word in sh, word
    assert "$keys = @(Node-Keys $target)" in ps and 'node_keys "$target"' in sh


# ---- the Windows 11 run (1.1.5 final): TOML escapes, PowerShell 5.1 and its
# stderr, the profile file under MobaXterm / Git Bash, missing folders, host keys

PWSH = shutil.which("pwsh")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason="needs pwsh (PowerShell 7) to run the .ps1")

# saved by mace gui connect (its own escapes), and written by hand (every basic-string escape tomllib reads)
TRICKY = {"gateway": "me@gw.example.edu", "node": "dev-node-01", "hop": "jump",
          "dir": "C:\\Users\\me\\tmp\\k \"q\" \t tab caf\u00e9 \U0001F600 \u0001",
          "roots": ["a\\tb", "x\\\\y", "\\n"], "setup": "echo '\\t' \"$X\""}
HAND = ('[defaults]\nprofile = "h"\n\n[profiles.h]\ngateway = "me@gw.example.edu"\nnode = "dev-node-01"\n'
        'hop = "nested"\n'
        'dir = "C:\\\\Users\\\\me\\\\tmp\\\\k\\t\\"\\b\\f\\r|\\u00e9|\\U0001F600|\\u0041\\\\u0041"\n'
        'roots = ["\\\\\\\\server\\\\share", "a\\"b", "\\u00e9\\t"]\n')


def _want(tmp_path, conf_text):
    import tomllib
    data = tomllib.loads(conf_text)
    prof = data["profiles"][data["defaults"]["profile"]]
    unode = C.effective_node_user(prof["gateway"])
    return C.build_ssh_argv(prof, int(prof.get("local_port") or 8765), 40000, 40001, prof.get("hop", "jump"), unode,
                            node_keys=C.node_key_options(prof["gateway"], C.node_target(prof, unode))
                            if prof.get("hop", "jump") == "jump" else [],
                            prompt=C.prompt_wait(C.jump_chain(prof, prof.get("hop", "jump"), unode)))


def _toml_cases(tmp_path):
    saved = C.dump_profiles({"defaults": {"profile": "t"}, "profiles": {"t": TRICKY}})
    return [("saved", saved), ("hand", HAND)]


@pytest.mark.parametrize("case", ["saved", "hand"])
def test_toml_escapes_round_trip_in_the_bash_script(tmp_path, case):
    """\\\\ then t is a backslash and a t (C:\\\\Users\\\\me\\\\tmp stays C:\\Users\\me\\tmp), as tomllib reads it."""
    text = dict(_toml_cases(tmp_path))[case]
    env = _env(tmp_path)
    conf = Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml"
    conf.parent.mkdir(parents=True)
    conf.write_text(text, encoding="utf-8")
    want = _want(tmp_path, text)
    r = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "".join(a + "\n" for a in _argv_lines(r.stdout.decode("utf-8"))) == "".join(a + "\n" for a in want)
    assert "\t" not in want[-2] and ("C:\\Users\\me\\tmp\\k" in want[-1])


def _ps_env(tmp_path):
    env = _env(tmp_path)
    env["APPDATA"] = str(tmp_path / "appdata")
    env.pop("USERNAME", None)
    return env


def _run_ps(env, *args):
    return subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-File", str(PS1), *args], env=env,
                          capture_output=True, timeout=120, stdin=subprocess.DEVNULL)


def _ps_dry(stdout):
    """(one argument per line, the PowerShell line) of the .ps1's -DryRun output."""
    text = stdout.decode("utf-8").replace("\r\n", "\n")
    args, marker, rest = text.partition("# PowerShell (paste as is; not for cmd.exe):\n")
    assert marker, text
    args = "".join(ln + "\n" for ln in _argv_lines(args))       # without the "# hop ..." label
    return args, rest.rstrip("\n")


@needs_pwsh
@pytest.mark.parametrize("case", ["saved", "hand"])
def test_toml_escapes_round_trip_in_the_powershell_script(tmp_path, case):
    from test_connect_windows import _ms_argv
    text = dict(_toml_cases(tmp_path))[case]
    env = _ps_env(tmp_path)
    for base in (env["APPDATA"], env["XDG_CONFIG_HOME"]):     # Windows reads APPDATA, pwsh elsewhere XDG
        conf = Path(base) / "mace" / "connect.toml"
        conf.parent.mkdir(parents=True, exist_ok=True)
        conf.write_text(text, encoding="utf-8")
    want = _want(tmp_path, text)
    r = _run_ps(env, "-DryRun")
    assert r.returncode == 0, r.stderr.decode()
    args, ps_line = _ps_dry(r.stdout)
    assert args == "".join(a + "\n" for a in want[1:])
    assert ps_line.startswith("ssh --% ") and _ms_argv(ps_line[len("ssh --% "):]) == want[1:]


@needs_pwsh
@pytest.mark.parametrize("name", sorted(PROFILES))
def test_powershell_profile_parity_with_mace_gui_connect(tmp_path, name):
    """The .ps1 reads the profile and builds mace gui connect's argv (run by pwsh)."""
    env = _ps_env(tmp_path)
    data = {"defaults": {"profile": name}, "profiles": {name: PROFILES[name]}}
    C.save_profiles(data, Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml")
    C.save_profiles(data, Path(env["APPDATA"]) / "mace" / "connect.toml")
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    p = _run_ps(env, "-DryRun")
    assert p.returncode == 0, p.stderr.decode()
    assert _ps_dry(p.stdout)[0].splitlines() == want[1:]


def _ps_code_lines():
    for n, line in enumerate(PS1.read_text().splitlines(), 1):
        code = line.split(" #", 1)[0] if not line.lstrip().startswith("#") else ""
        yield n, code


def test_powershell_never_redirects_a_native_commands_stderr():
    """Windows PowerShell 5.1: with $ErrorActionPreference = "Stop", a native
    command's stderr line redirected by 2>&1 (or 2>$null) becomes a
    NativeCommandError that ends the script (about_Redirection; only
    PowerShell 7.2+ changed that). ssh -V writes its version to stderr, so
    every real run failed. Native programs go through Invoke-Native (a
    Process that reads both pipes itself) instead."""
    text = PS1.read_text()
    assert '$ErrorActionPreference = "Stop"' in text
    for n, code in _ps_code_lines():
        assert not re.search(r"\d?>&\d|\b2>|\*>", code), (n, code)        # no stream redirection at all
        assert not re.search(r"&\s*['\"]?ssh", code), (n, code)           # no "& ssh ..." call
        assert "Write-Error" not in code, (n, code)                        # ends the script under Stop
    assert 'Invoke-Native "ssh" @("-V")' in text and text.count('Invoke-Native "ssh" @("-G"') == 2
    assert "$psi.RedirectStandardError = $true" in text.split("function Invoke-Native")[1].split("\n}\n")[0]
    # the session itself leaves ssh's stderr on the console (its prompts must show), outside PowerShell's streams
    assert "$psi.RedirectStandardError = $false" in text
    # Start-Process (the browser) can throw too: never unguarded under Stop
    for n, code in _ps_code_lines():
        if "Start-Process" in code:
            assert "try {" in code, (n, code)


def test_powershell_unquote_is_one_pass():
    text = PS1.read_text()
    body = text.split("function Unquote-Basic")[1].split("\nfunction ")[0]
    assert "[regex]::Replace(" in body and "-replace" not in body
    sh_body = SH.read_text().split("unbasic() {")[1].split("\n}\n")[0]
    assert "sed" not in sh_body


@needs_pwsh
def test_powershell_parses():
    r = subprocess.run([PWSH, "-NoProfile", "-Command",
                        "$t = $null; $e = $null; "
                        f"$null = [System.Management.Automation.Language.Parser]::ParseFile('{PS1}', [ref]$t, "
                        "[ref]$e); if ($e) { $e; exit 1 }"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


# PowerShell ends a single-quoted string at ' and also at the curly quotes U+2018-U+201B; Windows
# PowerShell 5.1 reads a BOM-less .ps1 as ANSI, where the UTF-8 byte 0x91 of Ñ (C3 91) is ‘
QUOTES = ["it's", "O’Brien", "‘a’ ‚b‛", "x’; Remove-Item -Recurse C:\\ #", "/home/PEÑA/proj", "tab\there",
          "line\nnext", "€ and \U0001F600", "’"]


@pytest.mark.parametrize("value", QUOTES)
def test_powershell_export_quotes_every_single_quote_character(value):
    lit = CS._ps_str(value)
    assert lit.isascii(), lit
    # outside the [char] codes only '...' runs with every quote doubled: nothing can end a string early
    for run in re.findall(r"'((?:[^']|'')*)'", lit):
        assert not set(run.replace("''", "")) & set("'\u2018\u2019\u201a\u201b"), lit
    block = "\n".join(CS.defaults_block("powershell", {"dir": value, "roots": [value, "b"]}))
    assert block.isascii()


@needs_pwsh
def test_powershell_export_values_read_back_exactly(tmp_path):
    block = "\n".join(CS.defaults_block("powershell", {"dir": QUOTES[3], "setup": QUOTES[4], "roots": QUOTES}))
    script = tmp_path / "v.ps1"
    # CRLF and no BOM, as mace gui connect --export-script powershell writes it
    script.write_text(block + "\n[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
                      "ConvertTo-Json -Compress @($D_DIR, $D_SETUP, $D_ROOTS)\n", encoding="utf-8", newline="\r\n")
    r = subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-File", str(script)], capture_output=True,
                       timeout=120, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr.decode()
    import json
    assert json.loads(r.stdout.decode("utf-8")) == [QUOTES[3], QUOTES[4], QUOTES]


def _fake_windows_bash(tmp_path, uname, with_cygpath):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "uname").write_text(f"#!/bin/sh\necho {uname}\n")
    (fakebin / "uname").chmod(0o755)
    if with_cygpath:
        (fakebin / "cygpath").write_text("#!/bin/sh\n[ \"$1\" = -u ] && echo %s\n" % shlex.quote(str(tmp_path / "win")))
        (fakebin / "cygpath").chmod(0o755)
    env = _env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    env["APPDATA"] = "C:\\Users\\me\\AppData\\Roaming"
    return env


@pytest.mark.parametrize("uname", ["CYGWIN_NT-10.0-22631", "MSYS_NT-10.0-22631", "MINGW64_NT-10.0-22631"])
def test_bash_script_reads_the_windows_profile_under_mobaxterm_and_git_bash(tmp_path, uname):
    env = _fake_windows_bash(tmp_path, uname, with_cygpath=True)
    win = tmp_path / "win" / "mace" / "connect.toml"
    C.save_profiles({"defaults": {"profile": "w"}, "profiles": {"w": {"gateway": "me@gw", "node": "n1"}}}, win)
    r = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-2] == "me@n1"
    assert f"reading the profiles of Windows' mace gui connect in {win}" in r.stderr
    # the XDG file wins when it exists
    C.save_profiles({"defaults": {"profile": "x"}, "profiles": {"x": {"gateway": "me@gw", "node": "n2"}}},
                    Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml")
    r = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert r.stdout.splitlines()[-2] == "me@n2" and "Windows' mace gui connect" not in r.stderr


def test_bash_script_ignores_appdata_on_linux(tmp_path):
    env = _fake_windows_bash(tmp_path, "Linux", with_cygpath=True)
    C.save_profiles({"defaults": {"profile": "w"}, "profiles": {"w": {"gateway": "me@gw", "node": "n1"}}},
                    tmp_path / "win" / "mace" / "connect.toml")
    r = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "Windows' mace gui connect" not in r.stderr


def test_bash_winpath_without_cygpath(tmp_path):
    body = SH.read_text().split("winpath() {")[1].split("\n}\n")[0]
    r = subprocess.run(["bash", "-c", "winpath() {" + body + "\n}\nwinpath 'C:\\Users\\me\\AppData\\Roaming'"],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.stdout in ("/cygdrive/c/Users/me/AppData/Roaming", "/c/Users/me/AppData/Roaming")


@pytest.mark.parametrize("hop", ["jump", "nested"])
def test_msys_paths_pass_unchanged_and_conversion_is_off(tmp_path, hop):
    """Git Bash: // and /c/ paths reach ssh as written (MSYS2_ARG_CONV_EXCL), with mace gui connect's argv."""
    env = _fake_windows_bash(tmp_path, "MINGW64_NT-10.0-22631", with_cygpath=False)
    flags = ["--gateway", "me@gw.example.edu", "--node", "dev-node-01", "--hop", hop, "--dir", "//home/me/x",
             "--root", "/c/Users/me/proj", "--dry-run"]
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *flags],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    got = subprocess.run(["bash", str(SH), *flags], env=env, capture_output=True, text=True, timeout=60)
    assert _argv_lines(got.stdout) == want
    assert "/c/Users/me/proj" in want[-1] and "/home/me/x" in want[-1]
    fakebin = tmp_path / "fakebin"
    (fakebin / "ssh").write_text("#!/bin/sh\n[ \"$1\" = -G ] && exit 0\necho \"conv=$MSYS2_ARG_CONV_EXCL\" >&2\n"
                                 "exit 255\n")
    (fakebin / "ssh").chmod(0o755)
    run = subprocess.run(["bash", str(SH), *flags[:-1], "--no-open"], env=env, capture_output=True, text=True,
                         timeout=60, stdin=subprocess.DEVNULL)
    assert "conv=*" in run.stderr


def _stub_ssh_body(tmp_path, body):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "ssh").write_text("#!/bin/sh\n[ \"$1\" = -G ] && exit 0\n" + body + "\n")
    (fakebin / "ssh").chmod(0o755)
    env = _env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    env.pop("BROWSER", None)
    return env


def test_bash_script_names_a_missing_folder(tmp_path):
    env = _stub_ssh_body(tmp_path, "echo 'bash: line 1: cd: /mnt/home/me/nope: No such file or directory' >&2\n"
                                   "exit 1")
    r = subprocess.run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--dir", "/mnt/home/me/nope",
                        "--no-open"], env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 2
    assert "the folder /mnt/home/me/nope does not exist on n1" in r.stderr


@pytest.mark.parametrize("hop,cmd", [("jump", "ssh -J me@gw.example.edu dev-node-01 true"),
                                     ("nested", "ssh me@gw.example.edu true")])
def test_bash_script_host_key_failure_gives_the_trust_command(tmp_path, hop, cmd):
    env = _stub_ssh_body(tmp_path, "echo 'Host key verification failed.' >&2\nexit 255")
    r = subprocess.run(["bash", str(SH), "--gateway", "me@gw.example.edu", "--node", "me@dev-node-01", "--hop", hop,
                        "--no-open"], env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    cmd = cmd.replace(" dev-node-01", " me@dev-node-01")
    assert r.returncode == 1 and f"    {cmd}\n" in r.stderr
    assert ("--hop nested" in r.stderr) is (hop == "jump")
    py = C.host_key_trust_command({"gateway": "me@gw.example.edu", "node": "me@dev-node-01"}, hop, None)
    assert py == cmd


def test_powershell_has_the_same_hints():
    ps = PS1.read_text()
    assert 'if ($code -eq 1)' in ps and "does not exist on" in ps
    assert "Host key verification failed" in ps and "$script:TrustCmd" in ps and "-Hop nested" in ps
    assert '[ValidateSet("", "auto", "jump", "nested")]' in ps and "$HopAuto" in ps
    assert "-Encoding UTF8" in ps


@needs_pwsh
@pytest.mark.parametrize("stderr_line,code,want", [
    ("Host key verification failed.", 255, "ssh -J me@gw.example.edu me@dev-node-01 true"),
    ("bash: line 1: cd: /mnt/home/me/nope: No such file or directory", 1, "the folder /mnt/home/me/nope does not exist"),
])
def test_powershell_real_run_reaches_its_hints(tmp_path, stderr_line, code, want):
    """The run path past -DryRun (ssh -V through Invoke-Native, the session,
    the exit-code hints), with stub ssh programs; ssh -V writes to stderr as
    the real one does."""
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    # one ssh for -V and for the session (the script finds one program, Find-Native, for both)
    (fakebin / "ssh").write_text("#!/bin/sh\n[ \"$1\" = -V ] && { echo 'OpenSSH_for_Windows_9.5p2' >&2; exit 0; }\n"
                                 "echo %s >&2\nexit %d\n" % (shlex.quote(stderr_line), code))
    (fakebin / "ssh.exe").write_text("#!/bin/sh\nexit 0\n")
    for f in ("ssh", "ssh.exe"):
        (fakebin / f).chmod(0o755)
    env = _ps_env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    r = _run_ps(env, "-Gateway", "me@gw.example.edu", "-Node", "me@dev-node-01", "-Dir", "/mnt/home/me/nope",
                "-NoOpen", "-LocalPort", "18765")
    out = (r.stdout + r.stderr).decode().replace("\r\n", "\n")
    out = re.sub(r"\s*\n\s*", " ", out)                  # warnings wrap at the console width
    assert r.returncode == 1, out
    assert want in out, out
    assert "NativeCommandError" not in out


@pytest.mark.parametrize("first,leg", [
    ("The authenticity of host 'gw.example.edu (192.0.2.7)' can't be established.", "gateway"),
    ("No ED25519 host key is known for gw.example.edu and you have requested strict checking.", "gateway"),
    ("The authenticity of host 'dev-node-01 (<no hostip for proxy command>)' can't be established.", "node"),
    ("", "both"),
])
def test_bash_script_names_the_leg_whose_host_key_failed(tmp_path, first, leg):
    """With -J the gateway's key is checked here too (its own ssh process, the
    real known_hosts): the message names the host, as mace gui connect's does."""
    lines = ([first] if first else []) + ["Host key verification failed."]
    env = _stub_ssh_body(tmp_path, "printf '%s\\n' " + " ".join(shlex.quote(x) for x in lines) + " >&2\nexit 255")
    r = subprocess.run(["bash", str(SH), "--gateway", "me@gw.example.edu", "--node", "dev-node-01", "--no-open"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    gw, node = "    ssh me@gw.example.edu true\n", "    ssh -J me@gw.example.edu me@dev-node-01 true\n"  # the gateway's user
    assert r.returncode == 1
    assert (gw in r.stderr) is (leg in ("gateway", "both")), r.stderr
    assert (node in r.stderr) is (leg in ("node", "both")), r.stderr
    if leg == "both":
        assert r.stderr.index(gw) < r.stderr.index(node)
    kind, msg = C.classify_failure(255, lines, "dev-node-01", "me@gw.example.edu", hop="jump",
                                   trust_cmd=node.strip(), gateway_cmd=gw.strip())
    assert (gw.strip() in msg) is (gw in r.stderr) and (node.strip() in msg) is (node in r.stderr)


def test_powershell_gives_both_host_key_steps_for_the_jump_hop():
    ps = PS1.read_text()
    assert "$script:GatewayTrustCmd" in ps and "first" in ps.split("$script:GatewayTrustCmd")[-1]


# ---- connect.toml with Windows line ends (Python on Windows wrote CRLF before 1.1.5 final)

@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_crlf_and_lf_profiles_read_alike_in_python_and_bash(tmp_path, eol):
    env = _env(tmp_path)
    conf = Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml"
    conf.parent.mkdir(parents=True)
    text = C.dump_profiles({"defaults": {"profile": "j"}, "profiles": {"j": PROFILES["jump"]}})
    conf.write_bytes(text.replace("\n", eol).encode())
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    assert "dev-node-01" in want[-2]
    got = subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    assert _argv_lines(got.stdout) == want
    assert "\r" not in got.stdout


@needs_pwsh
@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_crlf_and_lf_profiles_read_alike_in_powershell(tmp_path, eol):
    env = _ps_env(tmp_path)
    text = C.dump_profiles({"defaults": {"profile": "j"}, "profiles": {"j": PROFILES["jump"]}})
    C.save_profiles({"defaults": {"profile": "j"}, "profiles": {"j": PROFILES["jump"]}},
                    Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml")     # what mace gui connect reads
    conf = Path(env["APPDATA"]) / "mace" / "connect.toml"
    conf.parent.mkdir(parents=True)
    conf.write_bytes(text.replace("\n", eol).encode())
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    p = _run_ps(env, "-DryRun")
    assert p.returncode == 0, p.stderr.decode()
    assert _ps_dry(p.stdout)[0].splitlines() == want[1:]


def test_save_profiles_writes_lf_line_ends(tmp_path, monkeypatch):
    """Even on Windows: text mode there would write CRLF, which older connect scripts misread."""
    import tomllib
    real_fdopen = C.os.fdopen
    seen = {}

    def fdopen(fd, mode="r", *a, **kw):
        seen.update(kw)
        return real_fdopen(fd, mode, *a, **kw)
    monkeypatch.setattr(C.os, "fdopen", fdopen)
    p = C.save_profiles({"defaults": {"profile": "j"}, "profiles": {"j": PROFILES["jump"]}}, tmp_path / "c.toml")
    assert seen.get("newline") == "\n"
    raw = p.read_bytes()
    assert b"\r" not in raw
    assert tomllib.loads(raw.decode())["profiles"]["j"]["node"] == "dev-node-01"


# ---- MobaXterm hand test (1.1.5 final): READY seen at once, the stty noise, // paths, dry-run labels

FAKE_FORWARD = r'''#!/bin/bash
[ "$1" = -G ] && exit 0
LP=""; prev=""
for a in "$@"; do [ "$prev" = -L ] && LP="$(printf '%s' "$a" | cut -d: -f2)"; prev="$a"; done
# the local forward: its first connection stalls (a forward that is not ready), later ones answer 200
PY_SERVER
SRV=$!
# a node's login profile that runs stty without a terminal
echo "stty: 'standard input': Inappropriate ioctl for device" >&2
sleep 0.5
echo 'MACE_GUI_READY {"prefix": "/s/x/", "token": "t", "login": "http://127.0.0.1:1/s/x/?login=abc"}'
while IFS= read -r l; do [ "$l" = detach ] && break; [ "$l" = stop ] && break; done
kill $SRV 2>/dev/null
exit 0
'''
PY_SERVER = ('"%s" -c \'import socket, sys, time\n'
             's = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
             's.bind(("127.0.0.1", int(sys.argv[1]))); s.listen(5)\n'
             'stalled = s.accept()[0]\n'
             'while True:\n'
             '    c = s.accept()[0]; c.recv(4096); c.sendall(b"HTTP/1.0 200 OK\\r\\n\\r\\n{}"); c.close()\n'
             '\' "$LP" &')


def _pty_run(argv, env, until, limit=30.0):
    import pty
    import select
    import time
    pid, fd = pty.fork()
    if pid == 0:                                    # pragma: no cover - the child
        os.execvpe(argv[0], argv, env)
    buf, t0 = b"", time.monotonic()
    try:
        while time.monotonic() - t0 < limit:
            r, _, _ = select.select([fd], [], [], 0.2)
            if r:
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    break
                if not data:
                    break
                buf += data
                if until in buf:
                    return buf.decode(errors="replace"), time.monotonic() - t0
        return buf.decode(errors="replace"), None
    finally:
        # the child leads its own session (pty.fork): end the script, its ssh and the fake forward together
        import signal
        import time as _t
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            end = _t.monotonic() + 3
            while _t.monotonic() < end:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                _t.sleep(0.1)
            else:
                continue
            break
        try:
            os.killpg(pid, signal.SIGKILL)          # what is left of the group (the fake forward)
        except (ProcessLookupError, PermissionError):
            pass
        os.close(fd)


def _forward_env(tmp_path):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    (fakebin / "ssh").write_text(FAKE_FORWARD.replace("PY_SERVER", PY_SERVER % sys.executable))
    (fakebin / "ssh").chmod(0o755)
    env = _env(tmp_path)
    env["PATH"] = f"{fakebin}:{env.get('PATH', '/usr/bin:/bin')}"
    env.pop("BROWSER", None)
    return env


@pytest.mark.parametrize("hop", ["nested", "jump"])
def test_bash_script_shows_the_url_without_input_on_a_terminal(tmp_path, hop):
    """READY must lead to the URL at once, with nothing typed: a forward whose
    first connection stalls used to block the script on it for good (MobaXterm
    showed the URL only after Enter)."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = _forward_env(tmp_path)
    out, took = _pty_run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--hop", hop, "--no-open",
                          "--local-port", str(port)], env, b"MACE GUI on n1:")
    assert took is not None and took < 15, out
    assert "http://127.0.0.1:%d/s/x/?login=abc" % port in out


def test_bash_script_drops_the_stty_noise_before_ready(tmp_path):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = _forward_env(tmp_path)
    out, took = _pty_run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--hop", "nested", "--no-open",
                          "--local-port", str(port)], env, b"MACE GUI on n1:")
    assert took is not None, out
    assert "Inappropriate ioctl" not in out


def test_bash_script_reads_ssh_output_from_a_file_not_a_fifo():
    """ssh's stdout is a regular file the script polls (MobaXterm's ssh wrote
    READY to the old FIFO only once something else woke it up)."""
    sh = SH.read_text()
    assert 'mkfifo "$TMPD/in"\n' in sh and '"$TMPD/out"' in sh and 'mkfifo "$TMPD/in" "$TMPD/out"' not in sh
    assert "read -t" in sh.split("http_ok() {")[1].split("\n}\n")[0]


def test_double_slash_profile_path_parity(tmp_path):
    """A profile with dir = "//mnt/research/x" (saved by mace gui connect): the
    script's argv equals mace gui connect's (both send the literal /mnt/...)."""
    env = _env(tmp_path)
    prof = {"gateway": "me@gw.example.edu", "node": "dev-node-01", "hop": "nested", "dir": "//mnt/research/PFGP",
            "roots": ["//mnt/research/PFGP/a b"]}
    C.save_profiles({"defaults": {"profile": "d"}, "profiles": {"d": prof}},
                    Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml")
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", "--dry-run"],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    got = _argv_lines(subprocess.run(["bash", str(SH), "--dry-run"], env=env, capture_output=True, text=True,
                                     timeout=60).stdout)
    assert got == want
    assert "cd -- /mnt/research/PFGP" in want[-1]


@pytest.mark.parametrize("flags,label", [(["--gateway", "g", "--node", "n", "--hop", "nested"], "# hop nested"),
                                         (["--gateway", "g", "--node", "n", "--hop", "jump"], "# hop jump"),
                                         (["--gateway", "g", "--node", "n", "--hop", "auto"], "# hop jump"),
                                         (["--gateway", "g"], "# no hop")])
def test_bash_dry_run_labels_the_hop(tmp_path, flags, label):
    out = subprocess.run(["bash", str(SH), "--dry-run", *flags], env=_env(tmp_path), capture_output=True,
                         text=True, timeout=60).stdout.splitlines()
    assert out[0].startswith(label) and out[1] == "ssh"


@needs_pwsh
def test_powershell_dry_run_labels_the_hop(tmp_path):
    p = _run_ps(_ps_env(tmp_path), "-Gateway", "g", "-Node", "n", "-Hop", "nested", "-DryRun")
    assert p.stdout.decode().splitlines()[0].startswith("# hop nested")


def test_bash_script_drops_refused_channels_until_the_tunnel_answers(tmp_path):
    """The jump hop's local forward listens from the moment ssh connects: a
    connection that comes before the server listens (an old GUI tab retrying)
    makes ssh print 'channel N: open failed: connect failed: Connection
    refused'. Noise until the tunnel answers; kept in the error file."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = _forward_env(tmp_path)
    fake = tmp_path / "fakebin" / "ssh"
    fake.write_text(fake.read_text().replace(
        "sleep 0.5\n", "echo 'channel 2: open failed: connect failed: Connection refused' >&2\n"
                       "echo 'channel 2: open failed: connect failed: Connection refused' >&2\nsleep 0.5\n"))
    out, took = _pty_run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--hop", "jump", "--no-open",
                          "--local-port", str(port)], env, b"MACE GUI on n1:")
    assert took is not None, out
    assert "open failed" not in out


def test_bash_script_keeps_refused_channels_for_the_diagnosis(tmp_path):
    env = _stub_ssh_body(tmp_path, "echo 'channel 2: open failed: connect failed: Connection refused' >&2\n"
                                   "echo 'me@n1: Permission denied (publickey).' >&2\nexit 255")
    r = subprocess.run(["bash", str(SH), "--gateway", "me@gw", "--node", "n1", "--no-open"], env=env,
                       capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 1 and "Permission denied" in r.stderr
    assert "open failed" not in r.stderr                 # never confirmed: not shown, but the file has it
    sh = SH.read_text()
    assert 'printf \'%s\\n\' "$l" >> "$TMPD/err"' in sh


# ---- a ConnectTimeout from your ssh config is kept (1.1.6 review): connect.py and both scripts alike

def _stub_ssh_g_timeout(tmp_path, value):
    fakebin = tmp_path / "fakebin-ct"
    fakebin.mkdir()
    (fakebin / "ssh").write_text('#!/bin/sh\n[ "$1" = -G ] || exit 255\n'
                                 f'printf "user netid\\nconnecttimeout {value}\\n"\n')
    (fakebin / "ssh").chmod(0o755)
    return fakebin


@pytest.mark.parametrize("hop", ["jump", "nested"])
@pytest.mark.parametrize("value", ["90", "none"])
def test_config_connect_timeout_parity(tmp_path, hop, value):
    env = _env(tmp_path)
    env["PATH"] = f"{_stub_ssh_g_timeout(tmp_path, value)}:{env.get('PATH', '/usr/bin:/bin')}"
    flags = ["--gateway", "netid@gw.example.edu", "--node", "dev-node", "--hop", hop, "--dry-run"]
    r = subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *flags],
                       env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    want = shlex.split([ln for ln in r.stdout.splitlines() if ln.startswith("ssh ")][0])
    if value == "90":
        assert "ConnectTimeout=20" not in want and "ConnectTimeout=120" not in want
        assert ("ConnectTimeout=90" in want[-1]) is (hop == "nested")
    else:
        # through -J the gateway's login (a passphrase, 2FA) happens inside the node's ConnectTimeout
        assert ("ConnectTimeout=120" if hop == "jump" else "ConnectTimeout=20") in want
    got = _argv_lines(subprocess.run(["bash", str(SH), *flags], env=env, capture_output=True, text=True,
                                     timeout=60).stdout)
    assert got == want
    if PWSH:
        pe = dict(env, APPDATA=str(tmp_path / "appdata"))
        pe.pop("USERNAME", None)
        ps = _run_ps(pe, "-Gateway", "netid@gw.example.edu", "-Node", "dev-node", "-Hop", hop, "-DryRun")
        assert ps.returncode == 0, ps.stderr.decode()
        args, _ = _ps_dry(ps.stdout)
        assert args == "".join(a + "\n" for a in want[1:])


# ------------------------------------------------------------------ --save / -Save and the first run
SAVED = "Saved the profile "


def _sub(tmp_path, name):
    (tmp_path / name).mkdir(exist_ok=True)
    return tmp_path / name


def _flags(prof):
    """A profile as mace gui connect's (and mace-gui-connect.sh's) flags."""
    out = []
    for k in ("gateway", "jump", "node", "hop", "dir", "mace", "setup", "conda"):
        if k in prof:
            out += [f"--{k}", prof[k]]
    if "local_port" in prof:
        out += ["--local-port", str(prof["local_port"])]
    out += [f"--ssh-option={x}" for x in prof.get("ssh_options", [])]
    for x in prof.get("roots", []):
        out += ["--root", x]
    if prof.get("open") is False:
        out.append("--no-open")
    return out


def _ps_flags(prof):
    """The same profile as the .ps1's parameters, in PowerShell syntax (for -Command)."""
    names = {"gateway": "Gateway", "jump": "Jump", "node": "Node", "hop": "Hop", "dir": "Dir", "mace": "Mace",
             "setup": "Setup", "conda": "Conda"}
    out = [f"-{n} {CS._ps_str(prof[k])}" for k, n in names.items() if k in prof]
    if "local_port" in prof:
        out.append(f"-LocalPort {int(prof['local_port'])}")
    for k, n in (("ssh_options", "SshOption"), ("roots", "Root")):
        if prof.get(k):
            out.append(f"-{n} " + ",".join(CS._ps_str(x) for x in prof[k]))
    if prof.get("open") is False:
        out.append("-NoOpen")
    return " ".join(out)


def _run_ps_cmd(env, args_text, script=PS1):
    return subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-Command",
                           f"& {CS._ps_str(str(script))} {args_text}; exit $LASTEXITCODE"], env=env,
                          capture_output=True, timeout=120, stdin=subprocess.DEVNULL)


def _conf(env):
    return Path(env["XDG_CONFIG_HOME"]) / "mace" / "connect.toml"


def _sh(env, *args, **kw):
    return subprocess.run(["bash", str(SH), *args], env=env, capture_output=True, timeout=60,
                          stdin=subprocess.DEVNULL, **kw)


def _py(env, *args):
    return subprocess.run([sys.executable, str(REPO / "mace_cli"), "--no-banner", "gui", "connect", *args],
                          env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)


def _unsaved(lines):
    return [ln for ln in lines if not ln.startswith(SAVED)]


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_save_parity_with_mace_gui_connect(tmp_path, name):
    """--save p with a profile's flags writes what mace gui connect --save p writes, and the
    --dry-run after it is the same argv."""
    a, b = _env(_sub(tmp_path, "a")), _env(_sub(tmp_path, "b"))
    flags = _flags(PROFILES[name])
    r = _sh(a, *flags, "--save", "p", "--dry-run", text=True)
    assert r.returncode == 0, r.stderr
    py = _py(b, *flags, "--save", "p", "--dry-run")
    assert py.returncode == 0, py.stderr
    assert C.load_profiles(_conf(a)) == C.load_profiles(_conf(b)) == {"defaults": {"profile": "p"},
                                                                      "profiles": {"p": PROFILES[name]}}
    assert f"{SAVED}p in {_conf(a)}." in r.stdout
    want = shlex.split([ln for ln in py.stdout.splitlines() if ln.startswith("ssh ")][0])
    assert _unsaved(_argv_lines(r.stdout)) == want


@needs_pwsh
@pytest.mark.parametrize("name", sorted(PROFILES))
def test_powershell_save_parity_with_mace_gui_connect(tmp_path, name):
    a, b = _ps_env(_sub(tmp_path, "a")), _env(_sub(tmp_path, "b"))
    p = _run_ps_cmd(a, _ps_flags(PROFILES[name]) + " -Save -SaveAs p -DryRun")
    assert p.returncode == 0, p.stderr.decode()
    py = _py(b, *_flags(PROFILES[name]), "--save", "p", "--dry-run")
    assert C.load_profiles(_conf(a)) == C.load_profiles(_conf(b))
    want = shlex.split([ln for ln in py.stdout.splitlines() if ln.startswith("ssh ")][0])
    out = p.stdout.decode("utf-8").replace("\r\n", "\n")
    assert f"{SAVED}p in {_conf(a)}." in out
    kept = "".join(ln + "\n" for ln in _unsaved(out.split("\n")))
    assert _ps_dry(kept.encode())[0].splitlines() == want[1:]


MERGE = {"defaults": {"profile": "other"},
         "profiles": {"other": {"gateway": "o@gw", "node": "o1", "dir": "~/o"},
                      "t": {"gateway": "me@gw", "node": "n1", "dir": "~/x", "slurm": True,
                            "slurm_time": "1:00:00", "remote_shell": "bash", "custom": "keep me"}}}


def _merge_file(env):
    text = C.dump_profiles(MERGE).replace("[profiles.t]\n", "[profiles.t]\n# my own note\n")
    _conf(env).parent.mkdir(parents=True, exist_ok=True)
    _conf(env).write_text(text, encoding="utf-8")
    return text


def _outside(text, section):
    """The lines of text outside [section]."""
    out, inside = [], False
    for ln in text.split("\n"):
        if ln.startswith("["):
            inside = ln == f"[{section}]"
        if not inside:
            out.append(ln)
    return out


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
def test_save_merges_into_its_own_section_only(tmp_path, kind):
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    env = _ps_env(tmp_path) if kind == "pwsh" else _env(tmp_path)
    run = (lambda e, *a: _sh(e, *a)) if kind == "bash" else (lambda e, *a: _run_ps_cmd(e, " ".join(a)))
    before = _merge_file(env)
    args = ("t", "--node", "n2", "--save", "--dry-run") if kind == "bash" else ("t", "-Node", "n2", "-Save",
                                                                                 "-DryRun")
    r = run(env, *args)
    assert r.returncode == 0, r.stderr
    after = _conf(env).read_text(encoding="utf-8")
    want = {"defaults": dict(MERGE["defaults"]), "profiles": {k: dict(v) for k, v in MERGE["profiles"].items()}}
    want["profiles"]["t"]["node"] = "n2"
    assert C.load_profiles(_conf(env)) == want
    assert _outside(after, "profiles.t") == _outside(before, "profiles.t")
    assert "# my own note" in after
    r = run(env, *args)
    assert r.returncode == 0 and _conf(env).read_text(encoding="utf-8") == after      # idempotent


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
def test_save_as_another_name_copies_the_keys_mace_gui_connect_copies(tmp_path, kind):
    """t saved as j2: the slurm and remote_shell keys go along (PROFILE_KEYS), custom does not."""
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    a = _ps_env(_sub(tmp_path, "a")) if kind == "pwsh" else _env(_sub(tmp_path, "a"))
    b = _env(_sub(tmp_path, "b"))
    _merge_file(a)
    _merge_file(b)
    r = (_sh(a, "t", "--save", "j2", "--dry-run") if kind == "bash"
         else _run_ps_cmd(a, "t -SaveAs j2 -DryRun"))
    assert r.returncode == 0, r.stderr
    _py(b, "t", "--save", "j2", "--dry-run")
    got = C.load_profiles(_conf(a))
    assert got == C.load_profiles(_conf(b))
    assert got["profiles"]["j2"]["slurm_time"] == "1:00:00" and "custom" not in got["profiles"]["j2"]


ESC = {"gateway": "me@gw.example.edu", "node": "dev-node-01",
       "dir": 'C:\\Users\\me\\tmp q"uote\\ tab\there nl\nx del\x7f caf\u00e9 \x01 \U0001F600',
       "setup": "echo '\\t' \"$X\"", "roots": ["a\\tb", "x\\\\y", "\u00e9\t"]}


@pytest.mark.parametrize("lc", ["C", "C.UTF-8"])
def test_save_escapes_round_trip(tmp_path, lc):
    env = dict(_env(tmp_path), LC_ALL=lc)
    r = _sh(env, *_flags(ESC), "--save", "e", "--dry-run")
    assert r.returncode == 0, r.stderr
    text = _conf(env).read_text(encoding="utf-8")
    assert C.load_profiles(_conf(env))["profiles"]["e"] == ESC
    assert "\\u007f" in text and "\\u0001" in text and "caf\u00e9" in text      # as _qstr: only C0 and DEL
    r = _sh(_env(tmp_path), "--dry-run")
    want = _want(tmp_path, text)
    assert "".join(a + "\n" for a in _argv_lines(r.stdout.decode("utf-8"))) == "".join(a + "\n" for a in want)


@needs_pwsh
def test_powershell_save_escapes_round_trip(tmp_path):
    env = _ps_env(tmp_path)
    p = _run_ps_cmd(env, _ps_flags(ESC) + " -SaveAs e")
    assert C.load_profiles(_conf(env))["profiles"]["e"] == ESC, p.stderr.decode()
    assert C.dump_profiles({"profiles": {"e": ESC}}).split("[profiles.e]\n")[1] in _conf(env).read_text("utf-8")


def _form_checks(conf):
    raw = conf.read_bytes()
    assert raw.startswith(C.HEADER.encode()) and b"\r" not in raw            # no BOM, LF only
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    if os.name == "posix":
        assert (conf.stat().st_mode & 0o777) == 0o600
    assert [p.name for p in conf.parent.iterdir()] == ["connect.toml"]       # no temporary file left


def test_save_file_form(tmp_path):
    env = _env(tmp_path)
    r = _sh(env, "--gateway", "me@gw", "--node", "n1", "--save", "--dry-run")
    assert r.returncode == 0, r.stderr
    _form_checks(_conf(env))
    assert _conf(env).read_text() == C.HEADER + '\n[defaults]\nprofile = "default"\n\n[profiles.default]\n' \
                                                 'gateway = "me@gw"\nnode = "n1"\n'


@needs_pwsh
def test_powershell_save_file_form(tmp_path):
    env = _ps_env(tmp_path)
    p = _run_ps_cmd(env, "-Gateway me@gw -Node n1 -Save -DryRun")
    assert p.returncode == 0, p.stderr.decode()
    _form_checks(_conf(env))
    assert _conf(env).read_text() == C.HEADER + '\n[defaults]\nprofile = "default"\n\n[profiles.default]\n' \
                                                 'gateway = "me@gw"\nnode = "n1"\n'


REFUSED = {
    "multiline": '[defaults]\nprofile = "p"\n\n[profiles.p]\ngateway = "gw"\nssh_options = [\n  "-v",\n]\n',
    "literal": "[profiles.p]\nnode = 'lit'\n",
    "inline": '[profiles]\np = { gateway = "gw" }\n',
    "dotted": '[profiles]\np.gateway = "gw"\n',
    "subtable": '[profiles.p]\ngateway = "gw"\n\n[profiles.p.extra]\nx = 1\n',
    "root-dotted": 'profiles.p.gateway = "gw"\n',
    "triple-quoted": '[profiles.q]\nsetup = """\n[profiles.p]\n"""\n',
    "quoted-header": '[profiles."p"]\ngateway = "gw"\n',
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_save_refuses_a_form_it_cannot_rewrite(tmp_path, case):
    """A profile in a form the script cannot rewrite: nothing written, exit 2 (else a file tomllib refuses)."""
    import tomllib
    tomllib.loads(REFUSED[case])                                              # valid TOML, every one
    for kind in ("bash", "pwsh"):
        if kind == "pwsh" and PWSH is None:
            continue
        env = _ps_env(_sub(tmp_path, kind)) if kind == "pwsh" else _env(_sub(tmp_path, kind))
        _conf(env).parent.mkdir(parents=True)
        _conf(env).write_bytes(REFUSED[case].encode())
        r = (_sh(env, "p", "--gateway", "gw2", "--save", "--dry-run") if kind == "bash"
             else _run_ps_cmd(env, "p -Gateway gw2 -Save -DryRun"))
        assert r.returncode == 2, (kind, r.stdout, r.stderr)
        assert b"connect.toml has a form this script cannot rewrite (line " in r.stderr, kind
        assert _conf(env).read_bytes() == REFUSED[case].encode()
        assert [p.name for p in _conf(env).parent.iterdir()] == ["connect.toml"]


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
def test_save_drops_crlf_and_a_byte_order_mark(tmp_path, kind):
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    env = _ps_env(tmp_path) if kind == "pwsh" else _env(tmp_path)
    text = C.dump_profiles({"defaults": {"profile": "w"}, "profiles": {"w": {"gateway": "me@gw", "node": "n1"},
                                                                     "x": {"gateway": "x@gw"}}})
    _conf(env).parent.mkdir(parents=True)
    _conf(env).write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
    r = _sh(env, "--node", "n2", "--save", "--dry-run") if kind == "bash" else _run_ps_cmd(env, "-Node n2 -Save -DryRun")
    assert r.returncode == 0, r.stderr
    _form_checks(_conf(env))
    assert C.load_profiles(_conf(env))["profiles"] == {"w": {"gateway": "me@gw", "node": "n2"},
                                                       "x": {"gateway": "x@gw"}}


def test_save_names(tmp_path):
    env = _env(tmp_path)
    r = _sh(env, "--gateway", "g", "--save", "bad name", "--dry-run", text=True)
    assert r.returncode == 2 and "mace-gui-connect: profile names use letters, digits, - and _" in r.stderr
    assert not _conf(env).exists()
    # no name: the positional profile, then the [defaults] profile, then "default"
    assert _sh(env, "work", "--gateway", "g", "--save", "--dry-run").returncode == 0
    assert C.load_profiles(_conf(env)) == {"defaults": {"profile": "work"}, "profiles": {"work": {"gateway": "g"}}}
    assert _sh(env, "--node", "n9", "--save", "--dry-run").returncode == 0
    assert C.load_profiles(_conf(env))["profiles"]["work"] == {"gateway": "g", "node": "n9"}
    env2 = _env(_sub(tmp_path, "2"))
    assert _sh(env2, "--gateway", "g", "--save=", "--dry-run").returncode == 0
    assert list(C.load_profiles(_conf(env2))["profiles"]) == ["default"]


@needs_pwsh
def test_powershell_save_names(tmp_path):
    env = _ps_env(tmp_path)
    p = _run_ps_cmd(env, "-Gateway g -SaveAs 'bad name' -DryRun")
    assert p.returncode == 2 and b"profile names use letters, digits, - and _" in p.stderr
    assert not _conf(env).exists()
    assert _run_ps_cmd(env, "work -Gateway g -Save -DryRun").returncode == 0
    assert _run_ps_cmd(env, "-Node n9 -Save -DryRun").returncode == 0
    assert C.load_profiles(_conf(env)) == {"defaults": {"profile": "work"},
                                           "profiles": {"work": {"gateway": "g", "node": "n9"}}}


def test_bash_save_writes_the_windows_file_under_git_bash(tmp_path):
    env = _fake_windows_bash(tmp_path, "MINGW64_NT-10.0-22631", with_cygpath=True)
    r = _sh(env, "--gateway", "me@gw", "--node", "n1", "--dir", "/c/x", "--save", "--dry-run", text=True)
    assert r.returncode == 0, r.stderr
    win = tmp_path / "win" / "mace" / "connect.toml"
    assert f"saving to the profiles of Windows' mace gui connect in {win}" in r.stderr
    assert f"{SAVED}default in {win}." in r.stdout
    assert C.load_profiles(win)["profiles"]["default"] == {"gateway": "me@gw", "node": "n1", "dir": "/c/x"}
    assert not _conf(env).exists()


@pytest.mark.parametrize("kind", ["bash", "powershell"])
def test_save_in_an_exported_copy_keeps_its_filled_values_only(tmp_path, kind):
    if kind == "powershell" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    out = tmp_path / ("c.sh" if kind == "bash" else "c.ps1")
    out.write_text(CS.export_script(kind, {"gateway": "me@gw", "node": "n1"}), encoding="utf-8")
    if kind == "bash":
        env = _env(tmp_path)
        r = subprocess.run(["bash", str(out), "--save", "--dry-run"], env=env, capture_output=True, timeout=60)
    else:
        env = _ps_env(tmp_path)
        r = _run_ps_cmd(env, "-Save -DryRun", script=out)
    assert r.returncode == 0, r.stderr
    assert C.load_profiles(_conf(env))["profiles"] == {"default": {"gateway": "me@gw", "node": "n1"}}


# the first run: the questions of mace gui connect, read from its source
def _first_run_strings():
    import inspect
    src = inspect.getsource(C.first_run_prompts)
    return re.findall(r'ask\("([^"]+)"\)', src), re.findall(r'say\("([^"]+)"\)', src)


def test_first_run_strings_are_in_both_scripts():
    qs, says = _first_run_strings()
    assert len(qs) == 7 and len(says) == 2
    sh, ps = SH.read_text(), PS1.read_text()
    for s in qs + says + ["No connection profile yet: a few questions (saved to ", ", no passwords)."]:
        assert s in sh and s in ps, s
    code = "\n".join(c for _, c in _ps_code_lines())
    for word in ("Read-Host", "Set-Content", "Out-File", "Move-Item"):
        assert word not in code, word
    assert re.search(r"UTF8Encoding\(?\s*\$false", code) and "[System.IO.File]::Replace(" in code
    params = set(re.findall(r"\[(?:string|int|string\[\]|switch)\]\$(\w+)", ps))
    assert {"Save", "SaveAs"} <= params
    assert {"save"} <= set(re.findall(r"^\s+--([a-z-]+)[)=]", sh, re.M))


def _stub_ssh_255(tmp_path):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir(exist_ok=True)
    (fakebin / "ssh").write_text("#!/bin/sh\nexit 255\n")
    (fakebin / "ssh").chmod(0o755)
    return fakebin


def _pty_dialog(argv, env, answers, limit=60.0):
    """Run argv on a terminal; write each reply when its question shows. -> (output, exit code or None)."""
    pty = pytest.importorskip("pty")
    import select
    import signal
    import time
    pid, fd = pty.fork()
    if pid == 0:                                    # pragma: no cover - the child
        os.execvpe(argv[0], argv, env)
    buf, pos, todo, code, t0 = b"", 0, list(answers), None, time.monotonic()
    try:
        while time.monotonic() - t0 < limit:
            r, _, _ = select.select([fd], [], [], 0.2)
            if r:
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    data = b""
                if data:
                    buf += data
                    continue
            elif todo and todo[0][0].encode() in buf[pos:]:
                # the question shows and the program went quiet: it waits for the reply now
                pos = buf.index(todo[0][0].encode(), pos) + len(todo[0][0].encode())
                os.write(fd, todo.pop(0)[1].encode())
                continue
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                code = os.waitstatus_to_exitcode(status)
                pid = 0
                break
    finally:
        if pid:
            try:
                os.killpg(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError, PermissionError):
                pass
        os.close(fd)
    return buf.decode("utf-8", errors="replace").replace("\r\n", "\n"), code


# the questions in order: Gateway (asked again after a blank), Node, Jump, Folder, Setup, mace, profile name
FIRST_ANSWERS = ["", "me@gw.example.edu", "dev-node-01", "", "~/runs", "module load Python", "", "bad name"]


def _first_run_argv(kind):
    return ["bash", str(SH)] if kind == "bash" else [PWSH, "-NoProfile", "-File", str(PS1)]


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
def test_first_run_asks_mace_gui_connects_questions_and_saves(tmp_path, kind):
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    env = _ps_env(tmp_path) if kind == "pwsh" else _env(tmp_path)
    env["PATH"] = f"{_stub_ssh_255(tmp_path)}:{env.get('PATH', '/usr/bin:/bin')}"
    qs, says = _first_run_strings()
    order = [qs[0]] + qs
    out, code = _pty_dialog(_first_run_argv(kind), env, [(q, a + "\n") for q, a in zip(order, FIRST_ANSWERS)])
    assert code is not None, out
    # the dev-node hint right after the gateway, then the node, and only then the jump host
    assert qs[1].startswith("Node to run on") and qs[2].startswith("Jump host before the gateway")
    seen = [f"No connection profile yet: a few questions (saved to {_conf(env)}, no passwords).", qs[0], qs[0],
            says[0]] + qs[1:] + [says[1], f"{SAVED}default in {_conf(env)}."]
    at = 0
    for s in seen:
        at = out.index(s, at) + len(s)                                       # each one, in this order
    assert "): : " not in out and ": :" not in out
    answers = iter(FIRST_ANSWERS)
    got = C.first_run_prompts(lambda q: next(answers), say=lambda s: None)
    name = got.pop("_name")
    assert C.load_profiles(_conf(env)) == {"defaults": {"profile": name}, "profiles": {name: got}}


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
@pytest.mark.parametrize("key,at", [("\x04", 0), ("\x03", 3)])
def test_first_run_end_of_input_or_ctrl_c_writes_nothing(tmp_path, kind, key, at):
    """Ctrl+D at the gateway question ends the run (no loop); Ctrl+C at question 3 writes nothing."""
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    if kind == "pwsh" and key == "\x03" and os.name != "nt":
        pytest.skip("pwsh outside Windows holds Ctrl+C in [Console]::ReadLine; Windows checks it in a console")
    env = _ps_env(tmp_path) if kind == "pwsh" else _env(tmp_path)
    qs, _ = _first_run_strings()
    replies = [(q, a + "\n") for q, a in zip(qs[:at], FIRST_ANSWERS[1:])] + [(qs[at], key)]
    out, code = _pty_dialog(_first_run_argv(kind), env, replies, limit=30.0)
    assert code is not None and code != 0, out
    assert not _conf(env).exists()
    if not _conf(env).parent.exists():
        return
    assert list(_conf(env).parent.iterdir()) == []


@pytest.mark.parametrize("kind", ["bash", "pwsh"])
def test_first_run_needs_a_terminal_and_no_dry_run(tmp_path, kind):
    if kind == "pwsh" and PWSH is None:
        pytest.skip("needs pwsh (PowerShell 7) to run the .ps1")
    env = _ps_env(tmp_path) if kind == "pwsh" else _env(tmp_path)
    if kind == "bash":
        r, flags = _sh(env, text=True), ("--gateway", "--node", "--dir")
        err = r.stderr
    else:
        r, flags = _run_ps(env), ("-Gateway", "-Node", "-Dir")
        err = r.stderr.decode()
    assert r.returncode == 2
    assert (f"mace-gui-connect: no profile yet. Pass {flags[0]} <login host> (and usually {flags[1]} <dev node> "
            f"and {flags[2]} <folder>), or run it in a terminal to answer a few questions.") in err
    assert not _conf(env).exists()
    out, code = _pty_dialog(_first_run_argv(kind) + ["--dry-run" if kind == "bash" else "-DryRun"], env, [])
    assert code == 2 and "Gateway (" not in out and "no profile yet" in out


# A Ctrl+Z inside an answer ("me@host", Ctrl+Z, Enter in a Windows console) ends input, as a line-leading one
# does: [Console]::ReadLine() and Python's input() return the text with U+001A, and neither Trim() nor strip()
# removes it. A terminal elsewhere sends Ctrl+Z as SIGTSTP, so the answer is fed on stdin here.
def _ps_ask_function():
    m = re.search(r"(?ms)^function Ask\(.*?^}$", PS1.read_text())
    assert m, "function Ask not found in the .ps1"
    return m.group(0)


PS_HOST = PWSH or (shutil.which("powershell") if os.name == "nt" else None)


@pytest.mark.skipif(PS_HOST is None, reason="needs PowerShell (pwsh, or powershell.exe on Windows)")
@pytest.mark.parametrize("line,code,got", [("me@host\x1a\n", 2, None), ("\x1a\n", 2, None),
                                           ("  me@host \n", 0, "me@host")])
def test_powershell_ask_treats_ctrl_z_in_an_answer_as_end_of_input(tmp_path, line, code, got):
    """The .ps1's own Ask function, its answer read from stdin: exit 2 for an answer with U+001A."""
    script = tmp_path / "ask.ps1"
    script.write_text(_ps_ask_function() + '\n$a = Ask "Gateway: "\n[Console]::Out.WriteLine("GOT[" + $a + "]")\n'
                      "exit 0\n", encoding="utf-8")
    argv = [PS_HOST, "-NoProfile", "-NonInteractive"] + (["-ExecutionPolicy", "Bypass"] if os.name == "nt" else [])
    env = {**_env(tmp_path), "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1", "POWERSHELL_TELEMETRY_OPTOUT": "1",
           "POWERSHELL_UPDATECHECK": "Off"}
    r = subprocess.run(argv + ["-File", str(script)], input=line.encode("utf-8"), env=env, capture_output=True,
                       timeout=120)
    out = r.stdout.decode("utf-8", errors="replace")
    assert r.returncode == code, (out, r.stderr.decode("utf-8", errors="replace"))
    assert ("GOT[" in out) == (got is not None), out
    if got is not None:
        assert f"GOT[{got}]" in out


def test_first_run_prompts_treats_ctrl_z_in_an_answer_as_end_of_input():
    asked = []

    def ask(q):
        asked.append(q)
        return "me@host\x1a"
    with pytest.raises(EOFError):
        C.first_run_prompts(ask, say=lambda s: None)
    assert len(asked) == 1 and asked[0].startswith("Gateway")       # not asked again, not saved as the gateway
    answers = iter(["me@gw.example.edu", "dev-node\x1a"])
    with pytest.raises(EOFError):
        C.first_run_prompts(lambda q: next(answers), say=lambda s: None)


def test_mace_gui_connect_ctrl_z_in_an_answer_exits_2_and_saves_nothing(tmp_path, monkeypatch):
    class _Tty:
        def isatty(self):
            return True
    answers = iter(["me@host\x1a"])
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert C.main(["--save"]) == 2
    assert not (tmp_path / "cfg").exists() and not (tmp_path / "home").exists()
