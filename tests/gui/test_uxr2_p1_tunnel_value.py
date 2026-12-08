"""U-182 (b): the tunnel line a server sends to the page (/api/info "tunnel", which the lost-connection banner
offers to rerun) is empty when no login host is known, so the page never holds the placeholder LOGIN_HOST; a known
host fills it. The terminal's hint keeps its placeholder (tests/gui/test_tunnel_hint_paste_safe.py and the others pin
it). The real `mace gui`, no browser."""
import guiharness as H
import p4util as U


def _info(tmp, **env):
    root = tmp / "root"
    root.mkdir()
    (root / "a.cif").write_text((H.EXAMPLES / "structures" / "Si.cif").read_text())
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_SITE_CONFIG="none", **env)
    try:
        return U.req(base, "api/info")[2]
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def test_no_login_host_known(tmp_path):
    info = _info(tmp_path, MACE_GUI_GATEWAY="")
    assert info["tunnel"] == "", info["tunnel"]


def test_a_known_login_host(tmp_path):
    info = _info(tmp_path, MACE_GUI_GATEWAY="login.example.edu")
    assert info["tunnel"].startswith("ssh -N -J ") and "@login.example.edu " in info["tunnel"], info["tunnel"]
    assert "LOGIN_HOST" not in info["tunnel"]
