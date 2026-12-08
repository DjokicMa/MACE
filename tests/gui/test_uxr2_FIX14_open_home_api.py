"""File > Open Folder opens the home folder (round 322): its listing shows no hidden name, and its credentials and
hidden files are never read through any route (the hidden-read rule), while a project file opens; the database
dialog counts no output inside a hidden folder. Through the real ``mace_cli gui`` subprocess and HTTP."""
import shutil

from test_open_folder_api import Srv

import guiharness as H


def test_the_home_opens_and_its_hidden_files_stay_hidden(tmp_path):
    home = tmp_path / "home"
    for rel, text in ((".ssh/id_rsa", "PRIVATE KEY\n"), (".Xauthority", "cookie\n"),
                      (".config/mace/mp_api_key.env", "MP_API_KEY=x\n")):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text(text)
    (home / "proj").mkdir()
    shutil.copyfile(H.EXAMPLES / "structures" / "MgO.cif", home / "proj" / "a.cif")
    (home / ".old").mkdir()
    shutil.copyfile(H.EXAMPLES / "outputs" / "Si_sp.out", home / ".old" / "y.out")
    s = Srv(tmp_path, home / "proj")
    try:
        st, body = s.req("api/open-folder", {"path": str(home)})
        assert st == 200, body
        st, files = s.req("api/files")
        paths = {f["path"] for f in files["files"]}
        assert "proj/a.cif" in paths and not any(p.startswith(".") or "/." in p for p in paths), paths
        for rel in (".ssh/id_rsa", ".Xauthority", ".config/mace/mp_api_key.env", ".old/y.out"):
            for route in ("text", "file"):
                st, r = s.req(f"api/{route}?path={rel}")
                assert st == 403, (route, rel, st, r)
        st, r = s.req("api/text?path=proj/a.cif")
        assert st == 200, r
        st, r = s.req("api/db/build/info?folder=.")
        assert st == 200 and r["outputs"] == 0, r
    finally:
        s.stop()
