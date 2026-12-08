"""Open Folder's "is not a folder" names a folder of the same name in another letter case (Linux names are
case-sensitive: a typed ~/crystal17 is not ~/Crystal17). Through the real ``mace_cli gui`` subprocess and HTTP: the
Open button (POST open-folder) and the dialog's Enter (GET folders)."""
from urllib.parse import quote

from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)


def _both(s, path):
    st1, b1 = s.req("api/open-folder", {"path": path})
    st2, b2 = s.req("api/folders?path=" + quote(path))
    return (st1, b1.get("error")), (st2, b2.get("error"))


def test_a_folder_in_another_letter_case_is_named(tmp_path, home):
    base = home / "projA"
    (base / "Abc").mkdir()
    s = Srv(tmp_path, base)
    try:
        for got in _both(s, f"{base}/ABC"):
            assert got == (404, f"{base}/ABC is not a folder. Did you mean {base}/Abc?"), got
        (base / "abc").mkdir()
        for got in _both(s, f"{base}/ABC"):
            assert got == (404, f"{base}/ABC is not a folder. Did you mean {base}/Abc or {base}/abc?"), got
        (base / "aBc").mkdir()
        (base / "abC").mkdir()
        for got in _both(s, f"{base}/ABC"):
            assert got[1] == (f"{base}/ABC is not a folder. Did you mean {base}/Abc, {base}/aBc or {base}/abC?"), got
    finally:
        s.stop()


def test_a_hidden_folder_or_no_match_keeps_the_old_sentence(tmp_path, home):
    base = home / "projA"
    (base / ".XYZ").mkdir()
    s = Srv(tmp_path, base)
    try:
        for path in (f"{base}/xyz", f"{base}/nothing"):
            for got in _both(s, path):
                assert got == (404, f"{path} is not a folder"), got
    finally:
        s.stop()
