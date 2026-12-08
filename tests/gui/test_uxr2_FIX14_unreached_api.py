"""The Explorer's listing stops at 4000 files; when it stops it names the folders it did not reach or left part-way
(``unreached``, shallowest first, each with ``partial``), never a hidden one or a link. Through the real ``mace_cli
gui`` subprocess and HTTP."""
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)

CIF = "data_x\n_cell_length_a 4.2\n"


def fill(folder, n):
    folder.mkdir(parents=True)
    for i in range(n):
        (folder / f"f{i:05d}.cif").write_text(CIF)


def test_a_cut_listing_names_the_folders_it_did_not_reach(tmp_path, home):
    big = home / "big"
    fill(big / "a", 4000)
    fill(big / "b", 1)
    (big / ".old").mkdir()
    (big / ".old" / "y.cif").write_text(CIF)
    (big / "lnk").symlink_to(big / "b")
    s = Srv(tmp_path, big)
    try:
        st, r = s.req("api/files")
        assert st == 200 and r["truncated"] is True and len(r["files"]) == 4000, (st, r.get("truncated"))
        assert r["unreached"] == [{"path": "b", "partial": False}], r["unreached"]
    finally:
        s.stop()


def test_a_folder_left_part_way_is_partial_and_comes_first(tmp_path, home):
    big = home / "big"
    fill(big / "a" / "deep", 4001)
    fill(big / "a" / "later", 1)
    fill(big / "b", 1)
    s = Srv(tmp_path, big)
    try:
        st, r = s.req("api/files")
        assert st == 200 and r["truncated"] is True
        assert r["unreached"] == [{"path": "a", "partial": True}, {"path": "b", "partial": False},
                                  {"path": "a/deep", "partial": True}, {"path": "a/later", "partial": False}], \
            r["unreached"]
    finally:
        s.stop()


def test_a_whole_listing_has_none(tmp_path, home):
    s = Srv(tmp_path, home / "projA")
    try:
        st, r = s.req("api/files")
        assert st == 200 and r["truncated"] is False and r["unreached"] == []
    finally:
        s.stop()
