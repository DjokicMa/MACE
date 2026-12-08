"""Move to Trash's question for a top-level folder of a served home: ``files/trash`` with ``measure: true`` answers
what the items hold (files, bytes; links not followed) and moves nothing; a hidden path or one outside the folder is
refused as every read is. Through the real ``mace_cli gui`` subprocess and HTTP."""
from test_open_folder_api import Srv, home  # noqa: F401  (the fake home fixture)


def test_measure_counts_and_moves_nothing(tmp_path, home):
    w = home / "work"
    (w / "sub").mkdir(parents=True)
    (w / "a.cif").write_text("x" * 1000)
    (w / "sub" / "b.txt").write_text("y" * 500)
    (w / ".keep").write_text("z" * 10)                 # inside the folder: it moves with it, so it counts
    (w / "lnk").symlink_to(home / "projA")             # a link: its own size, never followed
    s = Srv(tmp_path, home)
    try:
        gen = s.req("api/info")[1]["root_gen"]
        st, r = s.req("api/files/trash", {"paths": ["work"], "measure": True, "root_gen": gen})
        assert st == 200, r
        assert r["files"] == 3 and r["capped"] is False and r["bytes"] == 1510, r
        assert (w / "a.cif").is_file() and (w / "sub" / "b.txt").is_file()
        for bad in (".ssh", "../elsewhere"):
            st, r = s.req("api/files/trash", {"paths": [bad], "measure": True, "root_gen": gen})
            assert st in (400, 403, 404) and r.get("error"), (bad, st, r)
        assert (home / ".ssh").is_dir()
    finally:
        s.stop()
