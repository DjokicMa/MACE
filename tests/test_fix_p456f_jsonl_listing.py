"""F456-86 (FIX-P456f part f3): the Explorer lists a pre-screen's ``index.jsonl`` (the index an enumeration job or
an MLIP pre-screen writes, ``mace/builder/jobs.py`` and ``screen.py`` ``INDEX_FILE``), and no other ``.jsonl``:
every other JSON-lines file stays out of the listing as in 1.1.6. The narrowing was the choice ruled on 2026-11-20
(of two: narrow to the index, or list every ``.jsonl`` as a change), so 1.1.6's listing holds for every other
``.jsonl`` and no listed change is made.

The 1.1.6 listing below was read by running ``v1.1.6``'s ``GuiState.list_files`` (``git archive v1.1.6 mace``) on
this very folder, 2026-11-20: ``{"notes.json": "json", "screen/job.json": "json"}``."""
from mace.builder import jobs, screen

V116 = {"notes.json": "json", "screen/job.json": "json"}


def _folder(root):
    (root / "screen").mkdir()
    (root / "logs").mkdir()
    (root / "screen" / "index.jsonl").write_text('{"id": 0}\n')
    (root / "screen" / "job.json").write_text("{}\n")
    (root / "logs" / "fake_slurm_log.jsonl").write_text('{"t": 1}\n')
    (root / "x.jsonl").write_text('{"a": 1}\n')
    (root / "notes.json").write_text("{}\n")
    (root / "index.jsonl").write_text('{"id": 1}\n')


def _listing(root):
    from mace.gui import server
    return {f["path"]: f["kind"] for f in server.GuiState(root, "t").list_files()["files"]}


def test_the_index_name_is_the_builders_own():
    assert jobs.INDEX_FILE == screen.INDEX_FILE == "index.jsonl"


def test_only_a_pre_screen_index_is_listed_of_the_jsonl_files(tmp_path):
    _folder(tmp_path)
    assert _listing(tmp_path) == {**V116, "index.jsonl": "json", "screen/index.jsonl": "json"}


def test_every_other_file_lists_as_in_1_1_6(tmp_path):
    _folder(tmp_path)
    got = _listing(tmp_path)
    assert {p: k for p, k in got.items() if not p.endswith("index.jsonl")} == V116


def test_the_kind_by_name():
    from mace.gui import filekind
    assert filekind.kind_by_name("index.jsonl") == "json"
    assert filekind.kind_by_name("x.jsonl") == ""
    assert filekind.kind_by_name("fake_slurm_log.jsonl") == ""
    assert filekind.kind_by_name("a.json") == "json"
