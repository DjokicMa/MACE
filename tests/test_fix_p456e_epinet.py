"""FIX-P456e (e2), F456-31: an EPINET framework's record names the archive its net came from.

``record.component_version("epinet")`` said "unknown" (an asset reported nothing), so a recipe recorded
``"epinet": "unknown"``. The fetched set's own ``manifest.json`` (``mace.analysis.epinet.fetch`` writes it with the
archive's date and SHA-256) is the source: the record names both.

Sources (V2): the manifest is written here in fetch's schema (``epinet.ASSET_SCHEMA``, ``ARCHIVE_DATE``); the
SHA-256 is the pinned archive's (``epinet.ARCHIVE_SHA256``).
"""
import json


def _fetched(tmp_path, monkeypatch):
    from mace.analysis import epinet
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgd"))
    d = epinet.folder()
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"schema": epinet.ASSET_SCHEMA, "tool": "epinet",
                                                 "version": epinet.ARCHIVE_DATE, "sha256": epinet.ARCHIVE_SHA256,
                                                 "nets": 1}), encoding="utf-8")
    return epinet


def test_the_record_names_the_archives_date_and_sha256(tmp_path, monkeypatch):
    from mace import builder
    from mace.builder import record
    epinet = _fetched(tmp_path, monkeypatch)
    want = f"{epinet.ARCHIVE_DATE} (SHA-256 {epinet.ARCHIVE_SHA256})"
    assert record.component_version("epinet") == want
    assert record.components_of(builder.get("framework.build_epinet"))["epinet"] == want


def test_before_the_set_is_fetched_it_is_unknown(tmp_path, monkeypatch):
    from mace.builder import record
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty"))
    assert record.component_version("epinet") == "unknown"
