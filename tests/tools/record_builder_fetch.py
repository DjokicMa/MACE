#!/usr/bin/env python3
"""Re-record the Builder's fetch answers listed in tests/data/builder_fetch/MANIFEST.json (PB-R1). Development
tool, not shipped, not collected by pytest; it makes live HTTPS requests, so only a person runs it.

    python tests/tools/record_builder_fetch.py [--only FILE ...]

Each non-synthetic entry's URL is fetched once (no retry) through this file's own ``_open`` (the
``mace/preopt/fetch.py`` form plus the key header; ``tests/test_bld_fetch.py`` checks that it builds the same URL
and headers as ``mace.builder.fetch``), and its body is written to the entry's file, byte for byte, with the
status, content type, size, sha256 and UTC date in the manifest. Response headers are never written. An entry
marked ``"keyed"`` sends the Materials Project key from the ``MP_API_KEY`` environment variable (never an
argument; never printed, logged or written) and is skipped when it is unset. Synthetic entries are hand-written
and skipped.
"""
import argparse
import datetime
import hashlib
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "builder_fetch"
UA = "mace-tool-builder-fetch"            # mace.builder.fetch.UA
TIMEOUT_S = 300.0                         # OQMD's element filter took 150 s on 2026-11-11


def build_request(url, key=None):
    headers = {"User-Agent": UA}
    if key:
        headers["X-API-KEY"] = key
    return urllib.request.Request(url, headers=headers)


class _SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            raise urllib.error.URLError("redirected to another host")      # the key header never leaves its host
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(request, timeout):
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()),
                                         _SameHost())
    try:
        with opener.open(request, timeout=timeout) as r:
            return r.status, r.headers.get_content_type(), r.read()
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.headers.get_content_type(), exc.read()


def record(entry, data=DATA):
    """Fetch one entry and write its body; returns the entry updated (or unchanged when skipped)."""
    key = None
    if entry.get("keyed"):
        key = os.environ.get("MP_API_KEY", "").strip()
        if not key:
            print(f"{entry['file']}: skipped (MP_API_KEY is not set)")
            return entry
    try:
        status, ctype, body = _open(build_request(entry["url"], key), TIMEOUT_S)
    except (urllib.error.URLError, OSError) as exc:          # no retry: the entry keeps its old recording
        print(f"{entry['file']}: not recorded ({type(exc).__name__})")
        return entry
    finally:
        del key
    path = data / entry["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    entry = dict(entry, status=status, content_type=ctype, size=len(body),
                 sha256=hashlib.sha256(body).hexdigest(),
                 fetched=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    print(f"{entry['file']}: HTTP {status}, {len(body)} bytes, sha256 {entry['sha256']}")
    return entry


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", nargs="+", default=None, help="the manifest files to record (default: all)")
    args = p.parse_args(argv)
    manifest = json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8"))
    out = []
    for entry in manifest["entries"]:
        if entry.get("synthetic") or (args.only and entry["file"] not in args.only):
            out.append(entry)
            continue
        out.append(record(entry))
    manifest["entries"] = out
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
