"""A stand-in for the PORMAKE worker: answers each request with the answer recorded in a transcript.

    python replay_worker.py transcript.jsonl

The transcript (written by ``record_transcript.py`` through ``tee_worker.py``) holds the real worker's hello line,
then one ``{"request", "answer"}`` line per request. A request is matched by its canonical JSON; one that is not
in the transcript answers ``{"ok": false, "code": "error", "message": "not in the transcript: ..."}``.
Standard library only.
"""
import json
import sys


def _key(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def main():
    hello, answers = {"op": "hello", "protocol": 1}, {}
    with open(sys.argv[1], encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            line = json.loads(raw)
            if "hello" in line:
                hello = line["hello"]
            else:
                answers.setdefault(_key(line["request"]), line["answer"])
    print(json.dumps(hello), flush=True)
    for raw in sys.stdin:
        if not raw.strip():
            continue
        req = json.loads(raw)
        if req.get("op") == "quit":
            break
        ans = answers.get(_key(req), {"ok": False, "code": "error", "message": "not in the transcript: " + _key(req)})
        print(json.dumps(ans), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
