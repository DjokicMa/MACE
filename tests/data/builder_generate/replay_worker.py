"""A stand-in for the MatterGen worker: answers each request with the answer recorded in a transcript.

    python replay_worker.py transcript.jsonl [--die-after N] [--started FILE]

The transcript (written by ``record_transcript.py`` through ``tee_worker.py``) holds the real worker's hello line,
then one ``{"request", "answer"}`` line per request. A request is matched by its canonical JSON; one that is not
in the transcript answers ``{"ok": false, "code": "error", "message": "not in the transcript: ..."}``.
``--die-after N``: after N answers, the next request makes it print a last line to stderr and exit 1 (a worker that
dies mid-job). ``--started FILE``: write FILE when it starts (a test that no worker started checks it is absent).
Standard library only.
"""
import json
import sys

DIED = "RuntimeError: CUDA error: an illegal memory access was encountered (replayed worker death)"


def _key(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def main(argv):
    path, die_after, started = argv[0], None, None
    rest = argv[1:]
    while rest:
        flag, value, rest = rest[0], rest[1], rest[2:]
        if flag == "--die-after":
            die_after = int(value)
        elif flag == "--started":
            started = value
    if started:
        with open(started, "w", encoding="utf-8") as fh:
            fh.write("started\n")
    hello, answers = {"op": "hello", "protocol": 1}, {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            line = json.loads(raw)
            if "hello" in line:
                hello = line["hello"]
            else:
                answers.setdefault(_key(line["request"]), line["answer"])
    print(json.dumps(hello), flush=True)
    n = 0
    for raw in sys.stdin:
        if not raw.strip():
            continue
        req = json.loads(raw)
        if req.get("op") == "quit":
            break
        if die_after is not None and n >= die_after:
            print(DIED, file=sys.stderr, flush=True)
            return 1
        ans = answers.get(_key(req), {"ok": False, "code": "error", "message": "not in the transcript: " + _key(req)})
        print(json.dumps(ans), flush=True)
        n += 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
