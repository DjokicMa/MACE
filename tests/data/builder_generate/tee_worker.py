"""Records a transcript of the real MatterGen worker: forwards each request to it and appends the pair.

    python tee_worker.py transcript.jsonl <python> <worker> ...

Every request line goes to the worker; its answer goes back unchanged and is appended to the transcript as
``{"request", "answer"}`` (the hello line as ``{"hello"}``). A request already in the transcript is not written
again. Standard library only.
"""
import json
import subprocess
import sys


def _key(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def main():
    path, argv = sys.argv[1], sys.argv[2:]
    seen = set()
    try:
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = json.loads(raw) if raw.strip() else {}
                if "request" in line:
                    seen.add(_key(line["request"]))
    except FileNotFoundError:
        pass
    child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    hello = child.stdout.readline()
    with open(path, "a", encoding="utf-8") as log:
        if not seen:
            log.write(json.dumps({"hello": json.loads(hello)}, sort_keys=True) + "\n")
        print(hello.rstrip("\n"), flush=True)
        for raw in sys.stdin:
            if not raw.strip():
                continue
            req = json.loads(raw)
            child.stdin.write(raw if raw.endswith("\n") else raw + "\n")
            child.stdin.flush()
            if req.get("op") == "quit":
                break
            ans = child.stdout.readline()
            if _key(req) not in seen:
                seen.add(_key(req))
                log.write(json.dumps({"request": req, "answer": json.loads(ans)}, sort_keys=True) + "\n")
                log.flush()
            print(ans.rstrip("\n"), flush=True)
    child.stdin.close()
    return child.wait()


if __name__ == "__main__":
    sys.exit(main())
