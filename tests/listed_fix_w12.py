"""Adapter for tests/data/listed_changes/W12-cluster-about.json (FIX-W12, twentieth round "Cluster note: say
“about”").

`cluster_about` parses one SLURM maintenance record (``scontrol show res -o``, no offset in its times) in a
child process whose local zone is America/Detroit, at a fixed "now", and returns what `mace cluster` says
about its start in the overview, the fit warning and the reservations table.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ZONE = "America/Detroit"
# 2026-11-01T04:00:00Z = 00:00 EDT, the midnight before clocks go back (02:00 EDT -> 01:00 EST):
# 2026-11-01T00:00Z is day 20758 of the epoch (20758 x 86400 = 1793491200 s), plus 4 h
NOW = 1793491200 + 4 * 3600

_CHILD = r"""
import json, sys, time
if hasattr(time, "tzset"):
    time.tzset()
sys.path.insert(0, sys.argv[1])
from mace.cluster import cli, reservations as R
start, now = sys.argv[2], float(sys.argv[3])
text = ("ReservationName=maint1 StartTime=%s EndTime=2026-11-01T12:00:00 Duration=08:00:00 Nodes=ALL "
        "NodeCnt=11 CoreCnt=1000 Features=(null) PartitionName=(null) Flags=MAINT,IGNORE_JOBS,SPEC_NODES,ALL_NODES "
        "TRES=cpu=1000 Users=root Groups=(null) Accounts=(null) Licenses=(null) State=INACTIVE" % start)
(rec,) = R.parse(text)
row = {**rec, "starts_in_s": rec["start_ts"] - now}
fit = cli.fit_text({"reservations": R.conflicts(86400, now, [{"name": "general-short", "nodes": "n[1-2]"}], [rec])})
table = cli.reservations_text({"reservations": [row]})
ov = cli.overview_text({"cluster": "c", "usage": {"running": 0, "pending": 0, "running_cpus": 0}, "limits": {},
                        "usable_partitions": ["general-short"], "fairshare": [], "quota_warnings": [],
                        "totals": {"nodes": 1, "idle": 1, "mixed": 0, "allocated": 0, "down_drain": 0,
                                   "cpus_free": 1, "cpus_total": 1},
                        "reservations_soon": [row]})
pick = lambda t, s: next((" ".join(x.split()) for x in t.splitlines() if s in x), None)
print(json.dumps({"approx_start": rec.get("approx_start"), "start_ts": rec["start_ts"],
                  "overview": pick(ov, "maint1"), "fit": pick(fit, "maint1"), "table": pick(table, "maint1")}))
"""


def run_child(start, now=NOW):
    env = {k: v for k, v in os.environ.items() if k not in ("TZ", "PYTHONPATH")}
    env["TZ"] = ZONE
    p = subprocess.run([sys.executable, "-c", _CHILD, str(REPO), start, str(now)], env=env, cwd=str(REPO),
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads(p.stdout)


def cluster_about(text):
    """text: the reservation's StartTime as SLURM prints it (local time, no offset)."""
    return run_child(text.strip())
