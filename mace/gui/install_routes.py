"""Settings > Install and set up, from the GUI: the rows of ``mace.setup.status`` and the Python packages installer
(``mace setup list`` and ``mace setup install python``'s code, one path for the three surfaces).

GET  install/status?page=P   {rows, loopback, host_writable}: ``status.rows([P])``, a row "installing" while the
                             server runs its install (this installer's task, or the Builder's setup task)
POST install/recheck         {page} -> the same, every owner asked again
POST install/python/plan     {items} -> ``pyextras.make_plan(items)`` (an item outside the page's list: 400 by name)
POST install/python/run      {items, digest, accept: true} -> a task running ``pyextras.install``: its log streams in
                             the task's ``log``; Cancel stops pip and removes what the run added. 400 without
                             ``accept`` or with the plan's problems, 409 while one runs or when the plan changed
POST install/withdraw        {id, accept: true} -> ``status.withdraw(id)``; without ``accept`` a 409 with what
                             withdrawing does; the answer holds the status read again

Every POST already needs the session token, ``X-Requested-With`` and a loopback Host (server.py). A GUI bound to the
network installs only into the Python that runs MACE, as every install here does.
"""
from __future__ import annotations

import datetime
import os
import sysconfig
import threading
from typing import Any, Dict, List, Mapping, Optional

LOG_LINES = 400
_LOCK = threading.Lock()
#: the Builder's setup task (``builder_routes._setup``) for a tool: its row reads "installing" while it runs
BUILDER_SETUP = "builder.setup."


def _loopback(st) -> bool:
    from .server import is_loopback
    return is_loopback(getattr(st, "bind_host", "127.0.0.1"))


def _stamp(t: Optional[float]) -> str:
    if not t:
        return ""
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def running(st) -> Dict[str, Dict[str, Any]]:
    """The server's live installs, by row id: this installer's task (each of its items) and the Builder's setup
    tasks (their tool), with when it started and its last log line."""
    out: Dict[str, Dict[str, Any]] = {}
    tid = getattr(st, "install_python_task", None)
    tasks = getattr(st, "tasks", None)
    if tasks is None:
        return out
    if tid:
        try:
            t = tasks.get(tid)
        except KeyError:
            t = None
        if t is not None and t.state in ("queued", "running"):
            last = (t.log or "").strip().splitlines()[-1:] or [t.message or ""]
            for item in getattr(st, "install_python_items", ()):
                out[item] = {"since": _stamp(t.started or t.created), "last": last[0], "task": t.id}
    for rec in tasks.running():
        if str(rec.get("kind") or "").startswith(BUILDER_SETUP):
            tool = rec["kind"][len(BUILDER_SETUP):]
            last = (rec.get("log") or "").strip().splitlines()[-1:] or [rec.get("message") or ""]
            out.setdefault(tool, {"since": _stamp(rec.get("started")), "last": last[0], "task": rec["id"]})
    return out


def status_answer(st, page: Any, recheck: bool = False) -> Dict[str, Any]:
    from mace.setup import status
    pages = None if page in (None, "") else [page]
    if pages is not None and (not isinstance(page, str) or page not in status.PAGES):
        raise ValueError(f"no page {page!r}: the pages are {', '.join(status.PAGES)}")
    return {"rows": status.rows(pages, recheck=recheck, running=running(st)), "loopback": _loopback(st),
            "host_writable": os.access(sysconfig.get_paths()["purelib"], os.W_OK)}


def _items(body: Mapping[str, Any]) -> List[str]:
    from mace.setup import pyextras
    items = body.get("items")
    if not isinstance(items, list):
        raise ValueError("items is a list of the Python packages page's row ids")
    pyextras.check(items)                     # by name, before anything else
    return items


def _refresh(st) -> None:
    """What was installed, seen at once: the Builder's probes, Clean's and the Calculators' detection."""
    from . import mlip_routes
    from mace.builder import deps
    deps.reset()
    mlip_routes._refresh(st)


def _run_route(handler, body: Dict[str, Any]):
    from mace.preopt import mlip_install
    from mace.setup import pyextras
    from . import mlip_routes, tasks as gui_tasks
    st = handler.state
    items = _items(body)
    if body.get("accept") is not True:
        return handler._json({"error": "Start the install from its plan (accept)"}, 400)
    digest = body.get("digest")
    if not isinstance(digest, str) or not digest:
        return handler._json({"error": "Start the install from its plan (digest)"}, 400)
    with _LOCK:
        cur = getattr(st, "install_python_task", None)
        if cur:
            try:
                if st.tasks.get(cur).state in ("queued", "running"):
                    return handler._json({"error": "Python packages are being installed already", "task": cur}, 409)
            except KeyError:
                pass
        plan = pyextras.make_plan(items)
        if plan["digest"] != digest:
            return handler._json({"error": pyextras.STALE.format(what="pip would install other versions now"),
                                  "plan": plan}, 409)
        if plan["problems"]:
            return handler._json({"error": "; ".join(plan["problems"]), "plan": plan}, 400)

        said: List[str] = []
        held: Dict[str, Any] = {}

        def fn(log, canceled, progress):
            def say(line: str) -> None:
                said.append(str(line))
                del said[:-LOG_LINES]
                log(line)
            try:
                res = pyextras.install(plan, digest, log=say, canceled=canceled, progress=progress)
            except mlip_install.InstallCanceled as exc:
                from .pool_worker import JobCanceled
                if held.get("task") is not None:  # a canceled task's log is its cancel note: the log, then the result
                    held["task"].cancel_note = "\n".join(said + [str(exc)])
                raise JobCanceled(str(exc))
            except (pyextras.PlanChanged, pyextras.PlanRefused) as exc:
                raise gui_tasks.TaskFailed(str(exc))
            except mlip_install.InstallError as exc:
                raise gui_tasks.TaskFailed(str(exc), hint="The log shows each step.")
            finally:
                _refresh(st)
            return {"ok": True, **res}
        t, answer = mlip_routes._task(handler, "install-python", "Install " + ", ".join(plan["install"]), fn)
        held["task"] = t
        st.install_python_task = t.id
        st.install_python_items = tuple(plan["install"])
    return answer


def _withdraw_route(handler, body: Dict[str, Any]):
    from mace.setup import status
    st = handler.state
    item = body.get("id")
    if not isinstance(item, str) or not item:
        return handler._json({"error": "id names an acknowledgment (mace setup acknowledgments lists them)"}, 400)
    info = status.withdraw_info(item)         # ValueError in words: 400
    if body.get("accept") is not True:
        return handler._json({"error": "Withdraw it from its confirmation (accept)", "withdraw": info}, 409)
    done = status.withdraw(item)
    return handler._json({"withdrawn": done, **status_answer(st, "access")})


def handle(handler, method: str, route: str, payload):
    st = handler.state
    body = payload if isinstance(payload, dict) else {}
    try:
        if method == "GET" and route == "install/status":
            page = body.get("page")               # parse_qs: a list of the values given
            return handler._json(status_answer(st, page[-1] if isinstance(page, list) and page else page))
        if method == "POST" and route == "install/recheck":
            return handler._json(status_answer(st, body.get("page"), recheck=True))
        if method == "POST" and route == "install/python/plan":
            from mace.setup import pyextras
            return handler._json(pyextras.make_plan(_items(body)))
        if method == "POST" and route == "install/python/run":
            return _run_route(handler, body)
        if method == "POST" and route == "install/withdraw":
            return _withdraw_route(handler, body)
    except ValueError as exc:
        return handler._json({"error": str(exc)}, 400)
    if method == "GET" and route in POST_ROUTES:
        return handler._json({"error": f"no route {route} (POST?)"}, 405)
    return handler._json({"error": f"no route {route}"}, 405 if route == "install/status" else 404)


POST_ROUTES = ("install/recheck", "install/python/plan", "install/python/run", "install/withdraw")
