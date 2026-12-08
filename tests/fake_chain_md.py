"""The MD and MC steps of the fake-code end-to-end tests (P8-J2), built on P8-J1's ``tests/fake_chain.py``.

``python -I tests/fake_chain_md.py REQUEST.json`` registers the development fakes submittable in this
process only (CODES §6 G5, Q9), as ``fake_chain`` does, and prints one JSON line, the summary; everything
else goes to stderr. Each action stores through the existing tables only (``files``, ``property_blobs``,
``properties`` and ``calculations``); the schema is never touched.

Actions (``action`` in the request):

* ``md``: ``fake_chain.chain`` for a ``fake_md`` child (``parent``, ``child``, ``work_dir``, ``job_name``,
  optional ``db``). The completed run's trajectory (``trajectory_of``), the frames the representative rule
  keeps (``select_frames``) and its handle are reported; with ``db`` the trajectory file is a ``files``
  row (its sha256 as the checksum) and the mean of each thermo series over the kept frames a property
  (the series itself is ``chain``'s ``property_blobs`` row). ``facet_calls`` counts every call of the MD
  backend's ``fermi``/``kmesh_of`` and of CRYSTAL's ``fermi`` (each still runs as shipped).
* ``mc``: the same for a ``fake_mc`` child; with ``db`` the isotherm point (the reservoir and the average
  loading) is a property. A refusal of the code's own settings at write time is reported as
  ``write_refusals`` (nothing is written, submitted or stored).
* ``frame``: ``parent_structure`` of a ``fake_md`` run (``parent``) with the ``frame`` rule, written to
  ``cif`` with ``ase.io.write``; reports the frame's index, choice, structure and provenance.
* ``link``: no ``mace_cli`` route takes a parent for a submitted deck, so the row ``calc_id`` (``mace
  submit --track``'s) gets ``prerequisite_calc_id`` = ``parent_calc_id`` and the test-only settings key
  ``e2e_geometry_frame`` = ``{"parent_calc_id", "rule", "index"}`` (never a CORE R4 reserved key; the
  real field is PQ-G's ``RunRecord.geometry_frame``).
"""
import contextlib
import json
import math
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:                  # python -I puts neither tests/ nor the repository on sys.path
    sys.path.insert(0, str(HERE))
import fake_chain  # noqa: E402

# (code, method): the electronic facets the MD chain must never call
COUNTED = (("fake_md", "fermi"), ("fake_md", "kmesh_of"), ("crystal", "fermi"))
CATEGORY = "fake_e2e"


def count_facets():
    """Wrap each ``COUNTED`` method of its backend's class so a call is counted and then runs as
    shipped; returns the counts (a dict the summary reports)."""
    from mace import codes
    calls = {}
    for name, attr in COUNTED:
        cls = type(codes.get(name))
        original = getattr(cls, attr, None)
        if original is None:
            continue
        key = "%s.%s" % (name, attr)
        calls[key] = 0

        def counted(self, *args, _key=key, _original=original, **kwargs):
            calls[_key] += 1
            return _original(self, *args, **kwargs)
        setattr(cls, attr, counted)
    return calls


def _unit(name):
    return "eV" if name.endswith("_ev") else "K" if name.endswith("_k") else None


def _store(db, material_id, calc_id, values, extractor, blob=False):
    from mace.database.materials import MaterialDatabase
    mdb = MaterialDatabase(str(db))
    for name, value in sorted(values.items()):
        mdb.store_material_property(material_id, name, value, property_category=CATEGORY, calc_id=calc_id,
                                    property_unit=_unit(name), extractor_script=extractor, blob=blob)
    return mdb


def chain(request):
    """``fake_chain.chain`` on the request; a write-time refusal is reported, not raised."""
    from mace.core.refusal import RefusedError
    try:
        return fake_chain.chain(request["parent"], request["child"], request["work_dir"], request["job_name"],
                                db=request.get("db"), frame=request.get("frame"))
    except RefusedError as exc:
        return {"write_refusals": [r.to_dict() for r in exc.refusals]}


def md(request):
    from mace import codes
    from mace.core.run import RunHandle
    from mace.core.trajectory import FrameRule, select_frames
    summary = chain(request)
    if summary.get("classify") != ["completed", None]:
        return summary
    parent = fake_chain.run_handle(request["parent"])
    backend = codes.get("fake_md")
    run = RunHandle(parent.material_id, code="fake_md", work_dir=str(Path(request["work_dir"])),
                    job_name=request["job_name"], calc_id=summary.get("calc_id"))
    ref, thermo = backend.trajectory_of(run), backend.thermo_series(run)
    cut = select_frames(ref, thermo, FrameRule("representative")).discarded
    averages = {"md_average_" + name: math.fsum(values[cut:]) / len(values[cut:])
                for name, values in thermo.series.items()}
    summary.update(md_run=run.to_dict(), trajectory=ref.to_dict(), kept_from=cut, averages=averages)
    db = request.get("db")
    if db is not None and run.calc_id:
        mdb = _store(db, run.material_id, run.calc_id, averages, backend.extractor_script())
        mdb.add_file_record(run.calc_id, "trajectory", Path(ref.path).name, ref.path, checksum=ref.sha256)
    return summary


def mc(request):
    summary = chain(request)
    db = request.get("db")
    if db is not None and summary.get("calc_id") and summary.get("classify") == ["completed", None]:
        from mace import codes
        out = summary["output"]
        point = {"reservoir": out["reservoir"], "average_loading_count": out["average_loading_count"]}
        material_id = fake_chain.run_handle(request["parent"]).material_id
        _store(db, material_id, summary["calc_id"], {"mc_isotherm_point": point},
               codes.get("fake_mc").extractor_script())
        summary["isotherm_point"] = point
    return summary


def frame(request):
    """The frame the rule picks from a ``fake_md`` run, written as a CIF."""
    import ase.io
    from mace.codes.handoff import parent_structure
    structure, choice, notes = parent_structure(fake_chain.run_handle(request["parent"]),
                                                frame=fake_chain.frame_rule(request["frame"]))
    ase.io.write(request["cif"], structure.to_ase(), format="cif")
    return {"index": choice.indices[0], "choice": choice.to_dict(), "notes": list(notes),
            "structure": structure.to_dict(), "provenance": dict(structure.provenance), "cif": request["cif"]}


def link(request):
    from mace.database.materials import MaterialDatabase
    conn = sqlite3.connect(request["db"])
    try:
        with conn:
            conn.execute("UPDATE calculations SET prerequisite_calc_id = ? WHERE calc_id = ?",
                         (request["parent_calc_id"], request["calc_id"]))
    finally:
        conn.close()
    provenance = {"parent_calc_id": request["parent_calc_id"], "rule": request["rule"], "index": request["index"]}
    MaterialDatabase(request["db"]).update_calculation_settings(request["calc_id"],
                                                                {"e2e_geometry_frame": provenance}, merge=True)
    return {"e2e_geometry_frame": provenance}


ACTIONS = {"md": md, "mc": mc, "frame": frame, "link": link}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    request = json.loads(Path(argv[0]).read_text())
    fake_chain.setup_path()
    with contextlib.redirect_stdout(sys.stderr):           # the summary is the only stdout line
        fake_chain.register(with_py=False)
        calls = count_facets()
        summary = ACTIONS[request["action"]](request)
        summary["facet_calls"] = calls
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
