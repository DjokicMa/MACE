"""The test-only chain driver of the fake-code end-to-end tests (P8-J1; P8-J2 imports it unchanged).

A finished parent run (a CRYSTAL OPT that ``mace_cli`` submitted through fake SLURM, or any run a code
can read) hands its structure to a child calculation in a development fake code. No ``mace_cli`` route
reaches a non-CRYSTAL step in 1.1.7, so this leg runs here, in its own interpreter
(``python -I tests/fake_chain.py REQUEST.json``), with the fakes registered submittable in this process
only (CODES §6 G5; Q9: "test-fixture registration may submit to fake SLURM and a temporary DB"):

1. ``check_handoff(parent, child)``; a refusal or an unanswered ask stops here, before anything is
   written, submitted or stored;
2. ``parent_structure(parent)[0]`` (reported, for the tests' comparison) and the child code's
   ``write_input`` with the verdict's structure;
3. only after ``codes.submission_refusal(code) is None``: the code's ``job_template`` patched to
   ``tests/data/fake_code/fake_job.sh`` (the template stays test-local in 1.1.7);
4. the rendered job script submitted with the fake ``sbatch`` on ``PATH`` (``tests/fake_slurm.py``
   records it), then run here with ``bash`` and a bounded timeout (no background job);
5. ``classify``, ``facts`` and ``extract`` of the output, and, with a database, the child's row
   (``create_calculation`` under the parent's material, ``prerequisite_calc_id`` the parent's) and its
   properties (``store_material_property``).

It prints one JSON line, the summary. Everything else goes to stderr.

Request (JSON): ``action`` ("chain" or "handoff"), ``parent`` (a ``RunHandle`` dict), ``child``
(``code``, ``calc_type``, ``method``: a registry name or a ``MethodDescriptor`` dict, optional ``md``
and ``settings``), ``work_dir``, ``job_name``, optional ``db``, ``frame`` (a ``--frame`` text or a
``FrameRule`` dict), ``freq_geometry``, ``patches`` (names of helpers that must never be called:
"vacuum_axes", "dimensionality_hint"), ``settings_extra`` (merged into the stored row's settings) and
``with_py`` (register ``fake_py`` too; default true).
"""
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
TEMPLATE = HERE / "data" / "fake_code" / "fake_job.sh"
JOB_TIMEOUT = 60          # seconds for the fake sbatch and for the job script itself

# the helpers a handoff must never need (a slab keeps its pbc from the parent, never from a vacuum guess)
PATCHABLE = {
    "vacuum_axes": ("mace.preopt.core", "vacuum_axes"),
    "dimensionality_hint": ("mace.gui.structures", "dimensionality_hint"),
}


def setup_path():
    """The repository and ``tests/`` on ``sys.path`` (``python -I`` adds neither)."""
    for p in (str(REPO_ROOT), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def install_patches(names):
    """Replace each named helper by one that counts its calls and raises; returns the counts (a dict
    the summary reports). Installed before the handoff code is imported, so a ``from ... import``
    made later binds the patched helper too."""
    import importlib
    calls = {}
    for name in names:
        module_name, attr = PATCHABLE[name]
        module = importlib.import_module(module_name)
        calls[name] = 0

        def boom(*args, _name=name, **kwargs):
            calls[_name] += 1
            raise AssertionError("%s must not be called by the handoff" % _name)
        setattr(module, attr, boom)
    return calls


def register(with_py=True):
    """The development fakes (and ``fake_py``) registered submittable in this process only."""
    from mace import codes
    from mace.codes import devfakes
    devfakes.register_all(codes.register, submittable=True)
    if with_py and "fake_py" not in codes.names(include_hidden=True):
        codes.register(codes.CodeEntry("fake_py", "fake_code:FakePyCode", "FAKEPY", dev=True, submittable=True))


def run_handle(parent):
    from mace.core.run import RunHandle
    return RunHandle.from_dict(parent)


def calculation(child):
    """The child's ``CalculationSpec`` (its method as a ``MethodDescriptor``)."""
    from mace.core.calculation import CalculationSpec
    from mace.core.dynamics import MDIntent
    from mace.core.methods import MethodDescriptor
    from mace.methods import descriptor
    method = child["method"]
    if isinstance(method, dict):
        method = MethodDescriptor.from_dict(method)
    else:
        name, method = method, descriptor(method)
        if method is None:
            raise ValueError("unknown method %r" % name)
    md = child.get("md")
    return CalculationSpec(method=method, calc_type=child["calc_type"], code=child["code"],
                           md=None if md is None else MDIntent.from_dict(md),
                           settings=dict(child.get("settings") or {}))


def frame_rule(frame):
    if frame is None:
        return None
    from mace.core.trajectory import FrameRule, parse_frame_rule
    return parse_frame_rule(frame) if isinstance(frame, str) else FrameRule.from_dict(frame)


def handoff(parent, child, *, frame=None, freq_geometry=None):
    """The verdict of ``check_handoff`` (a ``HandoffVerdict``)."""
    from mace.codes.handoff import check_handoff
    return check_handoff(run_handle(parent), calculation(child), frame=frame_rule(frame),
                         freq_geometry=freq_geometry)


def render(template, *, job_name, python, deck, repo=REPO_ROOT):
    """The job script: exactly the four placeholders replaced (the template holds other braces)."""
    text = Path(template).read_text(encoding="utf-8")
    for key, value in (("{job_name}", job_name), ("{python}", str(python)), ("{deck}", str(deck)),
                       ("{repo}", str(repo))):
        text = text.replace(key, value)
    return text


def submit(script, work_dir):
    """The fake ``sbatch`` (first on ``PATH``) records the script; returns the job id it printed."""
    p = subprocess.run(["sbatch", str(script)], cwd=str(work_dir), capture_output=True, text=True,
                       timeout=JOB_TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError("sbatch failed: %s" % (p.stderr.strip() or p.stdout.strip()))
    return p.stdout.strip().split()[-1]


def store(db_path, material_id, calc_type, *, deck, work_dir, job_id, out, status, parent_calc_id, settings):
    """The child's row in ``db_path`` (the existing tables only), submitted then ``status``; returns
    (calc_id, the ``MaterialDatabase``)."""
    from mace.database.materials import MaterialDatabase
    db = MaterialDatabase(str(db_path))
    calc_id = db.create_calculation(material_id=material_id, calc_type=calc_type, input_file=str(deck),
                                    work_dir=str(work_dir), settings=settings,
                                    prerequisite_calc_id=parent_calc_id)
    db.update_calculation_status(calc_id, "submitted", slurm_job_id=job_id)
    db.update_calculation_status(calc_id, status, output_file=str(out))
    return calc_id, db


def store_properties(db, material_id, calc_id, values, extractor):
    """``extract()``'s values: a list or dict as a ``property_blobs`` row, a scalar as a property."""
    stored = {}
    for name, value in sorted(values.items()):
        unit = "eV" if name.endswith("_ev") else None
        db.store_material_property(material_id, name, value, property_category="fake_e2e", calc_id=calc_id,
                                   property_unit=unit, extractor_script=extractor,
                                   blob=isinstance(value, (list, dict)))
        stored[name] = value
    return stored


def chain(parent, child, work_dir, job_name, *, db=None, frame=None, freq_geometry=None, settings_extra=None):
    """Leg B: the handoff, the child's input, the fake-SLURM job and (with ``db``) the stored row. Returns
    the summary dict."""
    from mace import codes
    from mace.codes.base import has_facet
    from mace.codes.handoff import parent_structure
    summary = {"driver_executable": sys.executable}
    verdict = handoff(parent, child, frame=frame, freq_geometry=freq_geometry)
    summary["verdict"] = verdict.to_dict()
    if verdict.status in ("refused", "ask"):
        return summary
    summary["parent_structure"] = parent_structure(run_handle(parent), frame=frame_rule(frame))[0].to_dict()
    spec = calculation(child)
    backend = codes.get(spec.code)
    refusal = codes.submission_refusal(spec.code)
    if refusal is not None:
        summary["submission_refusal"] = refusal.to_dict()
        return summary
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = backend.write_input(spec, work_dir, structure=verdict.structure, parent=run_handle(parent),
                                job_name=job_name)
    deck = paths[0]
    summary["deck"] = str(deck)
    summary["written"] = [str(p) for p in paths]

    # the job fragment: the code's own job_template is asked first (it refuses a non-submittable code,
    # and a submittable fake has no fragment in 1.1.7); only then the test template stands in
    original = type(backend).job_template

    def job_template(stage):
        try:
            return original(backend, stage)
        except NotImplementedError:
            return TEMPLATE
    backend.job_template = job_template
    template = backend.job_template("calc")
    if has_facet(backend, "python_driven"):
        python = backend.environment(None)
        (work_dir / (job_name + ".structure.json")).write_text(json.dumps(verdict.structure.to_dict()))
    else:
        python = sys.executable
    summary["python"] = str(python)
    script = work_dir / (job_name + ".sh")
    script.write_text(render(template, job_name=job_name, python=python, deck=deck.name))
    summary["script"] = str(script)
    job_id = submit(script, work_dir)
    summary["job_id"] = job_id
    run = subprocess.run(["bash", str(script)], cwd=str(work_dir), capture_output=True, text=True,
                         timeout=JOB_TIMEOUT)
    summary["job_rc"] = run.returncode
    if run.returncode != 0:
        summary["job_stderr"] = run.stderr[-3000:]
    out = backend.output_for(deck)
    summary["out"] = str(out)
    summary["output"] = json.loads(out.read_text()) if out.is_file() else None
    # a python-driven code's script runs in the job only: no module of this process comes from it
    files = [getattr(m, "__file__", None) for m in list(sys.modules.values())]
    summary["script_module_loaded"] = any(f and str(Path(f).resolve()) == str(deck.resolve()) for f in files)
    status, error = backend.classify(out)
    summary["classify"] = [status, error]
    summary["facts"] = backend.facts(out).to_dict()
    if db is not None and status == "completed":
        p = run_handle(parent)
        settings = {"code": spec.code, "calculation": spec.to_dict(), "handoff_status": verdict.status,
                    "parent_code": p.code}
        settings.update(settings_extra or {})
        calc_id, mdb = store(db, p.material_id, spec.calc_type, deck=deck, work_dir=work_dir, job_id=job_id, out=out,
                             status=status, parent_calc_id=p.calc_id, settings=settings)
        extracted = backend.extract(out, p.material_id, calc_id)
        summary["calc_id"] = calc_id
        summary["stored"] = store_properties(mdb, p.material_id, calc_id, extracted, backend.extractor_script())
    return summary


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    request = json.loads(Path(argv[0]).read_text())
    setup_path()
    summary = {}
    with contextlib.redirect_stdout(sys.stderr):           # the summary is the only stdout line
        calls = install_patches(request.get("patches") or ())
        register(with_py=request.get("with_py", True))
        if request["action"] == "handoff":
            summary = {"verdict": handoff(request["parent"], request["child"], frame=request.get("frame"),
                                          freq_geometry=request.get("freq_geometry")).to_dict()}
        elif request["action"] == "chain":
            summary = chain(request["parent"], request["child"], request["work_dir"], request["job_name"],
                            db=request.get("db"), frame=request.get("frame"),
                            freq_geometry=request.get("freq_geometry"), settings_extra=request.get("settings_extra"))
        else:
            raise ValueError("unknown action %r" % request["action"])
        summary["patched_calls"] = calls
        summary["fake_dev_switch"] = os.environ.get("MACE_DEV_FAKE_CODES")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
