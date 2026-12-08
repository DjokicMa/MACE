"""A test kinds module for tests/gui/test_bld_sketch_e2e.py (MACE_GUI_TEST_BUILDER_KINDS=ketcher_stub_kinds, this
folder on PYTHONPATH): no kinds of its own; its ``ketcher`` setup hook installs the stub in this folder as the
Ketcher bundle (``mace.builder.ketcher.finish_bundle``: the host files and the bundle manifest) instead of
downloading the release archive, so the GUI's Set Up Ketcher… runs end to end."""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ()
SETUP = {"ketcher": "ketcher_stub_kinds:setup"}
STUB_FILES = ("asset-manifest.json", "static/css/ketcher_stub.css", "static/js/ketcher_stub.js")


def install(dest):
    """The stub as a finished bundle in ``dest`` (made new); returns the bundle manifest."""
    from mace.builder import ketcher
    dest = Path(dest)
    work = dest.with_name(dest.name + ".stub-new")
    if work.exists():
        shutil.rmtree(work)
    for rel in STUB_FILES:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / rel, work / rel)
    man = ketcher.finish_bundle(work, version="stub-1")
    if dest.exists():
        shutil.rmtree(dest)
    work.rename(dest)
    return man


def setup(*, yes, accept_academic, tty, ask, out):
    from mace.builder import ketcher
    out(ketcher.LICENSE_LINE + "\n")
    man = install(ketcher.folder())
    out(f"the Ketcher stub is set up: {len(man['files'])} files\n")
    return 0
