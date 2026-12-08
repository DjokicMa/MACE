"""The viewport commands of every atomistic view, declared: what each command does in each view.

Data only, read by tests/gui/test_view_commands_table_complete.py (every viewport command the page registers and
every viewer it constructs has a row or a column here) and by tests/gui/test_view_commands_every_view_e2e.py (each
cell in Firefox and Chromium). A cell's target is one of:
  W       the command works there (the view, the camera or what is drawn changes as the command says);
  DLG     it opens its dialog or panel;
  HOST    it opens a dialog about the document the view belongs to;
  a text  it is grayed with exactly that reason;
  OWED    it is grayed with a reason that is not "Needs a structure" (the exact words are not settled yet);
  LATER   it is grayed because its code is not written yet, and the reason says so (not the comparison's text);
  SLICE_STEP  (a key) the key steps the cube's slice there (its index or plane moves, the camera stays).
A cell with a key is a pair (the menu and palette route, the command's first key). The comment above each row gives
the cause of each cell (W: works today; another code names the cause fixed for that cell) and is never
asserted."""

W, DLG, HOST, OWED, LATER = "works", "dialog", "host", "owed", "later"
# Up and Down step the slice in the cube's slice view (js/docs/volume.js, as the CLI's slice browser does); Alt+Up and
# Alt+Down still turn the view 90 degrees there, and Left and Right turn it 15 degrees
SLICE_STEP = "steps the slice"
# grayed until its code is written (picking in a trajectory's view: not counted as grayed by design)
NOT_YET = "Not available in trajectory views yet"

# where each view's files come from (the example suite; ".xz" files are unpacked; a key ending in "/" is a folder)
SUITE = "examples/suite/"
FILES = {
    "s/MgO.cif": "examples/gui/structures/MgO.cif",
    "s/diamond_opt.cif": SUITE + "2-dense-3d/diamond/OPT/diamond_opt.cif",
    "s/diamond_opt_copy.cif": SUITE + "2-dense-3d/diamond/OPT/diamond_opt.cif",
    "s/hBN.cif": SUITE + "3-slab-2d/hBN/structure/hBN.cif",
    "s/EC_opt.cif": SUITE + "5-molecule-0d/EC/OPT/EC_opt.cif",
    "o/diamond_opt.out": SUITE + "2-dense-3d/diamond/OPT/diamond_opt.out.xz",
    "o/diamond_opt.d12": SUITE + "2-dense-3d/diamond/OPT/diamond_opt.d12",
    "f/diamond_freq.out": SUITE + "2-dense-3d/diamond/FREQ/diamond_freq.out.xz",
    "f/diamond_freq.d12": SUITE + "2-dense-3d/diamond/FREQ/diamond_freq.d12",
    "c/diamond_DENS.CUBE": SUITE + "2-dense-3d/diamond/CHARGE+POTENTIAL/diamond_charge+potential_DENS.CUBE.xz",
    "m/diamond_orbitals.out": SUITE + "2-dense-3d/diamond/ORBITALS/diamond_orbitals.out",
    "m/diamond_orbitals.d3": SUITE + "2-dense-3d/diamond/ORBITALS/diamond_orbitals.d3",
    "m/diamond_orbitals_orb_00001_K000_real.molden": SUITE + "2-dense-3d/diamond/ORBITALS/diamond_orbitals_orb_00001_K000_real.molden.xz",
    "l/SOD_ff_lmp_opt_UFF4MOF.lammpstrj": SUITE + "lammps/1-porous/SOD/OPT/SOD_ff_lmp_opt_UFF4MOF.lammpstrj.xz",
    "l/SOD_ff_lmp_opt_UFF4MOF.log": SUITE + "lammps/1-porous/SOD/OPT/SOD_ff_lmp_opt_UFF4MOF.log",
    # the whole run folder: its Properties (the Thermo player) find the run by its input (.lmp) and record (.mace.json)
    "md/": SUITE + "lammps/2-dense-3d/diamond/MD/",
    "b/diamond_band.BAND.DAT": SUITE + "2-dense-3d/diamond/BAND/diamond_band.BAND.DAT.xz",
    "b/diamond_band.d3": SUITE + "2-dense-3d/diamond/BAND/diamond_band.d3",
    "b/diamond_band.out": SUITE + "2-dense-3d/diamond/BAND/diamond_band.out.xz",
    # a chain whose atoms lie on a cell face (x = -0.003): Boundary Atoms in the mode and volume views
    "p/polyacetylene_freq.out": SUITE + "4-polymer-1d/polyacetylene/FREQ/polyacetylene_freq.out.xz",
    "p/polyacetylene_freq.d12": SUITE + "4-polymer-1d/polyacetylene/FREQ/polyacetylene_freq.d12",
    "p/polyacetylene_DENS.CUBE": SUITE + "4-polymer-1d/polyacetylene/CHARGE+POTENTIAL/polyacetylene_charge+potential_DENS.CUBE.xz",
    "b/diamond_band.f25": SUITE + "2-dense-3d/diamond/BAND/diamond_band.f25.xz",
}

# the 20 columns: how each view is opened (steps the e2e test runs in order), the viewer the commands must move
# ("side:" = in the right editor group's page) and the viewers that must stay as they were
VIEWS = {
    "S3": {"label": "Structure 3D", "open": [("open", "s/MgO.cif")], "viewer": "viewer-main"},
    "S2": {"label": "Structure 2D", "open": [("open", "s/hBN.cif")], "viewer": "viewer-main"},
    "S0": {"label": "Structure 0D", "open": [("open", "s/EC_opt.cif")], "viewer": "viewer-main"},
    "OPT": {"label": "Optimization", "open": [("open", "o/diamond_opt.out")], "viewer": "viewer-before"},
    "OUT": {"label": ".out as Structure", "open": [("openStructure", "o/diamond_opt.out")], "viewer": "viewer-before"},
    "CMP": {"label": "Compare", "open": [("open", "s/diamond_opt.cif"), ("compareWith", "s/diamond_opt_copy.cif")],
            "viewer": "viewer-before"},
    "SIDE": {"label": "Side by side", "open": [("open", "o/diamond_opt.out"), ("look", "side")], "viewer": "viewer-before",
             "also": ["viewer-after"]},
    "DUMP": {"label": "LAMMPS dump", "open": [("open", "l/SOD_ff_lmp_opt_UFF4MOF.lammpstrj")], "viewer": "viewer-before"},
    "FREQ": {"label": "FREQ modes", "open": [("open", "f/diamond_freq.out"), ("pauseModes", "")], "viewer": "viewer-freq"},
    "CUBE": {"label": "Cube isosurface", "open": [("open", "c/diamond_DENS.CUBE")], "viewer": "viewer-volume"},
    "SLICE": {"label": "Cube with a slice", "open": [("open", "c/diamond_DENS.CUBE"), ("slice", "")], "viewer": "viewer-volume"},
    # an orbital is evaluated again over every drawn cell: 3 x 3 x 3 draws in about 6 s on a shared node (p5, 07:25Z)
    # (one script reading every cell at 4 s passed the driver's 120 s read: the slow time for the range cells only)
    "ORB": {"label": "Orbital", "open": [("open", "m/diamond_orbitals_orb_00001_K000_real.molden")], "viewer": "viewer-volume",
            "settleMs": 4000, "slowCells": ["view.range1", "view.range2", "view.range3", "view.rangeCycle", "view.rangeCells", "view.rangeCustom",
                                            "view.rangePanel", "view.boundary"]},
    "SUP": {"label": "Supercell frame", "open": [("open", "s/MgO.cif"), ("run", "build.supercell")], "viewer": "viewer-main"},
    "SLAB": {"label": "Slab pane", "open": [("open", "s/diamond_opt.cif"), ("run", "build.slab")], "viewer": "viewer-slab-preview",
             "still": ["viewer-main"]},
    "RED": {"label": "Reduce Symmetry pane", "open": [("open", "s/diamond_opt.cif"), ("run", "build.crystal.reduce"), ("reducePick", 4)],
            "viewer": "bld-preview-gl", "still": ["viewer-main"]},
    "NANO": {"label": "Nanotube pane", "open": [("open", "s/diamond_opt.cif"), ("run", "build.nano.tube")], "viewer": "bld-preview-gl",
             "still": ["viewer-main"]},
    "THM": {"label": "Thermo player", "open": [("open", "md/diamond_md_lmp_nvt298p15K_UFF4MOF.log"), ("thermo", "")],
            "viewer": "thm-view-gl", "still": ["viewer-main"]},
    "BZ": {"label": "Brillouin zone view", "open": [("open", "b/diamond_band.BAND.DAT"), ("zone", "")], "viewer": "kp-bz-*",
           "still": []},
    "SPL": {"label": "Split window, left group focused", "open": [("open", "s/MgO.cif"), ("toSide", "s/hBN.cif"),
                                                                     ("run", "view.focusLeftGroup")],
            "viewer": "viewer-main", "still": ["side:viewer-main"]},
    "SPR": {"label": "Split window, right group focused", "open": [("open", "s/MgO.cif"), ("toSide", "s/hBN.cif"),
                                                                      ("run", "view.focusRightGroup")],
            "viewer": "side:viewer-main", "still": ["viewer-main"], "refocus": "view.focusRightGroup"},
}
COLUMNS = list(VIEWS)

# every viewer the page constructs (a viewer("...") call, or a call with a computed id): its columns
VIEWERS = {
    "viewer-main": ["S3", "S2", "S0", "SUP", "SPL", "SPR"],
    "viewer-before": ["OPT", "OUT", "CMP", "SIDE", "DUMP"],
    "viewer-after": ["SIDE"],
    "viewer-freq": ["FREQ"],
    "viewer-volume": ["CUBE", "SLICE", "ORB"],
    "viewer-slab-preview": ["SLAB"],
    "bld-preview-gl": ["RED", "NANO"],
    "thm-view-gl": ["THM"],
}
# the calls with a computed id: (file under mace/gui/static, the argument) -> its columns
VIEWER_CALLS = {("js/bz_view.js", "vid"): ["BZ"]}

# viewport commands that have no row, each with its reason
EXCLUDED = {
    "view.rotation.free": "a setting every view's drag reads (View > Rotation and Zoom), not a command on one view",
    "view.rotation.axes": "a setting every view's drag reads",
    "view.angleSnap.off": "a setting every view's drag reads", "view.angleSnap.15": "a setting every view's drag reads",
    "view.angleSnap.30": "a setting every view's drag reads", "view.angleSnap.45": "a setting every view's drag reads",
    "view.angleSnap.90": "a setting every view's drag reads", "view.angleSnap.custom": "a setting every view's drag reads",
    "view.zoomToward.center": "a setting every view's wheel reads", "view.zoomToward.pointer": "a setting every view's wheel reads",
    "view.palette": "opens the command palette, which runs the rows",
    "explorer.openAsText": "a document command (opens the file as text)",
    "file.open": "a document command", "file.save": "a document command", "edit.undo": "a document command",
    "edit.redo": "a document command", "build.clean": "a document command", "calc.setup": "a document command",
    "view.focusViewport": "moves the keyboard focus to the view; it changes nothing drawn",
    "view.zoomIn": "zooms the page's UI, not a view", "view.zoomOut": "zooms the page's UI, not a view",
    "view.zoomReset": "resets the page's UI zoom, not a view",
    "view.printPatterns": "a pattern setting of exported images, not a view",
    "view.inspectorDrawer": "a panel command (the Inspector as a drawer)", "view.focusExplorer": "a panel command",
    "view.focusInspector": "a panel command", "view.database": "a panel command (the Database view)",
    "view.tasks": "a panel command (the bottom panel's Tasks)",
    "nav.goToAtom": "opens the palette's atom search, which picks an atom of a structure (as the atom menu does)",
}
# the toolbar's split buttons and segments: their entries are rows above
TOOLBAR_GROUPS = {"viewAlong", "range", "sym"}

# the rows: each command and its class (how the test reads a change and puts it back)
COMMANDS = [
    ("view.pivotCell", "camera"),
    ("view.pivotSelection", "camera"),
    ("view.reset", "camera"),
    ("view.frameSelection", "camera"),
    ("view.snapNearestAxis", "camera"),
    ("view.alongA", "camera"),
    ("view.alongB", "camera"),
    ("view.alongC", "camera"),
    ("view.alongAStar", "camera"),
    ("view.alongCStar", "camera"),
    ("view.rotateLeft", "camera"),
    ("view.rotateUp", "camera"),
    ("view.rotateInPlaneMinus", "camera"),
    ("view.rotate15Right", "camera"),
    ("view.zoomIn3D", "camera"),
    ("view.zoomOut3D", "camera"),
    ("view.projection", "toggle"),
    ("view.cell", "toggle"),
    ("view.boundary", "toggle"),
    ("view.bonds", "toggle"),
    ("view.labelsCycle", "toggle"),
    ("view.axes", "toggle"),
    ("view.measurements", "toggle"),
    ("view.polyhedra", "toggle"),
    ("view.labels.element", "radio"),
    ("view.range2", "radio"),
    ("view.rangeCycle", "radio"),
    ("view.style.spacefill", "radio"),
    ("view.style.wireframe", "radio"),
    ("view.alongUVW", "dialog"),
    ("view.rangeCells", "dialog"),
    ("view.rangeCustom", "dialog"),
    ("view.rangePanel", "dialog"),
    ("view.renderPanel", "dialog"),
    ("view.elementColors", "dialog"),
    ("file.exportImage", "dialog"),
    ("file.exportAnimation", "dialog"),
    ("file.copyImage", "dialog"),
    ("view.contextMenu", "dialog"),
    ("tool.orbit", "tool"),
    ("tool.pan", "tool"),
    ("tool.zoom", "tool"),
    ("tool.measure", "tool"),
    ("tool.select", "tool"),
    ("tool.lasso", "tool"),
    ("tool.rotate", "tool"),
    ("select.all", "selection"),
    ("select.none", "selection"),
    ("view.alongBStar", "camera"),
    ("view.rotateRight", "camera"),
    ("view.rotateDown", "camera"),
    ("view.rotateInPlanePlus", "camera"),
    ("view.rotate15Left", "camera"),
    ("view.rotate15Up", "camera"),
    ("view.rotate15Down", "camera"),
    ("view.labels.off", "radio"),
    ("view.labels.index", "radio"),
    ("view.labels.both", "radio"),
    ("view.labels.wyckoff", "radio"),
    ("view.range1", "radio"),
    ("view.range3", "radio"),
    ("view.style.ballstick", "radio"),
    ("view.style.stick", "radio"),
    ("viewport.addAtomHere", "tool"),     # with no point: the Add Atom tool (editor/commands.js)
    ("edit.paste", "dialog"),
    ("build.calculateBonds", "dialog"),
    ("file.exportLegend", "dialog"),
    ("tool.move", "tool"),
    ("tool.add", "tool"),
    ("tool.replace", "tool"),
    ("tool.bond", "tool"),
]

# the reasons of the cells grayed by design, as the page shows them
T1 = 'Not in the mode view: open its structure (Structure, top right)'
T2 = "The comparison draws the run's own cell: Edit This Step opens a step with every display option"
T3 = 'The optimization view repeats whole cells: Display Range › N × M × L… (whole cells)'
T4 = "Open a FREQ output's modes, an optimization, or an MD or NEB trajectory"
T5 = 'Trajectories are view-only. Use Edit This Step'
T6 = 'The mode view is view-only: open its structure (Structure, top right) to edit'
T7 = 'Rotate works in a structure document; drag to turn this view, or use View › Rotate 90° (Alt+arrows)'
T8 = 'Nothing is selected'
T9 = 'Accept or discard the preview first'
T10 = 'Center Rotation on Selection needs picked atoms: pick them in a structure document'
T11 = 'Wyckoff letters are shown in a structure: open its structure'
T12 = "The Brillouin zone view shows k-space: this command acts on the crystal's atoms or cell"
T13 = "The player is view-only: open the run's structure to edit"

# command -> {view: target}; the comment above each row: its cells' causes (menu/key)
CELLS = {
    # view.pivotCell: S3=W S2=W S0=W OPT=E OUT=E CMP=E SIDE=E DUMP=E FREQ=E CUBE=E
    #   SLICE=E ORB=E SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=C
    "view.pivotCell": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.pivotSelection: S3=W S2=W S0=W OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=gS CUBE=gS
    #   SLICE=gS ORB=gS SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W SPR=C
    "view.pivotSelection": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": T10, "CUBE": T10,
        "SLICE": T10, "ORB": T10, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.reset: S3=W/W S2=W/W S0=W/W OPT=A1/A1 OUT=A1/A1 CMP=A1/A1 SIDE=A1/A1 DUMP=A1/A1 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.reset": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.frameSelection: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=g1f/g1f CUBE=g1v/g1v
    #   SLICE=g1v/g1v ORB=g1v/g1v SUP=W/W SLAB=gP/gP RED=gP/gP NANO=gP/gP THM=gP/gP BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.frameSelection": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (T1, T1), "CUBE": (OWED, OWED),
        "SLICE": (OWED, OWED), "ORB": (OWED, OWED), "SUP": (W, W), "SLAB": (OWED, OWED), "RED": (OWED, OWED),
        "NANO": (OWED, OWED), "THM": (T13, T13), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.snapNearestAxis: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=C/C
    "view.snapNearestAxis": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongA: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.alongA": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongB: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W·/W
    "view.alongB": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongC: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W·/W
    "view.alongC": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongAStar: S3=W/W S2=W/W S0=W/W OPT=A3/A3 OUT=A3/A3 CMP=A3/A3 SIDE=A3/A3 DUMP=A3/A3 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.alongAStar": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongCStar: S3=W/W S2=W/W S0=W/W OPT=A3/A3 OUT=A3/A3 CMP=W· SIDE=A3/A3 DUMP=A3/A3 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/D SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=B/B SPL=W/W SPR=W·/W
    "view.alongCStar": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateLeft: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotateLeft": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateUp: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=B/B SPL=W/W SPR=W·/W
    "view.rotateUp": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateInPlaneMinus: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=B/B SPL=W/W SPR=W·/W
    "view.rotateInPlaneMinus": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotate15Right: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotate15Right": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.zoomIn3D: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=C/C
    "view.zoomIn3D": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.zoomOut3D: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W· SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=B/B SPL=W/W SPR=C/C
    "view.zoomOut3D": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.projection: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=W/W RED=W/W NANO=W/W THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.projection": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.cell: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=A5/A5 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.cell": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.boundary: S3=W· S2=W S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=W·b CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=W· RED=W· NANO=W· THM=B BZ=gZ SPL=W· SPR=W·
    "view.boundary": {
        "S3": W, "S2": W, "S0": W, "OPT": T2, "OUT": T2,
        "CMP": T2, "SIDE": T2, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.bonds: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W SIDE=W/W DUMP=A5/A5 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.bonds": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.labelsCycle: S3=W/W S2=W/W S0=W/W OPT=R5/R5 OUT=R5/R5 CMP=R5 SIDE=R5/R5 DUMP=R5/R5 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.labelsCycle": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.axes: S3=W/W S2=W/W S0=W/W OPT=A4/A4 OUT=A4/A4 CMP=A4 SIDE=A4/A4 DUMP=A4/A4 FREQ=A4/A4 CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B NANO=B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W·/W
    "view.axes": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.measurements: S3=W·/W S2=W·/W· S0=W·/W· OPT=W·/W· OUT=W·/W· CMP=W· SIDE=W·/W· DUMP=W·/W· FREQ=gx/gx CUBE=gx/gx
    #   SLICE=gx/gx ORB=gx/gx SUP=W/W· SLAB=gP/gP RED=gP NANO=gP THM=gP/gP BZ=gZ/gZ SPL=W/W· SPR=W·/W
    "view.measurements": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (T1, T1), "CUBE": (OWED, OWED),
        "SLICE": (OWED, OWED), "ORB": (OWED, OWED), "SUP": (W, W), "SLAB": (OWED, OWED), "RED": OWED,
        "NANO": OWED, "THM": (T13, T13), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.polyhedra: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=W· RED=W· NANO=W· THM=B BZ=gZ SPL=W· SPR=W·
    "view.polyhedra": {
        "S3": W, "S2": W, "S0": W, "OPT": NOT_YET, "OUT": NOT_YET,
        "CMP": NOT_YET, "SIDE": NOT_YET, "DUMP": NOT_YET, "FREQ": T1, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.labels.element: S3=W S2=W S0=W OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W·
    "view.labels.element": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.range2: S3=W S2=W S0=W OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W
    "view.range2": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.rangeCycle: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=W· NANO=W· THM=B/B BZ=gZ/gZ SPL=W/W SPR=W·/W
    "view.rangeCycle": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.style.spacefill: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=A5/A5 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.style.spacefill": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.style.wireframe: S3=W/W S2=W/W S0=W/W OPT=A5/D2 OUT=A5/D2 CMP=W· SIDE=A5/D2 DUMP=A5/A5 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=W· NANO=W· THM=B/B BZ=gZ/gZ SPL=W/W SPR=W·/Ck?
    "view.style.wireframe": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": W, "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": W,
        "NANO": W, "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.alongUVW: S3=W S2=W S0=W OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=R5 CUBE=R5
    #   SLICE=R5 ORB=R5 SUP=W SLAB=R5 RED=R5 NANO=R5 THM=R5 BZ=gZ SPL=W SPR=W·
    "view.alongUVW": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.rangeCells: S3=dlg S2=dlg S0=dlg OPT=dlg OUT=dlg CMP=W· SIDE=dlg DUMP=dlg FREQ=W CUBE=dlg
    #   SLICE=dlg ORB=dlg SUP=dlg SLAB=dlg RED=W· NANO=W· THM=h BZ=h SPL=dlg SPR=dlg
    "view.rangeCells": {
        "S3": DLG, "S2": DLG, "S0": DLG, "OPT": DLG, "OUT": DLG,
        "CMP": W, "SIDE": DLG, "DUMP": DLG, "FREQ": W, "CUBE": DLG,
        "SLICE": DLG, "ORB": DLG, "SUP": DLG, "SLAB": DLG, "RED": W,
        "NANO": W, "THM": HOST, "BZ": T12, "SPL": DLG, "SPR": DLG,
    },
    # view.rangeCustom: S3=dlg S2=dlg S0=dlg OPT=g4 OUT=g4 CMP=g4 SIDE=g4 DUMP=g4 FREQ=W CUBE=dlg
    #   SLICE=dlg ORB=dlg SUP=dlg SLAB=dlg RED=W· NANO=W· THM=h BZ=h SPL=dlg SPR=dlg
    "view.rangeCustom": {
        "S3": DLG, "S2": DLG, "S0": DLG, "OPT": T3, "OUT": T3,
        "CMP": T3, "SIDE": T3, "DUMP": T3, "FREQ": W, "CUBE": DLG,
        "SLICE": DLG, "ORB": DLG, "SUP": DLG, "SLAB": DLG, "RED": W,
        "NANO": W, "THM": HOST, "BZ": T12, "SPL": DLG, "SPR": DLG,
    },
    # view.rangePanel: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=W· RED=W· NANO=W· THM=h BZ=h SPL=W· SPR=W·
    "view.rangePanel": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": T1, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": HOST, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.renderPanel: S3=dlg S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=W· RED=W· NANO=W· THM=h BZ=h SPL=W· SPR=C
    "view.renderPanel": {
        "S3": DLG, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": T1, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": HOST, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.elementColors: S3=W S2=W S0=dlg OPT=dlg OUT=dlg CMP=W· SIDE=dlg DUMP=dlg FREQ=W CUBE=dlg
    #   SLICE=dlg ORB=dlg SUP=W SLAB=dlg RED=W· NANO=W· THM=h BZ=h SPL=W SPR=W·
    "view.elementColors": {
        "S3": W, "S2": W, "S0": DLG, "OPT": DLG, "OUT": DLG,
        "CMP": W, "SIDE": DLG, "DUMP": DLG, "FREQ": W, "CUBE": DLG,
        "SLICE": DLG, "ORB": DLG, "SUP": W, "SLAB": DLG, "RED": W,
        "NANO": W, "THM": HOST, "BZ": HOST, "SPL": W, "SPR": W,
    },
    # file.exportImage: S3=dlg S2=dlg S0=dlg OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=R5 CUBE=dlg
    #   SLICE=dlg ORB=dlg SUP=dlg SLAB=R5 RED=R5 NANO=R5 THM=R5 BZ=R5 SPL=dlg SPR=dlg
    "file.exportImage": {
        "S3": DLG, "S2": DLG, "S0": DLG, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": DLG, "FREQ": DLG, "CUBE": DLG,
        "SLICE": DLG, "ORB": DLG, "SUP": DLG, "SLAB": DLG, "RED": DLG,
        "NANO": DLG, "THM": DLG, "BZ": DLG, "SPL": DLG, "SPR": DLG,
    },
    # file.exportAnimation: S3=g6 S2=g6 S0=g6 OPT=dlg OUT=dlg CMP=g6 SIDE=dlg DUMP=dlg FREQ=W CUBE=g6
    #   SLICE=g6 ORB=g6 SUP=g6 SLAB=g6 RED=g6 NANO=g6 THM=h BZ=h SPL=g6 SPR=g6
    "file.exportAnimation": {
        "S3": T4, "S2": T4, "S0": T4, "OPT": DLG, "OUT": DLG,
        "CMP": T4, "SIDE": DLG, "DUMP": DLG, "FREQ": W, "CUBE": T4,
        "SLICE": T4, "ORB": T4, "SUP": T4, "SLAB": T4, "RED": T4,
        "NANO": T4, "THM": HOST, "BZ": T4, "SPL": T4, "SPR": T4,
    },
    # file.copyImage: S3=W· S2=W· S0=W· OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=R5 CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=R5 RED=R5 NANO=R5 THM=R5 BZ=R5 SPL=W· SPR=W·
    "file.copyImage": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": W, "SPL": W, "SPR": W,
    },
    # view.contextMenu: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=W· RED=W· NANO=W· THM=B BZ=gZ SPL=W· SPR=C
    "view.contextMenu": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.orbit: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.orbit": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.pan: S3=W S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.pan": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.zoom: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.zoom": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.measure: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.measure": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.select: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.select": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.lasso: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W CUBE=W·
    #   SLICE=W· ORB=W· SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W SPR=W·
    "tool.lasso": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.rotate: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.rotate": {
        "S3": W, "S2": W, "S0": W, "OPT": T7, "OUT": T7,
        "CMP": T7, "SIDE": T7, "DUMP": T7, "FREQ": T7, "CUBE": T7,
        "SLICE": T7, "ORB": T7, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # select.all: S3=W S2=W S0=W OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=g7 CUBE=g7
    #   SLICE=g7 ORB=g7 SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W SPR=W·
    "select.all": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": OWED, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # select.none: S3=gx S2=gx S0=gx OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=gx SPR=gx
    "select.none": {
        "S3": T8, "S2": T8, "S0": T8, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": OWED, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T8, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": T8, "SPR": T8,
    },
    # view.alongBStar: S3=W/W S2=W/W S0=W/W OPT=A3/A3 OUT=A3/A3 CMP=A3/A3 SIDE=A3/A3 DUMP=A3/A3 FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.alongBStar": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateRight: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W/W SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotateRight": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateDown: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W·/W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W·/W
    "view.rotateDown": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotateInPlanePlus: S3=W/W S2=W/W S0=W/W OPT=W/W OUT=W/W CMP=W·/W· SIDE=W/W DUMP=W/W FREQ=W/W CUBE=W/W
    #   SLICE=W/W ORB=W/W SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W·/W
    "view.rotateInPlanePlus": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotate15Left: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotate15Left": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotate15Up: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotate15Up": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, SLICE_STEP), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.rotate15Down: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=W/D2 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=B/B SPL=W/W SPR=W/W
    "view.rotate15Down": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, SLICE_STEP), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (W, W), "SPL": (W, W), "SPR": (W, W),
    },
    # view.labels.off: S3=W S2=W S0=W OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W·
    "view.labels.off": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.labels.index: S3=W S2=W S0=W OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W·
    "view.labels.index": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.labels.both: S3=W S2=W S0=W OPT=R5 OUT=R5 CMP=R5 SIDE=R5 DUMP=R5 FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W·
    "view.labels.both": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.labels.wyckoff: S3=W S2=W S0=W OPT=g2 OUT=g2 CMP=g2 SIDE=g2 DUMP=g2 FREQ=gW CUBE=gW
    #   SLICE=gW ORB=gW SUP=W SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W SPR=W·
    "view.labels.wyckoff": {
        "S3": W, "S2": W, "S0": W, "OPT": OWED, "OUT": OWED,
        "CMP": OWED, "SIDE": OWED, "DUMP": OWED, "FREQ": T11, "CUBE": T11,
        "SLICE": T11, "ORB": T11, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T11, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.range1: S3=W S2=W S0=W OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W
    "view.range1": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.range3: S3=W S2=W S0=W OPT=W OUT=W CMP=W SIDE=W DUMP=W FREQ=W CUBE=W
    #   SLICE=W ORB=W SUP=W SLAB=B RED=B NANO=B THM=B BZ=gZ SPL=W SPR=W
    "view.range3": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": W, "RED": W,
        "NANO": W, "THM": W, "BZ": T12, "SPL": W, "SPR": W,
    },
    # view.style.ballstick: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=A5/A5 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.style.ballstick": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # view.style.stick: S3=W/W S2=W/W S0=W/W OPT=W/D2 OUT=W/D2 CMP=W/D2 SIDE=W/D2 DUMP=A5/A5 FREQ=W/D2 CUBE=W/D
    #   SLICE=W/D ORB=W/D SUP=W/W SLAB=B/B RED=B/B NANO=B/B THM=B/B BZ=gZ/gZ SPL=W/W SPR=W/W
    "view.style.stick": {
        "S3": (W, W), "S2": (W, W), "S0": (W, W), "OPT": (W, W), "OUT": (W, W),
        "CMP": (W, W), "SIDE": (W, W), "DUMP": (W, W), "FREQ": (W, W), "CUBE": (W, W),
        "SLICE": (W, W), "ORB": (W, W), "SUP": (W, W), "SLAB": (W, W), "RED": (W, W),
        "NANO": (W, W), "THM": (W, W), "BZ": (T12, T12), "SPL": (W, W), "SPR": (W, W),
    },
    # viewport.addAtomHere: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "viewport.addAtomHere": {
        "S3": W, "S2": W, "S0": W, "OPT": T5, "OUT": T5,
        "CMP": T5, "SIDE": T5, "DUMP": T5, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T9, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # edit.paste: S3=W· S2=W· S0=W· OPT=W· OUT=W· CMP=W· SIDE=W· DUMP=W· FREQ=W· CUBE=W·
    #   SLICE=W· ORB=W· SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "edit.paste": {
        "S3": W, "S2": W, "S0": W, "OPT": W, "OUT": W,
        "CMP": W, "SIDE": W, "DUMP": W, "FREQ": W, "CUBE": W,
        "SLICE": W, "ORB": W, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # build.calculateBonds: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=W· SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "build.calculateBonds": {
        "S3": W, "S2": W, "S0": W, "OPT": OWED, "OUT": OWED,
        "CMP": OWED, "SIDE": OWED, "DUMP": OWED, "FREQ": OWED, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": W, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # file.exportLegend: S3=dlg S2=dlg S0=dlg OPT=dlg OUT=dlg CMP=dlg SIDE=dlg DUMP=dlg FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=dlg SLAB=h RED=h NANO=h THM=h BZ=h SPL=dlg SPR=C
    "file.exportLegend": {
        "S3": DLG, "S2": DLG, "S0": DLG, "OPT": DLG, "OUT": DLG,
        "CMP": DLG, "SIDE": DLG, "DUMP": DLG, "FREQ": OWED, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": DLG, "SLAB": HOST, "RED": HOST,
        "NANO": HOST, "THM": HOST, "BZ": T12, "SPL": DLG, "SPR": W,
    },
    # tool.move: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.move": {
        "S3": W, "S2": W, "S0": W, "OPT": T5, "OUT": T5,
        "CMP": T5, "SIDE": T5, "DUMP": T5, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T9, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.add: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.add": {
        "S3": W, "S2": W, "S0": W, "OPT": T5, "OUT": T5,
        "CMP": T5, "SIDE": T5, "DUMP": T5, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T9, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.replace: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.replace": {
        "S3": W, "S2": W, "S0": W, "OPT": T5, "OUT": T5,
        "CMP": T5, "SIDE": T5, "DUMP": T5, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T9, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
    # tool.bond: S3=W· S2=W· S0=W· OPT=gx OUT=gx CMP=gx SIDE=gx DUMP=gx FREQ=gx CUBE=gx
    #   SLICE=gx ORB=gx SUP=gx SLAB=gP RED=gP NANO=gP THM=gP BZ=gZ SPL=W· SPR=W·
    "tool.bond": {
        "S3": W, "S2": W, "S0": W, "OPT": T5, "OUT": T5,
        "CMP": T5, "SIDE": T5, "DUMP": T5, "FREQ": T6, "CUBE": OWED,
        "SLICE": OWED, "ORB": OWED, "SUP": T9, "SLAB": OWED, "RED": OWED,
        "NANO": OWED, "THM": T13, "BZ": T12, "SPL": W, "SPR": W,
    },
}

# the cells the ordinary suite runs (MACE_GUI_TABLE unset): in each view the first cell of each cause, by the menu
# route and by key, and for each kind of target one command through the real View menu and one through the palette
# toggles whose view has nothing for them to show in the test's files: read by the View menu's checkmark, not by a
# drawn change (each one draws when there is something: its own cases elsewhere), with the reason
NOTHING_TO_SHOW = {
    **{("view.measurements", v): "no measurement has been made in the file" for v in ("S3", "S2", "S0", "SUP", "SPL", "SPR")},
    **{("view.measurements", v): "no measurement has been made in the run's view" for v in ("OPT", "OUT", "CMP", "SIDE", "DUMP")},
    ("view.polyhedra", "S2"): "hBN has no atom with four or more neighbors to draw a polyhedron around",
    ("view.polyhedra", "SPR"): "the right group shows hBN: no atom with four or more neighbors to draw a polyhedron around",
    ("view.polyhedra", "S0"): "EC is C, H and O: carbon is never a polyhedron's center and no other atom is a cation",
    **{("view.polyhedra", v): "diamond is carbon only: carbon is never a polyhedron's center" for v in ("SLAB", "RED", "NANO", "THM")},
    ("view.boundary", "S0"): "a molecule has no cell faces",
    # the drawn files' two carbons sit at +-1/8 of the cell (diamond_freq.out, the cube's atoms, the orbital's): none on a face
    **{("view.boundary", v): "diamond's two atoms lie at +-1/8 of the cell, on no face" for v in ("FREQ", "CUBE", "SLICE", "ORB")},
    # the player's frame: the 216-atom MD cell, no atom within 0.02 of a face (read in the page, 2026-12-03)
    ("view.boundary", "THM"): "the MD frame's 216 atoms lie on no cell face",
    # the diamond slab's 10 atoms sit at 1/8 and 3/8 of a and b, 0.40-0.60 of c (read in the page, 2026-12-03)
    ("view.boundary", "SLAB"): "the diamond slab's atoms lie on no cell face",
}
# each NOTHING_TO_SHOW cell's command draws where there is something to show: the cases that prove it
DRAWN_ELSEWHERE = {
    "view.polyhedra": "test_view_target_own_display_e2e.py::test_a_pane_draws_its_own_polyhedra (MgO's slab: MgO6)",
    "view.boundary": "test_view_target_own_display_e2e.py::test_boundary_atoms_draw_in_the_mode_and_volume_views (SOD) and "
                     "::test_a_pane_draws_its_own_boundary_atoms (MgO's slab)",
    "view.measurements": "test_view_target_display_e2e.py, the editor's measurement cases and "
                         "test_trajectory_comparison_e2e.py::test_measure_in_a_trajectory_follows_the_shown_frame",
}

ALWAYS = [
    ("view.pivotCell", "S3", "run"), ("view.reset", "S3", "key"), ("view.boundary", "S3", "run"), ("view.rangeCells", "S3", "run"),
    ("file.exportAnimation", "S3", "run"), ("select.none", "S3", "run"), ("view.pivotCell", "S2", "run"), ("view.reset", "S2", "key"),
    ("view.measurements", "S2", "run"), ("view.measurements", "S2", "key"), ("view.rangeCells", "S2", "run"), ("file.exportAnimation", "S2", "run"),
    ("select.none", "S2", "run"), ("view.pivotCell", "S0", "run"), ("view.reset", "S0", "key"), ("view.boundary", "S0", "run"),
    ("view.measurements", "S0", "key"), ("view.rangeCells", "S0", "run"), ("file.exportAnimation", "S0", "run"), ("select.none", "S0", "run"),
    ("view.pivotCell", "OPT", "run"), ("view.pivotSelection", "OPT", "run"), ("view.reset", "OPT", "run"), ("view.reset", "OPT", "key"),
    ("view.frameSelection", "OPT", "run"), ("view.frameSelection", "OPT", "key"), ("view.snapNearestAxis", "OPT", "run"), ("view.snapNearestAxis", "OPT", "key"),
    ("view.alongAStar", "OPT", "run"), ("view.alongAStar", "OPT", "key"), ("view.rotateLeft", "OPT", "key"), ("view.boundary", "OPT", "run"),
    ("view.labelsCycle", "OPT", "run"), ("view.labelsCycle", "OPT", "key"), ("view.axes", "OPT", "run"), ("view.axes", "OPT", "key"),
    ("view.measurements", "OPT", "run"), ("view.measurements", "OPT", "key"), ("view.style.wireframe", "OPT", "run"), ("view.alongUVW", "OPT", "run"),
    ("view.rangeCells", "OPT", "run"), ("view.rangeCustom", "OPT", "run"), ("file.exportImage", "OPT", "run"), ("select.all", "OPT", "run"),
    ("view.pivotCell", "OUT", "run"), ("view.pivotSelection", "OUT", "run"), ("view.reset", "OUT", "run"), ("view.reset", "OUT", "key"),
    ("view.frameSelection", "OUT", "run"), ("view.frameSelection", "OUT", "key"), ("view.snapNearestAxis", "OUT", "run"), ("view.snapNearestAxis", "OUT", "key"),
    ("view.alongAStar", "OUT", "run"), ("view.alongAStar", "OUT", "key"), ("view.rotateLeft", "OUT", "key"), ("view.boundary", "OUT", "run"),
    ("view.labelsCycle", "OUT", "run"), ("view.labelsCycle", "OUT", "key"), ("view.axes", "OUT", "run"), ("view.axes", "OUT", "key"),
    ("view.measurements", "OUT", "run"), ("view.measurements", "OUT", "key"), ("view.style.wireframe", "OUT", "run"), ("view.alongUVW", "OUT", "run"),
    ("view.rangeCells", "OUT", "run"), ("view.rangeCustom", "OUT", "run"), ("file.exportImage", "OUT", "run"), ("select.all", "OUT", "run"),
    ("view.pivotCell", "CMP", "run"), ("view.pivotSelection", "CMP", "run"), ("view.reset", "CMP", "run"), ("view.reset", "CMP", "key"),
    ("view.frameSelection", "CMP", "run"), ("view.frameSelection", "CMP", "key"), ("view.snapNearestAxis", "CMP", "run"), ("view.snapNearestAxis", "CMP", "key"),
    ("view.alongB", "CMP", "run"), ("view.alongAStar", "CMP", "run"), ("view.alongAStar", "CMP", "key"), ("view.rotateLeft", "CMP", "key"),
    ("view.boundary", "CMP", "run"), ("view.labelsCycle", "CMP", "run"), ("view.axes", "CMP", "run"), ("view.alongUVW", "CMP", "run"),
    ("view.rangeCustom", "CMP", "run"), ("file.exportImage", "CMP", "run"), ("file.exportAnimation", "CMP", "run"), ("select.all", "CMP", "run"),
    ("view.rotateDown", "CMP", "key"), ("file.exportLegend", "CMP", "run"), ("view.pivotCell", "SIDE", "run"), ("view.pivotSelection", "SIDE", "run"),
    ("view.reset", "SIDE", "run"), ("view.reset", "SIDE", "key"), ("view.frameSelection", "SIDE", "run"), ("view.frameSelection", "SIDE", "key"),
    ("view.snapNearestAxis", "SIDE", "run"), ("view.snapNearestAxis", "SIDE", "key"), ("view.alongAStar", "SIDE", "run"), ("view.alongAStar", "SIDE", "key"),
    ("view.rotateLeft", "SIDE", "key"), ("view.boundary", "SIDE", "run"), ("view.labelsCycle", "SIDE", "run"), ("view.labelsCycle", "SIDE", "key"),
    ("view.axes", "SIDE", "run"), ("view.axes", "SIDE", "key"), ("view.measurements", "SIDE", "run"), ("view.measurements", "SIDE", "key"),
    ("view.style.wireframe", "SIDE", "run"), ("view.alongUVW", "SIDE", "run"), ("view.rangeCells", "SIDE", "run"), ("view.rangeCustom", "SIDE", "run"),
    ("file.exportImage", "SIDE", "run"), ("select.all", "SIDE", "run"), ("view.pivotCell", "DUMP", "run"), ("view.pivotSelection", "DUMP", "run"),
    ("view.reset", "DUMP", "run"), ("view.reset", "DUMP", "key"), ("view.frameSelection", "DUMP", "run"), ("view.frameSelection", "DUMP", "key"),
    ("view.snapNearestAxis", "DUMP", "run"), ("view.snapNearestAxis", "DUMP", "key"), ("view.alongA", "DUMP", "key"), ("view.alongAStar", "DUMP", "run"),
    ("view.alongAStar", "DUMP", "key"), ("view.cell", "DUMP", "run"), ("view.cell", "DUMP", "key"), ("view.boundary", "DUMP", "run"),
    ("view.labelsCycle", "DUMP", "run"), ("view.labelsCycle", "DUMP", "key"), ("view.axes", "DUMP", "run"), ("view.axes", "DUMP", "key"),
    ("view.measurements", "DUMP", "run"), ("view.measurements", "DUMP", "key"), ("view.alongUVW", "DUMP", "run"), ("view.rangeCells", "DUMP", "run"),
    ("view.rangeCustom", "DUMP", "run"), ("file.exportImage", "DUMP", "run"), ("select.all", "DUMP", "run"), ("view.pivotCell", "FREQ", "run"),
    ("view.pivotSelection", "FREQ", "run"), ("view.reset", "FREQ", "run"), ("view.reset", "FREQ", "key"), ("view.frameSelection", "FREQ", "run"),
    ("view.frameSelection", "FREQ", "key"), ("view.rotate15Right", "FREQ", "key"), ("view.boundary", "FREQ", "run"), ("view.axes", "FREQ", "run"),
    ("view.axes", "FREQ", "key"), ("view.measurements", "FREQ", "run"), ("view.measurements", "FREQ", "key"), ("view.alongUVW", "FREQ", "run"),
    ("file.exportImage", "FREQ", "run"), ("select.all", "FREQ", "run"), ("view.labels.wyckoff", "FREQ", "run"), ("edit.paste", "FREQ", "run"),
    ("view.pivotCell", "CUBE", "run"), ("view.pivotSelection", "CUBE", "run"), ("view.reset", "CUBE", "run"), ("view.reset", "CUBE", "key"),
    ("view.frameSelection", "CUBE", "run"), ("view.frameSelection", "CUBE", "key"), ("view.rotateLeft", "CUBE", "key"), ("view.boundary", "CUBE", "run"),
    ("view.measurements", "CUBE", "run"), ("view.measurements", "CUBE", "key"), ("view.alongUVW", "CUBE", "run"), ("view.rangeCells", "CUBE", "run"),
    ("file.exportAnimation", "CUBE", "run"), ("select.all", "CUBE", "run"), ("view.labels.wyckoff", "CUBE", "run"), ("view.pivotCell", "SLICE", "run"),
    ("view.pivotSelection", "SLICE", "run"), ("view.reset", "SLICE", "run"), ("view.reset", "SLICE", "key"), ("view.frameSelection", "SLICE", "run"),
    ("view.frameSelection", "SLICE", "key"), ("view.rotateLeft", "SLICE", "key"), ("view.boundary", "SLICE", "run"), ("view.measurements", "SLICE", "run"),
    ("view.measurements", "SLICE", "key"), ("view.alongUVW", "SLICE", "run"), ("view.rangeCells", "SLICE", "run"), ("file.exportAnimation", "SLICE", "run"),
    ("select.all", "SLICE", "run"), ("view.labels.wyckoff", "SLICE", "run"), ("view.pivotCell", "ORB", "run"), ("view.pivotSelection", "ORB", "run"),
    ("view.reset", "ORB", "run"), ("view.reset", "ORB", "key"), ("view.frameSelection", "ORB", "run"), ("view.frameSelection", "ORB", "key"),
    ("view.rotateLeft", "ORB", "key"), ("view.boundary", "ORB", "run"), ("view.measurements", "ORB", "run"), ("view.measurements", "ORB", "key"),
    ("view.alongUVW", "ORB", "run"), ("view.rangeCells", "ORB", "run"), ("file.exportAnimation", "ORB", "run"), ("select.all", "ORB", "run"),
    ("view.labels.wyckoff", "ORB", "run"), ("view.pivotCell", "SUP", "run"), ("view.reset", "SUP", "key"), ("view.boundary", "SUP", "run"),
    ("view.measurements", "SUP", "key"), ("view.rangeCells", "SUP", "run"), ("file.exportAnimation", "SUP", "run"), ("select.none", "SUP", "run"),
    ("view.pivotCell", "SLAB", "run"), ("view.pivotSelection", "SLAB", "run"), ("view.reset", "SLAB", "key"), ("view.frameSelection", "SLAB", "key"),
    ("view.projection", "SLAB", "run"), ("view.projection", "SLAB", "key"), ("view.boundary", "SLAB", "run"), ("view.rangeCells", "SLAB", "run"),
    ("file.exportAnimation", "SLAB", "run"), ("file.exportLegend", "SLAB", "run"), ("view.pivotCell", "RED", "run"), ("view.pivotSelection", "RED", "run"),
    ("view.reset", "RED", "key"), ("view.frameSelection", "RED", "key"), ("view.alongB", "RED", "run"), ("view.projection", "RED", "run"),
    ("view.projection", "RED", "key"), ("file.exportAnimation", "RED", "run"), ("view.rotateDown", "RED", "key"), ("file.exportLegend", "RED", "run"),
    ("view.pivotCell", "NANO", "run"), ("view.pivotSelection", "NANO", "run"), ("view.reset", "NANO", "key"), ("view.frameSelection", "NANO", "key"),
    ("view.alongB", "NANO", "run"), ("view.projection", "NANO", "run"), ("view.projection", "NANO", "key"), ("file.exportAnimation", "NANO", "run"),
    ("view.rotateDown", "NANO", "key"), ("file.exportLegend", "NANO", "run"), ("view.pivotCell", "THM", "run"), ("view.pivotSelection", "THM", "run"),
    ("view.reset", "THM", "key"), ("view.frameSelection", "THM", "key"), ("view.alongUVW", "THM", "run"), ("view.pivotCell", "BZ", "run"),
    ("view.reset", "BZ", "run"), ("view.reset", "BZ", "key"), ("view.frameSelection", "BZ", "key"), ("view.rangeCells", "BZ", "run"),
    ("view.pivotCell", "SPL", "run"), ("view.reset", "SPL", "key"), ("view.boundary", "SPL", "run"), ("view.measurements", "SPL", "key"),
    ("view.rangeCells", "SPL", "run"), ("file.exportAnimation", "SPL", "run"), ("select.none", "SPL", "run"), ("view.pivotCell", "SPR", "run"),
    ("view.reset", "SPR", "run"), ("view.reset", "SPR", "key"), ("view.frameSelection", "SPR", "run"), ("view.snapNearestAxis", "SPR", "key"),
    ("view.alongB", "SPR", "run"), ("view.alongB", "SPR", "key"), ("view.rotateLeft", "SPR", "key"), ("view.rangeCells", "SPR", "run"),
    ("file.exportAnimation", "SPR", "run"), ("select.none", "SPR", "run"), ("view.reset", "S3", "menu"), ("view.snapNearestAxis", "S3", "palette"),
    ("view.reset", "SLAB", "menu"), ("view.snapNearestAxis", "SLAB", "palette"), ("view.reset", "RED", "menu"), ("view.snapNearestAxis", "RED", "palette"),
    ("view.reset", "NANO", "menu"), ("view.snapNearestAxis", "NANO", "palette"), ("view.reset", "THM", "menu"), ("view.snapNearestAxis", "THM", "palette"),
    ("view.reset", "BZ", "menu"), ("view.snapNearestAxis", "BZ", "palette"), ("view.reset", "SPL", "menu"), ("view.snapNearestAxis", "SPL", "palette"),
    ("view.reset", "SPR", "menu"), ("view.snapNearestAxis", "SPR", "palette"),
]
