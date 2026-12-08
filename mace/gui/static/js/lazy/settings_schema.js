/* The Settings dialog's rows: one declarative list (spec §3) that drives the
 * sections, the search and the reset links. Every key in settings.js
 * DEFAULTS appears here once, except keymap (the Keyboard section). */
import { THEMES, groupLabel } from "../themes.js";
import { formatChord } from "../commands.js";
import { LIGHTING, STYLES, options as presetOptions } from "../viewport/presets.js";

export const P3 = "Not used in this version yet";
const opts = (...xs) => xs.map((x) => (Array.isArray(x) ? x : [x, x]));
// the UI scale's steps: View › Zoom UI In and Out's (shell.js zoomUi: 10 % steps from 80 to 150 %), so a scale set there is always listed
const UI_SCALES = [80, 90, 100, 110, 120, 130, 140, 150];
// the plot presets (mace/plotting/presets.py ORDER) and families
const PRESET_OPTIONS = [["default", "Default"], ["publication", "Publication"], ["vesta", "VESTA-like"], ["presentation", "Presentation"], ["grayscale", "Print grayscale"], ["colorblind", "Colorblind safe"]];
// the spin color schemes (presets.py SPIN_SCHEMES)
const SPIN_OPTIONS = [["auto", "Auto (the plot style's)"], ["mace", "MACE pink/cyan"], ["blue-red", "Blue/red"], ["black-vermilion", "Black/vermilion"], ["custom", "Custom"]];
const FAMILY_ROWS = [["band", "Band & DOS style", false], ["spectra", "Spectra style", false], ["maps", "Maps & volumes style", true], ["scf", "SCF & run charts style", false]];
export const SECTIONS = [["appearance", "Appearance"], ["viewport", "Viewport"], ["units", "Units and numbers"],
  ["plots", "Plots"], ["editor", "Editor"], ["keyboard", "Keyboard"], ["files", "Files and data"], ["mace", "Calculation defaults"],
  ["server", "Server"],
  ["cluster", "Cluster and scheduler"], ["folder", "This folder"], ["advanced", "Advanced"],
  ["mlip", "ML potentials"], ["builder", "Builder tools"], ["python", "Python packages"], ["programs", "Programs and codes"],
  ["access", "Data access and licenses"]];
/* The nav's one heading: its id, its words and its sections (drawn last, after Advanced) */
export const NAV_GROUPS = [["install", "Install and set up", ["mlip", "builder", "python", "programs", "access"]]];
/* Calculation defaults: a row with `code` is drawn under that code's sub-heading (its product name, the
 * codes in CATEGORIES order: setup/codes), after the rows for every code. A code's other defaults are
 * views of the site keys `mace convert --code <code>` reads (CODE_KEYS, labeled as `mace site` prints
 * them, values from site/settings' `codes`, site_cli.code_settings); a code with none says so. */
export const CODE_KEYS = {
  qe: [["pseudo_root", "Pseudopotential folder", "Where pseudopotential families unpack and install",
    "Stored as [qe] pseudo_root in site.toml; the MACE_QE_PSEUDO_ROOT variable wins."],
    ["pseudo_dir", "Your UPF folder", "Your own folder of UPF files", "Stored as [qe] pseudo_dir in site.toml."],
    ["default_pseudo_family", "Default pseudopotential family", "The pseudopotential family of an input that names none",
      "Stored as [qe] default_pseudo_family in site.toml."]],
};
/* Settings of the site file (site.toml), not of the GUI profile: each row shows the value MACE uses and where it comes
 * from (site/settings' `fact`), and a change runs `mace site set KEY VALUE` (Reset: `mace site unset KEY`) through
 * site/edit, as a shell would; the CLI's words are the answer. {section, key, label, fact, unit, help} */
export const SITE_ROWS = [
  ["files", "properties.dos_temperature_k", "DOS carrier temperature", { fact: "dos_temperature", unit: "K",
    help: "The temperature of the carrier concentrations MACE derives from a DOS at a temperature of your own (beside the 298.15 K and 300 K ones). A command's own option wins over it.",
    stored: "Stored as [properties] dos_temperature_k in site.toml; the MACE_DOS_TEMPERATURE_K variable and mace analyze --dos-temperature win over it." }],
  // [paths] scratch and scratch_fallback (mace site set paths.scratch DIR): folders, so a plain text box (no unit)
  ["files", "paths.scratch", "Scratch folder", { fact: "scratch", help: "Where jobs run their calculations. Empty: the site's default.",
    stored: "Stored as [paths] scratch in site.toml; the MACE_SCRATCH_BASE variable wins." }],
  ["files", "paths.scratch_fallback", "Fallback scratch folder", { fact: "scratch_fallback", help: "Tried when the scratch folder does not exist. Empty: none.",
    stored: "Stored as [paths] scratch_fallback in site.toml; the MACE_SCRATCH_FALLBACK variable wins." }],
].map(([section, key, label, o]) => ({ section, key, label, ...o }));
/* {key, section, label, control, options, min, max, step, unit, help, wired} */
export const SCHEMA = [
  ["appearance", "theme", "Theme", "themes", { options: THEMES.map((t) => [t.id, t.label, t.desc, groupLabel(t.group)]),
    help: "Point at a theme to preview it; plots and 3D views follow. Also View › Theme › Color Theme…" }],
  ["appearance", "plots.surface", "Plot background", "segmented", { options: opts(["theme", "Follow theme"], ["light", "Light"], ["dark", "Dark"]),
    help: "A light or dark plot in any theme (band, DOS, runs, spectra, volume slices, Gallery); exports match. The 3D view's own: Viewport › Background" }],
  ["plots", "plots.style", "Plot style", "select", { options: PRESET_OPTIONS.filter(([k]) => k !== "vesta").concat([["vesta", "VESTA-like (maps and volumes)"]]),
    help: "The look of every plot (exports match), or of each family below. Publication: Okabe–Ito after black, black frame, ticks outside, no grid, heavier lines. VESTA-like: VESTA's section map and yellow/cyan isosurfaces (maps and volumes; other plots draw Default). Presentation: large text, thick lines. Print grayscale: black and grays, told apart by line style and markers. Colorblind safe: Okabe–Ito, cividis maps. mace plotting --style draws the same. White figures: Plot background Light (and Viewport › Lighting preset Publication for the 3D view)" }],
  ...FAMILY_ROWS.map(([f, label, vesta]) => ["plots", `plots.style.${f}`, label, "select", { options: [["same", "Same as Plot style"], ...PRESET_OPTIONS.filter(([k]) => vesta || k !== "vesta")],
    help: f === "maps" ? "2D maps (fort.25), volume slices and isosurfaces" : f === "band" ? "Band structures, DOS, BOLTZTRA data, and the Gallery's band and DOS panes" : f === "spectra" ? "IR and Raman spectra, the FREQ sticks" : "SCF and optimization charts, Compare Convergence" }]),
  ["appearance", "density", "Density", "segmented", { options: opts(["compact", "Compact"], ["comfortable", "Comfortable"]), help: "Rows of 24 or 28 px" }],
  ["appearance", "uiScale", "UI scale", "segmented", { options: UI_SCALES.map((v) => [v, `${v}%`]), help: "Scales the interface, not the browser zoom" }],
  ["appearance", "reduceMotion", "Reduce motion", "segmented", { options: opts(["system", "System"], ["on", "On"], ["off", "Off"]) }],
  ["appearance", "inspector.detail", "Inspector detail", "segmented", { options: opts(["remember", "Remember per view"], ["basic", "Always Basic"], ["advanced", "Always Advanced"]),
    help: "Remember per view: each kind of view keeps the Inspector's Basic | Advanced as you last picked it (unpicked: Basic, or what the server was started with). Always Basic or Always Advanced: every view opens that way; the Inspector's switch, View › Advanced Inspector and \"N more in Advanced\" still change the view on screen, until another view shows",
    stored: "Unpicked, the server's MACE_GUI_INSPECTOR_TIER variable decides." }],
  ["viewport", "colorScheme", "Color scheme", "select", { options: (H) => (H.M().paletteIds ? H.M().paletteIds().map((k) => [k, H.M().paletteLabel(k)]) : opts("vesta", "jmol")),
    action: ["palette-editor", "Edit Element Colors…"],
    help: "The element colors every view draws, and mace plotting's default. Edit them, save your own, share them as JSON (element_colors.LICENSE.txt)" }],
  ["viewport", "radiusSet", "Radii", "select", { options: opts(["atomic", "Atomic"], ["covalent", "Covalent"], ["ionic", "Ionic (Shannon)"], ["vdw", "van der Waals"]),
    help: "The radius each atom is drawn at, times Atom size. Atomic: VESTA's atomic radii (Atom size 0.4 is VESTA's ball and stick, 40 %); Covalent: Cordero 2008; Ionic: Shannon, six-coordinate; van der Waals: as the views drew before 1.1.6 (every transition metal one size)" }],
  ["viewport", "atomScale", "Atom size", "range", { min: 0.1, max: 1, step: 0.05, help: "Ball and stick" }],
  ["viewport", "bondRadius", "Bond radius", "range", { min: 0.03, max: 0.4, step: 0.01, unit: "Å" }],
  ["viewport", "bondTolerance", "Bond tolerance", "range", { min: 0.8, max: 1.6, step: 0.01, unit: "× the sum of the covalent radii", help: "Drawn bonds only; the bond table keeps 1.2. Pair rules and a document's own values: Build › Calculate Bonds…",
    action: ["calculate-bonds", "Calculate Bonds…"] }],
  ["viewport", "bondMin", "Shortest bond", "number", { min: 0, max: 3, step: 0.05, unit: "Å", help: "Atoms closer than this are not bonded (overlapping sites)" }],
  ["viewport", "bondMetalMetal", "Bonds between metals", "check", { help: "Off: no Mg–Mg in MgO, as VESTA draws ionic solids; a structure of metals only (an alloy, an intermetallic) keeps its metal–metal bonds" }],
  ["viewport", "bondColoring", "Bond coloring", "segmented", { options: opts(["split", "Split"], ["uniform", "Uniform"]), wired: false, hidden: true }],
  ["viewport", "background", "Background", "select", { options: opts(["theme", "Theme"], ["white", "White"], ["black", "Black"], ["custom", "Custom color"]),
    help: "White or Black keeps the 3D view light or dark in any theme; its axes, labels and cell follow it" }],
  ["viewport", "backgroundColor", "Custom background", "color", { help: "Used when Background is Custom color", needs: ["background", "custom"] }],
  ["viewport", "labels", "Labels", "select", { options: opts(["off", "Off"], ["element", "Element"], ["index", "Index"], ["both", "Element+Index"], ["wyckoff", "Wyckoff"]) }],
  ["viewport", "labelSize", "Label size", "number", { min: 9, max: 20, step: 1, unit: "px" }],
  ["viewport", "projection", "Projection", "segmented", { options: opts(["orthographic", "Orthographic"], ["perspective", "Perspective"]), help: "Crystals read better in orthographic, as in VESTA" }],
  ["viewport", "viewport.defaultView", "Default view", "segmented", { options: opts(["standard", "Standard"], ["a", "Along a"], ["c", "Along c"]),
    help: "How a structure first shows: Standard is c up with a toward you, to the lower left (Home goes back to it)" }],
  ["viewport", "quality", "Quality", "select", { options: opts(["auto", "Auto"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]),
    help: "Level of detail: limits of 2k / 20k / 200k drawn atoms, halved (Low) or doubled (High)" }],
  ["viewport", "antialias", "Antialiasing", "check", { help: "Applies to views created after a reload" }],
  ["viewport", "viewport.rotation", "Rotation", "segmented", { options: opts(["free", "Free"], ["axes", "Turntable"]),
    help: "Free: a drag turns about any axis (trackball). Turntable: a horizontal drag turns about the structure's up, a vertical one about the screen's horizontal axis, so the structure stays upright (no roll). Every 3D view; also the toolbar's Rotation menu" }],
  ["viewport", "viewport.angleSnap", "Angle snap", "segmented", { options: opts(["off", "Off"], ["15", "15°"], ["30", "30°"], ["45", "45°"], ["90", "90°"], ["custom", "Custom"]),
    help: "On: a drag turns the view in whole steps (summed from where the drag began), and the arrow keys turn by one step. View › Snap View to Nearest Axis (0) lines the view up with a, b, c, a*, b*, c* or x, y, z" }],
  ["viewport", "viewport.snapStep", "Custom angle", "number", { min: 0.1, max: 180, step: 0.5, unit: "°",
    help: "The step of Angle snap › Custom (any angle), and the step Ctrl snaps by while a drag would turn freely. The Rotate tool (R) sets it too" }],
  ["viewport", "viewport.rotatePivot", "Rotate pivot", "select", { options: opts(["centroid", "Selection centroid"], ["com", "Center of mass"], ["cell", "Cell center"], ["origin", "Origin"]),
    help: "What the Rotate tool (R) turns selected atoms about: their centroid or center of mass (made whole across the cell's faces), the middle of the cell (of the drawn box along a slab's or molecule's open directions) or the origin. Each document keeps its own choice in the Rotate panel, which can also pick an atom" }],
  ["viewport", "viewport.zoomToward", "Zoom toward", "segmented", { options: opts(["center", "View center"], ["pointer", "Mouse pointer"]),
    help: "View center: the wheel zooms toward the middle of the view, the rotation center, which stays put. Mouse pointer: the point under the pointer stays under it, as in map apps (the rotation center moves with it). Every 3D view" }],
  ["viewport", "invertWheelZoom", "Invert scroll zoom", "check", { help: "Off: scrolling up zooms in, toward the structure, as in VESTA. On: scrolling up zooms out. Applies to every 3D view" }],
  ["viewport", "showAxes", "Axis triad", "check"],
  ["viewport", "showCell", "Unit cell", "check"],
  ["viewport", "showBoundary", "Boundary atoms", "check"],
  ["viewport", "showPolyhedra", "Coordination polyhedra", "check"],
  ["viewport", "polyCenters", "Polyhedron centers", "text", { help: "auto: the cations coordinated by anions, without a perovskite's A site or carbon; or element symbols separated by commas (Ti,Si). Each document can pick its own: Inspector › Rendering › Polyhedra" }],
  ["viewport", "polyOpacity", "Polyhedron opacity", "range", { min: 0.1, max: 1, step: 0.05, help: "The faces' opacity: 0.5 lets the atoms inside show through" }],
  ["viewport", "polyEdges", "Polyhedron edges", "check", { help: "Thin edges a shade darker than the faces" }],
  ["viewport", "polyCenterAtom", "Polyhedron center atom", "segmented", { options: opts(["small", "Small"], ["hidden", "Hidden"], ["full", "Full size"]),
    help: "The atom inside each polyhedron, as VESTA offers: small (the default), hidden, or as large as elsewhere" }],
  ["viewport", "displayLo", "Display range from", "triple", { min: -5, max: 10, help: "Fractional a, b, c where the drawn range starts (each document can change it: Inspector › Range & boundary)" }],
  ["viewport", "displayHi", "Display range to", "triple", { min: -5, max: 10, help: "Fractional a, b, c where it ends: 1, 1, 1 is the unit cell; 1.1 with a start of −0.1 adds 10%" }],
  ["viewport", "bondedOutside", "Bonded atoms outside", "select", { options: opts(["off", "None"], ["neighbors", "Bonded neighbors"], ["molecules", "Whole molecules"]),
    help: "Draw atoms outside the range bonded to atoms inside it (one shell), or complete every discrete molecule" }],
  ["viewport", "depthCue", "Depth cueing", "range", { min: 0, max: 1, step: 0.05, percent: true, help: "How much the farthest atoms fade toward the background. 0 is off." }],
  ["viewport", "renderPreset", "Lighting preset", "select", { options: presetOptions(LIGHTING),
    help: `The lighting new documents start with (${LIGHTING.map((p) => p.label).join(", ")}); choosing one sets the values below. Each document's own: Inspector › Rendering › Lighting` }],
  ["viewport", "renderCustom", "Custom lighting", "saved", { summary: (v) => (v && typeof v === "object"
    ? `Saved: light ${v.lightStrength}, ${v.lightDirection}, ambient ${v.ambient}, depth cueing ${v.depthCue}${v.shininess ? `, shininess ${v.shininess}` : ""}${v.outline ? ", outline" : ""}, ${v.background} background`
    : "None saved yet"), help: "What the Lighting preset Custom brings back, kept whenever you edit a lighting value in the Inspector. Reset forgets it." }],
  ["viewport", "stylePreset", "Style preset", "select", { options: presetOptions(STYLES),
    help: `How new documents draw and color atoms (${STYLES.map((p) => p.label).join(", ")}); choosing one sets the values below. Each document's own: Inspector › Rendering › Style` }],
  ["viewport", "styleCustom", "Custom style", "saved", { summary: (v) => (v && typeof v === "object"
    ? `Saved: ${v.atomDraw === "auto" ? "Display style" : v.atomDraw}, ${v.atomColor} colors, atom scale ${v.atomScale}, sticks ${v.bondRadius} Å${v.showPolyhedra ? ", polyhedra" : ""}${v.styleOutline ? ", outline" : ""}`
    : "None saved yet"), help: "What the Style preset Custom brings back, kept whenever you edit a style value in the Inspector. Reset forgets it." }],
  ["viewport", "atomDraw", "Atom drawing", "select", { options: opts(["auto", "Display style"], ["ballstick", "Ball and stick"], ["spacefill", "Space-filling"], ["sticks", "Thin sticks"], ["cartoon", "Cartoon (proteins)"]),
    help: "Display style: the atom style of Inspector › Display. Cartoon: a protein's helices, strands and coil (a document with chain and residue names; other documents draw the Display style)" }],
  ["viewport", "atomColor", "Atom colors", "select", { options: opts(["scheme", "Color scheme"], ["vesta", "VESTA"], ["gray", "Grayscale"], ["spin", "Spin moment"], ["chain", "Chain"], ["residue", "Residue"],
    ["ss", "Secondary structure"], ["position", "Position in chain"], ["bfactor", "B-factor"], ["custom", "Custom chain colors"]),
    help: "Color scheme: the one above. Spin moment: Mulliken spins of the matching run (blue down, red up). Chain, Residue, Secondary structure, Position in chain (N to C terminus), B-factor (a PDB or mmCIF file's), Custom chain colors: a protein's (a PDB or mmCIF document)" }],
  ["viewport", "cartoon.shape", "Cartoon shape", "segmented", { options: opts(["ribbon", "Ribbon"], ["tube", "Tube"], ["trace", "Trace"]),
    help: "Ribbon: flat helices, strand arrows and a thin coil. Tube: one round tube of the coil radius. Trace: a thin line through the Cα atoms" }],
  ["viewport", "cartoon.width", "Cartoon helix width", "number", { min: 0.2, max: 4, step: 0.1, unit: "Å", help: "The width of a helix ribbon (strands keep their arrows)" }],
  ["viewport", "cartoon.coilRadius", "Cartoon coil radius", "number", { min: 0.05, max: 2, step: 0.05, unit: "Å", help: "The coil's half width, and the radius of the Tube and Trace shapes" }],
  ["viewport", "cartoon.arrows", "Cartoon strand arrows", "check", { help: "An arrowhead at the C-terminal end of each strand" }],
  ["viewport", "cartoon.opacity", "Cartoon opacity", "range", { min: 0.1, max: 1, step: 0.05 }],
  ["viewport", "cartoon.quality", "Cartoon smoothness", "segmented", { options: opts(["low", "Low"], ["medium", "Medium"], ["high", "High"]),
    help: "How finely the cartoon's curves are drawn; above 2,000 residues High draws as Medium, above 10,000 the shape is the Trace" }],
  ["viewport", "atomRadii", "Atom radii", "select", { options: opts(["auto", "Radii setting"], ["atomic", "Atomic"], ["vdw", "van der Waals"]), help: "Radii setting: Radii above" }],
  ["viewport", "styleOutline", "Style outline", "check", { help: "Outlines whatever the lighting (Grayscale print)" }],
  ["viewport", "lightStrength", "Light strength", "range", { min: 0.3, max: 1.6, step: 0.05 }],
  ["viewport", "lightDirection", "Light direction", "segmented", { options: opts(["front", "Front"], ["upper-left", "Upper Left"], ["top", "Top"]) }],
  ["viewport", "ambient", "Ambient light", "range", { min: 0, max: 0.6, step: 0.05, help: "Light from all directions: lifts the shaded side of every atom" }],
  ["viewport", "shininess", "Shininess", "range", { min: 0, max: 1, step: 0.05, help: "A specular highlight on every atom (Glossy dark)" }],
  ["viewport", "ambientOcclusion", "Ambient occlusion", "range", { min: 0, max: 1, step: 0.05, help: "Darkens creases and contacts between atoms; costs frame time on large structures" }],
  ["viewport", "outline", "Outline", "check"],
  ["viewport", "outlineWidth", "Outline width", "range", { min: 0.02, max: 0.3, step: 0.01 }],
  ["viewport", "outlineColor", "Outline color", "color", { help: "Blank uses the theme's text color, or black or white, whichever stands out on a white, black or custom background" }],
  ["viewport", "cellColor", "Cell color", "color", { help: "Blank uses the theme's" }],
  ["viewport", "viewport.vacuumMode", "Vacuum spacing", "select", { options: opts(["bbox", "Bounding box"], ["open", "Open (infinite)"], ["cell", "File-defined"], ["crystal", "CRYSTAL 500 Å"], ["gap", "Custom"]),
    help: "The default Vacuum of a slab, polymer or molecule (each document can pick its own in Inspector › Display): the box drawn along a non-periodic axis (a slab's c, a molecule's x, y, z) and how far apart a display range or a supercell above 1 there repeats it. Bounding box: the atoms + 1 Å each side; Open: no walls, no repeats; File-defined: the file's own (a CRYSTAL output's 500 Å, an extended XYZ's or a cube's box); CRYSTAL 500 Å; Custom: the atoms + the gap. Display only" }],
  ["viewport", "viewport.vacuumGap", "Custom vacuum gap", "number", { min: 0, max: 1000, step: 0.5, unit: "Å", help: "Vacuum spacing › Custom: the vacuum between the repeated atoms" }],
  ["viewport", "viewport.printPatterns", "Print patterns", "segmented", { options: opts(["off", "Off"], ["auto", "Similar grays"], ["all", "Every element"]),
    help: "Slashes, cross-hatching, stipples and more on the atoms' surfaces, so elements of the same lightness stay distinct in a black-and-white print (Grayscale print style); exports and animations draw them too. Similar grays: only elements too close in lightness to tell apart" }],
  ["units", "coordMode", "Coordinates", "segmented", { options: opts(["frac", "Fractional"], ["cart", "Cartesian"]), help: "New documents' Frac/Cart choice" }],
  ["units", "lengthUnit", "Length unit", "segmented", { options: opts(["Å", "Å"], ["bohr", "bohr"]), wired: false, hidden: true }],
  ["units", "energyUnit", "Energy unit", "select", { options: opts(["eV", "eV"], ["meV", "meV"], ["Ha", "Ha"], ["kJ/mol", "kJ·mol⁻¹"], ["kcal/mol", "kcal·mol⁻¹"]),
    help: "Newly opened plots and run charts; an open plot keeps its own choice" }],
  ["units", "decimals.coord", "Coordinate decimals", "number", { min: 0, max: 10, step: 1, help: "Inspector › Selection and the Atoms table" }],
  ["units", "decimals.length", "Length decimals", "number", { min: 0, max: 10, step: 1, help: "Inspector › Cell and the calculator" }],
  ["units", "decimals.angle", "Angle decimals", "number", { min: 0, max: 10, step: 1 }],
  ["plots", "plots.relTo", "Energies relative to", "select", { options: opts(["first", "First point"], ["final", "Final point"], ["minimum", "Minimum"], ["absolute", "Absolute"]),
    help: "Run charts" }],
  ["plots", "plots.segments", "FINALRUN segments", "segmented", { options: opts(["continuous", "Continuous"], ["separate", "Separate"]),
    help: "Run energy charts: one curve across the FINALRUN restarts, or each segment relative to its own point" }],
  ["plots", "plots.logDeltaE", "Log |ΔE| by default", "check", { help: "Run energy charts open on the log view" }],
  ["plots", "plots.per", "Energy per", "segmented", { options: opts(["cell", "Cell"], ["atom", "Atom"], ["fu", "Formula unit"]) }],
  ["plots", "plots.dosColors", "DOS projections", "select", { options: opts(["auto", "Auto"], ["total", "Total only"], ["element", "By element"], ["orbital", "By orbital"], ["element-orbital", "Element × orbital"]),
    help: "Auto: by orbital for one element, element × orbital for two or three, by element for more. By element: the element's 3D color (Viewport › Color scheme), darkened where too light to read. By orbital: s, p, d, f in four hues, elements by line style. Element × orbital: shades of each element's color, s/p/d/f also by line style. mace plotting --dos-colors" }],
  ["plots", "plots.dosTotal", "DOS total", "check", { help: "Draw the total DOS beside the projections" }],
  ["plots", "plots.spinDos", "Spin DOS", "segmented", { options: opts(["auto", "Auto"], ["mirrored", "Mirrored"], ["overlaid", "Overlaid"]),
    help: "Auto: a spin-polarized run mirrored (spin down on the left), a closed-shell run one-sided, as mace plotting draws them" }],
  ["plots", "plots.spinColors", "Color pair", "select", { options: SPIN_OPTIONS,
    help: "Bands and DOS: the color pair, on light and dark plots: spin up / spin down, a closed-shell run's bands (Single: the first color; Overlay: both) and DOS total. Auto: the plot style's (Blue/red; Publication black/vermilion; Print grayscale and Colorblind safe their own). Custom: the two colors below. mace plotting --spin-colors" }],
  ["plots", "plots.spinUp", "First color", "color", { help: "The custom pair's first color (spin up) (blank: the scheme's). A color set here also applies with Auto. mace plotting --spin-up-color" }],
  ["plots", "plots.spinDown", "Second color", "color", { help: "The custom pair's second color (spin down) (blank: the scheme's). mace plotting --spin-down-color" }],
  ["plots", "plots.bandStyle", "Band style", "select", { options: opts(["auto", "Auto"], ["single", "Single"], ["overlay", "Overlay"], ["ink", "Ink"]),
    help: "A closed-shell run's bands: Single (one solid line in the pair's first color), Overlay (the second color dashed on top), Ink (the neutral ink color, the plot's text color). Auto: Single with a gap, Overlay for a metal. A spin-polarized run draws spin up solid, spin down dashed. mace plotting --band-style" }],
  ["plots", "plots.bandColor", "Band color", "color", { help: "Band style Single: the bands and one-sided DOS total of a run that is not spin-polarized (closed shell, or α = β). Blank: the pair's first color. A spin-polarized run keeps the color pair. mace plotting --band-color" }],
  ["plots", "plots.spinDownDash", "Spin down line", "segmented", { options: opts(["dash", "Dashed"], ["dot", "Dotted"], ["dashdot", "Dash-dot"], ["solid", "Solid"]),
    help: "Bands and DOS: spin down (β) drawn this way, spin up solid; dashed by default so the spins read apart without color (mace plotting --spin-down-style, --spin-down-solid)" }],
  ["plots", "plots.dosSmooth", "DOS smoothing", "number", { min: 0, max: 1, step: 0.01, unit: "eV",
    help: "Gaussian smoothing of the drawn DOS (display only, labeled in the plot): its sigma; 0 = off, 0.05 takes the spikes off and keeps the structure (mace plotting --dos-smooth)" }],
  ["plots", "plots.background", "Background", "select", { options: opts(["theme", "Theme"], ["white", "White"], ["black", "Black"], ["custom", "Custom color"]),
    help: "Band, DOS, spectra, convergence, transport and map plots (a plot's own: Plot options › Style); text and grid follow its lightness; PNG/SVG exports match (mace plotting draws white)" }],
  ["plots", "plots.backgroundColor", "Custom background", "color", { help: "Used when Background is Custom color", needs: ["plots.background", "custom"] }],
  ["plots", "plots.lineWidth", "Line width", "number", { min: 0.5, max: 6, step: 0.5, unit: "px" }],
  ["plots", "plots.exportScale", "PNG export scale", "number", { min: 1, max: 8, step: 1, unit: "×" }],
  ["plots", "plots.energyWindow", "Band and DOS energy window", "pair", { min: -100, max: 100, unit: "eV",
    help: "Newly opened band structures and DOS: from, to, around the Fermi level (mace plotting --e-lower/--e-upper read a folder's value)" }],
  ["plots", "plots.fermiShift", "Fermi shift", "number", { min: -50, max: 50, step: 0.01, unit: "eV",
    help: "Newly opened band structures and DOS start with the reference moved by this much" }],
  ["plots", "analysis.imagNoiseCm", "Imaginary-mode noise level", "number", { min: 0, max: 200, step: 1, unit: "cm⁻¹",
    help: "Imaginary modes smaller than this are listed as numerical noise (info), larger ones as warnings" }],
  ["editor", "defects.minImageDistance", "Defect image distance", "number", { min: 6, max: 30, step: 0.5, unit: "Å",
    help: "Point Defect's default supercell is the smallest with defects at least this far from their images" }],
  ["editor", "symmetryModeDefault", "Symmetry mode", "segmented", { options: opts(["sym", "Sym"], ["p1", "P1"]),
    help: "For documents with more than one operation; P1 otherwise" }],
  ["editor", "symprec", "Symmetry tolerance", "number", { min: 1e-6, max: 0.5, step: "any", unit: "Å", help: "New documents' spglib tolerance" }],
  ["editor", "defaultElement", "Default element", "element", { help: "Add Atom's first element" }],
  ["editor", "nudgeStepFrac", "Nudge step (fractional)", "number", { min: 1e-4, max: 0.5, step: "any" }],
  ["editor", "nudgeStepCart", "Nudge step (Cartesian)", "number", { min: 1e-3, max: 5, step: "any", unit: "Å" }],
  ["editor", "wrapIntoCell", "Wrap into the cell", "check", { help: "Moved atoms that leave the cell come back in" }],
  ["editor", "confirmOverwrite", "Confirm before overwriting", "check", { help: "The first in-place save of each file asks" }],
  ["editor", "keepBackup", "Keep a .bak when saving", "check", { help: "MgO.cif.bak, made once and never replaced" }],
  ["editor", "autosaveDrafts", "Autosave drafts", "number", { min: 0, max: 600, step: 1, unit: "s", help: "In this browser, while modified; 0 turns it off" }],
  ["editor", "undoLimit", "Undo steps", "number", { min: 10, max: 2000, step: 1, help: "Per document, for documents opened after a change; the memory limit may keep fewer" }],
  ["files", "explorerExclude", "Hide in the Explorer", "list", { help: "One pattern per line, e.g. *.bak" }],
  ["files", "defaultDb", "Database", "text", { help: `What Database (${formatChord("Mod+Shift+D")}) opens: a path inside the folder; blank uses materials.db` }],
  ["files", "recentLimit", "Recent files", "number", { min: 0, max: 50, step: 1 }],
  ["files", "database.columns", "Database columns", "list", { help: "One per line, in order: material_id, formula, space_group, dimensionality, codes, n_calcs, n_completed, band_gap, finished_at, status, updated_at; the Database view uses them the next time it draws its header" }],
  ["files", "database.refreshSeconds", "Refresh the Database view", "select", { options: [[0, "Off"], [15, "Every 15 s"], [30, "Every 30 s"], [60, "Every 60 s"]],
    help: "Checks the file only (no query) and reloads when running jobs record results" }],
  ["files", "files.liveMinutes", "Live window", "number", { min: 1, max: 1440, step: 1, unit: "min",
    help: "An output with no end marker counts as running when it changed this recently (when SLURM cannot say)" }],
  // a trajectory's frames (properties/frames: auto's target, the refusal, the symmetry of a large frame)
  ["files", "files.atomFramesShown", "Frames shown by Auto", "number", { min: 10000, max: 100000000, step: 1, unit: "atom positions",
    help: "Auto shows about 200 frames of a trajectory, and fewer when frames × atoms would be more than this" }],
  ["files", "files.maxAtomFrames", "Frames sent at once", "number", { min: 100000, max: 100000000, step: 1, unit: "atom positions",
    help: "The most atom positions (frames × atoms) the Frames player asks the server for at once. A larger reply takes longer and uses more memory in the browser." }],
  ["files", "files.frameSymmetryAtoms", "Symmetry of trajectory frames up to", "number", { min: 0, max: 10000000, step: 1, unit: "atoms",
    help: "A larger frame opens without its space group; Compute Now in the Inspector finds it" }],
  // a trajectory's Play (js/playspeed.js) and its comparison with a reference frame
  ["files", "trajectory.playSpeed", "Trajectory playback speed", "select", { options: [[0.25, "×¼"], [0.5, "×½"],
    ...[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024].map((m) => [m, `×${m}`])],
    help: "How fast Play moves through a trajectory: ×1 shows 10 frames a second; faster speeds skip frames to keep 30 drawn a second" }],
  ["files", "trajectory.prefetchFrames", "Frames asked ahead", "number", { min: 1, max: 1000, step: 1, unit: "frames",
    help: "How many frames Play asks for before it shows them. The frames read this way are kept up to Frames shown by Auto, the oldest dropped first" }],
  ["files", "trajectory.playArrowsAtoms", "Arrows while a trajectory plays", "number", { min: 0, max: 10000000, step: 1, unit: "atoms",
    help: "Above this many atoms, displacement arrows show only when the trajectory is paused" }],
  ["files", "trajectory.reference", "Trajectory reference", "segmented", { options: opts(["first", "First frame"], ["last", "Last frame"]),
    help: "The frame a trajectory's comparison starts from (Compare with This Step pins another)" }],
  ["files", "files.historyKeep", "File History versions", "number", { min: 1, max: 1000, step: 1, help: "Per file; the newest copy is always kept" }],
  ["files", "files.historyDays", "File History age", "number", { min: 1, max: 3650, step: 1, unit: "days" }],
  ["files", "files.historyMaxMB", "File History size (inputs)", "number", { min: 10, max: 100000, step: 10, unit: "MB" }],
  ["files", "files.historyOutputsMaxMB", "File History size (outputs)", "number", { min: 10, max: 100000, step: 10, unit: "MB" }],
  // the Explorer's Trash (mace/gui/trash.py): each row's help names the default and where it comes from (trashHelp)
  ["files", "files.trashDir", "Trash folder", "text", {}],
  ["files", "files.trashRetention", "Empty the trash", "select", { options: (H) => trashOptions(H) }],
  ["files", "files.trashDays", "Custom number of days", "number", { min: 1, max: 365, step: 1, unit: "days",
    needs: ["files.trashRetention", "days"], help: "Items older than this go when a mace gui server starts" }],
  ["files", "files.openFreqAs", "Open FREQ outputs as", "segmented", { options: opts(["modes", "Normal modes"], ["structure", "Structure"]),
    help: "Double-clicking a FREQ output opens its normal modes, or its structure" }],
  ["viewport", "freq.amplitudeScale", "Normal-mode amplitude", "segmented", { options: opts(["physical", "Physical (zero-point)"], ["normalized", "Largest atom 0.5 Å"]),
    help: "Physical: ×1 moves each atom by CRYSTAL's classical amplitude √(ħ/ωμ) (NORMAL MODES NORMALIZED TO CLASSICAL AMPLITUDES); the Exaggeration slider scales it. Largest atom 0.5 Å: every mode is scaled for visibility. Same as mace plotting --freq without and with --normalize" }],
  ["appearance", "notifications.infoSeconds", "Info notices stay", "number", { min: 2, max: 60, step: 1, unit: "s",
    help: "Information and success notices close after this; warnings and errors stay until closed" }],
  ["viewport", "mesh.quality", "Mesh quality", "segmented", { options: opts(["draft", "Draft"], ["standard", "Standard"], ["high", "High"], ["publication", "Publication"]),
    help: "How finely every 3D surface is meshed: volume isosurfaces, a crystal shape, a net's spheres (pore surfaces have their own below). Draft is fast for screening many materials; Publication is dense for a figure and can take seconds. The Inspector changes one overlay (and its Advanced numbers)" }],
  ["viewport", "volume.quality", "Volume quality", "segmented", { options: opts(["low", "Low"], ["medium", "Medium"], ["high", "High"]),
    help: "The volume grid at Standard mesh quality: 0.25 M, 1 M or 2 M points sent to the 3D view (statistics always use the full grid)" }],
  ["viewport", "volume.mepColors", "Potential colors", "segmented", { options: opts(["chemistry", "Chemistry (red −, blue +)"], ["physics", "Physics (red +, blue −)"]),
    help: "Electrostatic potential isosurfaces, slices, 2D maps and potential-colored surfaces. Chemistry: red = negative (electron-rich), as GaussView and VMD. Same as mace plotting --potential-colors. Spin and difference volumes stay + blue, − red" }],
  ["viewport", "pores.accessible", "Accessible pores", "check", { help: "Analysis › Porosity draws the channels a probe reaches from outside (POAV) in the 3D view" }],
  ["viewport", "pores.inaccessible", "Inaccessible pockets", "check", { help: "Analysis › Porosity draws the closed pockets (PONAV), each one whole and closed" }],
  ["viewport", "pores.opacity", "Pore surface opacity", "range", { min: 0.05, max: 1, step: 0.05,
    help: "Only each pore's far walls are drawn, so the atoms in front stay sharp; lower shows more of the atoms behind" }],
  ["viewport", "pores.style", "Pore surface style", "segmented", { options: opts(["solid", "Solid"], ["wireframe", "Wireframe"], ["edges", "Solid + edges"], ["points", "Points"]),
    help: "Solid at the opacity above (below 1 it is translucent), its triangle edges, both, or its vertices as dots" }],
  ["viewport", "pores.shading", "Pore surface shading", "segmented", { options: opts(["smooth", "Smooth"], ["flat", "Flat"]) }],
  ["viewport", "pores.sides", "Pore walls drawn", "segmented", { options: opts(["auto", "Far + faint near"], ["single", "Far only"], ["double", "Both sides"]),
    help: "Far + faint near: each pore's far walls, and its near walls faintly, so the atoms in front stay sharp" }],
  ["viewport", "pores.quality", "Pore surface mesh quality", "segmented", { options: opts(["preview", "Preview"], ["draft", "Draft"], ["standard", "Standard"], ["high", "High"], ["publication", "Publication"]),
    help: "How finely Analysis › Porosity's surfaces are meshed, apart from the other surfaces: they are the heaviest (two walls each, repeated over every cell of a supercell), so Preview by default, a tier below Draft for pore surfaces only. The Inspector raises one overlay's; Export Image draws them at Publication" }],
  ["viewport", "pores.dropNearWhileDragging", "Drop the faint near walls while dragging", "check", { help: "Fewer triangles while the view turns: the pores' near walls come back when you let go" }],
  ["viewport", "pores.colorPockets", "Color pockets individually", "check", { help: "Each closed pocket in its own color (color-blind safe) instead of one" }],
  ["plots", "spectra.lineShape", "IR line shape", "segmented", { options: opts(["lorentzian", "Lorentzian"], ["gaussian", "Gaussian"]),
    help: "Spectra broadened from the modes; CRYSTAL's IRSPEC default is Lorentzian" }],
  ["editor", "structure.vacuumGap", "Vacuum gap", "number", { min: 2, max: 100, step: "any", unit: "Å",
    help: "Box margin Setup gives a molecule, slab or polymer" }],
  ["editor", "structure.dimVacuum", "Vacuum for dimensionality", "number", { min: 0.5, max: 100, step: "any", unit: "Å",
    help: "Empty space between atom surfaces (gap minus covalent radii) that marks a molecule, slab or polymer, as the command line decides it",
    stored: "The rule of mace calc and mace preopt." }],
  ["files", "export.dpi", "Export resolution", "number", { min: 30, max: 2400, step: 1, unit: "DPI",
    help: "Export Image's resolution: written into the PNG, and the pixels of a physical size" }],
  ["files", "export.units", "Export units", "segmented", { options: opts(["in", "in"], ["cm", "cm"]), help: "A physical size's units" }],
  ["files", "export.vectorShading", "SVG shading", "segmented", { options: opts(["flat", "Flat"], ["shaded", "Shaded"]),
    help: "Shaded draws each atom with a gradient; flat colors otherwise" }],
  ["files", "saveFormat", "Save format", "segmented", { options: opts(["cif", "CIF"], ["poscar", "POSCAR"], ["xyz", "XYZ"]), help: "What Save As picks first" }],
  ["mace", "functional", "Functional", "cli", { code: "crystal", cli: "functional", help: "Calculation Setup's default for a deck made from a CIF; a follow-up keeps its parent's" }],
  ["mace", "basisSet", "Basis set", "cli", { code: "crystal", cli: "basis_set", help: "Calculation Setup's default for a deck made from a CIF; a follow-up keeps its parent's" }],
  ["mace", "qeFunctional", "Functional", "select", { code: "qe", options: (H) => codeMethods(H, "qe"),
    help: "Calculation Setup's functional, and the command line's, for an input made from a CIF; a follow-up keeps its parent's. A command's own option wins over this.",
    stored: "Stored as [setup] qe_functional in your settings, which mace convert --code qe reads too; the MACE_SETUP_QE_FUNCTIONAL variable and a command's own option win." }],
  ["mace", "lammpsForceField", "Force field", "select", { code: "lammps", options: (H) => codeMethods(H, "lammps"),
    help: "Calculation Setup's force field, and the command line's, for an input made from a CIF; a follow-up keeps its parent's. A command's own option wins over this.",
    stored: "Stored as [setup] lammps_force_field in your settings, which mace convert --code lammps reads too; the MACE_SETUP_LAMMPS_FORCE_FIELD variable and a command's own option win." }],
  ["mace", "exampleConfig", "Example config", "cli", { cli: "example_config" }],
  ["mace", "optionsFileName", "Options file name", "text", { help: "Calculation Setup's Save Settings; the default name gives <stem>_options.json (cif2d12, opt2d12) or <stem>_<TYPE>_d3.json (opt2d3)" }],
  ["mace", "setupAutoPreview", "Preview the deck while editing", "check", { help: `CRYSTAL23's Calculation Setup runs the CLI 600 ms after a change (nice 10, one CPU slot); off: Preview (${formatChord("Mod+Enter")}) only` }],
  ["mace", "runPreflightOnPreview", "Run preflight with Preview Input", "check", { help: "mace preflight on each previewed input (the structure check here; TESTPDIM where crystal is installed)" }],
  ["server", "session.idleHours", "Sign out after … without use", "segmented", { options: [[1, "1 h"], [4, "4 h"], [12, "12 h"], [24, "24 h"], [72, "72 h"], [0, "Never"]],
    help: "Only keyboard and mouse input count as use; your edits stay as drafts and tasks keep running" }],
  ["server", "session.maxDays", "Sign out at the latest after", "number", { min: 1, max: 30, step: 1, unit: "days" }],
  ["server", "server.idleStopHours", "Stop the server after … without use", "number", { min: 0, max: 72, step: 1, unit: "hours",
    help: "0 = never (the default). It stops only when no task is running; a warning comes 5 minutes before" }],
  ["server", "update.check", "Check for MACE updates", "check", {
    help: "Looks for a newer MACE in the background at start and then every few hours; an available update shows in the status bar. Help › Check for Updates works either way",
    stored: "The same check as mace update --check." }],
  ["server", "update.channel", "Update channel", "segmented", { options: opts(["release", "Release"], ["preview", "Preview"], ["latest", "Latest"]),
    help: "Release: the newest vX.Y.Z; Preview: also vX.Y.Z-preview; Latest: origin/main (docs/update.md)" }],
  ["server", "update.intervalHours", "Check for updates every", "number", { min: 1, max: 168, step: 1, unit: "hours" }],
  ["cluster", "cluster.pollSeconds", "Job poll interval", "number", { min: 30, max: 300, step: 1, unit: "s",
    help: "How often the server asks SLURM for your jobs while the Jobs tab, the Cluster view or a Job document is open (one squeue per interval, shared)" }],
  ["cluster", "cluster.showView", "Cluster view", "segmented", { options: opts(["auto", "Auto"], ["on", "On"], ["off", "Off"]),
    help: "Auto shows the Cluster button where SLURM or a quota tool exists. Quota levels and scan limits live in ~/.config/mace/site.toml (mace cluster quota shows them)" }],
  ["cluster", "cluster.notify", "Notify me when my jobs finish", "check", {
    help: "A browser notification per finished job (the browser asks first; it works on localhost, not on a remote http address)" }],
  ["mace", "submit.rememberLast", "Remember Submit options", "check", { help: "The Submit dialog starts with the options you used last (kept in your GUI profile)" }],
  ["mace", "rejoin", "Atoms across a cell boundary", "select", { options: (H) => rejoinOptions(H),
    help: "A molecule's or chain's atoms on the two sides of a cell boundary its run does not repeat (every code): touching joins them only when in contact, nearest always, off writes them as the file places them. A command's own option wins over this.",
    stored: "Stored as [setup] rejoin in your settings; the MACE_REJOIN variable and a command's own option win." }],
  ["mace", "rejoinMargin", "Contact margin", "number", { min: 0, max: 10, step: "any", unit: "Å",
    help: "Touching: in contact up to the two covalent radii plus this many Å; blank is 2.5. A command's own option wins over this.",
    stored: "Stored as [setup] rejoin_margin in your settings; the MACE_REJOIN_MARGIN variable and a command's own option win." }],
  ["advanced", "heartbeatSeconds", "Heartbeat", "number", { min: 2, max: 120, step: 1, unit: "s", help: "Stored for later: the server sends a heartbeat every 10 s for now", wired: false, later: "", hidden: true }],
  ["advanced", "devShowCommandIds", "Show command ids in the palette", "check"],
  ["advanced", "max_workers", "CPU workers", "number", { min: 0, max: 1024, step: 1, help: "0 = auto" }],
  ["advanced", "analysis.batchJobs", "Analyze Structures: files at once", "number", { min: 1, max: 4, step: 1,
    help: "Explorer › Analyze Structures… runs a Structure Analysis tool on this many files at a time (each holds one CPU slot)" }],
  ["advanced", "cache_mb", "Cache limit", "number", { min: 64, max: 65536, step: 1, unit: "MB" }],
  ["advanced", "gpu_device", "GPU", "select", { options: opts(["none", "None"], ["0", "GPU 0"], ["1", "GPU 1"], ["2", "GPU 2"], ["3", "GPU 3"]),
    help: "The GPU for MACE's own GPU features; not used by the GUI server. Default GPU 0; None keeps everything on the CPU." }],
].map(([section, key, label, control, o = {}]) => ({ section, key, label, control, wired: true, ...o }));

/* Settings › Viewport's sub-headings, in this order (the last three start folded), and the group of each Viewport
 * row: the dialog draws a group's rows in their SCHEMA order under its heading. */
export const VIEWPORT_GROUPS = [["atoms", "Atoms and bonds"], ["labels", "Labels"], ["camera", "Camera and mouse"],
  ["polyhedra", "Polyhedra"], ["range", "Range"], ["lighting", "Lighting"], ["style", "Style"],
  ["cartoon", "Cartoon", true], ["volumes", "Volumes", true], ["pores", "Pores", true]];
const VIEWPORT_GROUP_KEYS = {
  atoms: ["colorScheme", "radiusSet", "atomScale", "bondRadius", "bondTolerance", "bondMin", "bondMetalMetal", "bondColoring"],
  labels: ["labels", "labelSize"],
  camera: ["projection", "viewport.defaultView", "viewport.rotation", "viewport.angleSnap", "viewport.snapStep", "viewport.rotatePivot",
    "viewport.zoomToward", "invertWheelZoom", "showAxes"],
  polyhedra: ["showPolyhedra", "polyCenters", "polyOpacity", "polyEdges", "polyCenterAtom"],
  range: ["showCell", "showBoundary", "displayLo", "displayHi", "bondedOutside", "viewport.vacuumMode", "viewport.vacuumGap"],
  lighting: ["depthCue", "renderPreset", "renderCustom", "lightStrength", "lightDirection", "ambient", "shininess", "ambientOcclusion",
    "outline", "outlineWidth", "outlineColor"],
  style: ["background", "backgroundColor", "quality", "antialias", "stylePreset", "styleCustom", "atomDraw", "atomColor", "atomRadii",
    "styleOutline", "cellColor", "viewport.printPatterns", "freq.amplitudeScale"],
  cartoon: ["cartoon.shape", "cartoon.width", "cartoon.coilRadius", "cartoon.arrows", "cartoon.opacity", "cartoon.quality"],
  volumes: ["mesh.quality", "volume.quality", "volume.mepColors"],
  pores: ["pores.accessible", "pores.inaccessible", "pores.opacity", "pores.style", "pores.shading", "pores.sides", "pores.quality",
    "pores.dropNearWhileDragging", "pores.colorPockets"],
};
for (const [group, keys] of Object.entries(VIEWPORT_GROUP_KEYS)) for (const k of keys) SCHEMA.find((r) => r.key === k).group = group;
// Files and data: the Export rows under their own sub-heading (not folded), after the section's other rows
for (const k of ["export.dpi", "export.units", "export.vectorShading"]) SCHEMA.find((r) => r.key === k).group = "export";
/* {section: [[group, heading, folded, plain]]}: a plain group is a sub-heading, not a fold */
export const SECTION_GROUPS = { viewport: VIEWPORT_GROUPS, files: [["export", "Export", false, true]] };

/* Settings › Files and data › Trash folder and Empty the trash: the choices numbered with the default first, and
 * each row's default line naming where the default comes from (site.toml's [gui] trash_dir and trash_retention,
 * else MACE's own), as the server resolves them (GET files/trash, asked when the rows first draw). A choice here
 * wins over site.toml, which wins over MACE's default. */
let trashFallback = null, trashAsked = false;
const TRASH_DEFAULT = { dir: "", dir_source: "MACE", retention: "days:7", retention_text: "After 7 days, at start", retention_source: "MACE" };
const TRASH_CHOICES = [["on-stop", "When the server stops"], ["manual", "Only by hand"]];
function trashFacts(H) {
  if (!trashAsked && H && H.api) {
    trashAsked = true;
    H.api("files/trash").then((r) => { trashFallback = r.fallback || null; redrawTrash(H); }).catch(() => { trashAsked = false; });
  }
  return trashFallback || TRASH_DEFAULT;
}
function trashOptions(H) {
  const f = trashFacts(H), kind = f.retention.startsWith("days") ? "days" : f.retention;
  const others = TRASH_CHOICES.filter(([k]) => k !== kind).map(([k, t], n) => [k, `${n + 2} - ${t}`]);
  return [["", `1 - ${f.retention_text} (default)`], ...others, ["days", "Custom number of days…"]];
}
const fromSite = (src) => (src && src !== "MACE" ? ` (from ${src})` : "");
const TRASH_STORED = { "files.trashDir": "Stored in your GUI settings; without a value, [gui] trash_dir in site.toml, then MACE's own.",
  "files.trashRetention": "Stored in your GUI settings; without a value, [gui] trash_retention in site.toml, then MACE's own." };
const TRASH_HELP = {
  "files.trashDir": () => { const f = trashFacts(); return `Default: ${f.dir || "a .mace-trash folder in your scratch space, else ~/.local/share/mace-tool/trash"}${fromSite(f.dir_source)}. ` +
    "One trash for every folder; blank uses the default. A trash in your scratch space counts against your scratch quota"; },
  // the default itself is choice 1 of the list (trashOptions): said once, there
  "files.trashRetention": () => { const f = trashFacts(); return (f.retention_source === "MACE" ? "" : `Choice 1 is ${f.retention_source}'s. `) +
    "Emptied when a mace gui server starts; reconnecting to a running one does not empty it. File › Trash… restores or empties it by hand"; },
};
for (const [k, fn] of Object.entries(TRASH_HELP)) {
  const r = SCHEMA.find((x) => x.key === k);
  if (r) { Object.defineProperty(r, "help", { get: fn, enumerable: true, configurable: true }); r.stored = TRASH_STORED[k]; }
}
function redrawTrash(H) {
  const sel = document.querySelector("#settings #set-files-trashRetention");
  if (sel) {
    const v = sel.value;
    sel.innerHTML = trashOptions(H).map(([o, t]) => `<option value="${H.esc(o)}"${o === v ? " selected" : ""}>${H.esc(t)}</option>`).join("");
  }
  for (const k of Object.keys(TRASH_HELP)) {
    const h = document.querySelector(`#settings [data-row="${k}"] .set-help`);
    if (h) h.textContent = SCHEMA.find((x) => x.key === k).help;
  }
}

/* Settings › Calculation defaults › Quantum ESPRESSO › Functional and LAMMPS › Force field: the code's method list
 * as mace convert --code takes it (setup/code/options methods, asked when the row first draws), numbered with MACE's
 * default first (blank, so the setting stays unset); a saved value the list no longer offers stays listed. */
const methodLists = {}, methodAsked = {};
function codeMethods(H, code) {
  if (!methodAsked[code] && H && H.api) {
    methodAsked[code] = true;
    H.api("setup/code/options", { body: { action: "methods", code } })
      .then((r) => { methodLists[code] = r; redrawMethods(H, code); }).catch(() => { methodAsked[code] = false; });
  }
  const r = methodLists[code];
  if (!r) return [["", "MACE's default"]];
  const rest = r.choices.filter((x) => x.value !== r.default);
  const def = r.choices.find((x) => x.value === r.default);
  const out = [["", `1 - ${def ? def.label : r.default} (default)`], ...rest.map((x, i) => [x.value, `${i + 2} - ${x.label}`])];
  const key = code === "qe" ? "qeFunctional" : "lammpsForceField", v = H.settings && H.settings.get(key);
  if (v && !out.some(([o]) => o === v)) out.push([v, v === r.default ? (def ? def.label : v) : `${v} (not offered)`]);
  return out;
}
/* Settings › Calculation defaults › Atoms across a cell boundary: numbered with MACE's default first (blank, so the
 * setting stays unset); a saved "touching" (the default, stored by name) stays as stored and is listed by its name. */
function rejoinOptions(H) {
  const out = [["", "1 - Touching (default)"], ["nearest", "2 - Nearest"], ["off", "3 - Off"]];
  if (H && H.settings && H.settings.get("rejoin") === "touching") out.push(["touching", "Touching"]);
  return out;
}
function redrawMethods(H, code) {
  const row = SCHEMA.find((x) => x.code === code && x.control === "select" && typeof x.options === "function");
  const sel = row && document.querySelector(`#settings #set-${row.key}`);
  if (!sel) return;
  const v = (H.settings && H.settings.get(row.key)) || "";       // the saved value (the first draw had only the placeholder)
  sel.innerHTML = codeMethods(H, code).map(([o, t]) => `<option value="${H.esc(o)}"${o === v ? " selected" : ""}>${H.esc(t)}</option>`).join("");
}
