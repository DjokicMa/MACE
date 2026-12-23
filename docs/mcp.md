# MACE over MCP (`mace mcp`)

`mace mcp` serves MACE's tools to any client that speaks the
[Model Context Protocol](https://modelcontextprotocol.io) (MCP): agent frameworks,
editors and notebooks that can drive local tools. The client starts `mace mcp` as a
child process and talks JSON-RPC 2.0 to it over stdin/stdout. Every tool wraps
something MACE already does - the GUI's structure readers and builders, `mace preopt`,
`mace convert` / `opt2d12` / `opt2d3`, `mace preflight`, `mace submit`,
`mace cluster`, the completion checker, the property extractor and the materials.db
queries - so a client gets exactly what the CLI and the GUI give you.

Nothing extra has to be installed: MACE has its own small MCP transport. When the
official `mcp` Python package is installed (`pip install mcp`, MIT license), `mace mcp`
uses it instead, which brings the newest protocol versions with it.

## Start it

```bash
mace mcp --check                     # a self-test: initialize, list the tools, exit
mace mcp --list-tools                # what each tool does
mace mcp --config --root ~/calcs     # the JSON block for a client's server list
```

`--config` prints a block like this (absolute paths, so it works from clients that
start with a minimal `PATH`):

```json
{
  "mcpServers": {
    "mace": {
      "command": "/path/to/python",
      "args": ["/path/to/MACE/mace_cli", "mcp", "--root", "/home/you/calcs"]
    }
  }
}
```

Add it to your client's MCP server configuration (most clients use this
`mcpServers` layout). The client starts and stops the server; you never run plain
`mace mcp` in a terminal yourself (it waits for JSON on stdin).

### On a cluster, from your own computer

MCP over stdio works through SSH, so a client on your laptop can drive MACE on the
cluster:

```json
{
  "mcpServers": {
    "mace-hpcc": {
      "command": "ssh",
      "args": ["-T", "hpcc", "bash -lc 'mace mcp --root $HOME/calcs'"]
    }
  }
}
```

`bash -lc` loads your login environment (modules, `PATH`). Nothing in your shell
start-up files may print to stdout for a non-interactive shell: stdout carries the
protocol. Run `ssh -T hpcc "bash -lc 'mace mcp --check'"` once to see that it starts.

## Options

| Option | Meaning |
|---|---|
| `--root DIR` | The folder the tools work in (default: the current folder). Paths are relative to it, and a path outside it (`..`, an absolute path, a symbolic link pointing out) is refused. |
| `--read-only` | Offer only the tools that read: no file writes, no submit, no cancel. |
| `--allow-outside-root` | Accept paths outside `--root`. |
| `--transport auto\|builtin\|sdk` | `auto` (default): the official `mcp` package when installed, else the built-in transport. |
| `--workers N` | Built-in transport: tool calls that run at once (default 2). |
| `--list-tools [--json]`, `--config`, `--check` | For you, not for a client: list, print a client block, self-test. |
| `--debug` | Tracebacks on stderr. |

The server logs on stderr only (clients usually show it in their MCP log).

## Safety

* **Confirmations.** `job_submit` and `job_cancel` do nothing unless the call carries
  `"confirm": true`. Without it they answer with exactly what they would do (the inputs,
  the `mace submit` command lines, the finished results a resubmission would overwrite,
  the job ids) and mark the answer as not done, so the client has to ask you first. Tools that
  write files create new files directly but need `"confirm": true` to replace an
  existing one.
* **File History.** A file replaced through `mace mcp` (and an output a submission
  overwrites) is kept in the GUI's File History first, so you can restore it from the
  GUI's File History (with the GUI serving the same folder) the same way as a GUI save.
* **Never written:** CRYSTAL outputs, job logs, wavefunctions, databases, MACE job
  scripts, and the decks of queued or running jobs - the same list the GUI protects.
* **The served folder.** Every path stays inside `--root` unless you start the server
  with `--allow-outside-root`. `--read-only` removes every tool that writes.
* Job cancels go through the GUI's checks: only your own queued or running jobs, never
  a whole job array (its tasks one by one), never the GUI's own job.

## Tools

**How many tools, and how they are laid out.** The server lists 44 tools in eight
groups: files, structure, builder, setup, jobs, results, analysis and calc. Each tool's
description says what it does, when to use it, what it needs first and what it does not
do; an argument's own description says what the argument means. The Builder's kinds are
reached through `builder_list`, `builder_describe` and `builder_run` (and `builder_report`
on a read-only server), not through one tool per kind. The whole tool list is about
63 kB of JSON.
A read-only server offers the Builder's report kinds through builder_report.

| Group | Tool | What it does |
|---|---|---|
| files | `files_list` | Files of a folder with MACE's kind for each (cif, d12, d3, out, band, dos, cube, db, ...). |
| structure | `structure_inspect` | Any structure MACE reads (CIF, D12, a frame of a CRYSTAL `.out`, XYZ, POSCAR, fort.34, MOL, PDB, GEN): formula, lattice, dimensionality, space group, sites, a vacuum/dimensionality hint (`vacuum_threshold`: the empty space in Å that makes an axis non-periodic, default 5 as in the GUI). `cif_setting` (here and on the other structure tools): read a CIF without symmetry operators in that setting (Read as…; `mace convert --cif-setting`). |
| | `structure_supercell` | `[na, nb, nc]` or a 3x3 matrix; slabs and polymers repeat along their periodic directions only. |
| | `structure_standardize` | spglib primitive or conventional standard cell, Niggli cell, or symmetrize (3D crystals); or `kind: setting` with `standardize_setting` (another setting, origin or axes of the same group, every atom kept; a slab onto its layer group's axes). `structure_inspect`'s `symmetry` lists the settings and what CRYSTAL reads. |
| | `structure_slab` | A slab along (hkl) with layers, vacuum, termination; `terminations_only` lists the terminations. |
| | `structure_clean` | `mace preopt` (springs, GFN-FF, xTB tiers, `mlip:<id>`, auto): `<stem>_preopt.cif` and its provenance. A starting geometry, not a result. |
| | `mlip_models` | The ML potentials preopt can use, their licenses and readiness (`mace mlip list`). |
| | `structure_vacuum` | `mace supercell --vacuum`: a slab, polymer or molecule repeated along its non-periodic directions too, spaced by a vacuum mode (bbox, file, crystal, open or a gap in Å). |
| builder | `builder_list` | The Builder's kinds as a short index (id, title, group, available, reason, license); `kind: "<id>"` returns one kind's form and `full: true` every form, as `mace build list --json` lists them; `academic: true` also lists the academic-only models. |
| | `builder_describe` | One kind before it runs: its index entry, `settings_schema` (each setting's name, type, limits and default, as `builder_run` takes it), the arguments it uses (`takes`), what it writes, whether it fetches data (`network`) and the tool that runs it (`run_with`). `academic: true` lists the academic-only models of a model setting. |
| | `builder_run` | Runs any kind: `kind`, `settings` named as `settings_schema` names them (left out: the default), and the shared arguments the kind takes (`path`, `frame`, `output`, `out`, `db`, `confirm_large`). The same build as `mace build run KIND` and the GUI's Build menu, writing the structure and its build record in the served folder (an enumerating kind: a job folder, `out`). A wrong setting is refused as `settings.<name>`. The cell kinds keep `structure_supercell`, `structure_slab` and `structure_standardize`. Every kind: [docs/builder.md](builder.md). |
| | `builder_report` | Runs a kind that only reports and writes nothing (special positions, topology identification, secondary structure, 2D depiction); offered by a read-only server. A kind that writes is refused with the tool to use. |
| | `builder_show` | A build record, as the GUI's Build tab and `mace build show` show it. |
| | `builder_rebuild` | Rebuild a record and compare (`mace build rebuild`): same, within tolerance, different, stored or refused. |
| | `builder_save` | Save a built file and its record into materials.db (`mace build save`). |
| setup | `setup_templates` | The shipped D12 option templates and D3 configurations. |
| | `setup_d12_preview` / `setup_d12_write` | The `.d12` deck for a CIF or a magnetic CIF (`.mcif`, its spins as ATOMSPIN; new calculation) or a finished `.out` / a `.d12` (follow-up, defaults from the parent), or another code's finished run (`mace next --code crystal`: `calc_type`, the hand-off answers, `options` as `--options-file`), with a template or an options object; charged-system switches included (`atomspin`: the starting spin per site of a new calculation). The preview runs the real CLI on a scratch copy; the write runs it on your files. |
| | `setup_d3_preview` / `setup_d3_write` | The `.d3` deck (BAND, DOSS, TRANSPORT, CHARGE, POTENTIAL, CHARGE+POTENTIAL, ORBITALS, COOP, XFAC, SPOLBP) for a finished run; the write copies the wavefunction as `mace opt2d3` does. SPOLBP takes `reference`, the reference structure's SCF output. |
| | `deck_preflight` | `mace preflight`: CRYSTAL's TESTPDIM on a copy of each deck (`static_only` without CRYSTAL). |
| | `setup_code_options` | Quantum ESPRESSO and LAMMPS: the calculation, method, ensemble and dimensionality menus (a grayed choice with its reason), every option with its default and where the default comes from, and `values_schema`, the options the two tools below take (an option's key with `.` as `_`, e.g. `qe_ecutwfc`). With a structure, the menus and defaults are that structure's, as GUI Setup shows them. |
| | `setup_code_preview` / `setup_code_write` | The Quantum ESPRESSO (`.pwi`) or LAMMPS (`.lmp`, `.data`) input for a CIF or a magnetic CIF (`.mcif`, its moments as the starting magnetization), or a finished run's follow-up: `code`, `calc_type`, optional `method`, `dimensionality`, `ensemble` and `values`. The same options, defaults and refusals as `mace convert --code` and GUI Setup (it is their path); the preview runs the command on a scratch copy and returns the input with every setting and its origin; the write puts the files in `output_dir` (default: the CIF's folder). CRYSTAL decks are `setup_d12_*`'s. |
| | `setup_next_options` | What each code can run after a finished run (`run`: a CRYSTAL `.out`, a Quantum ESPRESSO `.pwo`, a LAMMPS log), as `mace next --list --json` lists it and GUI Setup's Code select shows it: one row per code and calculation, the parent's code first, a grayed row with the reason (which names what to run first), the route and the questions a cross-code handoff asks. Nothing is written. |
| | `magnetic_orderings` | The symmetry-distinct magnetic orderings of a CIF or a magnetic CIF for CRYSTAL or Quantum ESPRESSO (`order`, `cell`, `supercell`, `moments`, `symprec`), as `mace convert --magnetic-list` prints them: each ordering's id, class, symmetry and description, the elements asked about and the search's counts. Nothing is written; `setup_d12_write` (`magnetic`) and `setup_code_write` (`magnetic_*` values) write the chosen ones. |
| | `install_status` | What MACE can use here and the command that installs or sets up the rest (`mace setup list`). It installs nothing. |
| jobs | `job_submit` | `mace submit` for the inputs of one code (CRYSTAL `.d12`/`.d3` decks, Quantum ESPRESSO `.pwi`, LAMMPS `.lmp`) of one folder or one folder, through the configured scheduler (SLURM, or MACE's local queue on a machine without one; `track`, `progress`, `walltime`, `array`, `max_running`, `scratch`, ...). A folder's inputs are those `mace submit <folder>` takes (never a job log or a backup copy). The preview names the finished results a run would write again (CRYSTAL's `.out`; QE's `.pwo` and `.xml`; LAMMPS's `.log`, final frame and trajectory); they go to File History first. It also names job scripts beside the inputs that your MACE did not write; in a folder with someone else's database or workflow files that you have not allowed, they are not submitted (`overwrite_sh` writes new ones). `progress` (a workflow template) implies `track`. Needs confirm. |
| | `job_status` | Your jobs on the site's scheduler, as the GUI's Jobs panel lists them: under SLURM `squeue`'s rows, or one job's state, progress, ETA and walltime risk; under PBS or MACE's local queue that scheduler's own list, or one job's row (the local queue also answers for a job that ended, from its record). |
| | `job_cancel` | The site's scheduler's own cancel after the GUI's checks: `scancel` under SLURM, `qdel` under PBS; MACE's local queue cancels its own jobs. Needs confirm; without it the answer names the jobs it would cancel and every other id with the reason it cannot be canceled. |
| | `workflow_status` | `mace workflow --list` / `--status ID`. |
| | `cluster_info` | `mace cluster overview / nodes / quota / limits / reservations`. |
| results | `outputs_scan` | Finished, failed (and why) and running outputs in a folder, as `mace completion` sorts them: every run of every code (CRYSTAL `.out`, Quantum ESPRESSO `.pwo`, LAMMPS `.log`) in `runs`, classified by its own code; read its `code`, `outcome` (completed, failed, running, ...), `calc_kind` and `error_class`, the same four fields for every code. CRYSTAL's `.out` files are also counted by calculation type and error (`counts`, `outputs`); `by_code` counts each code. |
| | `output_summary` | One run of any code: `code`, `outcome`, `calc_kind` and `error_class` (as in `outputs_scan`'s `runs`), status, stop reason, energy (the value materials.db stores, and the corrected energy where the code reports one), optimization steps and convergence, band gap, timing. A file that is not a run's output is refused. |
| | `output_properties` | Everything the property extractor parses from an output: CRYSTAL's extractor, or the rows Quantum ESPRESSO's and LAMMPS's own readers store (nothing is written to a database). |
| | `properties_thermo` | An MD run's thermo view, as the GUI's Properties tab and `mace plotting --thermo` draw it: the stored temperature, energy and pressure series with their units, the MSER cut and the averages after it. |
| | `db_summary`, `db_search`, `db_material` | Read-only materials.db queries: counts, filtered pages, one material with its calculations and properties. |
| analysis | `analysis_porosity`, `analysis_pxrd`, `analysis_topology` | `mace analyze`: pore surface area, void fraction and pore sizes; a simulated powder pattern; the net and its RCSR match. Read-only. |
| calc | `calc_backends` | `mace calc list`: the force fields, charge models, tight-binding methods and ML potentials, and whether each is installed. |
| | `calc_run` | `mace calc`: SP, OPT, FREQ, MD or charges on a structure; writes the report and the task's files (confirm to replace them; the old ones go to File History). `options` takes listed `mace calc` options by full name (`--fmax=0.02`, `--relax-cell`, `--vacuum-threshold=8`); `--model-file`, `--model-license-ok` and `--skf-dir` are yours to give on the command line, never the client's. |

A typical session: `files_list` -> `structure_inspect` -> (`structure_clean` /
`structure_supercell`) -> `setup_templates` -> `setup_d12_preview` ->
`setup_d12_write` -> `deck_preflight` -> `job_submit` (you confirm) -> `job_status` ->
`output_summary` -> `setup_d3_write` -> ... -> `db_search`. For Quantum ESPRESSO or
LAMMPS: `setup_code_options` -> `setup_code_preview` -> `setup_code_write` ->
`job_submit` -> `outputs_scan` -> `output_summary` (and `properties_thermo` for MD).
A Builder session lists the kinds, describes one and runs it with its settings named as
`settings_schema` names them:

```
builder_list {}
builder_describe {"kind": "nano.tube"}
builder_run {"kind": "nano.tube", "settings": {"tube_n": 8, "tube_kind": "zigzag"}}
```

Magnetic orderings: `magnetic_orderings` lists a structure's orderings,
`setup_d12_write` writes the ones you name, and `db_material` compares the
runs (`options` here is the example suite's NiO options, HSEsol-3c):

```
magnetic_orderings {"structure": "NiO.cif", "code": "qe", "order": "antiferromagnetic", "cell": "2x"}
setup_d12_write {"structure": "nio/NiO.cif", "options": {...}, "magnetic": {"order": "antiferromagnetic", "cell": "2x", "pick": "all", "with_fm": true}}
db_material {"db": "qe.db", "material_id": "NiO", "select": "lowest"}
```

The first answers what `mace convert --magnetic-list` prints, as data
(`"schema": "mace.magnetic-orderings/1"`: `parent` Fm-3m (225), `asks`
`["Ni"]`, the `sites` with their starting moments, and each ordering's id,
class, symmetry and description). A write that names no ordering when several
fit is refused with the list ("2 orderings fit; name the ones to write with
--magnetic-pick (ids, numbers, all or first:N)"); the write puts the study
folder beside the CIF (`nio/NiO/magnetic_orderings.json`, `nio/NiO/AFM-2/NiO.mcif`
and its deck, ...) and its answer lists the files (`written`) and the study
with each ordering's inputs (`magnetic`). `db_material` gives the material's `orderings` (the
Database card's tables) and, with `select`, the orderings that rule picks
(nothing is copied: the copy is `mace database --action orderings
--copy-to`'s or the card's).

A number in `values` is in the unit `setup_code_options` lists for its option, the
code's own as `mace convert`'s flag and GUI Setup take it (Quantum ESPRESSO's energies
in Ry, forces in Ry/bohr, the trust radius in bohr; LAMMPS's damping time in fs).

Long calls report progress when the client asks for it, and a client's cancel stops a
running MACE command (its process group) and drops the answer.

## Resources

| URI | Content |
|---|---|
| `mace://templates/d12/<name>` | A D12 options template (`mace/codes/crystal/d12/example_configs`). |
| `mace://templates/d3/<name>` | A D3 configuration (`mace/codes/crystal/d3/example_configs`). |
| `mace://docs/mcp` | This page. |

## Protocol support

The built-in transport speaks MCP protocol versions 2024-11-05, 2025-03-26,
2025-06-18 and 2025-11-25 (newline-delimited JSON-RPC 2.0 on stdio; `initialize`,
`ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`,
`resources/templates/list`, progress notifications, cancellation, batches). Tool
results carry `structuredContent` from 2025-06-18 on. With the official `mcp` package
(1.x or 2.x) the protocol side is that package's.

## Adding tools (for developers)

A MACE module adds a tool with one line in `mace/mcp_server/plugins.py`:

```python
PLUGINS = (
    plugin("porosity", "mace.analysis.porosity:mcp_porosity"),
    plugin("calc_opt", "mace.calculators.mcp:optimize", writes=True, confirm="on_overwrite"),
)
```

The function's signature is the tool's schema: typed parameters (`str`, `int`,
`float`, `bool`, lists, dicts, `Literal[...]` for choices, `Optional[...]` or a default
for optional ones); `Path` parameters are resolved inside the served folder; a
parameter named `ctx` receives the call's context (`ctx.progress(fraction, message)`,
`ctx.canceled` / `ctx.check()`, `ctx.write_file(path, bytes)` for a safe write,
`ctx.run_cli([...])` for a `mace` command). The docstring is the description (its
`Args:` lines describe the arguments) and the return value (dicts, lists, numbers,
numpy arrays) is the result. `writes=True` hides the tool in `--read-only`;
`confirm="always"` makes every call need `"confirm": true`. A function can carry the
same flags itself as `fn.__mcp__ = {"writes": True, "confirm": "always"}`.

A line whose module or function is missing (an optional part not installed) is
skipped with a note on stderr; the server still starts. Site-specific tools can be
added without editing MACE: `MACE_MCP_PLUGINS="mytools:check_quota,run=mytools:run_it"`
(comma-separated `module:function` or `name=module:function`, importable from the
server's `PYTHONPATH`).

## Troubleshooting

* `mace mcp --check` prints the server version, the protocol, the tool count and which
  transport `auto` picks.
* A client that reports "invalid JSON" on start: something printed to stdout before
  the server started (a shell start-up file over SSH, a wrapper script). `mace mcp`
  itself never writes anything but protocol messages to stdout.
* Tools that need SLURM answer `"slurm": false` with a note on a machine without it.
  `job_submit` submits through the configured scheduler: on a machine without SLURM that
  is MACE's local queue (`mace site set scheduler.backend none`), and where neither can
  run (a login node) it refuses with the scheduler's reason.
