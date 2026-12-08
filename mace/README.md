# MACE - Mendoza Automated CRYSTAL Engine

<p align="center">
  <pre>
      ███╗   ███╗ █████╗  ██████╗███████╗
      ████╗ ████║██╔══██╗██╔════╝██╔════╝
      ██╔████╔██║███████║██║     █████╗  
      ██║╚██╔╝██║██╔══██║██║     ██╔══╝  
      ██║ ╚═╝ ██║██║  ██║╚██████╗███████╗
      ╚═╝     ╚═╝╚═╝  ╚═╝ ╚═════╝╚══════╝
  </pre>
</p>

<p align="center">
  <strong>Automation toolkit for CRYSTAL, Quantum ESPRESSO and LAMMPS workflows</strong>
</p>

---

## Overview

MACE (Mendoza Automated CRYSTAL Engine) is an automation framework for calculations with CRYSTAL and, since 1.2.0, Quantum ESPRESSO and LAMMPS. It provides end-to-end workflow management, from structure preparation to property analysis, with automated error recovery and HPC integration. This page describes the `mace` package; the user guides are in [docs/](../docs/) ([README](../README.md#documentation) lists them).

**Developed by**: Marcus Djokic (Primary Developer)  
**Contributors**: Daniel Maldonado Lopez, Brandon Lewis, William Comaskey  
**PI**: Prof. Jose Luis Mendoza-Cortes  
**Institution**: Michigan State University, Mendoza Group

## Key Features

### Workflow Automation
- **Interactive workflow planning** with customizable calculation sequences
- **Automated progression** from geometry optimization to property calculations
- **Material tracking database** for calculation history
- **Error recovery** with configurable retry strategies

### CRYSTAL Integration
- **CIF to D12 conversion** with full customization options
- **Property calculations** including band structures, DOS, transport, and charge analysis
- **Phonon calculations** with automated band structure plotting
- **Basis set management** for different calculation types

### Other Codes and Structures
- **Quantum ESPRESSO** (`pw.x`: SP and OPT) and **LAMMPS** (SP, OPT and MD with UFF4MOF or UFF), each through `--code` and the GUI's Code menu
- **Mixed-code workflows**: a step can start from a run of another code
- **Magnetic orderings**: one input per symmetry-distinct collinear spin ordering (CRYSTAL and Quantum ESPRESSO)
- **The Builder** (`mace build`, the GUI's Build menu): molecules, frameworks, surfaces, polymers, proteins, enumerations

### HPC Optimization
- **SLURM, PBS Pro, OpenPBS and Torque** integration with automatic resource allocation
- **Queue management** with concurrent job limiting
- **Scratch space optimization** for large calculations
- **Multi-node parallelization** support

### Analysis Tools
- **Automated property extraction** from output files
- **Plot generation** (`mace plotting`) for band structures, DOS, crystal structures, cube volumetrics, vibrational modes, and IR/Raman spectra
- **CSV reports** for material properties
- **Electronic structure classification** (metal/semiconductor/insulator)

## Quick Start

### Installation
```bash
# Clone the repository
git clone https://github.com/DjokicMa/MACE.git
cd MACE

# Run interactive setup
python setup_mace.py --add-to-path

# Apply configuration
source ~/.zshrc  # or ~/.bashrc
```

See [INSTALLATION.md](../INSTALLATION.md) for detailed instructions.

### Basic Usage

#### Getting Help
```bash
# General help
mace --help

# Command-specific help (shows MACE wrapper options)
mace workflow --help
mace submit --help
mace monitor --help
mace analyze --help

# Conversion and deck commands
mace convert --help
mace opt2d12 --help
mace opt2d3 --help
```

#### 1. Interactive Workflow Planning
```bash
mace workflow --interactive
# Or with full path:
python ../mace_cli workflow --interactive
```
This launches an interactive session to:
- Select input files (CIFs or existing D12s)
- Choose calculation workflow (e.g., OPT → SP → BAND → DOS)
- Configure SLURM resources
- Set up material tracking

#### 2. Quick Workflow Execution
```bash
# Process CIF files with full electronic structure workflow
mace workflow --quick-start --cif-dir ./cifs --workflow full_electronic

# Run optimization only
mace workflow --quick-start --d12-dir ./d12s --workflow basic_opt
```

#### 3. Submit Individual Calculations
```bash
# Submit CRYSTAL calculations
mace submit calculation.d12
mace submit property.d3

# Record them in materials.db (enables monitor/analyze/recovery)
mace submit --track calculation.d12

# Or use direct scripts (if in PATH)
submitcrystal23.sh calculation.d12
submit_prop.sh property.d3
```

A manual submission runs exactly what you submitted and nothing else — MACE
does not infer a workflow from a hand-run calculation. To have follow-up steps
planned and run as each job completes, ask for it explicitly:

```bash
# Follow a workflow template after these decks finish
mace submit --progress full_electronic mat_opt.d12

# Configure every follow-up step yourself (same prompts as the planner)
mace submit --progress interactive mat_sp.d12
```

Many decks at once can go in as SLURM job arrays (opt-in): decks whose job
scripts ask for the same resources share one array, one task per deck, and
`--max-running N` limits how many tasks of each array run at once. Tasks are
`<array id>_<task>`; `scancel <array id>` cancels every task of the array.
See DOCUMENTATION.md, "Job arrays".

```bash
mace submit --array --max-running 10 my_calculations/
mace workflow --quick-start --d12-dir ./decks --workflow opt_sp --array
```

`--progress` writes a real workflow plan (into `workflow_configs/`) before
submitting and tags each job with its workflow ID, so progression follows that
plan rather than built-in defaults. It implies `--track`. The deck you submit
can enter the sequence at any point — submitting a hand-made SP under
`--progress full_electronic` continues with BAND and DOSS. Each deck is copied
into its step folder (`workflow_outputs/<id>/step_NNN_<TYPE>/<material>/`) and
runs there with a new job script, so the decks' folder, its `.sh` files and
outputs are left as they are; a deck whose `.out` is already a finished run of
its type is not run again, and its next step starts from that output.

#### 4. Monitor Progress
```bash
# Real-time monitoring dashboard (default mode)
mace monitor

# Check queue status
mace monitor --status

# View material properties
mace database --action properties --material-id diamond

# Filter materials by properties
mace database --action query --filter "band_gap > 3.0"
mace database --action query --filter "total_energy_ev < -1000" --filter "band_gap > 2" --logic AND
```

#### 5. Plot Results
```bash
# Interactive plotting (guided configuration)
mace plotting

# Plot band structures / DOS with defaults
mace plotting --band
mace plotting --dos

# Plot everything discovered in the current directory
mace plotting --all
```
`mace plotting` covers band structures, DOS, crystal structures, cube
volumetrics (density/ESP/spin), FREQ vibrational modes, and IR/Raman spectra.
Cube and FREQ rendering use `plotly` (in requirements.txt); cube isosurfaces
also need the optional `scikit-image`.

#### Terminal Appearance
```bash
mace --theme mono workflow --interactive   # themes: crystal (default), mono, ember, viridis, ocean
mace --theme ember --save-theme            # persist the theme as your default
mace --no-banner monitor                   # suppress the startup banner
```
The `MACE_THEME` environment variable also selects a theme, and
`MACE_NO_BANNER=1` suppresses the banner. Precedence: `--theme` >
`MACE_THEME` > saved config.

`--name-tokens VALUE` (a global option, like `--theme`) sets which parts
new file names write: `legacy` (the default: each code's own names, so
CRYSTAL keeps its 1.1.6 names), `full`, `auto` or a comma list of slots
such as `material,calc,method`. `MACE_NAME_TOKENS` carries the same value.
Precedence: `--name-tokens` (or `MACE_NAME_TOKENS`) > the profile key
`naming.tokens` > `[naming] tokens` in site.toml > `legacy`. In 1.2.0
CRYSTAL keeps its 1.1.6 file names under every value (see docs/cli.md,
"Site settings").

## Workflow Templates

MACE includes predefined workflow templates:

- **basic_opt**: Geometry optimization only
- **opt_sp**: OPT → Single point calculation
- **opt_sp_freq**: OPT → SP → FREQ
- **full_electronic**: OPT → SP → BAND → DOSS (recommended)
- **double_opt**: OPT → OPT2 → SP
- **transport_analysis**: OPT → SP → TRANSPORT
- **charge_analysis**: OPT → SP → CHARGE+POTENTIAL
- **combined_analysis**: OPT → SP → BAND → DOSS → TRANSPORT
- **complete**: OPT → SP → BAND → DOSS → FREQ

## Database Query and Analysis Features

### Property-Based Material Filtering

MACE includes property-based filtering to find materials matching specific criteria:

#### Basic Usage
```bash
# Find materials with large band gaps
mace database --action query --filter "band_gap > 3.0"

# Find materials with low total energy
mace database --action query --filter "total_energy_ev < -1000"

# Combine multiple filters with AND logic (default)
mace database --action query --filter "band_gap > 2" --filter "band_gap < 5"

# Use OR logic for filters
mace database --action query --filter "band_gap > 5.0" --filter "total_energy_ev < -1000" --logic OR
```

#### Supported Operators
- `>`, `>=`, `<`, `<=` - Numeric comparisons
- `==`, `!=` - Equality comparisons (works for both numbers and strings)
- `=` - Alias for `==`

#### Filter Examples
```bash
# Materials with specific space group
mace database --action query --filter "space_group == 227"

# Exclude specific formulas
mace database --action query --filter "formula != C"

# Complex queries
mace database --action query --filter "band_gap > 2.0" --filter "atoms_in_unit_cell < 10" --filter "total_energy_ev < -500"
```

#### Advanced SQL-like Filtering
MACE supports advanced SQL-like syntax for complex queries using parentheses, logical operators, and special functions:

```bash
# Parentheses and logical operators
mace database --action query --filter "(band_gap > 3 AND space_group = 227) OR total_energy_ev < -1000"

# LIKE operator for pattern matching
mace database --action query --filter "formula LIKE 'C%'"           # Formulas starting with C
mace database --action query --filter "formula LIKE '%O%'"          # Formulas containing O
mace database --action query --filter "formula NOT LIKE '%H%'"      # Formulas without H

# IN operator for value lists
mace database --action query --filter "space_group IN (225, 227, 229)"
mace database --action query --filter "electronic_classification IN ('insulator', 'semiconductor')"

# IS NULL/IS NOT NULL checks
mace database --action query --filter "transport_seebeck_max_uv_per_k IS NOT NULL"
mace database --action query --filter "band_gap IS NULL"

# Complex combinations
mace database --action query --filter "(formula LIKE 'C%' AND band_gap > 2) OR (space_group IN (227, 229) AND total_energy_ev < -500)"
mace database --action query --filter "(band_gap > 2 AND band_gap < 5) AND formula NOT LIKE '%O%'"
```

Note: Advanced filtering is automatically detected when using parentheses, AND/OR keywords, or SQL-style operators (=, LIKE, IN, IS).
Regular filtering with --logic OR/AND is still supported for simple queries.

### Property Statistics and Visualization

#### View All Properties
```bash
# Show property statistics across all materials
mace database --action properties

# Filter by category
mace database --action properties --category electronic
mace database --action properties --category structural

# Compact view
mace database --action properties --compact

# Show distribution data
mace database --action properties --json
```

#### Material-Specific Properties
```bash
# View all properties for a material
mace database --action properties --material-id diamond

# Filter by category
mace database --action properties --material-id diamond --category electronic

# Filter by calculation type
mace database --action properties --material-id diamond --from-calc OPT
```

### Available Property Categories
- **structural** - Atomic positions, density, cell volume
- **lattice** - Lattice parameters (a, b, c, α, β, γ)
- **electronic** - Band gaps, energies, electronic structure
- **electronic_classification** - Conductivity type, magnetic properties
- **optimization** - Convergence info, gradients, cycles
- **computational** - CPU time, calculation settings
- **thermodynamic** - Free energies, entropy, heat capacity
- **vibrational** - Frequencies, phonon properties

### Multi-Format Data Export

MACE supports exporting materials and properties data in multiple formats:

#### Export Formats
- **CSV** - Standard comma-separated values
- **JSON** - Structured data with metadata
- **Excel** - Formatted .xlsx with multiple sheets
- **LaTeX** - Publication-ready tables
- **HTML** - Interactive web tables

#### Basic Export
```bash
# Export all materials to Excel
mace database --action export --format excel --output materials.xlsx

# Export to JSON with metadata
mace database --action export --format json --output data.json

# Export filtered materials
mace database --action export --format csv --filter "band_gap > 3" --output high_gap.csv
```

#### Advanced Export Options
```bash
# Export only properties data
mace database --action export --properties-only --format excel

# Include specific properties with materials
mace database --action export --include-property band_gap --include-property total_energy_ev

# Include structure data (normally excluded)
mace database --action export --include-structures --format json

# Combine filters with export
mace database --action export --format latex --filter "space_group == 227" --filter "band_gap > 2"
```

#### Export Features
- **Automatic formatting** - Excel exports include styled headers and auto-sized columns
- **Metadata inclusion** - JSON and Excel formats include export metadata
- **Publication-ready** - LaTeX format generates tables ready for inclusion in papers
- **Web-friendly** - HTML format includes CSS styling and hover effects
- **Smart defaults** - Auto-generated filenames with timestamps
- **Filter support** - Export only materials matching property criteria

### Material Property Comparison

Compare properties across multiple materials to identify trends and relationships:

#### Basic Comparison
```bash
# Compare specific materials
mace database --action compare --materials "1_dia,2_dia2,3_dia3"

# Compare specific properties only
mace database --action compare --materials "1_dia,3_dia3" --properties "band_gap,total_energy_ev"

# Output as JSON for further analysis
mace database --action compare --materials "1_dia,2_dia2" --output-format json
```

#### Comparison Features
- **Side-by-side display** - Properties shown in easy-to-read table format
- **Automatic statistics** - Min/max values and relative differences calculated
- **Common property detection** - Identifies properties present in all materials
- **Largest differences** - Highlights properties with biggest variations
- **Formula and space group** - Material metadata included in comparison
- **Export formats** - Table (default), JSON, or raw dictionary

#### Example Output
```
Property                  | mat_1        | mat_2       | mat_3      
-------------------------------------------------------------------
Formula                   | C            | C2          | C3         
Space Group               | 227          | 227         | 225        
-------------------------------------------------------------------
band_gap                  | 6.0010 eV    | 6.8348 eV   | 5.2341 eV  
total_energy              | -76.21 Ha    | -152.43 Ha  | -228.64 Ha 

=== Summary ===
Common properties: 2

Largest relative differences:
  total_energy: 100.00% difference
    Min: -228.64 (mat_3)
    Max: -76.21 (mat_1)
```

### Missing Data Analysis

Identify missing properties across materials to guide future calculations:

#### Basic Usage
```bash
# Analyze all materials for missing properties
mace database --action missing

# Analyze specific materials
mace database --action missing --material-ids "1_dia,2_dia2,3_dia3"

# Check for specific properties
mace database --action missing --target-properties "band_gap,fermi_energy,phonon_frequencies"

# Get detailed report
mace database --action missing --detail-level detailed

# Export as JSON for programmatic analysis
mace database --action missing --output-format json
```

#### Analysis Features
- **Property completeness scoring** - Percentage of expected properties present
- **Calculation coverage** - Which calculation types have been run
- **Smart recommendations** - Suggests calculations to obtain missing properties
- **Property dependencies** - Understands which calculations produce which properties
- **Batch analysis** - Process entire material database or subsets

#### Report Levels
- **summary** - Overview statistics and key findings
- **detailed** - Includes top recommendations and property coverage
- **full** - Complete material-by-material breakdown

#### Example Output
```
=== Missing Data Analysis Report ===
Materials analyzed: 50
Average completeness: 67.3%

=== Key Findings ===

[HIGH] Most commonly missing properties across 50 materials:
  - transport_seebeck_300k: missing in 45 materials (90.0%)
  - phonon_frequencies: missing in 40 materials (80.0%)
  - band_n_kpoints: missing in 35 materials (70.0%)

[MEDIUM] Materials with less than 50% property completeness (5 found):
  - mat_123: 25.0% complete
  - mat_456: 30.0% complete

=== Calculation Coverage ===
OPT            100.0% (50/50)
SP              80.0% (40/50)
BAND            30.0% (15/50)
TRANSPORT       10.0% (5/50)
```

### Property Correlation Analysis

Discover relationships between material properties through statistical correlation analysis:

#### Basic Usage
```bash
# Analyze all property correlations
mace database --action correlate

# Analyze specific property pairs
mace database --action correlate --properties "band_gap,total_energy_ev;density,band_gap"

# Set minimum sample requirement
mace database --action correlate --min-samples 5

# Get results in different formats
mace database --action correlate --output-format json
mace database --action correlate --top-n 50  # Show top 50 correlations
```

#### Features
- **Pearson correlation coefficient** - Measures linear relationships (-1 to 1)
- **R-squared values** - Explains variance in the relationship
- **Linear regression** - Provides slope and intercept for predictions
- **Automatic property pairing** - Analyzes all numeric property combinations
- **Strong correlation detection** - Highlights |r| > 0.7 relationships

#### Example Output
```
=== Property Correlation Analysis ===
Materials analyzed: 50
Properties analyzed: 25
Property pairs analyzed: 300

=== Strong Correlations (|r| > 0.7) ===
Found 5 strong correlations:
  band_gap vs conductivity: r = -0.856 (R² = 0.733, n = 45)
  density vs bulk_modulus: r = 0.812 (R² = 0.659, n = 38)

Strongest positive correlation:
  a_lattice vs c_lattice: r = 0.923 (R² = 0.852)
Strongest negative correlation:
  band_gap vs conductivity: r = -0.856 (R² = 0.733)
```

### Property Distribution Analysis

Analyze property distributions to understand data spread, identify outliers, and visualize histograms:

#### Basic Usage
```bash
# Analyze all property distributions
mace database --action distribution

# Analyze specific properties
mace database --action distribution --properties "band_gap,density,total_energy_ev"

# Customize histogram bins
mace database --action distribution --bins 20

# Get results in different formats
mace database --action distribution --output-format json
mace database --action distribution --top-n 20  # Show top 20 properties
```

#### Features
- **Statistical analysis** - Min, max, mean, median, standard deviation
- **Histogram generation** - Visualize data distribution with customizable bins
- **Percentile calculation** - 25th, 50th, 75th, 90th, 95th, 99th percentiles
- **Outlier detection** - Identifies values beyond 1.5 * IQR
- **Categorical analysis** - Mode, frequency counts for non-numeric properties

#### Example Output
```
=== Property Distribution Analysis ===
Properties analyzed: 50
Materials included: 200

=== Numeric Properties ===
Property                Count    Min         Max         Mean       Std Dev
---------------------------------------------------------------------------
band_gap                  185    0.000       8.521       3.245       2.134
  Histogram: ▂▅█▇▆▃▂▁
  Outliers: 3 values beyond [0.234, 7.891]
density                   200    1.234      12.456       5.678       2.345
  Histogram: ▁▃▆█▇▅▂▁
total_energy             200   -5432.1     -123.4    -2345.6     1234.5
  Histogram: ▁▂▄▇█▆▃▁

=== Categorical Properties ===
Property                Count  Unique    Mode              Frequency
--------------------------------------------------------------------
crystal_system            200       7    cubic                45.0%
  Values: cubic(90), hexagonal(40), tetragonal(30), ...
electronic_classification 185       3    insulator            65.0%
  Values: insulator(120), semiconductor(50), metal(15)
```

### Workflow Progress Tracking

Track the completion status of multi-step workflows (OPT→SP→BAND→DOS) to monitor progress and identify bottlenecks:

#### Basic Usage
```bash
# Track default workflow progress for all materials
mace database --action workflow

# Track specific workflow
mace database --action workflow --workflow full_electronic

# Track specific materials
mace database --action workflow --material-ids "1_dia,2_dia2,3_dia3" --workflow opt_sp

# Use custom calculation sequence
mace database --action workflow --sequence "OPT,SP,TRANSPORT"

# Show detailed per-material progress
mace database --action workflow --workflow full_electronic --detailed

# Export progress data
mace database --action workflow --output-format csv > progress.csv
```

#### Predefined Workflows
- **basic_opt**: OPT only
- **opt_sp**: OPT → SP
- **full_electronic**: OPT → SP → BAND → DOSS
- **transport_analysis**: OPT → SP → TRANSPORT
- **charge_analysis**: OPT → SP → CHARGE+POTENTIAL
- **combined_analysis**: OPT → SP → BAND → DOSS → TRANSPORT
- **complete**: OPT → SP → BAND → DOSS → FREQ

#### Features
- **Progress visualization** - Histogram showing completion distribution
- **Step-by-step tracking** - Individual calculation status and runtime
- **Bottleneck identification** - Find slowest and most error-prone steps
- **Workflow insights** - Automated detection of stuck calculations
- **Dependency tracking** - Shows blocked calculations

#### Example Output
```
=== Workflow Progress Report ===
Workflow: full_electronic
Sequence: OPT → SP → BAND → DOSS

=== Summary ===
Total materials: 50
Completed: 15 (30.0%)
In progress: 20
Not started: 10
Failed: 5
Average completion: 47.5%

=== Progress Distribution ===
  0- 25%: ████████████ 12
 25- 50%: ████████████████████ 20
 50- 75%: ████████ 8
 75-100%: ██████████ 10

=== Insights ===
[PERFORMANCE] Slowest step: BAND (avg 24.5 hours)
[RELIABILITY] Most failures: DOSS (8 failures)
[WARNING] 3 materials have jobs running > 7 days
```

### Unit Conversion System

Convert property values between different units commonly used in materials science:

#### Basic Usage
```bash
# Show all available units for properties
mace database --action properties --all-units

# Convert units during property display
mace database --action properties --material-id diamond --units "total_energy_au:eV,crystallographic_a:Bohr"

# Another unit for one stored name (the units --all-units lists for it)
mace database --action properties --material-id diamond --units "total_energy_ev:kcal/mol"
```

#### Supported Unit Types
- **Energy**: hartree, eV, kcal/mol, kJ/mol, cm⁻¹, meV, THz
- **Length**: bohr, angstrom, nm, pm
- **Pressure**: hartree/bohr³, GPa, mbar, kbar, Pa, atm
- **Temperature**: K, °C, °F
- **Frequency**: THz, cm⁻¹, meV, GHz, MHz
- **Angle**: rad, degree

#### Example
```bash
# Original display (stored in Hartree)
Total Energy.......................... -76.213456 hartree

# With unit conversion
mace database --action properties --units "total_energy_ev:eV"
Total Energy.......................... -2074.123456 eV
```

## Directory Structure

### Overview
```
mace/
├── __init__.py               # __version__, the one place the version is set
├── run_mace.py               # Workflow manager interface (mace workflow)
├── run_workflow.py           # Older entry point; calls run_mace
├── enhanced_queue_manager.py # Older job scripts' entry point; calls queue/manager.py
├── material_monitor.py       # Older entry point; calls queue/monitor.py
├── completion_checker.py     # Moved to codes/crystal/classify.py; the old path still works
├── examples_suite.py         # mace examples: the bundled example suite
├── structure_transform.py    # mace transform: rotate and move atoms
├── update.py                 # mace update
├── update_report.py          # mace update --check --json (the GUI's update notice)
├── constants.py              # Physical constants (CODATA 2018)
│
├── codes/                    # The code registry, mace codes, mace next, handoffs between codes
│   ├── crystal/              # CRYSTAL: d12/ and d3/ deck generators, basis sets, readers, recovery
│   ├── qe/                   # Quantum ESPRESSO (pw.x): writer, reader, pseudopotentials, recovery
│   ├── lammps/               # LAMMPS: writer, reader, UFF typing, recovery
│   ├── ase/, mlip/, xtb/     # Hidden entries for the in-process calculators (ASE, ML potentials, xTB)
│   └── devfakes/             # Fake codes for development and tests
├── core/                     # Code-neutral types and rules shared by the codes
├── calculations/             # Calculation-type options and the default-deviation table
├── methods/                  # Read-only views of the method tables
├── magnetic/                 # Magnetic orderings (collinear spin orderings of a structure)
├── builder/                  # The Builder (mace build, the GUI's Build menu)
├── analysis/                 # Structure analysis: porosity, PXRD, topology, ...
├── properties/               # Derived properties: the registry and how each is shown
├── elastic/                  # ELASTCON, ELAPIEZO, PIEZOCON, PIEZOCP, PHOTOELA and EOS results
├── phonopy_bridge/           # Phonons through phonopy
├── transport/                # Transport relaxation time (mace tau)
├── orbitals/                 # CRYSTAL ORBITALS: Molden files on grids
├── defects/                  # Point defects: deck sets and analysis (mace defects)
├── preopt/                   # Starting geometries (mace preopt, mace mlip)
├── calculators/              # Force fields, tight binding and ML potentials (mace calc)
├── cluster/                  # mace cluster and the GUI's Cluster view
├── setup/                    # mace setup and Settings › Install and set up
├── gui/                      # mace gui: the server and the browser app (static/)
├── mcp_server/               # mace mcp: tools over the Model Context Protocol
├── plotting/                 # Plot generation (band, DOS, structure, cube, FREQ, spectra)
├── config/                   # Configuration files (recovery, naming tokens)
├── database/                 # Material tracking database (materials.db)
├── queue/                    # Job queue management
├── recovery/                 # Error detection and recovery
├── submission/               # Job scripts, site settings and submission
├── utils/                    # Utility functions and tools
└── workflow/                 # Workflow planning and execution
```

The user guides for the newer folders are in [docs/](../docs/):
[QE.md](../docs/QE.md), [LAMMPS.md](../docs/LAMMPS.md),
[workflows.md](../docs/workflows.md), [builder.md](../docs/builder.md),
[analysis.md](../docs/analysis.md), [properties.md](../docs/properties.md),
[calculators.md](../docs/calculators.md), [preopt.md](../docs/preopt.md),
[mcp.md](../docs/mcp.md), [gui.md](../docs/gui.md), and for magnetic orderings
[cli.md, "Magnetic orderings"](../docs/cli.md#magnetic-orderings). Adding a
code: [docs/developer/code_integration.md](../docs/developer/code_integration.md).
The sections below cover the older folders.

### Detailed Component Breakdown

#### **Root Level Scripts**

- **`run_mace.py`** - Main entry point for MACE workflow system
  - Interactive workflow planning mode
  - Quick-start templates for common workflows
  - Workflow execution and monitoring
  - Example: `python run_mace.py --interactive`

- **`run_workflow.py`** - Older entry point; calls `run_mace.py` (`mace
  workflow` imports `run_mace` itself)

- **`enhanced_queue_manager.py`** - Calls `queue/manager.py`, for job
  scripts written by older MACE versions

- **`material_monitor.py`** - Calls `queue/monitor.py` (`mace monitor`)
  - Live calculation status
  - Property extraction monitoring
  - Database health checks

#### **1. config/** - Configuration Management

Stores system configuration files for error recovery and workflow settings.

**Files:**
- **`recovery_config.yaml`** - Error recovery strategies
  ```yaml
  error_recovery:
    shrink_error:
      handler: "fixk_handler"
      max_retries: 3
      resubmit_delay: 300
    memory_error:
      handler: "memory_handler"
      memory_factor: 1.5
      max_retries: 2
  ```

#### **2. database/** - Material Tracking System

SQLite-based tracking system with ASE integration for complete calculation provenance.

**Core Components:**
- **`materials.py`** - Main database interface
  - Thread-safe material and calculation tracking
  - Property storage and retrieval
  - ASE structure integration
  - Property-based filtering capabilities
  - Example usage:
    ```python
    db = MaterialDatabase()
    db.create_material("diamond", "C")
    db.update_calculation_status(calc_id, "completed")
    
    # Filter materials by properties
    materials = db.filter_materials_by_properties(
        ["band_gap > 3.0", "total_energy_ev < -1000"],
        logic="AND"
    )
    ```

- **`query/`** - Advanced query and filtering module
  - **`filters.py`** - Property range filtering system
    - Support for numeric and string comparisons
    - Operators: >, >=, <, <=, ==, !=
    - AND/OR logic for combining filters
    - Example:
      ```python
      from mace.database.query import PropertyFilter
      filter = PropertyFilter()
      filter.add_filter("band_gap", ">", 3.0)
      filter.add_filter("space_group", "==", 227)
      ```

- **`utils/create_fresh_database.py`** - Database initialization
  - Creates schema with proper indices
  - Sets up trigger functions
  - Initializes workflow templates

- **`utils/database_status_report.py`** - Generate reports
  - Material statistics
  - Calculation success rates
  - Performance metrics

#### **3. queue/** - Job Queue Management

SLURM integration with job scheduling and throttling.

**Key Scripts:**
- **`manager.py`** - Enhanced queue manager class
  - Job submission with throttling
  - Resource allocation optimization
  - Callback handling for job completion
  - Integration with material database

- **`monitor.py`** - Queue monitoring utilities
  - Real-time job status tracking
  - Resource utilization analysis
  - Failure pattern detection

- **`queue_lock_manager.py`** - Concurrency control
  - Prevents race conditions
  - Manages callback throttling
  - Ensures atomic operations

#### **4. recovery/** - Error Detection and Recovery

Automated error handling with configurable recovery strategies.

**Components:**
- **`detector.py`** - Error pattern detection
  - Parses CRYSTAL output files
  - Identifies common error patterns
  - Classifies error severity

- **`recovery.py`** - Recovery engine
  - Applies fixes based on error type
  - Integrates with fixk.py and updatelists2.py
  - Automatic job resubmission
  - Attempts are capped per calculation lineage (default: 3) so a failing
    job is not resubmitted indefinitely
  - Example recovery flow:
    ```python
    from mace.recovery.recovery import ErrorRecoveryEngine
    engine = ErrorRecoveryEngine(db_path="materials.db")
    engine.detect_and_recover_errors(max_recoveries=10)
    ```

#### **5. submission/** - Job Submission

SLURM script generation and job submission utilities.

**Scripts:**
- **`crystal.py`** - Submit CRYSTAL calculations
  - Handles .d12 input files
  - Resource allocation
  - Scratch directory setup

- **`properties.py`** - Submit property calculations
  - Handles .d3 property files
  - Manages wavefunction dependencies
  - Optimized for memory-intensive calculations

- **`submitcrystal23.sh`** - CRYSTAL23 submission script
  - Module loading
  - Environment setup
  - Callback integration

- **`submit_prop.sh`** - Property submission script
  - Specialized for BAND/DOSS/TRANSPORT
  - Higher memory allocation
  - Wavefunction handling

- **`submitqe.sh`** and **`submitlammps.sh`** - The Quantum ESPRESSO and
  LAMMPS job scripts, on the prelude every MACE job script shares
  (`prelude.sh`: modules, scratch, the completion step)

- **`site.py`**, **`site_check.py`** - Site settings (`mace site`,
  `site.toml`) and their check (`mace site check`)

#### **6. utils/** - Utility Functions

Property extraction and analysis utilities.

**Property Extraction:**
- **`property_extractor.py`** - Extract all properties
  - Band gaps (direct/indirect)
  - Total energies
  - Structural parameters
  - Electronic properties

- **`formula_extractor.py`** - Chemical information
  - Extract molecular formula
  - Determine space group
  - Count atoms and species

- **`settings_extractor.py`** - Settings extraction
  - Parse D12/D3 input files
  - Extract calculation parameters
  - Store configuration history

**Analysis Tools:**
- **`advanced_electronic_analyzer.py`** - Electronic analysis
  - Band structure analysis
  - DOS integration
  - Fermi level determination

- **`population_analysis_processor.py`** - Population analysis
  - Mulliken charges
  - Orbital populations
  - Charge density analysis

**Display and Visualization:**
- **`banner.py`** - MACE banner display
- **`ui.py`** - Themed terminal UI (palettes: crystal, mono, ember, viridis, ocean; honors `--theme`, `MACE_THEME`, `MACE_NO_BANNER`)
- **`animation.py`** - Progress animations
- **`show_properties.py`** - Display extracted properties

#### **7. workflow/** - Workflow Management

Complete workflow planning and execution system.

**Core Components:**
- **`planner.py`** - Interactive workflow planner
  - CIF/D12 input selection
  - Template-based workflow design
  - Resource planning
  - Configuration persistence

- **`executor.py`** - Workflow execution engine
  - Dependency management
  - Error handling
  - Progress tracking
  - File organization

- **`context.py`** - Workflow context isolation
  - Each workflow runs in its own `.mace_context_<workflow_id>/` directory
  - `MACE_WORKFLOW_ID` and `MACE_CONTEXT_DIR` are exported into generated
    job scripts so completion callbacks resolve the correct database

- **`engine.py`** - Workflow automation
  - Automatic progression (OPT→SP→Properties)
  - State management
  - Recovery integration

**Subdirectory:**
- **`common/`** - Shared components
  - **`constants.py`** - Workflow constants
    - Calculation type definitions
    - Resource defaults
    - Template configurations

### Integration Points

1. **Material Database** ↔ **Queue Manager**
   - Automatic calculation tracking
   - Status updates on job completion

2. **Error Recovery** ↔ **Submission**
   - Automatic resubmission of fixed jobs
   - Resource adjustment based on errors

3. **Workflow Engine** ↔ **All Components**
   - Orchestrates entire calculation pipeline
   - Manages dependencies and data flow

4. **Property Extractor** ↔ **Database**
   - Stores extracted properties
   - Enables property queries

### Usage Patterns

**Simple Calculation:**
```bash
mace submit calculation.d12
```

**Complete Workflow:**
```bash
mace workflow --interactive
# Select CIFs → Choose workflow → Configure resources → Execute
```

**Monitoring:**
```bash
mace monitor
# Real-time view of all calculations
```

**Analysis:**
```bash
mace analyze --extract-properties output_directory/
# Extract and store all properties
```

## Documentation

- [INSTALLATION.md](../INSTALLATION.md) - Installation and setup guide
- [DOCUMENTATION.md](../DOCUMENTATION.md) - Technical documentation
- [docs/](../docs/) - The user guides ([README](../README.md#documentation) lists them)

## Advanced Features

### Material Database
Track all calculations with full provenance:
```python
from mace.database.materials import MaterialDatabase
db = MaterialDatabase()
properties = db.get_material_properties("diamond")
```

### Custom Workflows
Design calculation sequences (including custom step orders and per-step
resources) in the interactive planner:
```python
from mace.workflow.planner import WorkflowPlanner
planner = WorkflowPlanner(work_dir=".", db_path="materials.db")
planner.main_interactive_workflow()
```

### Error Recovery
Automatic error detection and fixing, capped at 3 recovery attempts per
calculation lineage by default (`--max-recovery-attempts`):
```yaml
# recovery_config.yaml
error_recovery:
  shrink_error:
    handler: "fixk_handler"
    max_retries: 3
    resubmit_delay: 300
```

## Contributing

Contributions are welcome through GitHub Issues and pull requests (fork,
branch, add tests for new behavior).

## Support

- **Issues**: Report bugs via GitHub Issues
- **Questions**: Contact the development team
- **Documentation**: See [DOCUMENTATION.md](../DOCUMENTATION.md) for full documentation

## License

This project is licensed under the MIT License - see the [LICENSE](../LICENSE) file for details.

## Citation

If you use MACE in your research, please cite it: the reference, its DOI and
the BibTeX entry are in the [README](../README.md#citation), and
[docs/citations.md](../docs/citations.md) lists the software and methods to
cite with it.

---

<p align="center">
  <strong>MACE - Making CRYSTAL calculations accessible and automated</strong>
</p>