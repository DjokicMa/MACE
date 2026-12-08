# Adding a calculation code to MACE

This guide is for developers who add a code to MACE (a DFT, force-field or
dynamics program beside CRYSTAL23). A new code must look and behave like the
codes MACE already runs: the same questions in the same order, the same
refusal texts on every surface, its results in `materials.db` and in the GUI.
Quantum ESPRESSO (`mace/codes/qe/`) and LAMMPS (`mace/codes/lammps/`) are the
worked examples; each item below names where they do it and the test that
enforces it. What the two codes do for a user is in [QE.md](../QE.md) and
[LAMMPS.md](../LAMMPS.md).

A code is one package `mace/codes/<code>/` with a backend class that
implements `mace/codes/base.py:CodeBackend`. Nothing outside `mace/codes/`
branches on a code's name: `tests/test_no_cross_contamination.py::test_no_code_branch_outside_codes`
and `tests/test_no_cross_contamination.py::test_no_dispatch_table_or_foreign_code_name_outside_codes`
refuse it. A code's modules import only the standard library and `mace.core`
at module level, so `mace` starts without it
(`tests/test_codes_import_order.py`, `tests/test_startup_imports.py`).

## 1. The registry entry

One `register(CodeEntry(...))` line in `mace/codes/__init__.py` (the class is
`mace/codes/__init__.py:CodeEntry`): `name` (the CLI's `--code` value),
`target` (`"mace.codes.<code>.backend:<Class>"`), `label` (the short name
prompts and reasons use, `QE`), `product_name` (the name lists, headings and
menus show, `Quantum ESPRESSO`), `category` (a key of
`mace/codes/__init__.py:CATEGORIES`: `pw` for plane waves, `ff` for force
fields) and `scope` (`mace/codes/__init__.py:SCOPES`, empty for both). `mace
codes`, Setup's Code select and `mace convert --help` group the codes by
category. Enforced by `tests/test_codes_base.py::test_code_categories_and_product_names`
and `tests/test_codes_listing_categories.py::test_text_is_grouped_by_category`.

## 2. Capabilities

`<code>/capabilities.py` builds the code's `mace/codes/base.py:CodeCapabilities`
from literals (`mace/codes/qe/capabilities.py:record`,
`mace/codes/lammps/capabilities.py:record`): its calculation kinds, method
classes, periodicities, ensembles and thermostats, each `("supported", "")` or
`("unsupported", reason)`. A kind with a promised release uses the `NOT_YET`
template ("FREQ in Quantum ESPRESSO arrives in MACE 1.2.1"; QE's
`mace/codes/qe/capabilities.py:LATER`); any other refused kind uses `NOT_RUN`
with the listing of what the code runs (`mace/codes/qe/capabilities.py:not_run_kind`).
`mace/codes/base.py:offer` and `mace/codes/base.py:options` read the record,
so every surface offers and refuses alike. Enforced by
`tests/test_code_conformance.py::test_conformance`,
`tests/test_codes_qe_capabilities.py::test_record_validates` and
`tests/test_codes_lammps_capabilities.py::test_record_is_lk36`.

## 3. The option schema and its layout

Every setting is a `mace/core/options.py:OptionSpec` the backend returns from
`option_specs(selection)` for any calculation kind, without a structure:
its key, type, default (a `DefaultRule` or a literal), units, section, help
with the code's own keyword, and `advanced`. `mace/codes/schema.py:specs_for`
merges the code's specs with the generic ones (`scf.*`, `opt.*`, `md.*`), and
the flags, questions, GUI form and MCP schema are generated from them
(`mace/codes/schema.py:add_arguments`, `mace/codes/schema.py:ask`). The
sections follow CRYSTAL's order (`mace/codes/qe/schema.py:SECTIONS`); a section
asks its Basic rows and puts the rest behind its Advanced gate; the layout
(merged questions such as "What to optimize", the method-type question, hidden
keys) is a `mace/codes/schema.py:PromptLayout` from the code's
`prompts.py` (`mace/codes/qe/prompts.py:layout`). Labels come from
`mace/codes/labels.py:LABELS`, one label per concept across codes
(`mace/codes/labels.py:label`). Enforced by
`tests/test_codes_qe_catalog.py::test_sections_order`,
`tests/test_ux_contract.py::test_every_generic_spec_has_a_label_row` and
`tests/test_code_conformance.py::test_option_specs_valid`.

## 4. Numbered and grouped lists

Every finite set is a numbered list: tiers from 0, every other list from 1
(`mace/codes/labels.py:choice_numbers`). A grouped list (`choice_groups` on the
spec) restarts its numbers in each group; the functionals are grouped by the
method-type table and its groups (`mace/codes/labels.py:METHOD_TYPES`,
`mace/codes/labels.py:DFT_GROUPS`), the same for every code, with a choice the
code does not run shown grayed with its reason. Aliases the code accepts are
taken on input and never listed (`mace/codes/qe/defaults.py:CHOICE_ALIASES`).
A tolerance tier is a Convergence list (Loose, Standard, Tight, Very tight,
Custom…), as LAMMPS's minimization force tolerance is. Enforced by
`tests/test_ux_contract.py::test_choice_numbers` and
`tests/test_ux_contract.py::test_grouped_walk_by_number`.

## 5. Defaults

`<code>/defaults.py` holds the code's manual defaults, one `ManualDefault`
with its citation per setting (`mace/codes/qe/defaults.py:manual_default`).
Where MACE deviates from the manual, the deviation is a row with its reason and
source: a generic row in `mace/calculations/deviations.py:DEVIATIONS`, or a
code's own in `mace/calculations/deviations.py:CODE_DEVIATIONS` (QE's 300 SCF
cycles; LAMMPS's tier values 0.06, 0.02, 0.006 and 0.002 eV/Å). Values are
round in the code's native units and shown with `mace/codes/labels.py:fmt_num`.
Every default stays adjustable: a flag, a Setup row, an options-file key, a
plan key. A follow-up defaults to its parent's values. Enforced by
`tests/test_codes_qe_catalog.py::test_defaults_resolve`,
`tests/test_ux_contract.py::test_fmt_num` and
`tests/test_codes_cli_generated.py::test_every_q0_flag_generated`.

## 6. Refusal texts and short captions

Every refusal and note is a constant of the code (one text per refusal, in
`capabilities.py` or the module that raises it), built from the templates of
`mace/core/refusal.py` where one fits, and short: one sentence on one line, no
final period, at most 200 characters, no markup (`mace/codes/base.py:lint_reason`). A grayed choice shows
a short caption (`mace/codes/labels.py:SHORT_REASONS`); the full reason is the
refusal. The same text reaches the CLI, the GUI, MCP and the workflow plan.
Enforced by `tests/test_codes_base.py::test_every_registered_code_reason_passes_r1`,
`tests/test_code_conformance.py::test_refusal_strings_stable` and
`tests/test_codes_lammps_capabilities.py::test_strings_are_lk38`.

## 7. Display units

Values are stored in MACE's canonical units (eV, eV/Å, Å) and shown and typed
in the code's own (QE: Ry, Ry/bohr, bohr; LAMMPS's damping time in fs): the
code's `DISPLAY_UNITS` table (`mace/codes/qe/defaults.py:DISPLAY_UNITS`,
`mace/codes/lammps/defaults.py:DISPLAY_UNITS`), read through
`mace/codes/labels.py:display_units`. A display unit never reaches an options
file, a plan, a run record or the database. Enforced by
`tests/test_ux_contract.py::test_display_unit_round_trip` and
`tests/gui/test_ux_parity.py::test_every_display_unit_field_is_converted_once`.

## 8. CLI, GUI, MCP and plan parity

One spec, every renderer: `mace convert --code <code>`, Setup's code pane,
MCP's `setup_code_*` tools and the workflow plan show the same offered set,
defaults and refusals, and the follow-up routes (`cli:follow`, `gui:follow`,
`cli:next`, the plan) the same as a single setup. Enforced by
`tests/test_surface_parity.py::test_surface_parity_fields`,
`tests/test_surface_parity.py::test_surface_parity_axes`, the route drivers of
`tests/route_parity.py` and
`tests/gui/test_ux_parity.py::test_an_untouched_form_is_the_cli_s_default_run`.

## 9. Database and GUI parity

A finished run is read once and stored once: the backend's `extract` and its
store (`mace/codes/qe/extract.py:store`, `mace/codes/lammps/extract.py:store`)
write property rows with the keys, units and categories of
`mace/utils/property_keys.py:KEYS`, the run columns, and the arrays of
`mace/database/arrays.py` (`mace/database/arrays.py:structure_entries`,
`mace/database/arrays.py:store_frames` for a trajectory). The Properties tab
and the Calculation page read the same rows; a quantity CRYSTAL also has uses
CRYSTAL's key (`mace/codes/qe/capabilities.py:SHARED_PROPERTY_KEYS`), and the
record's `property_kinds` choose the result views
(`mace/properties/registry.py:VIEWS`: LAMMPS's Thermo). Enforced by
`tests/test_codes_qe_extract.py::test_store_writes_every_key_in_its_unit`,
`tests/test_codes_qe_extract.py::test_rows_read_back_through_the_gui_reader`
and `tests/test_db_gui_parity.py::test_every_calculation_shows_its_stored_rows`.

## 10. Classify, read and recover

`classify(out)` gives the run's outcome and error class from its output, each
pattern taken from a recorded output or the code's source
(`mace/codes/qe/classify.py:classify`);
`facts(out)` reads the run once (`mace/codes/qe/read.py:facts`).
`recovery_handlers()` returns a handler for each class with an action; every
other class stops with the code's text (`mace/codes/qe/recovery.py:STOPS`,
`mace/codes/recovery_table.py:NEVER_RETRIED`). A handler edits the input
(never re-renders it), keeps the old files as `.prev<N>` and deletes nothing.
Enforced by `tests/test_codes_qe_read.py::test_classify_every_fixture`,
`tests/test_codes_qe_recovery.py::test_every_class_reaches_its_action` and
`tests/test_codes_lammps_recovery.py::test_a_killed_minimization_restarts_from_its_last_frame`.

## 11. The job template and the site keys

`runtime.py` gives the job script (`mace/codes/qe/runtime.py:job_template`:
`mace/submission/submitqe.sh`, on the prelude every job script shares,
`mace/submission/prelude.sh`), the scratch folder, the built-in job size per
kind (`mace/codes/qe/runtime.py:default_resources`) and the site keys the code
gives meaning to (`mace/codes/qe/runtime.py:SITE_KEYS`: `[qe]`, `[modules] qe`,
`[resources.qe]`), validated by `mace/codes/qe/runtime.py:site_values`.
`mace/submission/site.py:code_site_tables` collects them, so `mace site show`
lists them. Enforced by
`tests/test_codes_listing_categories.py::test_site_show_lists_qe_and_lammps_keys_after_crystal`.

## 12. The conformance kit

Before a code is offered: the capability and recognition checks of
`tests/test_code_conformance.py` (parametrized over every registered code, with
the fake codes of `tests/fake_code.py`), write goldens
(`tests/test_codes_qe_write.py::test_golden_inputs`), CLI subprocess tests
through `mace_cli` (`tests/test_cli_code_qe.py::test_real_suite_cifs`), the GUI
form tests and the layout snapshots of Setup's pane
(`tests/gui/test_ux_layout.py`, against `tests/data/ux/`), and example-suite
runs on a 3D, 2D, 1D and 0D material ([examples/suite](../../examples/suite/README.md),
`tests/test_examples_suite.py`), or a cited reason a dimensionality does not
apply.

## 13. Licenses

MACE is MIT and commercial-safe by default: nothing non-commercial or
academic-only is shipped, bundled, defaulted to, auto-selected or put in a
preset. Each model or data file the code uses has a
`mace/codes/base.py:LicenseRecord` (QE's bundled PseudoDojo tables:
`mace/codes/qe/pseudo.py:PSEUDO_LICENSES`, CC BY 4.0; LAMMPS's UFF:
`mace/codes/lammps/uff_types.py:LICENSES`, built in). The code itself is an
external program MACE calls, never bundled (Quantum ESPRESSO and LAMMPS are
GPL-2.0). An academic-only component is an explicit opt-in only, its
acknowledgment recorded with a date and its results tagged
(`mace/codes/base.py:license_choice`). Enforced by
`tests/test_codes_base.py::test_model_choice_default_must_be_commercial`,
`tests/test_codes_qe_pseudo.py::test_licenses_and_choices` and
`tests/test_codes_lammps_capabilities.py::test_model_policy`.

## 14. CHANGELOG and listed changes

A new code's behavior gets **Added** lines in `CHANGELOG.md` only. A change to
something a released MACE already did is a listed change: a pin in
`tests/data/listed_changes/` with the approval, checked by
`tests/test_listed_changes.py::test_approval_present`. MACE's text is American
English (`tests/test_american_english.py`), and no file carries AI attribution
(`tests/test_no_ai_attribution.py`).

## The cross-code handoff

A code can be the parent or the child of a run of another code (`mace next`,
workflow steps). `mace/codes/handoff.py:check_handoff` decides it, and
`mace/codes/handoff.py:check_edge` is its plan-time twin, in one order: the
parent's state, the child's `offer()`, the child's `accepts_handoff`, kinds
that need the child's own SCF, the questions an edge asks (the MD frame, a
supercell, a FREQ geometry), and the final intent offered through the child.

- **As a parent** a code provides `final_structure` and `facts`, and its
  outputs are recognized by content (`claims_output`). Per-code data in
  `mace/codes/handoff.py` says what it does not carry
  (`mace/codes/handoff.py:_NOT_CARRIED_FROM`: QE's pseudopotentials) and where
  its final moments come from (`mace/codes/handoff.py:_MAGMOM_SOURCE`).
- **As a child** it provides `accepts_handoff` and takes the parent's structure
  through `mace/core/handoff.py:structure_for_child`; the closest match of the
  parent's method is the ladder of `mace/codes/handoff.py:ladder_data` (the
  same functional, else the closest of its family, else the same rung), and
  the banner lists each substitution and what is not carried.

Enforced by `tests/test_core_handoff_codes.py::test_crystal_to_qe_ok_with_the_mesh`,
`tests/test_core_handoff_codes.py::test_qe_to_crystal_ok_without_the_mesh` and
`tests/test_core_handoff.py::test_structure_for_child_copies_and_records`.

## The arrays hook

The arrays a run stores (band, DOS, cube, trajectory and the other classes of
`mace/database/arrays.py:CLASSES`) follow `[database] arrays` in `site.toml`
(all classes by default; `mace/database/arrays.py:enabled_classes`). A code's
store writes the classes it has: QE the final geometry, the SCF and relaxation
histories and every relaxation step; LAMMPS the final geometry and every MD or
minimization frame. Stored arrays let the GUI and `mace plotting` draw a run
whose files are gone.
