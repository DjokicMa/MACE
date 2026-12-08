"""The Calculation Setup pane's selectors, written once (UXR2-SF2: CRYSTAL's rows are drawn by schema_form.js).

A row is ``.sf-field[data-key="<key>"]`` (the key of ``result.optionform.fields``, the key the pane posts); its
control is the ``[data-part]`` element inside ``.sf-ctl``; its default line is the ``.sf-meta`` paragraph right under
the row; a section is ``.sf-sec[data-sec="<section id>"]``; a unit stays ``.su-unit``. Each JS snippet takes its
arguments as ``arguments[0]``, ... (Selenium's ``execute_script``)."""

PANE = "#inspector"


def field(key):
    """The CSS selector of the row of ``key`` inside the pane."""
    return f'{PANE} .sf-field[data-key="{key}"]'


def control(key):
    """The CSS selector of the first control of the row of ``key``."""
    return f"{field(key)} .sf-ctl [data-part]"


def meta(key):
    """The CSS selector of the default line of the row of ``key``."""
    return f"{field(key)} > .sf-meta"


def section(sec):
    """The CSS selector of the section ``sec`` (its id in the form document) inside the pane."""
    return f'{PANE} .sf-sec[data-sec="{sec}"]'


# the keys of the rows drawn in the pane, in page order
KEYS = f"return [...document.querySelectorAll('{PANE} .sf-field[data-key]')].map((r) => r.dataset.key)"

# set the row arguments[0] to the value arguments[1] as a user does, and fire its change: a choice by the value of its
# entry in the form document (the list holds the entry's index), a yes/no by its switch (true or Yes: on; false or
# No: off), anything else as typed text
SET = """const key = arguments[0], value = arguments[1];
const s = window.__mace.setup.state(), doc = s && s.result && s.result.optionform;
const f = doc && doc.fields.find((x) => x.key === key);
const row = document.querySelector(`#inspector .sf-field[data-key="${CSS.escape(key)}"]`);
if (!f || !row) throw new Error(`no row ${key}`);
const c = row.querySelector('.sf-ctl [data-part]');
if (f.type === 'bool') c.checked = value === true || ['Yes', 'yes', 'y'].includes(value);
else if (f.type === 'choice') {
  const i = (f.choices || []).findIndex((x) => x.value === value);
  if (i < 0) throw new Error(`no choice ${value} of ${key}`);
  c.value = String(i);
} else c.value = String(value);
c.dispatchEvent(new Event('change', {bubbles: true}));"""

# click the row's Reset
RESET = """const row = document.querySelector(`#inspector .sf-field[data-key="${CSS.escape(arguments[0])}"]`);
row.querySelector('.sf-reset').click();"""

# the value the row of arguments[0] holds now, as the request posts it: a choice's value (not its index in the list), a
# yes/no's true or false, a text field's text; null when the pane has no such row
VALUE = """const key = arguments[0];
const s = window.__mace.setup.state(), doc = s && s.result && s.result.optionform;
const f = doc && doc.fields.find((x) => x.key === key);
const row = document.querySelector(`#inspector .sf-field[data-key="${CSS.escape(key)}"]`);
if (!f || !row) return null;
const c = row.querySelector('.sf-ctl [data-part]');
if (!c) return null;
if (f.type === 'bool') return c.checked;
if (f.type === 'choice') { const x = (f.choices || [])[Number(c.value)]; return c.value === '' || !x ? (f.default || {}).value ?? '' : x.value; }
return c.value;"""

# the entries of the row of arguments[0]'s list: [the value it posts, its text]
OPTIONS = """const key = arguments[0];
const s = window.__mace.setup.state(), doc = s && s.result && s.result.optionform;
const f = doc && doc.fields.find((x) => x.key === key);
const row = document.querySelector(`#inspector .sf-field[data-key="${CSS.escape(key)}"]`);
if (!f || !row) return [];
return [...row.querySelectorAll('.sf-ctl select option')].filter((o) => o.value !== '')
  .map((o) => [(f.choices || [])[Number(o.value)].value, o.textContent]);"""

# every row's default line (the first .sf-meta under the row: not its note, not a "current value not offered" line)
LINES = f"""return [...document.querySelectorAll('{PANE} .sf-field[data-key]')].map((r) => r.querySelector(':scope > .sf-meta:not(.sf-why):not(.sf-fnote)'))
  .filter(Boolean).map((m) => m.textContent)"""


# ---------------------------------------------------------------- the workflow builder (UXR2-SF3b row 3)
# A CRYSTAL step's settings in New Workflow are the step's form document drawn the same way (PX-F2): a row is
# `.wfb-form[data-step="<step>"] .sf-field[data-key="<key>"]` inside the dialog; the document is the step's form's
# `optionform` (`window.__maceWfBuilder.state().forms[<step>]`). A module step's form is drawn the same way. Each JS
# snippet takes the step as arguments[0] and the key as arguments[1].
WFB = "#wfb-dialog"


def wfb_field(step, key):
    """The CSS selector of the row of ``key`` in the builder's Settings of ``step``."""
    return f'{WFB} .wfb-form[data-step="{step}"] .sf-field[data-key="{key}"]'


def wfb_control(step, key):
    """The CSS selector of the first control of that row."""
    return f"{wfb_field(step, key)} .sf-ctl [data-part]"


def wfb_meta(step, key):
    """The CSS selector of that row's default line."""
    return f"{wfb_field(step, key)} > .sf-meta"


_WFB_ROW = """const step = arguments[0], key = arguments[1];
const r = window.__maceWfBuilder.state().forms[step], doc = r && r.optionform;
const f = doc && doc.fields.find((x) => x.key === key);
const row = document.querySelector(`#wfb-dialog .wfb-form[data-step="${CSS.escape(step)}"] .sf-field[data-key="${CSS.escape(key)}"]`);
"""

# the keys of the rows drawn in the step's Settings, in page order
WFB_KEYS = """return [...document.querySelectorAll(`#wfb-dialog .wfb-form[data-step="${CSS.escape(arguments[0])}"] .sf-field[data-key]`)]
  .map((r) => r.dataset.key)"""

# set the row to arguments[2] as a user does and fire its change (as SET above)
WFB_SET = _WFB_ROW + """const value = arguments[2];
if (!f || !row) throw new Error(`no row ${key}`);
const c = row.querySelector('.sf-ctl [data-part]');
if (f.type === 'bool') c.checked = value === true || ['Yes', 'yes', 'y'].includes(value);
else if (f.type === 'choice') {
  const i = (f.choices || []).findIndex((x) => x.value === value);
  if (i < 0) throw new Error(`no choice ${value} of ${key}`);
  c.value = String(i);
} else c.value = String(value);
c.dispatchEvent(new Event('change', {bubbles: true}));"""

# click the row's Reset
WFB_RESET = _WFB_ROW + "row.querySelector('.sf-reset').click();"

# the value the row holds now, as VALUE above; null when there is no such row
WFB_VALUE = _WFB_ROW + """if (!f || !row) return null;
const c = row.querySelector('.sf-ctl [data-part]');
if (!c) return null;
if (f.type === 'bool') return c.checked;
if (f.type === 'choice') { const x = (f.choices || [])[Number(c.value)]; return c.value === '' || !x ? (f.default || {}).value ?? '' : x.value; }
return c.value;"""

# the entries of the row's list: [the value it posts, its text, its group's label ("" outside a group), disabled]
WFB_OPTIONS = _WFB_ROW + """if (!f || !row) return [];
return [...row.querySelectorAll('.sf-ctl select option')].filter((o) => o.value !== '')
  .map((o) => [(f.choices || [])[Number(o.value)].value, o.textContent,
               o.parentElement.tagName === 'OPTGROUP' ? o.parentElement.label : '', o.disabled]);"""

# the row's default line (its first .sf-meta), "" when it has none
WFB_LINE = _WFB_ROW + """if (!row) return null;
const m = row.querySelector(':scope > .sf-meta:not(.sf-why):not(.sf-fnote)');
return m ? m.textContent : '';"""
