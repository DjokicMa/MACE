"""The writers of a materials export: `mace database --action export` and the
GUI's Database view export use this one class, so both write the same bytes
in every format (csv, json, excel, latex, html).

Standard library only at import (pandas and openpyxl load for an Excel
export): the GUI imports it without the mace.database package.
"""

import csv
import io
import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

# Single source of truth for the version (mace/__init__.py has no imports, so
# this is side-effect free); fall back defensively if the package is unavailable.
try:
    from mace import __version__ as MACE_VERSION
except Exception:  # pragma: no cover - defensive
    MACE_VERSION = "unknown"

FORMATS = ('csv', 'json', 'excel', 'latex', 'html')
EXTENSIONS = {'csv': 'csv', 'json': 'json', 'excel': 'xlsx', 'latex': 'latex', 'html': 'html'}


class ExportFormatter:
    """Handles formatting and exporting of materials data to various formats."""
    
    def __init__(self):
        """Initialize the formatter."""
        self.supported_formats = ['csv', 'json', 'excel', 'latex', 'html']
        
    def export(self, data: List[Dict], output_file: str, format: str = 'csv',
               properties_filter: List[str] = None,
               include_structures: bool = False,
               metadata: Dict = None) -> bool:
        """
        Export data to specified format.
        
        Args:
            data: List of records to export (materials or properties)
            output_file: Output file path
            format: Export format (csv, json, excel, latex, html)
            properties_filter: List of property names to include (None = all)
            include_structures: Whether to include structure data
            metadata: Additional metadata to include in export
            
        Returns:
            True if successful
        """
        out = self.render(data, format, properties_filter, include_structures, metadata)
        if out is None:
            return False
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(out)
        return True

    def render(self, data: List[Dict], format: str = 'csv',
               properties_filter: List[str] = None,
               include_structures: bool = False,
               metadata: Dict = None) -> Optional[bytes]:
        """The bytes export() writes (None where it writes nothing: no rows,
        except for JSON). The GUI's Database view export sends these."""
        format = format.lower()
        if format not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format}. Choose from {self.supported_formats}")

        # One metadata column: a material's record carries its metadata as
        # JSON text (metadata_json) and, from both routes, the same dict again
        # ('metadata'), which is left out (S-37)
        if data:
            data = [{k: v for k, v in r.items() if k != 'metadata' or 'metadata_json' not in r}
                    for r in data]

        # Filter data if needed (the LaTeX table keeps its own columns and
        # adds the named ones after them)
        full = data
        if properties_filter and data:
            data = self._filter_properties(data, properties_filter)

        # Remove structure data if not requested
        if not include_structures and data:
            data = self._remove_structure_data(data)

        if format == 'excel':
            return self._excel_bytes(data, metadata)
        buf = io.StringIO(newline='')
        ok = {'csv': lambda: self._write_csv(self._ordered(data), buf),
              'json': lambda: self._write_json(self._ordered(data), buf, metadata),
              'latex': lambda: self._write_latex(full if properties_filter else data, buf, metadata,
                                                 properties_filter),
              'html': lambda: self._write_html(data, buf, metadata)}[format]()
        return buf.getvalue().encode('utf-8') if ok else None

    LEAD_COLUMNS = ('material_id', 'formula', 'dimensionality')
    LAST_COLUMNS = ('metadata_json',)

    @staticmethod
    def _property_rank() -> Dict[str, int]:
        """Each property key -> its category's place in the inventory's order
        (property_keys.CATEGORIES; a category outside it after them)."""
        from mace.properties import inventory
        from mace.utils.property_keys import CATEGORIES
        return {r['name']: (CATEGORIES.index(r['category']) if r['category'] in CATEGORIES else len(CATEGORIES))
                for r in inventory.everything()}

    def _column_order(self, data: List[Dict]) -> List[str]:
        """The export's column order (S-37): the material id, formula and
        dimensionality; the property columns by category, then by name; the
        material's other columns as they come; metadata_json last."""
        keys = list(dict.fromkeys(k for r in data for k in r))
        rank = self._property_rank()
        lead = [k for k in self.LEAD_COLUMNS if k in keys]
        last = [k for k in self.LAST_COLUMNS if k in keys]
        rest = [k for k in keys if k not in lead and k not in last]
        props = sorted((k for k in rest if k in rank), key=lambda k: (rank[k], k))
        return lead + props + [k for k in rest if k not in rank] + last

    def _ordered(self, data: List[Dict]) -> List[Dict]:
        """The records with their keys in the export's column order."""
        if not data:
            return data
        order = self._column_order(data)
        return [{k: r[k] for k in order if k in r} for r in data]

    def _filter_properties(self, data: List[Dict], properties: List[str]) -> List[Dict]:
        """Filter data to include only specified properties (a name renamed
        in 1.1.6 by its current name, the column the export writes); the
        method column stays with them (where the values came from)."""
        from mace.utils.db_export_values import METHOD_COLUMN
        from mace.utils.property_keys import canonical
        properties = {canonical(p) for p in properties}
        if any(k in properties for record in data for k in record):
            properties.add(METHOD_COLUMN)
        filtered = []
        for record in data:
            filtered_record = {}
            for key, value in record.items():
                if key in properties or key in ['material_id', 'calc_id']:  # Always include IDs
                    filtered_record[key] = value
            filtered.append(filtered_record)
        return filtered
        
    def _remove_structure_data(self, data: List[Dict]) -> List[Dict]:
        """Remove large structure-related fields."""
        from mace.utils.db_export_values import STRUCTURE_FIELDS
        structure_fields = STRUCTURE_FIELDS
        
        cleaned = []
        for record in data:
            cleaned_record = {}
            for key, value in record.items():
                if key not in structure_fields:
                    cleaned_record[key] = value
            cleaned.append(cleaned_record)
        return cleaned
        
    def _write_csv(self, data: List[Dict], f) -> bool:
        """Export to CSV format."""
        if not data:
            return False
            
        
        # Every key, in the export's column order
        fieldnames = self._column_order(data)
        
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)

        return True
        
    def _write_json(self, data: List[Dict], f, metadata: Dict = None) -> bool:
        """Export to JSON format."""
        
        export_data = {
            'metadata': {
                'export_date': datetime.now().isoformat(),
                'record_count': len(data),
                'mace_version': MACE_VERSION
            },
            'data': data
        }
        
        if metadata:
            export_data['metadata'].update(metadata)
            
        json.dump(export_data, f, indent=2, default=str)

        return True
        
    def _excel_bytes(self, data: List[Dict], metadata: Dict = None) -> Optional[bytes]:
        """Export to Excel format with formatting (the .xlsx file's bytes)."""
        try:
            import pandas as pd
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils.dataframe import dataframe_to_rows
        except ImportError:
            raise ImportError("Excel export needs openpyxl, an optional package (requirements-optional.txt): "
                              "pip install 'openpyxl<4', or export as CSV")
            
        if not data:
            return None

        
        # Convert to DataFrame. A cell holds one value: a dict or list (a
        # material's "metadata") goes in as its JSON text; openpyxl refused it,
        # so every export of a database with metadata failed.
        df = pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (dict, list, tuple)) else v)
                            for k, v in r.items()} for r in data])
        
        # Create workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "Materials Data"
        
        # Add metadata sheet if provided
        if metadata:
            meta_ws = wb.create_sheet("Metadata")
            meta_ws['A1'] = "Export Information"
            meta_ws['A1'].font = Font(bold=True, size=14)
            
            row = 3
            for key, value in metadata.items():
                meta_ws[f'A{row}'] = key
                meta_ws[f'B{row}'] = str(value)
                row += 1
                
            meta_ws['A{}'.format(row+1)] = "Export Date"
            meta_ws['B{}'.format(row+1)] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
        # Write data to main sheet
        for r in dataframe_to_rows(df, index=False, header=True):
            ws.append(r)
            
        # Format header row
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_alignment = Alignment(horizontal="center")
        
        for cell in ws[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
            
        # Auto-adjust column widths
        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
            
        # Save workbook
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()
        
    def _write_latex(self, data: List[Dict], f, metadata: Dict = None,
                     properties: List[str] = None) -> bool:
        """Export to LaTeX table format (``properties``: the columns
        --include-property names, after the table's own)."""
        if not data:
            return False
            
        
        # Select key columns for LaTeX table (too many columns don't work well).
        # The energy is the final one (mace.properties.headline, ruling A1: the
        # corrected total where the method has one), with the plain total beside
        # it, labeled as such.
        from mace.properties import headline
        from mace.properties.display import describe, unit_text
        final, plain = '@final_energy', '@plain_energy'
        energies = {id(r): (headline.final_energy(r)[0], headline.plain_energy(r)) for r in data}
        key_columns = ['material_id', 'formula', 'space_group', 'band_gap', final, plain,
                       'optimization_converged']

        # Filter to available columns
        available_columns = []
        if data:
            first_record = data[0]
            for col in key_columns:
                if col == final:
                    if any(e[0] is not None for e in energies.values()):
                        available_columns.append(col)
                elif col == plain:
                    if any(e[1] is not None for e in energies.values()):
                        available_columns.append(col)
                elif col in first_record:
                    available_columns.append(col)
        if properties:
            from mace.utils.property_keys import canonical
            for col in dict.fromkeys(canonical(p) for p in properties):
                if col not in available_columns and any(col in r for r in data):
                    available_columns.append(col)
        labels = {headline.final_label(r) for r in data if headline.final_energy(r)[1] == headline.CORRECTED}
        names = {'material_id': 'Material', 'formula': 'Formula', 'space_group': 'Space group',
                 final: (labels.pop() if len(labels) == 1 else 'Final energy' if not labels else
                         'Final energy (corrections included where the method has them)') + ' (Ha)',
                 plain: f'Total energy, {headline.PLAIN_LABEL} (Ha)'}

        def header(col):
            if col in names:
                return names[col]
            d = describe(col)
            unit = unit_text(d['unit'])
            return d['label_plain'] + (f' ({unit})' if unit else '')

        def cell(record, col):
            if col == final:
                return energies[id(record)][0]
            if col == plain:
                return energies[id(record)][1]
            return record.get(col, '')

        if not available_columns:
            # Fallback to first 6 columns
            available_columns = list(data[0].keys())[:6]
            
        # Write LaTeX preamble
        f.write("% MACE Database Export\n")
        f.write(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if metadata:
            f.write(f"% Metadata: {metadata}\n")
        f.write("\n")

        # Begin table
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Materials Database Export}\n")
        f.write("\\label{tab:materials}\n")

        # Column specification
        col_spec = "|" + "|".join(["c"] * len(available_columns)) + "|"
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n")
        f.write("\\hline\n")

        # Header row
        headers = [self._latex_escape(header(col)) for col in available_columns]
        f.write(" & ".join(headers) + " \\\\\n")
        f.write("\\hline\\hline\n")

        # Data rows
        for record in data[:50]:  # Limit to 50 rows for LaTeX
            row_data = []
            for col in available_columns:
                value = cell(record, col)
                value = '' if value is None else value
                # Format numeric values
                if isinstance(value, float):
                    value = f"{value:.4f}"
                row_data.append(self._latex_escape(str(value)))
            f.write(" & ".join(row_data) + " \\\\\n")
            f.write("\\hline\n")

        # End table
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

        if len(data) > 50:
            f.write(f"\n% Note: Showing first 50 of {len(data)} total records\n")

        return True
        
    def _write_html(self, data: List[Dict], f, metadata: Dict = None) -> bool:
        """Export to HTML table format with styling."""
        if not data:
            return False
            
        
        # HTML header
        f.write("""<!DOCTYPE html>
<html>
<head>
    <title>MACE Database Export</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #366092; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        th { background-color: #366092; color: white; padding: 10px; text-align: left; }
        td { border: 1px solid #ddd; padding: 8px; }
        tr:nth-child(even) { background-color: #f2f2f2; }
        tr:hover { background-color: #e8f4f8; }
        .metadata { background-color: #f0f0f0; padding: 10px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <h1>MACE Database Export</h1>
""")
        
        # Metadata section
        if metadata or True:
            f.write('    <div class="metadata">\n')
            f.write('        <h3>Export Information</h3>\n')
            f.write(f'        <p><strong>Export Date:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>\n')
            f.write(f'        <p><strong>Total Records:</strong> {len(data)}</p>\n')
            if metadata:
                for key, value in metadata.items():
                    # escaped: a filter such as 'band_gap < 3' is text, not markup
                    f.write(f'        <p><strong>{self._html_escape(str(key))}:</strong> '
                            f'{self._html_escape(str(value))}</p>\n')
            f.write('    </div>\n')
            
        # Data table
        f.write('    <table>\n')
        
        # Header
        if data:
            f.write('        <tr>\n')
            for key in data[0].keys():
                header = key.replace('_', ' ').title()
                f.write(f'            <th>{self._html_escape(header)}</th>\n')
            f.write('        </tr>\n')
            
            # Data rows
            for record in data:
                f.write('        <tr>\n')
                for key in data[0].keys():
                    value = record.get(key, '')
                    if isinstance(value, float):
                        value = f"{value:.6f}".rstrip('0').rstrip('.')
                    f.write(f'            <td>{self._html_escape(str(value))}</td>\n')
                f.write('        </tr>\n')
                
        f.write('    </table>\n')
        f.write('</body>\n</html>')
        
        return True

    _LATEX_SPECIALS = {
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\^{}',
        '\\': r'\textbackslash{}',
    }
    _LATEX_RE = re.compile('|'.join(re.escape(c) for c in _LATEX_SPECIALS))

    def _latex_escape(self, text: str) -> str:
        """Escape special LaTeX characters in one pass (replacing them in turn
        re-escaped the backslashes just inserted: "1_dia" became
        "1\\textbackslash{}_dia", which does not compile)."""
        return self._LATEX_RE.sub(lambda m: self._LATEX_SPECIALS[m.group(0)], text)
        
    def _html_escape(self, text: str) -> str:
        """Escape HTML special characters."""
        replacements = {
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#39;',
        }
        for char, replacement in replacements.items():
            text = text.replace(char, replacement)
        return text


