"""
Property Range Filtering for MACE Database
==========================================
Provides flexible filtering of materials by property ranges.

Usage:
    filter = PropertyFilter()
    filter.add_filter("band_gap", ">", 3.0)
    filter.add_filter("total_energy", "<", -1000)
    
    filtered_materials = filter.apply(all_materials)
"""

import re
import operator
from typing import List, Dict, Any, Tuple, Optional, Union


class PropertyFilter:
    """Handles filtering of materials by property value ranges."""
    
    # Supported operators
    OPERATORS = {
        '>': operator.gt,
        '>=': operator.ge,
        '<': operator.lt,
        '<=': operator.le,
        '==': operator.eq,
        '!=': operator.ne,
        '=': operator.eq,  # Alias for ==
    }
    
    def __init__(self):
        """Initialize an empty filter."""
        self.filters = []
        self.logic = 'AND'  # Default to AND logic
        
    def add_filter(self, property_name: str, op: str, value: Union[float, str], 
                   property_type: str = 'numeric'):
        """
        Add a filter condition.
        
        Args:
            property_name: Name of the property to filter
            op: Operator (>, >=, <, <=, ==, !=)
            value: Value to compare against
            property_type: Type of property ('numeric' or 'string')
        """
        if op not in self.OPERATORS:
            raise ValueError(f"Unsupported operator: {op}")
        # a property renamed in 1.1.6 is found under its old name too (the
        # rows read are shown under the current names: property_keys)
        from mace.utils.property_keys import canonical
        property_name = canonical(property_name)
            
        self.filters.append({
            'property': property_name,
            'operator': op,
            'value': value,
            'type': property_type,
            'op_func': self.OPERATORS[op]
        })
        
    def set_logic(self, logic: str):
        """Set the logic for combining filters (AND/OR)."""
        if logic.upper() not in ['AND', 'OR']:
            raise ValueError("Logic must be 'AND' or 'OR'")
        self.logic = logic.upper()
        
    def apply_to_materials(self, materials: List[Dict], properties: List[Dict]) -> List[str]:
        """
        Apply filters to materials based on their properties.
        
        Args:
            materials: List of material records
            properties: List of property records
            
        Returns:
            List of material IDs that match the filters
        """
        if not self.filters:
            return [m['material_id'] for m in materials]
            
        # Build property lookup by material and property name
        prop_lookup = {}
        for prop in properties:
            mat_id = prop['material_id']
            prop_name = prop['property_name']
            if mat_id not in prop_lookup:
                prop_lookup[mat_id] = {}
            prop_lookup[mat_id][prop_name] = prop['property_value']
            
        # Apply filters
        matching_materials = []
        
        for material in materials:
            mat_id = material['material_id']
            mat_props = prop_lookup.get(mat_id, {})

            # Check each filter
            filter_results = []
            for filt in self.filters:
                prop_name = filt['property']

                if prop_name in mat_props:
                    prop_value = mat_props[prop_name]
                elif material.get(prop_name) is not None:
                    # a column of the materials table (space_group, formula, ...),
                    # as the advanced form reads it
                    prop_value = material[prop_name]
                else:
                    filter_results.append(False)
                    continue
                
                # Convert to appropriate type
                try:
                    if filt['type'] == 'numeric':
                        prop_value = float(prop_value)
                        compare_value = float(filt['value'])
                    else:
                        prop_value = str(prop_value)
                        compare_value = str(filt['value'])
                        
                    result = filt['op_func'](prop_value, compare_value)
                    filter_results.append(result)
                except (ValueError, TypeError):
                    filter_results.append(False)
                    
            # Apply logic
            if self.logic == 'AND':
                if all(filter_results):
                    matching_materials.append(mat_id)
            else:  # OR
                if any(filter_results):
                    matching_materials.append(mat_id)
                    
        return matching_materials
        
    def apply_to_properties(self, properties: List[Dict]) -> List[Dict]:
        """
        Apply filters directly to properties.
        
        Args:
            properties: List of property records
            
        Returns:
            Filtered list of properties
        """
        if not self.filters:
            return properties
            
        filtered = []
        
        for prop in properties:
            # Check each filter
            filter_results = []
            
            for filt in self.filters:
                if filt['property'] != prop['property_name']:
                    continue
                    
                try:
                    if filt['type'] == 'numeric':
                        prop_value = float(prop['property_value'])
                        compare_value = float(filt['value'])
                    else:
                        prop_value = str(prop['property_value'])
                        compare_value = str(filt['value'])
                        
                    result = filt['op_func'](prop_value, compare_value)
                    filter_results.append(result)
                except (ValueError, TypeError):
                    pass
                    
            # For property filtering, we only care if the property matches ANY filter for its name
            if filter_results and any(filter_results):
                filtered.append(prop)
                
        return filtered
        
    def __str__(self):
        """String representation of the filter."""
        if not self.filters:
            return "No filters"
            
        parts = []
        for filt in self.filters:
            parts.append(f"{filt['property']} {filt['operator']} {filt['value']}")
            
        return f" {self.logic} ".join(parts)


def parse_filter_string(filter_str: str) -> Tuple[str, str, Union[float, str]]:
    """
    Parse a filter string like "band_gap > 3.0" into components.
    
    Args:
        filter_str: Filter string to parse
        
    Returns:
        Tuple of (property_name, operator, value)
    """
    # Pattern to match: property_name operator value
    # Operators: >, >=, <, <=, ==, !=, =
    pattern = r'^\s*(\w+)\s*(>=|<=|!=|==|>|<|=)\s*(.+)\s*$'
    
    match = re.match(pattern, filter_str)
    if not match:
        raise ValueError(f"Invalid filter format: {filter_str}")
        
    property_name = match.group(1)
    operator = match.group(2)
    value_str = match.group(3).strip()
    
    # Try to convert value to float
    try:
        value = float(value_str)
    except ValueError:
        # Keep as string, remove quotes if present
        value = value_str.strip('"\'')
        
    return property_name, operator, value


def create_filter_from_strings(filter_strings: List[str], logic: str = 'AND') -> PropertyFilter:
    """
    Create a PropertyFilter from a list of filter strings.
    
    Args:
        filter_strings: List of filter strings like ["band_gap > 3.0", "total_energy < -1000"]
        logic: Logic to combine filters ('AND' or 'OR')
        
    Returns:
        Configured PropertyFilter object
    """
    filter_obj = PropertyFilter()
    filter_obj.set_logic(logic)
    
    for filter_str in filter_strings:
        prop_name, op, value = parse_filter_string(filter_str)
        
        # Determine type
        prop_type = 'numeric' if isinstance(value, (int, float)) else 'string'
        
        filter_obj.add_filter(prop_name, op, value, prop_type)
        
    return filter_obj

# Every name a filter reads is one value per material, the one the Database view shows (mace.properties.select):
# a Key result family of mace.properties.rows.KEY_RESULTS by its name ("gap": the Band gap column, a BAND run's
# fundamental gap, else band_gap), any other name as the stored key, except a stored key of a Key result
# (mace.properties.rows.view_columns): "band_gap", "direct_band_gap", ... are the view's cells where it shows one, as
# the export writes them, else the stored key.

#: the words of the two grammars that are not names (advanced_filters)
_WORDS = {"AND", "OR", "NOT", "LIKE", "IN", "IS", "NULL", "TRUE", "FALSE"}


def names_in(filter_strings: List[str]) -> List[str]:
    """The names the filter strings (either grammar) compare: each word that is not an operator, a number or a
    quoted text, in order."""
    out: List[str] = []
    for f in filter_strings or ():
        text = re.sub(r"'[^']*'|\"[^\"]*\"", " ", str(f or ""))
        for w in re.findall(r"\b[A-Za-z_]\w*\b", text):
            if w.upper() not in _WORDS and w not in out:
                out.append(w)
    return out


def filter_rows(conn, filter_strings: List[str], material_ids=None) -> List[Dict[str, Any]]:
    """Property rows ``{material_id, calc_id, property_name, property_value}`` of each name the filter strings use,
    one per material and name: the value the Database view shows (``mace.properties.select``), read set-based for
    those names only (never the whole properties table)."""
    from mace.properties import select
    names = names_in(filter_strings)
    return select.rows_for(conn, names, material_ids) if names else []


def unknown_names(conn, filter_strings: List[str]) -> List[str]:
    """The names the filter strings use that no material has: not a column of the materials table, not a Key result
    family and no key the name reads (``select.stored_keys``, the filter's own reading: ``band_gap`` reads
    ``band_fundamental_gap_ev`` too) stored on any row (under its current or an old name). Each is looked up by the
    index on ``property_name``."""
    from mace.properties import select
    from mace.utils.property_keys import query_names
    from mace.database.query.advanced_filters import parse_advanced_filter

    def compared(node):
        if node.get("type") == "comparison":
            yield node["property"]
        for side in ("left", "right", "operand"):
            if isinstance(node.get(side), dict):
                yield from compared(node[side])

    names: List[str] = []
    for f in filter_strings or ():
        try:
            got = list(compared(parse_advanced_filter(f)))
        except ValueError:       # the basic grammar only ("formula == C")
            try:
                got = [parse_filter_string(f)[0]]
            except ValueError:
                got = []
        names += [n for n in got if n not in names]
    cols = {r[1] for r in conn.execute("PRAGMA table_info(materials)")}
    fams = select.families()
    out = []
    for name in names:
        if name in cols or name in fams:
            continue
        if not any(conn.execute("SELECT 1 FROM properties WHERE property_name = ? LIMIT 1", (n,)).fetchone()
                   for key in select.stored_keys(name) for n in query_names(key, warn=False)):
            out.append(name)
    return out
