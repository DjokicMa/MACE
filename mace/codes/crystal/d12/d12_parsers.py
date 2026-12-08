#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
D12 Parser Module for CRYSTAL23
-------------------------------
This module contains parser classes for CRYSTAL input and output files.
It consolidates the parsing logic from CRYSTALOptToD12.py to reduce
code size and improve maintainability.

Author: Marcus Djokic
Institution: Michigan State University, Mendoza Group

Classes:
- CrystalOutputParser: Parses CRYSTAL17/23 output files (.out)
- CrystalInputParser: Parses CRYSTAL17/23 input files (.d12)

The code lives in d12_deck_text.py, d12_output_parser.py and d12_input_parser.py; every name is re-exported here.
"""

import re
from typing import Dict, List, Any, Optional
from .d12_constants import (
    SPACEGROUP_SYMBOLS,
    SPACEGROUP_SYMBOL_TO_NUMBER,
    SPACEGROUP_ALTERNATIVES,
    MULTI_ORIGIN_SPACEGROUPS,
    OPTGEOM_TYPE_KEYWORDS,
    RHOMBOHEDRAL_SPACEGROUPS,
    crystal23_functional_keyword,
    mace_functional_name,
    CUSTOM_FUNCTIONAL,
)
from .soc_ecp import (is_spin_orbit_deck, is_two_component_deck, is_two_component_output,
                     mechanics_output_type, mechanics_reference_problem)
from .d12_deck_text import (
    _dimensionality,
    _numbers,
    DIM_WORDS,
    LOW_DIM_GROUPS,
    DECK_GEOMETRY_KEYS,
    DECK_TEXT_KEYS,
    rotation_matrix_to_xyz,
    STANDALONE_XC_TO_FUNCTIONAL,
    XC_PAIR_TO_FUNCTIONAL,
)
from .d12_output_parser import CrystalOutputParser
from .d12_input_parser import CrystalInputParser
