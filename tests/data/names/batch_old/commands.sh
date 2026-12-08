#!/bin/bash
# Re-create these decks with: bash commands.sh (run it in t7)
# MACE Batch Setup: one command per line, as typed at the command line.
set -e
mace convert --batch --options_file batch_old/options/g1_options.json --cif_dir batch_old/inputs/g1 --output_dir batch_old/decks
