# Fiber models of `bio.nucleic`

One file per form: `B-DNA.json`, `A-DNA.json` and `A-RNA.json`. Each holds the form's rise and twist per base pair and
the cylindrical coordinates (r in Å, phi in degrees, z in Å) of one nucleotide of each base, heavy atoms only, with
the PDB Chemical Component Dictionary's atom names and order (OP3 left out). `mace.builder.nucleic.helix` builds a
strand by the helical screw and its Watson-Crick partner by the model's dyad, as each file's `convention` says.

## Provenance

The numbers are Struther Arnott's fiber-diffraction models (right-handed A-RNA, B-DNA and A-DNA) as tabulated in
`src/nabc/fd_helix.c` of AmberClassic (https://github.com/Amber-MD/AmberClassic/blob/main/src/nabc/fd_helix.c, the
tables `arna[]`, `abdna[]` and `adna[]` with their `hxht`/`hxrep` rise and twist; read 2026-11-16). They were
transcribed by a script that parsed those tables and checked every nucleotide's atom names against the CCD entries
DA, DC, DG, DT, A, C, G and U (https://files.rcsb.org/ligands/view/<ID>.cif, read 2026-11-16); nothing was retyped by
hand. The file names these references for its fiber-diffraction tables (its references 2 and 3 are its left-handed
and Sasisekharan models, which MACE does not ship); it does not say which table comes from which:

- Structures of synthetic polynucleotides in the A-RNA and A’-RNA conformations. X-ray diffraction anal- yses of the molecule conformations of (polyadenylic acid) and (polyinosinic acid).(polycytidylic acid). Arnott, S.; Hukins, D.W.L.; Dover, S.D.; Fuller, W.; Hodgson, A.R. J.Mol. Biol. (1973) 81:107-22.
- The molecular configuration of deoxyribonucleic acid: IV. X-ray diffraction study of the A form. Fuller, W., Wilkins, M.H.F., Wilson, H.R., Hamilton, L.D. and Arnott, S. J. Mol. Biol. (1965) 12:60.
- Arnott, S.; Campbell Smith, P.J.; Chandraseharan, R. in Handbook of Biochemistry and Molecular Biology, 3rd Edition. Nucleic Acids–Volume II , Fasman, G.P., ed. (Cleveland: CRC Press, 1976), pp. 411-422.

A result's summary names its form's model; the kind cites the three references (`mace build list --json`, the
manifest's citations).

## Terms

`fd_helix.c` carries its own license header (BSD 2-Clause); its notice is kept here and in each JSON file's
`source.notice`, as its conditions ask:

```
Copyright (c) 2018  David A. Case

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The verdict is commercial-safe and bundled (`mace.builder.licenses`, the `fiber-models` row). The data of 3DNA's
`fiber` program are not used or shipped; `bio.nucleic_3dna` runs the user's own 3DNA.
