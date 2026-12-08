# CRYSTAL23 TESTGEOM runs of the 80 layer groups

`re3_<n>.deck` is the geometry block of a SLAB deck in layer group n with three species on general
positions (C, N, O; the minimal lattice of the group's class: 3.0 x 4.0 A with 80 degrees, 3.0 x 4.0,
3.0 square, 3.0 hexagonal); `re3_<n>.testgeom` holds the atoms CRYSTAL built from it (for a centered group
the table in the crystallographic cell lists the primitive cell's atoms). CRYSTAL23 "public : 1.0.1 -
October 2022", module `CRYSTAL/23-intel-2023a` of a university cluster, one MPI rank, 2026-11-18.

For every group the atoms are the orbit of the three records under the operators of exactly one Hall
entry of the row's space group: the table `LAYER_SETTING_PROVED` of `mace/utils/setting.py`
(`tests/test_core_layer_groups.py::test_crystal_built_the_orbit_of_the_proved_hall_entry`).
