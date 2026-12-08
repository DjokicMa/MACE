# The workflow builder's CRYSTAL-only spec files, as the base wrote them

`base_specs.json` is what `mace/gui/workflow_build.spec_files` wrote at commit
`65094be3f3cf5324abbe4569485b4f7684758ea2` (before the builder's later steps gained the method rows and
its steps a code) for every draft `tests/test_workflow_build_codes.py` `crystal_drafts()` lists: each
template from two CIFs, a deck start, and drafts with a later method, resources, a properties settings file
and the execution block. It was recorded once on a dev node from that commit (`spec_bytes()` of the same
test file, run in a worktree of the commit) and is never regenerated: a CRYSTAL-only draft must keep writing
these bytes.
