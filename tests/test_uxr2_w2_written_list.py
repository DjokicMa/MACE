"""The hints print ``--options-file``, and the files a flow wrote are named when the piped answers run out (U-311).

``mace_cli`` as a subprocess: a ``--cif-dir`` run answers the first file only and says "n" to reusing its answers;
the second file's first question meets the end of the input, and the stop line names what was written before it."""
import shutil

from test_cli_code_qe import DIAMOND_CIF, HBN_CIF, _ase, child_env, mace


def test_the_save_hint_spelling(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work,
             stdin="\n" * 12)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "--batch --options-file qe_options.json)" in p.stdout
    assert "--options_file" not in p.stdout


def test_the_stop_names_what_was_written(tmp_path):
    _ase()
    work = tmp_path / "w"
    cifs = work / "cifs"
    cifs.mkdir(parents=True)
    shutil.copy(DIAMOND_CIF, cifs / DIAMOND_CIF.name)
    shutil.copy(HBN_CIF, cifs / HBN_CIF.name)
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", "--cif-dir", "cifs", cwd=work,
             stdin="\n\n\nn\n")
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert "; written before that: " in p.stderr, p.stderr
    assert "nothing was written" not in p.stderr
