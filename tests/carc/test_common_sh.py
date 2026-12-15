"""scripts/carc/common.sh: a job must run the code of its own project directory.

The cluster environment holds an editable install of the project that points at the directory it
was built from. A second copy of the project on the cluster (a new version under test next to the
one queued jobs use) would import that other copy without any sign of it; `common.sh` therefore
puts `<project>/src` on PYTHONPATH and stops the job when the package comes from elsewhere.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COMMON = REPO / "scripts" / "carc" / "common.sh"


def _environment(tmp_path: Path) -> Path:
    """A fake verified environment whose `python` is this interpreter (keeps its site-packages)."""
    env = tmp_path / "env"
    (env / "bin").mkdir(parents=True)
    wrapper = env / "bin" / "python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    (env / "genrec_env.ok").write_text('{"fake": true}\n')
    return env


def _source(tmp_path: Path, project: Path) -> subprocess.CompletedProcess:
    env = _environment(tmp_path)
    script = (
        f'. "{COMMON}"; echo "PYTHONPATH=$PYTHONPATH"; '
        '"$PYTHON" -c "import genrec; print(genrec.__file__)"'
    )
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "GENREC_DIR": str(project),
            "GENREC_ENV": str(env),
            "PYTHONPATH": "/somewhere/else",  # from the submitting shell: must not survive
        },
    )


def test_a_job_imports_the_package_of_its_own_project_directory(tmp_path):
    project = tmp_path / "copy_under_test"
    (project / "src" / "genrec").mkdir(parents=True)
    (project / "src" / "genrec" / "__init__.py").write_text("")
    res = _source(tmp_path, project)
    assert res.returncode == 0, res.stderr
    own = os.path.realpath(project / "src" / "genrec" / "__init__.py")
    lines = res.stdout.splitlines()
    assert f"PYTHONPATH={project}/src" in lines
    assert os.path.realpath(lines[-1]) == own  # not the repository this test runs from


def test_a_job_whose_package_comes_from_elsewhere_stops(tmp_path):
    """Without its own `src/genrec`, python finds the installed (editable) package: refused."""
    project = tmp_path / "no_package_here"
    project.mkdir()
    res = _source(tmp_path, project)
    assert res.returncode == 1
    assert "would not run the code of its project directory" in res.stderr
    assert str(REPO / "src" / "genrec") in res.stderr  # names where the package came from
