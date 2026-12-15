"""Capture the notebook kernel's environment for SSH sessions (runs as a cell on the VM).

SSH sessions on Colab get a minimal environment (no CUDA library path, no kernel PATH).  Run this
file once through `colab exec -f` (colabctl setup does): it writes $GENREC_CTL/kernel_env.sh with
`export` lines that scripts/colab/vm_setup.sh sources.  Standard library only; mode 0600.
"""

import os
import shlex
from pathlib import Path

EXACT = ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "PYTHONPATH")
PREFIXES = ("CUDA", "NVIDIA", "NCCL", "COLAB_GPU", "COLAB_RELEASE_TAG", "TBE_RUNTIME_ADDR")


def render(environ) -> str:
    """The text of kernel_env.sh for an environment mapping."""
    lines = ["# captured from the Colab kernel by scripts/colab/capture_env.py"]
    for key in sorted(environ):
        if key in EXACT or key.startswith(PREFIXES):
            lines.append(f"export {key}={shlex.quote(environ[key])}")
    return "\n".join(lines) + "\n"


def main() -> str:
    ctl = Path(os.environ.get("GENREC_CTL", "/content/genrec_ctl"))
    ctl.mkdir(parents=True, exist_ok=True)
    path = ctl / "kernel_env.sh"
    tmp = ctl / "kernel_env.sh.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(render(os.environ))
    os.replace(tmp, path)
    path.chmod(0o600)
    print(f"wrote {path}")
    return str(path)


if __name__ == "__main__":
    main()
