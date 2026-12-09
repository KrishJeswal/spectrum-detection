import os
import tempfile
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    # LF on every platform keeps sidecars byte-identical across OSes; fsync before the
    # rename so a sidecar (a completion marker) never survives a crash without its content.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
