"""Pack the built site into one file for a GitHub release. The same site gives the same file.

usage: uv run python demo/package.py [SITE] [OUTPUT]
"""

import hashlib
import sys
import tarfile
from pathlib import Path

site = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/demo-site")
output = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/demo-site.tar")
with tarfile.open(output, "w") as archive:
    for path in sorted(site.rglob("*")):
        if path.is_file():
            entry = tarfile.TarInfo(str(path.relative_to(site)))
            entry.size, entry.mode = path.stat().st_size, 0o644
            with path.open("rb") as file:
                archive.addfile(entry, file)
with output.open("rb") as file:
    print(f"{hashlib.file_digest(file, 'sha256').hexdigest()}  {output}")
