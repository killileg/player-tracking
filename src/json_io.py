"""Write JSON atomically in the destination directory."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path, data, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
            stream.close()
            if exclusive:
                path.hardlink_to(temporary)
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
