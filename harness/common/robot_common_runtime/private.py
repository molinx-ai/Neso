"""Private runtime configuration and receipts; standard-library only."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid



def read_private(path, *, max_bytes=65536):
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= max_bytes):
            raise ValueError('Runtime descriptor must be a private owned regular file, <=64KiB')
        data = json.loads(source.read())
    if not isinstance(data, dict):
        raise ValueError('Expected a JSON configuration object')
    return data


def write_private(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_digest(root):
    """Identify installed runtime files without requiring a framework-generated manifest."""
    root = Path(root)
    generated = {'runtime_manifest.json', 'package_receipt.json', '.agents/plugins/marketplace.json'}
    files = {}
    for path in sorted(root.rglob('*')):
        if any(part in {'__pycache__', '.git', '.venv', '.ipynb_checkpoints'} for part in path.parts):
            continue
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError('Installed plugin contains a symlink: ' + name)
        if path.is_file() and path.suffix not in {'.pyc', '.pyo'} and name not in generated:
            files[name] = digest(path)
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
