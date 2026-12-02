"""Build self-contained native Codex plugins using only the standard library."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'harness/marketplace.json'
GENERATED = {'runtime_manifest.json', 'package_receipt.json', '.agents/plugins/marketplace.json'}
IGNORED = {'__pycache__', '.git', '.venv', '.ipynb_checkpoints'}


def entries(registry=REGISTRY):
    values = json.loads(Path(registry).read_text())['plugins']
    names = [entry['name'] for entry in values]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate plugin ID in the registry')
    return {entry['name']: entry for entry in values}


def relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('Expected a nonempty relative package path')
    path = Path(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Unsafe package path: ' + value)
    return path


def registered(name, root=None, *, registry=REGISTRY):
    entry = entries(registry).get(name)
    if entry is None:
        raise ValueError('Unknown registered plugin: ' + str(name))
    relative = relative_path(entry['source']['path'])
    if entry['source']['source'] != 'local':
        raise ValueError('Plugin registry source must be local')
    directory = Path(root) / relative.relative_to('harness/plugins') if root is not None else ROOT / relative
    # Reject symlinks in the declared source path as well as inside the package.
    base = Path(root) if root is not None else ROOT
    for part in directory.relative_to(base).parts:
        base = base / part
        if base.is_symlink():
            raise ValueError('Plugin source symlinks are not allowed: ' + str(base))
    native = json.loads((directory / '.codex-plugin/plugin.json').read_text())
    if native.get('name') != name or not isinstance(native.get('version'), str):
        raise ValueError('Registered/native plugin identity mismatch: ' + name)
    return directory, entry['extensions']['neso'], native


def file_sources(directory):
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError('Plugin symlinks are not allowed: ' + str(directory))
    files = {}
    for path in sorted(directory.rglob('*')):
        name = path.relative_to(directory)
        if any(part in IGNORED for part in name.parts):
            continue
        if path.is_symlink():
            raise ValueError('Plugin symlinks are not allowed: ' + name.as_posix())
        if path.is_file() and path.suffix not in {'.pyc', '.pyo'} and name.as_posix() not in GENERATED:
            files[name.as_posix()] = path
    return files


def package_sources(directory, *, registry=REGISTRY):
    """Map installed paths to their single maintained source, including dependencies."""
    directory = Path(directory)
    native = json.loads((directory / '.codex-plugin/plugin.json').read_text())
    _, settings, _ = registered(native['name'], registry=registry)
    files = file_sources(directory)
    includes = settings.get('package', {}).get('include', {})
    if not isinstance(includes, dict):
        raise ValueError('Package include must map source paths to installed paths')
    for source, destination in includes.items():
        source, destination = relative_path(source), relative_path(destination)
        path = ROOT
        for part in source.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError('Package include symlinks are not allowed: ' + str(path))
        if path.is_dir():
            added = {(destination / name).as_posix(): file for name, file in file_sources(path).items()}
        elif path.is_file():
            added = {destination.as_posix(): path}
        else:
            raise ValueError('Missing package include: ' + str(source))
        if not added:
            raise ValueError('Empty package include: ' + str(source))
        for name, file in added.items():
            if name in GENERATED:
                raise ValueError('Reserved generated package path: ' + name)
            if name in files:
                raise ValueError('Duplicate package path: ' + name)
            files[name] = file
    for name in files:
        if any(parent.as_posix() in files for parent in Path(name).parents if parent != Path('.')):
            raise ValueError('Package file/directory collision: ' + name)
    return files


def copy_sources(sources, destination):
    """Copy source files without overwriting existing package files."""
    destination = Path(destination)
    for name, source in sorted(sources.items()):
        target = destination / relative_path(name)
        if target.exists() or target.is_symlink():
            raise ValueError('Duplicate package path: ' + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target, follow_symlinks=False)
        if target.is_symlink():
            raise ValueError('Plugin symlinks are not allowed: ' + name)


def assemble(directory, destination, *, registry=REGISTRY):
    sources = package_sources(directory, registry=registry)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError('Plugin destination must be empty')
    copy_sources(sources, destination)


def build_marketplace(destination, ids=None, *, registry=REGISTRY):
    """Publish complete native packages and a marketplace with no framework metadata."""
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError('Marketplace destination already exists: ' + str(destination))
    catalog = json.loads(Path(registry).read_text())
    registered_entries = entries(registry)
    names = list(registered_entries) if ids is None else list(ids)
    if not names or len(names) != len(set(names)):
        raise ValueError('Select one or more unique plugin IDs')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.codex-plugins-', dir=destination.parent) as folder:
        output = Path(folder) / 'marketplace'
        output.mkdir()
        plugins = []
        for name in names:
            directory, _, _ = registered(name, registry=registry)
            relative_path(name)
            assemble(directory, output / 'plugins' / name, registry=registry)
            entry = {key: value for key, value in registered_entries[name].items() if key != 'extensions'}
            entry['source'] = {'source': 'local', 'path': './plugins/' + name}
            plugins.append(entry)
        catalog['plugins'] = plugins
        manifest = output / '.agents/plugins/marketplace.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(catalog, indent=2) + '\n')
        output.rename(destination)
    return destination
