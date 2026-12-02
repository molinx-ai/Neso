"""Plugin registration, option validation and package assembly for inference."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

from harness import plugin_build
from . import bundle_seal

ROOT = Path(__file__).resolve().parents[4]
REGISTRY = ROOT / 'harness/marketplace.json'
PLUGIN_ROOT = ROOT / 'harness/plugins'
BASE_INPUTS = frozenset({'observation.rgb.v1', 'robot.state.v1', 'task.context.v1'})
DEPTH_INPUTS = frozenset({'observation.depth.v1'})
CALIBRATION_INPUTS = frozenset({'observation.calibration.v1'})


def registered(name, root=None):
    directory, settings, native = plugin_build.registered(name, root, registry=REGISTRY)
    if settings.get('kind') != 'capability':
        raise ValueError('Unknown registered plugin adapter: ' + name)
    return directory, settings, native


@dataclass(frozen=True)
class Capability:
    id: str
    directory: Path
    data: dict

    @property
    def requires(self): return frozenset(self.data['requires'])
    @property
    def skills(self): return tuple(self.data['skills'])
    @property
    def needs_depth(self): return bool(self.requires & DEPTH_INPUTS)
    def summary(self):
        return {key: self.data[key] for key in ('id', 'version', 'description', 'requires', 'provides', 'tools', 'skills')}


def read_capability(name, root=None):
    directory, settings, native = registered(name, root)
    if settings['kind'] != 'capability':
        raise ValueError('Not a registered robot capability: ' + name)
    data = {**settings, 'id': name, 'version': native['version'], 'description': native.get('description', '')}
    for field in ('requires', 'provides', 'tools', 'skills', 'environments'):
        value = data[field]
        if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value) or len(value) != len(set(value)):
            raise ValueError('Invalid registered capability ' + field)
    if not data['requires'] or not set(data['requires']) <= BASE_INPUTS | DEPTH_INPUTS | CALIBRATION_INPUTS:
        raise ValueError('Unknown required observation contract')
    if type(data.get('native_presentation', False)) is not bool:
        raise ValueError('native_presentation must be boolean')
    if type(data.get('validates_arguments', False)) is not bool:
        raise ValueError('validates_arguments must be boolean')
    for name in [data['module'] + '/__init__.py', data['module'] + '/plugin.py', *data['skills']]:
        path = directory / name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink() or not path.is_file():
            raise ValueError('Missing or unsafe registered capability file: ' + name)
    return Capability(data['id'], directory, data)


def selection(ids, root=None):
    if not isinstance(ids, (list, tuple)) or any(not isinstance(name, str) for name in ids) or len(ids) != len(set(ids)):
        raise ValueError('plugins must be a list of unique capability IDs')
    if len(ids) > 1 and set(ids) != {'rgbd-grounding', 'triangulation'}:
        raise ValueError('Only the RGBD and triangulation capability pair may be combined')
    return [read_capability(name, root) for name in ids]


def native_hook_paths(manifest):
    paths = manifest.get('hooks', [])
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list):
        raise ValueError('Native hooks must declare package-relative paths')
    paths = [plugin_build.relative_path(path).as_posix() for path in paths]
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate native hook path')
    return paths


def adapter_path(configured):
    root = Path(__file__).resolve().parent
    path = root / configured
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('Unsafe registry adapter path')
    return path


def options_for(ids, options=None, *, root=None, tool_timeout=None):
    if not isinstance(options or {}, dict):
        raise ValueError('plugin_options must be an object')
    result = deepcopy(options or {})
    if set(result) - set(ids):
        raise ValueError('Options refer to a disabled module')
    for cap in selection(ids, root):
        cfg = result.setdefault(cap.id, {})
        if not isinstance(cfg, dict):
            raise ValueError('Module options must be an object: ' + cap.id)
        configured = cap.data.get('configure')
        if configured is False and cfg:
            raise ValueError(f'{cap.id} has no module options; use its tool parameters')
        if configured:
            path = adapter_path(configured)
            name = '_robot_config_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result[cap.id] = module.configure(cfg, tool_timeout=tool_timeout)
    return result


def assemble_plugin(directory, destination):
    """Package the original native plugin with its registered dependencies and seal."""
    plugin_build.assemble(directory, destination, registry=REGISTRY)
    shutil.copyfile(Path(bundle_seal.__file__), destination / 'seal.py')
    bundle_seal.seal(destination)


def assemble_capabilities(capabilities, destination):
    """Install both original capability modules behind one robot MCP connection."""
    if len(capabilities) == 1:
        return assemble_plugin(capabilities[0].directory, destination)
    ids = [cap.id for cap in capabilities]
    if len(ids) != 2 or set(ids) != {'rgbd-grounding', 'triangulation'}:
        raise ValueError('Only the RGBD and triangulation capability pair may be combined')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError('Plugin destination must be empty')
    sources, hooks = {}, []
    for capability in capabilities:
        native = json.loads((capability.directory / '.codex-plugin/plugin.json').read_text())
        # Codex discovers plugin hooks only from explicit relative paths.
        hooks.extend("./" + path for path in native_hook_paths(native))
        for name, source in plugin_build.package_sources(capability.directory, registry=REGISTRY).items():
            if name == '.codex-plugin/plugin.json':
                continue
            if name in sources and sources[name].read_bytes() != source.read_bytes():
                raise ValueError('Conflicting capability package path: ' + name)
            sources[name] = source
    plugin_build.copy_sources(sources, destination)
    manifest = {'name': 'rgbd-triangulation', 'version': '1.0.0',
                'description': 'RGBD and triangulation tools for the same RoboDojo observation.',
                'skills': './skills/', 'mcpServers': './.mcp.json', 'hooks': hooks}
    path = destination / '.codex-plugin/plugin.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copyfile(Path(bundle_seal.__file__), destination / 'seal.py')
    bundle_seal.seal(destination)
