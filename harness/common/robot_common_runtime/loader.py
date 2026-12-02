"""Load capability packages into independent namespaces; never global `runtime`."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import types
from . import contracts


def load_factory(folder):
    # Stable SDK import in both source checkouts and assembled native bundles.
    # Module packages do not import the trainer or another capability's runtime.
    sys.modules.setdefault('robot_plugin_sdk',contracts)
    folder=Path(folder).resolve()
    parent='_robot_modules_'+hashlib.sha256(str(folder.parent).encode()).hexdigest()[:16]
    if parent not in sys.modules:
        module=types.ModuleType(parent);module.__path__=[str(folder.parent)];sys.modules[parent]=module
    name=parent+'.'+folder.name.replace('-','_')
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,folder/'__init__.py',submodule_search_locations=[str(folder)])
        if spec is None:raise ValueError('Capability package cannot be loaded')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    entry=name+'.plugin'
    if entry not in sys.modules:
        spec=importlib.util.spec_from_file_location(entry,folder/'plugin.py')
        module=importlib.util.module_from_spec(spec);sys.modules[entry]=module;spec.loader.exec_module(module)
    return sys.modules[entry].Plugin


def manifests(root,ids):
    found={}
    for path in sorted(Path(root).glob('*/plugin.py')):
        data=load_factory(path.parent).capability
        if data['id'] in found:raise ValueError('Duplicate installed capability ID')
        found[data['id']]=(path.parent,data)
    missing=set(ids)-found.keys()
    if missing:raise ValueError('Enabled capability not in the installed bundle: '+str(missing))
    return [found[x] for x in sorted(ids)]
