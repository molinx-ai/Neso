"""Standalone Codex MCP entrypoint for the installed robot capability package."""
import argparse
import json
import asyncio
import importlib.metadata
import os
from pathlib import Path
import sys


def check_dependencies(root):
    if sys.version_info[:2]!=(3,12):raise ValueError('Native capability runtime requires Python 3.12')
    for line in (root/'requirements.lock').read_text().splitlines():
        if line and not line.startswith('#'):
            name,version=line.split('==')
            if importlib.metadata.version(name)!=version:raise ValueError('Runtime dependency mismatch: '+name)


def resolve_config(filename):
    from robot_common_runtime.config import validate
    from robot_common_runtime.private import read_private

    home = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    path = Path(filename) if filename else home / 'robot/robot-capabilities.json'
    validate(read_private(path))
    return str(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config');p.add_argument('--check',action='store_true');p.add_argument('--expect-runtime-sha',help=argparse.SUPPRESS)
    p.add_argument('--native-worker',action='store_true',help=argparse.SUPPRESS)
    for n in ('owner-fd','stdio-closed-fd','launcher-pid'):p.add_argument('--'+n,type=int,help=argparse.SUPPRESS)
    p.add_argument('--session-id',help=argparse.SUPPRESS)
    args=p.parse_args();root=Path(__file__).resolve().parent;sys.path.insert(0,str(root))
    from robot_common_runtime.private import runtime_digest
    identity=runtime_digest(root)
    if args.expect_runtime_sha and args.expect_runtime_sha!=identity:raise ValueError('Native bundle identity mismatch')
    check_dependencies(root)
    if args.check:
        print(json.dumps({'runtime_sha256':identity,'modules':sorted(path.parent.name for path in (root/'modules').glob('*/plugin.py'))}))
        return
    args.config=resolve_config(args.config)
    if args.native_worker:
        if any(x is None for x in (args.owner_fd,args.stdio_closed_fd,args.launcher_pid,args.session_id)):p.error('Native worker requires ownership pipes')
        from robot_common_runtime.stdio import run
        asyncio.run(run(args.config,owner_fd=args.owner_fd,launcher_pid=args.launcher_pid,stdio_closed_fd=args.stdio_closed_fd,session_id=args.session_id))
    else:
        if any(x is not None for x in (args.owner_fd,args.stdio_closed_fd,args.launcher_pid,args.session_id)):p.error('Internal worker arguments require --native-worker')
        from robot_common_runtime.lifecycle import run_owned
        raise SystemExit(run_owned(args.config,runtime_sha256=identity))
if __name__=='__main__':main()
