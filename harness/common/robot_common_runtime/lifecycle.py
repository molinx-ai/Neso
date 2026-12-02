"""Plugin-owned worker launch; the rollout host never starts this process."""
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import uuid

from .config import read_private, validate


def run_owned(filename, *, mcp_url=None, runtime_sha256):
    """Native MCP entrypoint owns a private worker, using the same installed package.

    The worker gets the original native stdio pipes, a parent-liveness pipe, and
    a completion pipe. On native termination the entrypoint exits promptly;
    the detached worker drains accepted calls and publishes its private report.
    """
    data = validate(read_private(filename), mcp_url=mcp_url)
    sid = data.get('session_id') or 'app-' + uuid.uuid4().hex
    state = Path(data['state_dir']) if data.get('session_id') else Path(data['state_dir']) / sid
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    root = Path(__file__).resolve().parents[1]
    owner_read, owner_write = os.pipe()
    closed_read, closed_write = os.pipe()
    process = None
    previous = {}

    def disconnect(signum=None, frame=None):
        nonlocal owner_write
        if owner_write is not None:
            os.close(owner_write)
            owner_write = None
        if signum is not None:
            # Do not wait for export while Codex is waiting for this entrypoint.
            raise SystemExit(0)

    try:
        command = [sys.executable, '-B', str(root / 'launch.py'), '--config', str(filename),
                   '--expect-runtime-sha', runtime_sha256,
                   '--native-worker', '--owner-fd', str(owner_read),
                   '--stdio-closed-fd', str(closed_write), '--launcher-pid', str(os.getpid()),
                   '--session-id', sid]
        if mcp_url is not None:
            command += ['--mcp-url', mcp_url]
        # Each attempted entrypoint gets its own stderr file. A rejected duplicate
        # never overwrites the first worker's final report or execution identity.
        with (state / ('stdio-worker-' + str(os.getpid()) + '.log')).open('xb') as log:
            os.chmod(log.name, 0o600)
            process = subprocess.Popen(command, stdin=sys.stdin, stdout=sys.stdout, stderr=log,
                pass_fds=(owner_read, closed_write), start_new_session=True)
        os.close(owner_read); owner_read = None
        os.close(closed_write); closed_write = None
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, disconnect)
        while True:
            ready, _, _ = select.select([closed_read], [], [], .1)
            if ready:
                message = os.read(closed_read, 1)
                if message == b'C':
                    # MCP stdio is closed. Slow private finalization belongs to
                    # the worker; the host may now only wait for final.json.
                    return 0
                return process.wait()
            status = process.poll()
            if status is not None:
                return status
    finally:
        disconnect()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for fd in (owner_read, closed_read, closed_write):
            if fd is not None:
                os.close(fd)
