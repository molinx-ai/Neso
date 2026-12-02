"""Serve one configured robot environment over MCP, independently of training.

Usage: python -m tools.run_mcp_server --config /path/to/robot.mcp.json
See README.md for complete LIBERO and RoboDojo configuration examples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import signal
from contextlib import asynccontextmanager
from pathlib import Path

from neso.environments.config import ENVIRONMENTS, validate_task


@asynccontextmanager
async def _service(task, *, bind_host, public_host, port, token, simulator_python):
    from neso.environments.worker import EnvironmentWorker

    episode_id = secrets.token_hex(16)
    worker = EnvironmentWorker(task, episode_id, bind_host=bind_host, public_host=public_host,
                               simulator_python=simulator_python)
    try:
        endpoint = await worker.start_service(port=port, token=token)
        yield endpoint["mcp_url"], worker._check_running
    finally:
        await worker.close()


async def serve(configuration, *, bind_host="127.0.0.1", public_host=None, port=18002,
                token=None, simulator_python=None):
    task = validate_task(configuration, local_mcp=True)
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    token = token or secrets.token_urlsafe(32)
    public_host = public_host or ("127.0.0.1" if bind_host == "0.0.0.0" else bind_host)
    async with _service(task, bind_host=bind_host, public_host=public_host, port=port, token=token,
                        simulator_python=simulator_python) as (url, check_running):
        # This object can be copied directly into an MCP client's configuration.
        print(json.dumps({"mcpServers": {"robot": {
            "url": url, "headers": {"Authorization": f"Bearer {token}"},
        }}}), flush=True)
        while True:
            check_running()
            await asyncio.sleep(1)


async def _run(configuration, **options):
    loop = asyncio.get_running_loop()
    owner = asyncio.current_task()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, owner.cancel)
    try:
        await serve(configuration, **options)
    except asyncio.CancelledError:
        pass
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="JSON with environment, init_kwargs and reset_kwargs")
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--public-host", help="Client-visible hostname/IP; useful with --bind-host 0.0.0.0")
    parser.add_argument("--port", type=int, default=18002, help="HTTP port; 0 selects a free port (default: %(default)s)")
    parser.add_argument("--simulator-python", help="Simulator interpreter; defaults to <BACKEND>_PY_EXECUTABLE or this Python")
    args = parser.parse_args()
    try:
        configuration = validate_task(json.loads(args.config.read_text(encoding="utf-8")), local_mcp=True)
        if not 0 <= args.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        environment = configuration["environment"]
        simulator_python = args.simulator_python
        simulator_python = simulator_python or os.environ.get(f"{environment.upper()}_PY_EXECUTABLE")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        asyncio.run(_run(configuration, bind_host=args.bind_host, public_host=args.public_host, port=args.port,
                         token=os.environ.get("ROBOT_MCP_TOKEN"), simulator_python=simulator_python))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{ENVIRONMENTS[environment]} MCP startup/service failed: {exc}\n")


if __name__ == "__main__":
    main()
