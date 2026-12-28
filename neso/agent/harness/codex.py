"""Run one local Codex CLI in a private home and workspace."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import sys

from .pipelines import get_pipeline
from .plugins.registry import assemble_capabilities, native_hook_paths, selection


async def command(argv, *, cwd, env, timeout=120):
    process = await asyncio.create_subprocess_exec(
        *map(str, argv), cwd=cwd, env=env, start_new_session=True,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
        if process.returncode:
            raise RuntimeError(f"{argv[0]} exited {process.returncode}: {stderr.decode(errors='replace')[-2000:]}")
        return stdout.decode()
    finally:
        await stop_process(process)


async def stop_process(process):
    # Also stop plugin descendants after the CLI itself has exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), 5)
    except TimeoutError:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


def write_private(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(value)


class RobotCodexHarness:
    def __init__(self, *, codex="codex", model="Neso", adapter_url=None,
                 auth_file=None, context_length=65536, tool_timeout=300, reasoning_effort=None):
        self.codex = str(Path(shutil.which(codex) or codex).resolve())
        if not Path(self.codex).is_file():
            raise ValueError(f"Codex CLI not found: {codex}")
        self.model, self.adapter_url, self.auth_file = model, adapter_url, auth_file
        self.context_length, self.tool_timeout = context_length, tool_timeout
        self.reasoning_effort = reasoning_effort

    @asynccontextmanager
    async def adapter_session(self, *, evaluation=None):
        """Own one adapter session for the complete rollout, including failed startup."""
        if not self.adapter_url:
            yield None
            return
        import aiohttp

        url = self.adapter_url.rstrip("/").removesuffix("/v1") + "/neso/rollout-sessions"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as client:
            async def register():
                async with client.post(url, json={"evaluation": evaluation} if evaluation else {}) as response:
                    if response.status >= 400:
                        raise ValueError(f"Adapter rejected rollout session ({response.status}): {await response.text()}")
                    response.raise_for_status()
                    return (await response.json())["session_id"]

            sid = None
            registration = asyncio.create_task(register())
            try:
                try:
                    sid = await asyncio.shield(registration)
                except asyncio.CancelledError:
                    # Registration may already have allocated a server session.
                    sid = await registration
                    raise
                yield sid
            finally:
                if sid is not None:
                    async def close():
                        async with client.delete(url + "/" + sid,
                                                 headers={"Authorization": "Bearer " + sid}) as response:
                            response.raise_for_status()

                    cleanup = asyncio.create_task(close())
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        await cleanup
                        raise

    async def prepare(self, directory, endpoint, *, pipeline="raw", instruction="",
                      adapter_session=None, robodojo_evaluation=False, libero_evaluation=False):
        directory = Path(directory).resolve()
        home, workdir = directory / "codex-home", directory / "workspace"
        home.mkdir(mode=0o700)
        workdir.mkdir()
        env = {**os.environ, "CODEX_HOME": str(home), "PYTHONNOUSERSITE": "1"}
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        if self.auth_file:
            write_private(home / "auth.json", Path(self.auth_file).expanduser().read_text())
        settings = [f"model = {json.dumps(self.model)}", 'approval_policy = "never"',
                    'sandbox_mode = "read-only"', 'web_search = "disabled"']
        effort = self.reasoning_effort or ("medium" if libero_evaluation or robodojo_evaluation else None)
        if effort is not None:
            settings.append(f"model_reasoning_effort = {json.dumps(effort)}")
        if self.adapter_url:
            settings += ['model_provider = "molinx"', f"model_context_window = {self.context_length}",
                         f"model_auto_compact_token_limit = {int(self.context_length * .875)}",
                         '[model_providers.molinx]', 'name = "MolinX"',
                         f'base_url = {json.dumps(self.adapter_url.rstrip("/").removesuffix("/v1") + "/v1")}',
                         f'experimental_bearer_token = {json.dumps(adapter_session or "neso-local")}',
                         'wire_api = "responses"', 'supports_websockets = true', 'requires_openai_auth = false']
        if libero_evaluation:
            settings += ['[features]', 'multi_agent = false']
        plugins = [pipeline] if pipeline != "raw" else []
        if plugins:
            settings += ([] if libero_evaluation else ['[features]']) + ['plugins = true', 'remote_plugin = false']
        if pipeline == "raw":
            settings += ['[mcp_servers.robot]', f'url = {json.dumps(endpoint["mcp_url"])}',
                         'required = true', 'startup_timeout_sec = 120', f'tool_timeout_sec = {self.tool_timeout}',
                         'default_tools_approval_mode = "approve"', '[mcp_servers.robot.http_headers]',
                         f'Authorization = {json.dumps("Bearer " + endpoint["mcp_token"])}']
        write_private(home / "config.toml", "\n".join(settings) + "\n")
        expected_hooks, installs = [], []
        for name in plugins:
            modules = get_pipeline(pipeline).modules
            bundle = directory / "plugins" / name
            assemble_capabilities(selection(modules), bundle)
            manifest = json.loads((bundle / ".codex-plugin/plugin.json").read_text())
            receipt = json.loads((bundle / "package_receipt.json").read_text())
            await command([self.codex, "plugin", "marketplace", "add", bundle, "--json"], cwd=workdir, env=env)
            result = json.loads(await command([self.codex, "plugin", "add", receipt["selector"], "--json"],
                                              cwd=workdir, env=env))
            installed = Path(result["installedPath"]).resolve()
            if not installed.is_relative_to(home / "plugins/cache"):
                raise RuntimeError("Codex installed plugin outside the isolated home")
            await command([sys.executable, installed / "seal.py", "--check"], cwd=workdir, env=env)
            installs.append({"name": name, "runtime_sha256": receipt["runtime_sha256"]})
            for rel in native_hook_paths(manifest):
                source_path = installed / rel
                for event, groups in json.loads(source_path.read_text())["hooks"].items():
                    for group in groups:
                        for binding in group["hooks"]:
                            binding = dict(binding)
                            binding["command"] = binding["command"].replace("${PLUGIN_ROOT}", str(installed)).replace(
                                "${CLAUDE_PLUGIN_ROOT}", str(installed))
                            expected_hooks.append({"source": str(source_path), "event": event,
                                                   "matcher": group.get("matcher"), **binding})
            if name == pipeline:
                descriptor = {"schema": "robot-capabilities-v1", "pipeline": "robot-capabilities",
                              "state_dir": str(workdir / ".harness/robot-capabilities"),
                              "session_id": directory.name, "mcp_url": endpoint["mcp_url"],
                              "mcp_token": endpoint["mcp_token"], "modules": list(modules),
                              "options": {}, "task": {"instruction": instruction,
                                  **({"environment": "robodojo"} if robodojo_evaluation else {})},
                              "tool_timeout": self.tool_timeout}
                write_private(home / "robot/robot-capabilities.json", json.dumps(descriptor))
                with (home / "config.toml").open("a") as stream:
                    stream.write(f'\n[plugins.{json.dumps(receipt["selector"])}.mcp_servers.robot]\n'
                                 'enabled = true\ndefault_tools_approval_mode = "approve"\n'
                                 '\n[mcp_servers.robot]\n'
                                 f'command = {json.dumps(sys.executable)}\n'
                                 f'args = {json.dumps([str(installed / "launch.py"), "--config", str(home / "robot/robot-capabilities.json")])}\n'
                                 f'required = true\nstartup_timeout_sec = 120\ntool_timeout_sec = {self.tool_timeout}\n'
                                 'default_tools_approval_mode = "approve"\nenv_vars = ["CODEX_HOME"]\n')
        if expected_hooks:
            from .plugins import hook_trust
            await command([sys.executable, hook_trust.__file__, "--codex", self.codex, "--cwd", workdir,
                           "--expected", json.dumps(expected_hooks)], cwd=workdir, env=env)
        (directory / "plugins.json").write_text(json.dumps(installs, indent=2) + "\n")
        return home, workdir, env

    async def run(self, directory, endpoint, prompt, *, pipeline="raw", timeout=None,
                  robodojo_evaluation=False, libero_evaluation=False, stop_event=None):
        try:
            evaluation = "libero" if libero_evaluation else "robodojo" if robodojo_evaluation else None
            async with self.adapter_session(evaluation=evaluation) as sid:
                home, workdir, env = await self.prepare(directory, endpoint, pipeline=pipeline,
                                                       instruction=prompt,
                                                       adapter_session=sid, robodojo_evaluation=robodojo_evaluation,
                                                       libero_evaluation=libero_evaluation)
                launch = [self.codex, "exec", "--skip-git-repo-check", "--json", prompt]
                if robodojo_evaluation or libero_evaluation:
                    launch.extend(["--disable", "shell_tool"])
                with (Path(directory) / "codex.jsonl").open("wb") as stdout, \
                        (Path(directory) / "codex.stderr.log").open("wb") as stderr:
                    process = await asyncio.create_subprocess_exec(
                        *launch,
                        cwd=workdir, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                    try:
                        if stop_event is not None:
                            exited = asyncio.create_task(process.wait())
                            stopped = asyncio.create_task(stop_event.wait())
                            try:
                                done, _ = await asyncio.wait((exited, stopped), timeout=timeout,
                                                             return_when=asyncio.FIRST_COMPLETED)
                                if stop_event.is_set():
                                    return None
                                if exited in done:
                                    return exited.result()
                                raise TimeoutError("Codex episode timed out")
                            finally:
                                exited.cancel()
                                stopped.cancel()
                                await asyncio.gather(exited, stopped, return_exceptions=True)
                        return await asyncio.wait_for(process.wait(), timeout)
                    finally:
                        await stop_process(process)
        finally:
            # Tokens and any explicitly supplied login are ephemeral, not results.
            home = Path(directory) / "codex-home"
            if home.exists():
                shutil.rmtree(home)
