"""Register trust for the exact installed hooks selected for one sandbox.

Run inside the private Codex home, never against a developer's user settings.
No models, robots or tools are invoked by the app-server registration handshake.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shlex

EVENTS = {"PreCompact": "preCompact", "PostCompact": "postCompact", "SessionStart": "sessionStart"}


def compaction_hook_config(cwd, limit):
    if type(limit) is not int or limit < -1:
        raise ValueError("Harness compaction limit must be -1 or nonnegative")
    command = "python3 /tmp/slime-codex-compaction.py " + shlex.quote(str(cwd) + "/.harness") + f" {limit} json"
    return {"hooks": {event: [{"hooks": [{"type": "command", "command": command, "timeout": 10}]}]
                      for event in ("PreCompact", "PostCompact")}}


def compaction_hooks(home, cwd, limit):
    """Review the exact limiter written by CodexHarness into this private home.

    Do not discover or trust arbitrary user hooks. Any upstream change to the
    generated definition must be reviewed before enabling session plugins.
    """
    source = Path(home) / "hooks.json"
    if source.is_symlink() or not source.is_file():
        raise ValueError("Generated harness compaction hooks are missing or symlinked")
    expected = compaction_hook_config(cwd, limit)
    if json.loads(source.read_text()) != expected:
        raise ValueError("Generated harness compaction hooks differ from the reviewed definition")
    return [{"source": str(source), "event": event, "command": groups[0]["hooks"][0]["command"]}
            for event, groups in expected["hooks"].items()]


def binding_key(binding, *, native=False):
    event = binding["eventName"] if native else EVENTS[binding["event"]]
    return (event, binding["command"], binding.get("matcher") or "", binding.get("additionalContextLimit"))


def reviewed_hooks(hooks, expected):
    sources = {str(Path(x["source"]).resolve()) for x in expected}
    selected = [h for h in hooks if str(Path(h["sourcePath"]).resolve()) in sources]
    actual = sorted(binding_key(h, native=True) for h in selected)
    intended = sorted(binding_key(h) for h in expected)
    if actual != intended:
        raise ValueError("Native hook discovery differs from the selected plugin bindings")
    for hook in selected:
        if (hook.get("handlerType") != "command" or not hook.get("enabled")
                or not hook.get("currentHash", "").startswith("sha256:")):
            raise ValueError("Selected native hook is disabled or unreviewed")
    return selected


async def trust_hooks(codex, cwd, expected, *, harness_compaction_limit=None):
    if not expected and harness_compaction_limit is None:
        raise ValueError("No reviewed hook definitions supplied")
    home = Path(os.environ["CODEX_HOME"]).resolve()
    for item in expected:
        source = Path(item["source"]).resolve()
        if not source.is_relative_to(home / "plugins/cache"):
            raise ValueError("Hook source must belong to the sandbox's installed plugin cache")
    expected = list(expected)
    if harness_compaction_limit is not None:
        expected.extend(compaction_hooks(home, cwd, harness_compaction_limit))

    async def session(write):
        process = await asyncio.create_subprocess_exec(
            codex, "app-server", "--stdio", cwd=cwd,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=4 * 1024 * 1024)
        errors = asyncio.create_task(process.stderr.read())
        sequence = 0

        async def rpc(method, params):
            nonlocal sequence
            sequence += 1
            process.stdin.write((json.dumps({"id": sequence, "method": method, "params": params}) + "\n").encode())
            await process.stdin.drain()
            while line := await asyncio.wait_for(process.stdout.readline(), 20):
                response = json.loads(line)
                if response.get("id") == sequence:
                    if "error" in response:
                        raise RuntimeError("Native hook registration failed: " + json.dumps(response["error"]))
                    return response["result"]
            raise RuntimeError("Native hook registration server exited")

        try:
            await rpc("initialize", {"clientInfo": {"name": "slime-session-plugins", "version": "1"},
                                     "capabilities": {"experimentalApi": True}})
            process.stdin.write(b'{"method":"initialized"}\n')
            await process.stdin.drain()
            listing = await rpc("hooks/list", {"cwds": [cwd]})
            hooks = reviewed_hooks([h for group in listing["data"] for h in group["hooks"]], expected)
            for hook in hooks:
                if write:
                    await rpc("config/value/write", {
                        "keyPath": "hooks.state." + json.dumps(hook["key"]) + ".trusted_hash",
                        "value": hook["currentHash"], "mergeStrategy": "replace"})
                elif hook.get("trustStatus") != "trusted":
                    raise ValueError("Native hook trust did not persist")
            return [{"event": h["eventName"], "hash": h["currentHash"]} for h in hooks]
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 5)
                except TimeoutError:
                    process.kill()
                    await process.wait()
            await errors

    await session(True)
    return {"trusted": await session(False), "trust_bypass": False, "scope": "isolated Codex home"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--harness-compaction-limit", type=int)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(trust_hooks(args.codex, args.cwd, json.loads(args.expected),
        harness_compaction_limit=args.harness_compaction_limit))))
