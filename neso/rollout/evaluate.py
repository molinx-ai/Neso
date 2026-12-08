"""Evaluate fixed JSONL tasks using Codex and isolated simulator MCP services."""

from __future__ import annotations

import asyncio
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

from ..agent.harness.pipelines import get_pipeline
from ..environments.config import validate_task
from . import LIBERO_MAX_ACTIONS, evaluation_model_settings


def load_tasks(path, pipeline=None, *, seed=1234):
    tasks = []
    templates = json.loads((Path(__file__).resolve().parents[2] / "configs/prompt_templates.json").read_text())
    if not isinstance(templates, list) or not templates or not all(isinstance(t, str) for t in templates):
        raise ValueError("Robot evaluation requires a nonempty list of task-prompt templates")
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            prompt = row["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt must be nonempty text")
            metadata = row.get("metadata", {})
            profile = get_pipeline(pipeline or metadata.get("pipeline") or "raw")
            task = profile.configure_task(validate_task(metadata["robot"]))
            if task["environment"] == "robodojo":
                task["init_kwargs"]["evaluation"] = True
            if task["environment"] == "libero":
                task["max_actions"] = LIBERO_MAX_ACTIONS
            # Both environments use SlimeRobot's task wrapper; repeats share it.
            identity = json.dumps([seed, len(tasks), prompt], ensure_ascii=False).encode("utf-8")
            template = templates[int.from_bytes(hashlib.sha256(identity).digest()[:8], "big") % len(templates)]
            prompt = template.format(task=prompt)
            tasks.append({"prompt": prompt, "task": task, "pipeline": profile.name, "line": line_number})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not tasks:
        raise ValueError("The evaluation dataset is empty")
    return tasks


def summarize(results):
    groups = defaultdict(list)
    for result in results:
        task = result["task"]
        groups[(task["environment"], str(task["init_kwargs"].get("suite", "")),
                str(task["init_kwargs"]["task"]), result["pipeline"])].append(result)

    def counts(rows):
        successes = sum(row["status"] == "completed" and row.get("task_success") is True for row in rows)
        result = {"episodes": len(rows), "completed": sum(row["status"] == "completed" for row in rows),
                  "errors": sum(row["status"] != "completed" for row in rows), "successes": successes,
                  "success_rate": successes / len(rows) if rows else None}
        dojo = [row for row in rows if row["task"]["environment"] == "robodojo"]
        if dojo:
            scores = [row["robodojo_score"] for row in dojo if row.get("robodojo_score") is not None]
            result.update(robodojo_score_count=len(scores), robodojo_score_missing=len(dojo) - len(scores),
                          robodojo_score_mean=sum(scores) / len(scores) if scores else None)
        return result

    return {**counts(results), "groups": [dict(environment=key[0], suite=key[1], task=key[2], pipeline=key[3],
                                                **counts(rows)) for key, rows in sorted(groups.items())]}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def robodojo_score(outcome):
    verdict = outcome.get("terminal_verdict") or {}
    if (outcome.get("environment") != "robodojo" or verdict.get("terminal") is not True or
            verdict.get("source") != "RoboDojo RewardManager.get_reward(final_check=True)"):
        return None
    success = verdict.get("task_success")
    if type(success) is not bool or outcome.get("task_success") is not success:
        return None
    if success:
        return 100.0
    score = (verdict.get("evidence") or {}).get("native_score")
    return float(score) if type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 100 else None


async def evaluate_episode(item, directory, harness, *, simulator_python=None, timeout=None,
                           worker_factory=None):
    if worker_factory is None:
        from ..environments.worker import EnvironmentWorker
        worker_factory = EnvironmentWorker
    directory.mkdir()
    write_json(directory / "task.json", item)
    profile = get_pipeline(item["pipeline"])
    worker = worker_factory(item["task"], directory.name, bind_host="127.0.0.1", public_host="127.0.0.1",
                            simulator_python=simulator_python, simulator_env_vars=dict(profile.mcp.env_vars))
    result = {**item, "episode_id": directory.name, "status": "error", "task_success": False}
    robodojo = item["task"]["environment"] == "robodojo"
    if robodojo:
        result["robodojo_score"] = None
    started = time.monotonic()
    try:
        async with asyncio.timeout(timeout):
            endpoint = await worker.start_service()
            result["codex_exit_code"] = await harness.run(directory, endpoint, item["prompt"],
                pipeline=item["pipeline"], timeout=timeout,
                robodojo_evaluation=robodojo, libero_evaluation=not robodojo,
                stop_event=worker.episode_stopped)
            if result["codex_exit_code"] is None:
                result["termination_reason"] = worker.stop_reason
            outcome = await worker.finalize(include_process_rewards=True)
            write_json(directory / "outcome.json", outcome)
            result.update(task_success=bool(outcome["task_success"]),
                          ever_task_success=bool(outcome["ever_task_success"]),
                          num_moves=outcome["num_moves"], num_steps=outcome["num_steps"],
                          peak_progress=outcome["peak_progress"])
            if robodojo:
                result["robodojo_score"] = robodojo_score(outcome)
            if result["codex_exit_code"]:
                raise RuntimeError(f"Codex exited with status {result['codex_exit_code']}; see codex.stderr.log")
            result["status"] = "completed"
    except asyncio.CancelledError:
        result["status"], result["error"] = "cancelled", "Evaluation cancelled"
        raise
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await asyncio.shield(worker.close())
        except Exception as exc:
            result.update(status="error", cleanup_error=f"{type(exc).__name__}: {exc}")
        result["duration_seconds"] = time.monotonic() - started
        write_json(directory / "result.json", result)
    return result


async def run(args):
    from ..agent.harness.codex import RobotCodexHarness, command

    tasks = load_tasks(args.tasks, args.pipeline, seed=args.seed)
    environments = sorted({item["task"]["environment"] for item in tasks})
    harness = RobotCodexHarness(codex=args.codex, model=args.model, adapter_url=args.adapter_url,
                               auth_file=args.auth_file, context_length=args.context_length,
                               tool_timeout=args.tool_timeout, reasoning_effort=args.reasoning_effort)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    versions = {name: importlib.metadata.version(name) for name in ("mcp", "numpy", "scipy", "Pillow")}
    codex_version = await command([harness.codex, "--version"], cwd=output, env=os.environ)
    adapter_info = None
    if args.adapter_url:
        import aiohttp
        url = args.adapter_url.rstrip("/").removesuffix("/v1") + "/neso/info"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
            async with client.get(url, params={"evaluation": environments[0]}) as response:
                if response.status >= 400:
                    raise ValueError(f"Adapter preflight failed ({response.status}): {await response.text()}")
                response.raise_for_status()
                adapter_info = await response.json()
        if args.reasoning_effort is not None and args.reasoning_effort not in adapter_info["supported_reasoning_efforts"]:
            raise ValueError(f"Adapter does not support reasoning effort {args.reasoning_effort!r}; "
                             f"supported: {adapter_info['supported_reasoning_efforts']}")
        for environment in environments:
            settings = adapter_info.get(f"{environment}_evaluation") or {}
            if settings != evaluation_model_settings():
                raise ValueError(f"Adapter does not advertise the required {environment} evaluation defaults; restart the updated adapter")
    write_json(output / "manifest.json", {
        "schema": "neso-evaluation-v1", "dataset_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
        "python": sys.version, "packages": versions, "codex_version": codex_version.strip(),
        "model": args.model, "adapter_url": args.adapter_url, "pipeline_override": args.pipeline,
        "adapter": adapter_info, "reasoning_effort": args.reasoning_effort,
        "repeat": args.repeat, "concurrency": args.concurrency, "timeout": args.timeout,
        "tool_timeout": args.tool_timeout, "context_length": args.context_length,
        "seed": args.seed, "libero_max_actions": LIBERO_MAX_ACTIONS,
        "libero_model_settings": adapter_info["libero_evaluation"] if args.adapter_url and "libero" in environments else None,
        "robodojo_model_settings": adapter_info["robodojo_evaluation"] if args.adapter_url and "robodojo" in environments else None,
        "success_definition": "Final simulator task_success; CLI errors remain in the denominator",
    })
    semaphore, results = asyncio.Semaphore(args.concurrency), []

    async def one(index, repeat, item):
        async with semaphore:
            interpreter = args.simulator_python or os.environ.get(f'{item["task"]["environment"].upper()}_PY_EXECUTABLE')
            result = await evaluate_episode(item, output / f"episode-{index:05d}-r{repeat:03d}", harness,
                                            simulator_python=interpreter, timeout=args.timeout)
            results.append(result)
            with (output / "results.jsonl").open("a") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            write_json(output / "summary.json", summarize(results))
            print(json.dumps({"episode": result["episode_id"], "status": result["status"],
                              "task_success": result["task_success"]}), flush=True)

    async with asyncio.TaskGroup() as group:
        for index, item in enumerate(tasks):
            for repeat in range(args.repeat):
                group.create_task(one(index, repeat, item))
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2))
    return int(any(row["status"] != "completed" for row in results))
