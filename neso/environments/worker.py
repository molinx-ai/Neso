"""MCP episode workers and their isolated native simulation processes.

Each worker owns one simulator subprocess. HTTP/MCP and native
simulator dependencies are loaded only where needed, so
this module also runs as the subprocess entrypoint in a simulator interpreter.
"""

from __future__ import annotations

# Adapted from MolinxScale tools/robot_mcp_server.py (Apache-2.0).

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import os
import secrets
import signal
import subprocess
import sys
import threading
from copy import deepcopy
from pathlib import Path

from .backends import build_backend
from .config import ENVIRONMENTS, environment_key, validate_task
from .mcp import build_mcp
from .mcp.metadata import public_environment_info
from .mcp.schemas import ACTION_TOOLS, INITIALIZATION_REQUIRED, observation_schema
from .outcome import Outcome

logger = logging.getLogger(__name__)


def restored_control_targets(env, environment):
    """Import optional backend hold commands after a graph snapshot reset."""
    import math
    targets = getattr(env, "restored_gripper_targets", None)
    if targets is not None:
        if not isinstance(targets, dict) or not targets or not set(targets) <= {"left", "right"}:
            raise ValueError("Invalid restored gripper target mapping")
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
               for value in targets.values()):
            raise ValueError("Invalid restored gripper target value")
        arms = {leaf["path"][0].removesuffix("_gripper") for leaf in env.action_layout
                if leaf["path"][0].endswith("_gripper")}
        if not set(targets) <= arms:
            raise ValueError("Restored gripper target has no matching arm")
        return dict(targets)
    target = getattr(env, "restored_gripper_target", None) if environment == "Libero" else None
    return {"left": target} if target is not None else {}


# MCP episode lifecycle and state.


class EnvironmentWorker:
    """Serve one fixed simulation episode with at most one active MCP session."""

    def __init__(self, task, lease_id, *, bind_host, public_host,
                 simulator_python=None, simulator_env_vars=None):
        self.task = validate_task(task)
        self.init_delivered = False
        self.initial_observation = None
        self.bind_host, self.public_host = bind_host, public_host
        self.environment = ENVIRONMENTS[self.task["environment"]]
        self.lease_id = lease_id
        self.simulator_python = simulator_python
        self.simulator_env_vars = dict(simulator_env_vars or {})
        self.process = None
        self.initialized = False
        self.operation_lock = asyncio.Lock()
        self.episode_stopped = asyncio.Event()
        self.stop_reason = None
        self.sealed = False
        self.current_turn_id = None
        self.last_robot_tool_turn = 0
        self.mcp_token = secrets.token_urlsafe(32)
        self.mcp = None
        self.mcp_port = None
        self.endpoint = None
        self.closing = False
        self._closing_task = None

    async def ready(self):
        """Scheduling barrier, before starting the simulator and MCP server."""
        return True


    def _build_process(self):
        return build_process(self.task, lease_id=self.lease_id, python_executable=self.simulator_python,
                             env_vars=self.simulator_env_vars)


    async def start_service(self, *, port=0, token=None, process=None,
                            on_first_observation=None):
        """Start one episode and its HTTP service with an isolated simulator."""
        if self.closing or self.process is not None:
            raise RuntimeError("MCP worker already started or closing")
        try:
            try:
                self.process = process if process is not None else self._build_process()
                await self.process.start()
                await self._initialize_environment(on_first_observation)
            except Exception as exc:
                # Preserve the actor startup error contract now that native
                # initialization no longer runs inside Uvicorn's lifespan.
                raise RuntimeError(f"Robot environment startup failed: {exc}") from exc
            if self.closing:
                raise RuntimeError("MCP worker closed during startup")
            if token is not None:
                self.mcp_token = token
            self.mcp = build_mcp(environment=self.environment, bind_host=self.bind_host, token=self.mcp_token,
                                 call_environment=self._call_environment, get_environment_info=self._mcp_info,
                                 on_tool_call=self._record_tool_call)
            port = await self.mcp.start(port=port)
            self.mcp_port = port
            self._check_process()
            host = self.bind_host if self.public_host == "auto" else self.public_host
            self.endpoint = {"lease_id": self.lease_id, "mcp_token": self.mcp_token, "device": None,
                             "mcp_url": f"http://{host}:{port}/mcp",
                             "actor_id": None}
            return dict(self.endpoint)
        except BaseException:
            await self.close()
            raise

    def _check_process(self):
        if check := getattr(self.process, "check_running", None):
            check()
        native = getattr(self.process, "process", None)
        if self.process is None or self.process.closed or (native is not None and not native.is_alive()):
            raise RuntimeError("Robot environment worker has stopped")

    def _check_running(self):
        if self.closing or self.endpoint is None:
            raise RuntimeError("Environment worker is not running")
        self.mcp.check_running()
        self._check_process()

    async def begin_turn(self, turn_id):
        """Local turn attribution barrier; never exposed as an MCP tool."""
        if type(turn_id) is not int or turn_id < 1:
            raise ValueError("turn_id must be a positive integer")
        async with self.operation_lock:
            if self.sealed:
                raise RuntimeError("This episode has been finalized")
            if self.current_turn_id is not None and turn_id <= self.current_turn_id:
                raise ValueError("Model turns must increase strictly within an episode")
            self.current_turn_id = turn_id

    def _record_tool_call(self):
        if self.current_turn_id is not None:
            self.last_robot_tool_turn = self.current_turn_id

    async def _call_environment(self, operation, arguments):
        async with self.operation_lock:
            if self.sealed:
                raise RuntimeError("This episode has been finalized")
            self._check_process()
            if operation == "init":
                if arguments:
                    raise ValueError("init accepts no arguments; the episode is configured by the worker")
                if self.init_delivered:
                    raise RuntimeError("Environment is already initialized. Call init({}) only once per episode.")
                if not self.initialized:
                    raise RuntimeError("Environment worker has not finished startup")
                self.init_delivered = True
                observation, self.initial_observation = self.initial_observation, None
                return {"environment_info": public_environment_info(self._mcp_info()), "observation": observation}
            if operation not in (*ACTION_TOOLS, "get_observation", "get_environment_info"):
                raise ValueError(f"Unknown environment operation: {operation}")
            self._require_initialized()
            if operation == "get_environment_info":
                return public_environment_info(self._mcp_info())
            try:
                return await self.process.call(operation, arguments, context={"turn_id": self.current_turn_id})
            finally:
                if operation in ACTION_TOOLS:
                    state = self.process._outcome or {}
                    if state.get("max_actions") is not None and state["num_moves"] >= state["max_actions"]:
                        self.stop_reason = "action_limit"
                        self.episode_stopped.set()
                    elif self.task["environment"] == "libero" and state.get("max_actions") and state.get("task_failure"):
                        self.stop_reason = "task_failure"
                        self.episode_stopped.set()


    async def _initialize_environment(self, on_first_observation=None):
        """Reset and validate the first capture for this episode."""
        import jsonschema

        result = await self.process.call("reset", self.task["reset_kwargs"])
        if result.get("error") is not None:
            raise RuntimeError(f"Environment reset failed: {result['error']}")
        observation = await self.process.call("get_observation", {})
        jsonschema.validate(observation, observation_schema(self._mcp_info()))
        if on_first_observation is not None:
            on_first_observation(observation)
        self.initialized = True
        self.initial_observation = observation

    def _require_initialized(self):
        if not self.initialized or not self.init_delivered:
            raise RuntimeError(INITIALIZATION_REQUIRED)

    async def configure_video(self, configuration):
        """Private optional attachment before the first policy action."""
        async with self.operation_lock:
            self._check_running()
            if self.sealed:
                raise RuntimeError("This episode has been finalized")
            return await self.process.call("configure_video", configuration)

    async def get_mcp_endpoint(self):
        """Return URL, bearer token and actor/resource identity for this episode."""
        self._check_running()
        return dict(self.endpoint)

    async def get_mcp_url(self):
        self._check_running()
        return self.endpoint["mcp_url"]

    async def finalize(self, *, include_process_rewards=False):
        """Seal the episode and return its outcome through the local evaluation interface."""
        async with self.operation_lock:
            self._check_running()
            if not self.sealed:
                self.process.result()  # Reject invalid cached state before sealing.
                await self.process.call("finalize", {}, context={"turn_id": self.current_turn_id})
                self.sealed = True
            return self.process.result(include_process_rewards=include_process_rewards)

    async def get_progress(self, *, seal=False):
        """Read cached progress, optionally sealing an aborted episode.

        Sealing stops new actions immediately. An in-flight action makes the
        terminal state unknown, so return None instead of waiting for it.
        """
        if seal:
            self.sealed = True
            if getattr(self.process, "supports_interrupt", False):
                await self.process.interrupt()
            if self.operation_lock.locked():
                return None
        async with self.operation_lock:
            self._check_running()
            result = self.process.result()
            progress = {key: result.get(key) for key in (
                "initialized", "state_error", "metrics", "peak_progress", "num_steps", "num_moves", "task_failure", "task_success")}
            progress["last_robot_tool_turn"] = self.last_robot_tool_turn
            return progress

    async def get_process_rewards(self, *, start=0, limit=1000):
        """Read committed action metrics; the historical RPC name is retained."""
        if limit is None:
            raise ValueError("Paginated process rewards requires a finite limit")
        async with self.operation_lock:
            self._check_running()
            return self.process.history(start=start, limit=limit)


    async def close(self):
        if self._closing_task is None:
            self.closing = self.sealed = True
            self._closing_task = asyncio.create_task(self._close())
        # A second caller must wait for the release already underway.
        await asyncio.shield(self._closing_task)

    async def _close(self):
        try:
            if self.operation_lock.locked() and self.process is not None:
                # A timed-out native call may never answer its Pipe. Killing the
                # owned simulator unblocks the call before acquiring its lock.
                self.process.process.kill()
            # Wait for in-flight movement before ending sessions and the simulator.
            async with self.operation_lock:
                pass
        finally:
            try:
                if self.mcp is not None:
                    await self.mcp.close()
            finally:
                if self.process is not None:
                    await self.process.close()

    def _mcp_info(self):
        """Internal metadata for tool schemas and startup guards."""
        native = getattr(self.process, "info", None) or {}
        return {
            **native,
            "name": self.environment,
            "initialized": self.initialized and self.init_delivered,
        }




# Native simulator subprocess lifecycle and execution.


def build_process(task, *, lease_id, python_executable=None, env_vars=None):
    """Start the actor's private simulator interpreter with the resolved task."""
    executable = python_executable or sys.executable
    environment = dict(os.environ)
    # Preserve the host's selected GPU visibility.
    environment.update({key: value for key, value in (env_vars or {}).items()
                        if key != "CUDA_VISIBLE_DEVICES"})
    environment.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1")
    environment["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[2]),
                                               environment.get("PYTHONPATH", "")))
    if python_executable is not None:
        environment["PATH"] = os.pathsep.join((str(Path(executable).parent), environment.get("PATH", "")))
    if task["environment"] == "libero":
        environment.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    return EnvironmentProcess({
        "environment": ENVIRONMENTS[task["environment"]],
        "init_kwargs": task["init_kwargs"], "reset_kwargs": task["reset_kwargs"],
        "python": executable, "parent_pid": os.getpid(),
        "lease_id": lease_id,
        "objective": task.get("objective"), "task_snapshot": task.get("task_snapshot"),
        **({"max_actions": task["max_actions"]} if "max_actions" in task else {}),
    }, env=environment)


class EnvironmentProcess:
    def __init__(self, config, *, env=None):
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.config = config
        self._close_timeout = 5
        self.python = None
        self.info, self.closed = None, False
        self._outcome, self._records = None, []
        try:
            # Keep simulator dependencies isolated from the HTTP interpreter.
            process = subprocess.Popen(
                [config["python"], "-m", "neso.environments.worker", "--pipe-fd", str(child.fileno())],
                pass_fds=(child.fileno(),), start_new_session=True,
                env=env,
                # Python -m searches cwd before PYTHONPATH. Pin the simulator
                # to the same installed release as its parent.
                cwd=Path(__file__).resolve().parents[2],
            )
            self.process = NativeProcess(process)
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def _receive(self):
        response = self.connection.recv()
        if "python" in response:
            self.python = response["python"]
        if update := response.get("outcome"):
            state, records = update["state"], update["records"]
            start = len(self._records)
            if (state["num_moves"] != start + len(records)
                    or [record["move_id"] for record in records] != list(range(start + 1, start + len(records) + 1))):
                raise RuntimeError("Incomplete or duplicate move records in worker response")
            self._records.extend(records)
            self._outcome = state
        self.info = response.get("info", self.info)
        # Failed actions can still have executed physical steps. Apply their
        # attached state and records before propagating the tool error.
        if "error" in response:
            raise ValueError(response["error"])
        return response["result"]

    def result(self, *, include_process_rewards=False):
        """Read the snapshot carried by the latest response, without an RPC."""
        if self._outcome is None:
            raise RuntimeError("Environment worker has not returned episode state")
        if self._outcome.get("state_error"):
            raise RuntimeError("Task state evaluation failed: " + self._outcome["state_error"])
        result = deepcopy(self._outcome)
        if include_process_rewards:
            result["process_rewards"] = deepcopy(self._records)
        return result

    def history(self, *, start=0, limit=1000):
        """Page through records already received with action responses."""
        if type(start) is not int or start < 0:
            raise ValueError("start must be a nonnegative record offset")
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        if self._outcome is None:
            raise RuntimeError("Environment worker has not returned episode state")
        records = deepcopy(self._records[start:start + limit])
        return {"records": records, "next_start": start + len(records), "total": len(self._records)}


    async def start(self):
        def initialize():
            self.connection.send(self.config)
            self.config = None
            return self._receive()

        try:
            self.info = await asyncio.to_thread(initialize)
            return self.info
        except BaseException:
            if self._close_timeout is not None:
                self.process.kill()
            await self.close()
            raise

    async def call(self, operation, arguments, *, context=None):
        import anyio

        if self.closed or not self.process.is_alive():
            raise RuntimeError("Environment worker has stopped; this episode cannot continue")

        def exchange():
            self.connection.send((operation, arguments, context or {}))
            return self._receive()

        try:
            # Cancellation must not allow a later operation to read an earlier reply.
            with anyio.CancelScope(shield=True):
                return await asyncio.to_thread(exchange)
        except (EOFError, OSError):
            await self.close()
            raise

    def _close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.is_alive():
                try:
                    self.connection.send(("close", {}, {}))
                except (BrokenPipeError, EOFError, OSError):
                    pass
                try:
                    self.process.join(timeout=self._close_timeout)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.join()
        finally:
            self.connection.close()
            self.process.close()

    async def close(self):
        import anyio

        with anyio.CancelScope(shield=True):
            await asyncio.to_thread(self._close)


class NativeProcess:
    """Popen lifecycle with process-group cleanup for native descendants."""
    def __init__(self, process):
        self.process = process

    def is_alive(self):
        return self.process.poll() is None

    def join(self, timeout=None):
        self.process.wait(timeout=timeout)

    def _signal(self, sig):
        try:
            os.killpg(self.process.pid, sig)
        except ProcessLookupError:
            pass

    def kill(self):
        self._signal(signal.SIGKILL)

    def close(self):
        self.kill()  # also reclaim any native descendants after the worker exits


def run_worker(connection, config):
    """Trusted local Pipe traffic only. Never unpickle anything received over HTTP."""

    def terminate(signum, frame):
        # Multiprocessing's default SIGTERM would skip finally and leave the
        # environment's own simulator/control children and shared memory behind.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    session = episode_session(config)
    try:
        response = next(session)
        while True:
            connection.send(response)
            response = session.send(connection.recv())
    except (EOFError, BrokenPipeError, ConnectionResetError, StopIteration):
        pass
    finally:
        try:
            session.close()
        finally:
            connection.close()


def episode_session(config, env=None):
    """Run one episode's dispatch and outcome state on the native main thread."""
    outcome = None
    sent_moves = 0

    def respond(response):
        nonlocal sent_moves
        if outcome is not None:
            response["outcome"] = {
                "state": deepcopy(outcome.value),
                "records": outcome.history(start=sent_moves, limit=None)["records"],
            }
        if outcome is not None:
            sent_moves = outcome.value["num_moves"]
        return response

    try:
        import jsonschema
        from .mcp.adapter import BaseFrameEnvironment
        from .mcp.control import EEFControl, action_observation, capture_observation
        from .mcp.metadata import environment_class_info, environment_info
        from .mcp.schemas import ACTION_TOOLS, TASK_LIST, object_schema

        environment = config["environment"]
        task = {"environment": environment_key(environment), "init_kwargs": config["init_kwargs"],
                "reset_kwargs": config["reset_kwargs"], "objective": config.get("objective"),
                "task_snapshot": config.get("task_snapshot"),
                **({"max_actions": config["max_actions"]} if "max_actions" in config else {})}
        outcome = Outcome(config["lease_id"], episode_config=task)
        if env is None:
            env = build_backend(environment, config["init_kwargs"], task=task)
        outcome.value.update(deepcopy(getattr(env, "episode_metadata", {})))
        backend = env  # Capability schemas must use the native class, not an optional wrapper.
        factory = type(env)
        metadata = environment_class_info(factory, environment)
        def observation_backend(native):
            return BaseFrameEnvironment(native, environment)

        wire_env = observation_backend(env)
        control = EEFControl(wire_env)
        info = environment_info(wire_env, environment)
        response = respond({"result": info, "python": sys.executable})
        ready = False
        while True:
            operation, arguments, context = yield response
            try:
                if operation == "close":
                    break
                if operation == "configure_video":
                    if environment != "Libero" or outcome.value["num_moves"]:
                        raise ValueError("Video must be configured before the first LIBERO policy action")
                    from .video import VideoEnvironment
                    env = VideoEnvironment(env, initialized=ready,
                                           resolution=config["init_kwargs"].get("resolution", 256), **arguments)
                    wire_env = observation_backend(env)
                    control.env = wire_env
                    result = {"video_configured": True}
                elif operation == "finalize":
                    finalize = getattr(env, "finalize_task", None)
                    terminal = finalize() if finalize is not None else None
                    outcome.finalize(turn_id=context.get("turn_id"), terminal_result=terminal)
                    result = {"finalized": True}
                elif operation == "list_tasks":
                    jsonschema.validate(arguments, metadata["list_tasks_input_schema"])
                    list_tasks = getattr(factory, "list_tasks", None)
                    if list_tasks is None:
                        raise ValueError(f"{environment} does not support task discovery")
                    result = {"tasks": list_tasks(**arguments)}
                    jsonschema.validate(result, TASK_LIST)
                elif operation == "reset":
                    jsonschema.validate(arguments, info["reset_input_schema"])
                    ready = False
                    control.clear()
                    try:
                        result = env.reset(**arguments)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        outcome.reset(getattr(exc, "result", {
                            "error": error, "task_success": False, "state_error": error}))
                        raise
                    outcome.reset(result, env)
                    if result.get("error") is None:
                        control.gripper_targets.update(restored_control_targets(env, environment))
                    ready = result.get("error") is None
                    info = environment_info(observation_backend(backend), environment)
                elif operation == "get_observation" or operation in ACTION_TOOLS:
                    if not ready:
                        raise RuntimeError("Call reset successfully before observation or action")
                    if operation == "get_observation":
                        jsonschema.validate(arguments, object_schema())
                        result = capture_observation(wire_env, control, info)
                    else:
                        if outcome.value["task_success"]:
                            raise RuntimeError("Task objective is already complete")
                        # Reject invalid requests before any execution or camera read.
                        json.dumps(arguments, allow_nan=False)
                        jsonschema.validate(arguments, control.input_schemas.get(operation, object_schema()))
                        if prepare := getattr(env, "prepare_motion", None):
                            prepare()
                        # Record one complete policy action, including partial motion
                        # or a camera failure after a successful movement.
                        with outcome.move(env, operation, arguments, turn_id=context.get("turn_id")) as move:
                            execute = getattr(env, "execute_action", None)
                            move["outcome"] = (execute(operation, arguments) if execute is not None
                                               else getattr(control, operation)(arguments))
                            result = action_observation(move["outcome"], wire_env, control, info)
                else:
                    raise ValueError(f"Unknown environment operation: {operation}")
                # Reject NaN/Infinity and non-JSON values before they enter MCP responses.
                json.dumps(result, allow_nan=False)
                response = respond({"result": result, "info": info})
            except Exception as exc:  # noqa: BLE001 - preserve the session after an environment operation fails
                response = respond({"error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:
        logger.exception("Environment worker failed")
        yield respond({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                logger.exception("Environment close failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe-fd", required=True, type=int)
    args = parser.parse_args()
    from multiprocessing.connection import Connection
    connection = Connection(args.pipe_fd)
    config = connection.recv()

    def monitor_owner():
        # A hard Ray actor failure bypasses its close method. This independent
        # thread also terminates a simulator blocked inside native step/reset.
        while os.getppid() == config["parent_pid"]:
            threading.Event().wait(.5)
        os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=monitor_owner, daemon=True).start()
    run_worker(connection, config)


if __name__ == "__main__":
    main()
