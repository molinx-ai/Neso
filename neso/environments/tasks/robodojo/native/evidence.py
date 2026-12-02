"""Privileged evaluation evidence. This module never supplies policy inputs."""
import json
import os
from pathlib import Path
import time

from .progress import _json as safe_evidence


EVIDENCE_DIRECTORY_ENV = "SLIME_ROBODOJO_PROGRESS_EVIDENCE_DIR"


def write_evidence(runtime, snapshot):
    directory = os.environ.get(EVIDENCE_DIRECTORY_ENV)
    if not directory:
        return
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    backend = runtime.backend
    path = directory / f"{runtime.name}-layout{backend._process_layout}-pid{os.getpid()}-env{runtime.env_index}.jsonl"
    previous = getattr(runtime, "_evidence_action_count", 0)
    actions = backend._process_native_actions
    try:
        tape_valid = len(actions) == len(backend._process_actions) and previous <= len(actions)
        value = {
            "version": 1, "task": runtime.name, "layout_index": backend._process_layout,
            "eval_seed": backend.eval_seed, "pid": os.getpid(), "env_index": runtime.env_index,
            "time": time.time(), "end_step": backend.step_count,
            "physics_frame": getattr(runtime.env, "_slime_physics_frame", None),
            "official_instruction": str(runtime.env.obs_manager.instruction[runtime.env_index]),
            "snapshot": snapshot.to_dict(), "initial_poses": runtime.initial,
            "native_action_offset": previous, "native_action_count": len(actions),
            "native_actions_delta": actions[previous:],
            "process_actions_delta": backend._process_actions[previous:],
            "replay_valid": bool(getattr(backend, "_process_replay_valid", False) and tape_valid),
            "tape_status": "observed" if tape_valid else "native_process_tape_length_mismatch",
        }
        if previous == 0:
            value["native_initial_evaluation_state"] = {
                "manager": {key: safe_evidence(getattr(runtime.rm, key, None)) for key in (
                    "check_list", "final_check_list", "trigger_check_list", "trigger_query_list",
                    "query_list", "score_meta", "final_score_meta")},
                "parser": {key: safe_evidence(getattr(runtime.parser, key, None)) for key in (
                    "pre_state", "joint_ratio_transition_state", "robot_origin_endpose")},
            }
        probe = getattr(runtime, "_fine_progress_probe", None)
        if runtime._fine_progress_init_error is not None:
            value["fine_progress_error"] = runtime._fine_progress_init_error
        if probe is not None:
            try:
                value["fine_progress"] = probe.capture(
                    native_success=bool(snapshot.facts["native_success"]),
                    native_score=float(snapshot.facts["native_process_score"]),
                    step=backend.step_count,
                    physics_frame=getattr(runtime.env, "_slime_physics_frame", None))
            except Exception as error:
                value["fine_progress_error"] = repr(error)
        line = json.dumps(safe_evidence(value), allow_nan=False, separators=(",", ":"))
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a") as stream:
            stream.write(line + "\n")
        runtime._evidence_action_count = len(actions)
    except Exception as error:
        fd = os.open(path.with_suffix(".errors.jsonl"), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a") as stream:
            stream.write(json.dumps({"time": time.time(), "step": backend.step_count,
                                     "error": repr(error)}) + "\n")
