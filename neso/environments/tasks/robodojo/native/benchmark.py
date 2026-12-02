"""Evaluation bridge to authoritative native goals, stage queues and scores.

Stages advance only in the official simulator's RewardManager.step(). In
particular, an uncovered final scene does not skip cover_blocks' six stages.
"""

from copy import deepcopy
import logging
import math
import os

from ...core import Node, NodeValue, Snapshot, TaskGraph
from ..common import NATIVE_BENCHMARK_TASKS, TASKS, normalize_process_config
from .progress import NATIVE_COMMIT, NativeProgressProbe
from .evidence import EVIDENCE_DIRECTORY_ENV, write_evidence
from .replay import ReplayRuntime


logger = logging.getLogger(__name__)


def native_status(manager, env_index):
    # Disable final-check evaluation: this getter never advances goal queues.
    # Final checks run once at policy finalization. Query/trigger histories
    # advance only through the official simulator, never through this reader.
    success = float(manager.get_reward(final_check=False)[env_index])
    if success not in (0., 1.):
        raise ValueError(f"Invalid native terminal reward: {success}")
    score = float(manager.get_score()[env_index])
    if not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError(f"Invalid official process score: {score}")
    available = (manager.score_meta[env_index]["mode"] is not None
                 or manager.final_score_meta[env_index]["mode"] is not None)
    return bool(success), score, bool(available)


def build_graph(task, instruction):
    if task not in NATIVE_BENCHMARK_TASKS:
        raise ValueError(f"Native benchmark bridge does not support {task}")

    def full(state):
        success = bool(state.facts["native_success"])
        progress = max(float(success), state.facts["native_process_score"] / 100.)
        if task == "play_Xylophone":
            progress = max(float(success), state.facts["native_goal_stages_completed"] / 15.)
        return NodeValue(progress, success)

    return TaskGraph("robodojo/" + task,
                     (Node("full", full, None, lambda state, done: instruction),),
                     {"full": 1.}, lambda state: bool(state.facts["native_success"]),
                     instruction, objective="full")


class NativeBenchmarkRuntime(ReplayRuntime):
    def __init__(self, backend):
        self.backend, self.env, self.name = backend, backend.env, backend.task
        self.env_index = backend.env_index
        self.config = normalize_process_config(backend.process_config)
        self.rm = self.env.reward_manager
        self.parser = self.rm.func_parser
        self.layout = self.parser.layout_manager
        index = self.env_index
        self.total_stages = len(self.rm.check_list[index])
        self._terminal_verdict = None
        scene = self.env.seed_manager.get_seed_scene_info(backend._process_layout)
        labels = [item["label"] for kind in ("Rigid", "Geometry", "Articulation")
                  for items in scene.get(kind, {}).values() for item in items if item.get("label")]
        if any(not isinstance(label, str) for label in labels) or len(labels) != len(set(labels)):
            raise ValueError("Expected unique native scene labels")
        self.unsupported_dynamic_labels = [item["label"]
            for items in scene.get("Dynamic", {}).values() for item in items if item.get("label")]
        self.bindings = {label: None for label in labels}
        self.initial = {label: self.pose(label) for label in labels}
        self._fine_progress_probe = None
        self._fine_progress_init_error = None
        if os.environ.get(EVIDENCE_DIRECTORY_ENV):
            try:
                self._fine_progress_probe = NativeProgressProbe(self.rm, index, self.name)
            except Exception as error:
                self._fine_progress_init_error = repr(error)
                logger.warning("Could not initialize RoboDojo fine progress for %s", self.name, exc_info=True)
        self.task = build_graph(self.name, str(self.env.obs_manager.instruction[index]))
        self._physical = None
        if self.name in TASKS:
            from ..common import PhysicalRuntime

            self._physical = PhysicalRuntime(backend)
            self.task = self._physical.task
        self._last_observation = self._cached = None

    def observe(self):
        version = self._observation_version()
        if self._last_observation != version:
            with self.backend._runtime_context():
                success, score, available = native_status(self.rm, self.env_index)
                self._cached = Snapshot(self.task.id, {
                    "poses": {label: self.pose(label).tolist() for label in self.bindings},
                    "arms": self.arms(), "reward_version": "robodojo.official_benchmark.v2",
                    "evaluation_phase": "terminal" if self._terminal_verdict is not None else "policy",
                    "nonrigid_evidence": "analysis_only_native_condition_capture",
                    "dynamic_pose_status": "unsupported_by_official_pose_getter",
                    "unmeasured_dynamic_labels": self.unsupported_dynamic_labels,
                    "native_process_score_available": available,
                }, {"native_success": float(success), "native_process_score": score,
                    "native_process_score_available": float(available),
                    "native_goal_stages_remaining": float(len(self.rm.check_list[self.env_index])),
                    "native_goal_stages_completed": float(self.total_stages - len(self.rm.check_list[self.env_index])),
                    "native_xylophone_hits_completed": float((self.total_stages - len(self.rm.check_list[self.env_index]) + 1) // 2) if self.name == "play_Xylophone" else 0.})
                if self._physical is not None:
                    physical = self._physical.observe()
                    # Keep official score/terminal semantics and all scene poses
                    # alongside the same graph facts used by physical training.
                    self._cached = Snapshot(self.task.id,
                        {**physical.payload, **self._cached.payload,
                         "reward_version": physical.payload["reward_version"]},
                        {**physical.facts, **self._cached.facts})
            self._last_observation = version
            try:
                write_evidence(self, self._cached)
            except OSError:
                logger.warning("Could not save RoboDojo analysis evidence for %s", self.name, exc_info=True)
        return deepcopy(self._cached)

    def finalize(self):
        """Apply the official terminal checks exactly once, without physics."""
        if self._terminal_verdict is None:
            with self.backend._runtime_context():
                success = float(self.rm.get_reward(final_check=True)[self.env_index])
                if success not in (0., 1.):
                    raise ValueError("Invalid native terminal verdict")
                verified_success, score, available = native_status(self.rm, self.env_index)
                if verified_success != bool(success):
                    raise ValueError("Native terminal verdict changed without physics")
                self._terminal_verdict = {
                    "terminal": True, "task_success": bool(success),
                    "source": "RoboDojo RewardManager.get_reward(final_check=True)",
                    "evidence": {
                        "native_reference_commit": NATIVE_COMMIT,
                        "step_count": self.backend.step_count,
                        "physics_frame": getattr(self.env, "_slime_physics_frame", None),
                        "native_score": score, "native_score_available": available,
                        "goal_stages_remaining": len(self.rm.check_list[self.env_index]),
                        "final_stages_remaining": len(self.rm.final_check_list[self.env_index]),
                        "trigger_stages_remaining": len(self.rm.trigger_check_list[self.env_index]),
                    },
                }
                self._last_observation = None
                if self._physical is not None:
                    self._physical._last_observation = None
                self.observe()
        return deepcopy(self._terminal_verdict)

    def capture(self):
        result = super().capture()
        if self._physical is not None:
            state = self.observe()
            result.payload.update(verified_facts=state.facts,
                                  reset_identity=self._physical.reset_identity)
        return result

    def restore(self, snapshot):
        if self._physical is not None:
            from ..common import VERSION, verify_replay_feedback

            if snapshot.payload.get("reward_version") != VERSION:
                raise ValueError(f"Physical benchmark progress requires a {VERSION} replay; regenerate traces")
            if snapshot.payload.get("reset_identity") != self._physical.reset_identity:
                raise ValueError("Native reset layout or asset binding changed")
        super().restore(snapshot)
        if self._physical is not None:
            verify_replay_feedback(snapshot.payload, self.observe(), self._physical.bindings)
