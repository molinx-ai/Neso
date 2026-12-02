"""Conversation recording, shared episode summaries and viewer reads.

Each episode uses turns.jsonl and flat image assets. Complete JSONL lines are
the committed record; only the run-wide summary snapshot is written separately.
EpisodeIndexer maintains the run-wide index and periodically publishes it.
Recordings and summary snapshots use a local, thread-safe index.
"""

import base64
import copy
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock, RLock, Thread


logger = logging.getLogger(__name__)
BEIJING_TIME = timezone(timedelta(hours=8))
SNAPSHOT_NAME = "episode_summaries.json"
SNAPSHOT_VERSION = 1
TURN_TOOL_RESULTS_VERSION = 2
DEFAULT_SYNC_INTERVAL = 2.0
ACTOR_NAMESPACE = "neso-summaries"


OBJECT_KINDS = ("messages", "tools")
OBJECT_ID = re.compile(r"[0-9a-f]{64}")
ASSET_NAME = re.compile(r"[0-9a-f]{64}\.(?:png|jpg|webp|gif)")
IMAGE_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".recording-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="microseconds")


def _recording_copy(value):
    """Copy the journal payload, preserving non-finite numbers as diagnostic text."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "-Infinity" if value < 0 else "Infinity"
    if isinstance(value, dict):
        return {key: _recording_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_recording_copy(item) for item in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_summary(folder):
    """Rebuild metadata from complete log records, without loading image assets."""
    return RecordingLog(folder).summary


def progress_value(metrics):
    value = metrics.get("task_progress") if isinstance(metrics, dict) else None
    return value if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1 else None


def peak_progress(robot):
    snapshots = [robot.get("initial_metrics"), robot.get("metrics"),
                 {"task_progress": robot.get("peak_progress")}]
    for move in robot.get("process_rewards") or []:
        if isinstance(move, dict):
            snapshots.extend((move.get("metrics_before"), move.get("metrics")))
    values = [value for item in snapshots if (value := progress_value(item)) is not None]
    return max(values) if values else None


class RecordingObjects:
    def __init__(self, root=None, objects=None, asset_data=None, asset_url_prefix=None):
        self.root = Path(root) if root is not None else None
        self.objects = objects if objects is not None else {kind: {} for kind in OBJECT_KINDS}
        self.asset_data = asset_data if asset_data is not None else {}
        self.asset_url_prefix = asset_url_prefix
        self._asset_cache = {}

    def put(self, kind, value):
        identifier = digest(value)
        self.objects[kind].setdefault(identifier, value)
        return identifier

    def get(self, kind, identifier):
        if kind not in OBJECT_KINDS or not isinstance(identifier, str) or not OBJECT_ID.fullmatch(identifier):
            raise ValueError(f"Invalid recording reference: {kind}/{identifier!r}")
        try:
            return self.objects[kind][identifier]
        except KeyError as exc:
            raise ValueError(f"Missing recording object: {kind}/{identifier}") from exc

    def store_asset(self, value):
        cached = self._asset_cache.get(hashlib.sha256(value.encode()).digest())
        if cached is not None:
            return cached
        prefix, encoded = value.split(",", 1)
        mime = prefix[5:].split(";", 1)[0]
        if mime not in IMAGE_TYPES or not prefix.endswith(";base64"):
            raise ValueError("Unsupported recorded image encoding")
        binary = base64.b64decode(encoded, validate=True)
        name = hashlib.sha256(binary).hexdigest() + "." + IMAGE_TYPES[mime]
        reference = {"asset": name, "mime_type": mime, "prefix": prefix + ","}
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            target = self.root / name
            if not target.exists():
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=self.root, prefix=".asset-", delete=False) as stream:
                        temporary = Path(stream.name)
                        stream.write(binary)
                    temporary.replace(target)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        else:
            self.asset_data[name] = value
        self._asset_cache[hashlib.sha256(value.encode()).digest()] = reference
        return reference

    def pack(self, value):
        images = []
        def visit(item, path):
            if isinstance(item, str) and item.startswith("data:image/"):
                images.append({"path": path, **self.store_asset(item)})
                return None
            if isinstance(item, list):
                return [visit(child, [*path, index]) for index, child in enumerate(item)]
            if isinstance(item, dict):
                return {key: visit(child, [*path, key]) for key, child in item.items()}
            return item
        packed = {"value": visit(value, [])}
        if images:
            packed["image_refs"] = images
        return packed

    def unpack(self, packed):
        value = copy.deepcopy(packed["value"])
        for reference in packed.get("image_refs", []):
            name = reference["asset"]
            if not isinstance(name, str) or not ASSET_NAME.fullmatch(name):
                raise ValueError("Invalid asset reference")
            if self.asset_url_prefix is not None:
                image = self.asset_url_prefix + name
            elif name in self.asset_data:
                image = self.asset_data[name]
            elif self.root is not None:
                binary = (self.root / name).read_bytes()
                if hashlib.sha256(binary).hexdigest() != name.split(".")[0]:
                    raise ValueError("Asset hash mismatch")
                image = reference["prefix"] + base64.b64encode(binary).decode()
            else:
                raise ValueError(f"Missing image asset: {name}")
            path = reference["path"]
            if not path:
                value = image
                continue
            parent = value
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = image
        return value


def pack_turn(record, objects):
    messages = record["conversations"]
    if not messages:
        raise ValueError("A turn must include its model response")
    identifiers = [objects.put("messages", objects.pack(message)) for message in messages]
    systems = [objects.put("messages", objects.pack(message)) for message in record.get("system_prompts", [])]
    tool_results = [objects.put("messages", objects.pack(result)) for result in record.get("tool_results", [])]
    return {**{key: value for key, value in record.items()
               if key not in {"session_id", "reasoning_parser", "conversations", "tools", "system_prompts",
                              "tool_results"}},
            "input_message_ids": identifiers[:-1], "output_message_id": identifiers[-1],
            "system_prompt_ids": systems, "tools_id": objects.put("tools", objects.pack(record["tools"])),
            **({"tool_result_ids": tool_results} if "tool_results" in record else {})}


def expand_episode(record):
    objects = RecordingObjects(root=record.get("_asset_root"), objects=record["objects"],
                               asset_data=record.get("_asset_data"), asset_url_prefix=record.get("asset_url_prefix"))
    turns = []
    for turn in record["turn_snapshots"]:
        identifiers = [*turn["input_message_ids"], turn["output_message_id"]]
        messages = [objects.unpack(objects.get("messages", identifier)) for identifier in identifiers]
        turns.append({"session_id": record["session_id"], "reasoning_parser": record.get("reasoning_parser"),
                      **{key: value for key, value in turn.items()
                         if key not in {"input_message_ids", "output_message_id",
                                        "tools_id", "system_prompt_ids", "tool_result_ids"}},
                      "conversations": messages,
                      "system_prompts": [objects.unpack(objects.get("messages", identifier))
                                         for identifier in turn["system_prompt_ids"]],
                      "tool_results": [objects.unpack(objects.get("messages", identifier))
                                       for identifier in turn.get("tool_result_ids", [])],
                      "tools": objects.unpack(objects.get("tools", turn["tools_id"]))})
    return {"session_id": record["session_id"], "task": record.get("task", ""), "result": record.get("result"),
            "actions": copy.deepcopy(record.get("actions", [])),
            "turn_snapshots": turns, "conversations": turns[-1]["conversations"] if turns else []}


def context_patch(previous, current):
    start = 0
    while start < min(len(previous), len(current)) and previous[start] == current[start]:
        start += 1
    end = 0
    while end < min(len(previous), len(current)) - start and previous[-end - 1] == current[-end - 1]:
        end += 1
    return {"start": start, "delete": len(previous) - start - end, "insert": current[start:len(current) - end]}


def read_recording(folder, *, asset_url_prefix=None, summary=None):
    folder = Path(folder)
    if folder.name == "turns.jsonl":
        folder = folder.parent
    log = RecordingLog(folder, collect=True, summary=summary)
    summary = log.summary
    if (log.session["session_id"] != summary["session_id"] or log.count != summary["turns"]
            or (log.result is not None) != summary["completed"]):
        raise ValueError("Summary does not match committed recording")
    return {**log.session, "task": summary.get("task", ""), "result": log.result,
            "turn_snapshots": log.turns, "objects": log.objects, "actions": log.actions,
            "_asset_root": str(folder / "assets"), "asset_url_prefix": asset_url_prefix}


class RecordingLog:
    """One writer per episode; a newline commits an event, an incomplete tail is ignored."""
    def __init__(self, folder, session=None, *, collect=False, summary=None):
        session = _recording_copy(session)
        self.folder = Path(folder)
        if self.folder.name == "turns.jsonl":
            self.folder = self.folder.parent
        if self.folder.suffix == ".jsonl":
            raise ValueError("Use an episode directory, not a standalone JSONL")
        self.path = self.folder / "turns.jsonl"
        self.session = None
        self.count, self.offset = 0, 0
        self.context, self.tools_id = [], None
        self.ids = {kind: set() for kind in OBJECT_KINDS}
        self.objects = {kind: {} for kind in OBJECT_KINDS} if collect else None
        self.turns = [] if collect else None
        self.actions = [] if collect else None
        self.action_hashes = []
        self.result = None
        self.context_ends, self.last_context_tokens, self.weight_versions = [], 0, []
        self.progress, self.peak_progress = None, None
        self._asset_cache = {}
        self.summary = summary
        self._recorded_at = None
        if self.path.exists():
            size = self.path.stat().st_size
            limit = summary["committed_bytes"] if summary is not None else size
            if not 0 <= limit <= size:
                raise ValueError("Invalid committed recording size")
            with self.path.open("rb") as stream:
                while self.offset < limit:
                    line = stream.readline(limit - self.offset)
                    if not line.endswith(b"\n"):
                        if summary is not None:
                            raise ValueError("Committed recording is truncated")
                        break  # A writer can be appending, or have died mid-event.
                    self._restore(json.loads(line))
                    self.offset += len(line)
        if session is not None and self.session is not None and self.session != session:
            raise ValueError("Recording session configuration changed")
        if self.session is None:
            self.session = session
        if self.session is None:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            raise ValueError("Recording requires a complete session header")
        if self.offset and self.summary is None:
            timestamp = self._recorded_at or datetime.fromtimestamp(
                self.path.stat().st_mtime, BEIJING_TIME).isoformat(timespec="microseconds")
            self._publish(recorded_at=timestamp)

    def _advance_metrics(self, event, input_count):
        progress = event.get("progress_after", event.get("progress_before"))
        self._advance_progress(progress)
        def tokens(value):
            return value if type(value) is int and value >= 0 else None
        prompt, output = tokens(event.get("prompt_tokens")), tokens(event.get("output_tokens"))
        # A shorter recorded history and smaller input start a new context.
        # A token-count drop alone (e.g. image pruning for a summary request)
        # must not count as another compaction segment.
        if (self.count and input_count < len(self.context) - 1 and prompt is not None
                and self.last_context_tokens is not None and prompt < self.last_context_tokens):
            self.context_ends.append(self.last_context_tokens)
        self.last_context_tokens = prompt + output if prompt is not None and output is not None else None
        for version in event.get("weight_versions") or []:
            if type(version) in (str, int) and str(version) and str(version) not in self.weight_versions:
                self.weight_versions.append(str(version))

    def _advance_progress(self, progress):
        if (isinstance(progress, dict) and progress.get("initialized") and not progress.get("state_error")
                and progress_value(progress.get("metrics")) is not None):
            # Older journals interleave action events and request snapshots.
            # Never let an older snapshot replace a newer completed movement.
            previous_moves = (self.progress or {}).get('num_moves')
            moves = progress.get('num_moves')
            if type(previous_moves) is int and (type(moves) is not int or moves < previous_moves):
                return
            self.progress = copy.deepcopy(progress)
            peaks = [value for value in (self.peak_progress, peak_progress(progress)) if value is not None]
            self.peak_progress = max(peaks) if peaks else None

    def _check_action(self, action):
        if (not isinstance(action, dict) or type(action.get('move_id')) is not int
                or action['move_id'] != len(self.action_hashes) + 1
                or (action.get('turn_id') is not None and
                    (type(action['turn_id']) is not int or action['turn_id'] < 1))
                or type(action.get('end_step')) is not int or action['end_step'] < 0
                or type(action.get('num_steps')) is not int or action['num_steps'] < 0):
            raise ValueError('Invalid recorded action identity or step count')

    def _advance_action(self, action):
        self.action_hashes.append(digest(action))
        if self.actions is not None:
            self.actions.append(copy.deepcopy(action))
        metrics = action.get('metrics')
        if metrics is None and action['num_steps'] == 0 and not action.get('state_error'):
            metrics = action.get('metrics_before')
        self._advance_progress({'initialized': True, 'state_error': action.get('state_error'),
                               'metrics': metrics, 'peak_progress': action.get('peak_progress'),
                               'num_moves': action['move_id'], 'num_steps': action['end_step']})

    def _require(self, kind, identifier):
        if kind not in self.ids or not isinstance(identifier, str) or not OBJECT_ID.fullmatch(identifier):
            raise ValueError("Invalid recording reference")
        if identifier not in self.ids[kind]:
            raise ValueError(f"Missing recording object: {kind}/{identifier}")

    def _restore(self, event):
        if not isinstance(event, dict):
            raise ValueError("Recording events must be objects")
        if self.result is not None:
            raise ValueError("Recording event follows final result")
        kind = event.get("type")
        if self.session is None:
            if kind != "session" or not isinstance(event.get("session_id"), str):
                raise ValueError("Recording requires a session header")
            self.session = {key: value for key, value in event.items() if key != "type"}
            self._recorded_at = self.session.get("created_at")
            return
        self._recorded_at = event.get("recorded_at") or self._recorded_at
        if kind == 'action':
            self._check_action(event['action'])
            self._advance_action(event['action'])
            return
        if kind == "result":
            if not isinstance(event["metadata"], dict):
                raise ValueError("Invalid final result")
            self.result = event["metadata"]
            return
        if kind != "turn" or type(event.get("turn")) is not int or event["turn"] != self.count + 1:
            raise ValueError("Invalid recording event or turn sequence")
        for object_kind, table in event.get("objects", {}).items():
            if object_kind not in OBJECT_KINDS:
                raise ValueError("Invalid recording object kind")
            for identifier, value in table.items():
                if digest(value) != identifier:
                    raise ValueError("Recording object hash mismatch")
                if identifier in self.ids[object_kind]:
                    raise ValueError("Duplicate recording object")
                self.ids[object_kind].add(identifier)
            if self.objects is not None:
                self.objects[object_kind].update(table)
        inputs = list(self.context)
        if "context_patch" in event:
            patch = event["context_patch"]
            start, delete, insert = patch["start"], patch["delete"], patch["insert"]
            if (type(start) is not int or type(delete) is not int or not isinstance(insert, list)
                    or start < 0 or delete < 0 or start + delete > len(inputs)):
                raise ValueError("Invalid recording context patch")
            inputs[start:start + delete] = insert
        output = event["output_message_id"]
        tools = event.get("tools_id", self.tools_id)
        systems = event["system_prompt_ids"]
        tool_results = event.get("tool_result_ids", [])
        if not isinstance(systems, list) or not isinstance(tool_results, list):
            raise ValueError("System prompt and tool result references must be lists")
        for identifier in [*inputs, output, *systems, *tool_results]:
            self._require("messages", identifier)
        self._require("tools", tools)
        if self.turns is not None:
            self.turns.append({**{key: value for key, value in event.items()
                                if key not in {"type", "objects", "context_patch"}},
                               "input_message_ids": inputs, "tools_id": tools})
        self._advance_metrics(event, len(inputs))
        self.context, self.tools_id = [*inputs, output], tools
        self.count += 1

    def _append(self, event):
        payload = (json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b", buffering=0) as stream:
            if stream.tell() != self.offset:
                stream.truncate(self.offset)
            pending = memoryview(payload)
            while pending:
                written = stream.write(pending)
                if not written:
                    raise OSError("Could not append recording event")
                pending = pending[written:]
        self.offset += len(payload)

    def _ensure_header(self):
        if not self.offset:
            self.session.setdefault("created_at", now())
            self._append({"type": "session", **self.session})

    def start(self):
        if self.summary is None:
            old_offset = self.offset
            try:
                self._ensure_header()
                self._publish()
            except BaseException:
                self.offset = old_offset
                raise

    def _publish(self, *, recorded_at=None):
        result = self.result or {}
        robot = result.get("robot_result") or {}
        progress = robot or result.get("robot_progress") or {}
        terminal = bool(robot) or progress.get("terminal", False)
        current = progress_value(progress.get("metrics"))
        if current is None:
            current = progress_value((self.progress or {}).get("metrics"))
        final = current
        if self.result is not None:
            final = progress_value(progress.get("metrics")) if terminal else None
        peaks = [value for value in (self.peak_progress, peak_progress(progress)) if value is not None]
        result_task = ((result.get("robot") or {}).get("init_kwargs") or {}).get("task")
        task = result_task or self.session.get("task", "")
        def number(value):
            return value if type(value) in (int, float) and math.isfinite(value) else None
        counts = {**(self.progress or {}), **progress}
        moves, steps = counts.get("num_moves"), counts.get("num_steps")
        summary = {"session_id": self.session["session_id"], "reasoning_parser": self.session.get("reasoning_parser"),
                   "run_name": self.folder.parent.parent.name if self.folder.parent.name == "conversations" else self.folder.parent.name,
                   "task": str(task) if task is not None else "", "task_source": "result" if result_task else "session" if task else None,
                   "updated_at": recorded_at or now(), "created_at": (self.summary or {}).get("created_at") or self.session.get("created_at") or recorded_at or now(),
                   "turns": self.count, "committed_bytes": self.offset, "completed": self.result is not None,
                   "task_success": robot.get("task_success") if type(robot.get("task_success")) is bool else None,
                   "reward": number(robot.get("reward")), "process_reward": number(robot.get("process_reward")),
                   "moves": moves if type(moves) is int and moves >= 0 else None,
                   "steps": steps if type(steps) is int and steps >= 0 else None,
                   "current_progress": current,
                   "final_progress": final,
                   "peak_progress": max(peaks) if peaks else None,
                   "context_tokens": sum(self.context_ends) + self.last_context_tokens if self.last_context_tokens is not None else None,
                   "last_context_tokens": self.last_context_tokens, "context_compactions": len(self.context_ends),
                   "weight_versions": list(self.weight_versions),
                   "truncation_reason": result.get("truncation_reason"),
                   "episode_termination": result.get("episode_termination") or result.get("episode_end_reason"),
                   "summary_revision": self.offset}
        self.summary = summary

    def record(self, record):
        if self.result is not None:
            raise ValueError("Cannot append a turn after the final result")
        if type(record.get("turn")) is not int or record["turn"] != self.count + 1:
            raise ValueError("Invalid turn sequence")
        old_offset = self.offset
        old_metrics = (list(self.context_ends), self.last_context_tokens, list(self.weight_versions),
                       self.progress, self.peak_progress)
        objects = RecordingObjects(self.folder / "assets")
        objects._asset_cache = self._asset_cache
        packed = pack_turn(_recording_copy(record), objects)
        inputs = packed.pop("input_message_ids")
        tools = packed.pop("tools_id")
        patch = context_patch(self.context, inputs)
        new = {kind: {key: value for key, value in table.items() if key not in self.ids[kind]}
               for kind, table in objects.objects.items()}
        event = {"type": "turn", **packed, "objects": {kind: table for kind, table in new.items() if table}}
        event["recorded_at"] = record.get("recorded_at") or now()
        if patch["delete"] or patch["insert"]:
            event["context_patch"] = patch
        if tools != self.tools_id:
            event["tools_id"] = tools
        try:
            self._ensure_header()
            self._append(event)
            previous_count = self.count
            self._advance_metrics(event, len(inputs))
            self.count += 1
            try:
                self._publish(recorded_at=event["recorded_at"])
            finally:
                self.count = previous_count
        except BaseException:
            self.offset = old_offset
            (self.context_ends, self.last_context_tokens, self.weight_versions,
             self.progress, self.peak_progress) = old_metrics
            raise
        for kind, table in new.items():
            self.ids[kind].update(table)
        self.context, self.tools_id = [*inputs, packed["output_message_id"]], tools
        self.count += 1

    def finalize(self, metadata):
        if not isinstance(metadata, dict):
            raise ValueError("Final result must be an object")
        metadata = _recording_copy(metadata)
        if self.result is not None:
            if self.result == metadata:
                return
            raise ValueError("Episode already finalized")
        old_offset = self.offset
        try:
            self._ensure_header()
            recorded_at = now()
            self._append({"type": "result", "metadata": metadata, "recorded_at": recorded_at})
            self.result = metadata
            self._publish(recorded_at=recorded_at)
        except BaseException:
            self.offset, self.result = old_offset, None
            raise


class EpisodeRecorder:
    def __init__(self, directory, *, tokenizer, reasoning_parser=None, keep_raw_output=True, episode_indexer=None,
                 wait_for_progress=False, save_video=False, video_every_n_steps=1):
        self.directory = Path(directory)
        self.tokenizer = tokenizer
        self.reasoning_parser = reasoning_parser
        self.keep_raw_output = keep_raw_output
        self.wait_for_progress = wait_for_progress
        self.save_video = save_video
        self.video_every_n_steps = video_every_n_steps
        self.logs = {}
        self._pending_turns = {}
        self._paths = None
        self._lock = RLock()
        self.episode_indexer = episode_indexer
        self._summary_updates = []

    def start(self, sid, *, task="", metadata=None):
        with self._lock:
            log = self._log(sid, task=str(task), metadata=metadata)
            log.start()
            self._notify_summary(log)
            return {**copy.deepcopy(log.summary), "relative_path": log.folder.name}

    async def start_episode(self, sid, *, task="", metadata=None, worker=None, environment=None):
        """Start recording, then optionally attach video outside the recorder lock."""
        recording = self.start(sid, task=task, metadata=metadata)
        if self.save_video and worker is not None:
            from ..environments.video import configure_recording
            await configure_recording(worker, self.directory, recording, sid, environment, self.video_every_n_steps)
        return recording

    def _notify_summary(self, log):
        if self.episode_indexer is not None and log.summary is not None:
            sid = log.session["session_id"]
            summary = {**log.summary, "relative_path": log.folder.name}
            self.episode_indexer.update_episode(sid, summary)

    def _log(self, sid, *, task="", metadata=None, now=None):
        if not sid or Path(sid).name != sid or sid in {".", ".."}:
            raise ValueError(f"Invalid session ID: {sid!r}")
        if sid not in self.logs:
            if self._paths is None:
                self._paths = {}
            if sid not in self._paths:
                self._paths[sid] = []
                for path in self.directory.iterdir() if self.directory.exists() else []:
                    # Avoid a shared-filesystem metadata read for every other episode.
                    if (path.name == sid or path.name.endswith("__" + sid)) and path.is_dir():
                        try:
                            with (path / "turns.jsonl").open("rb") as stream:
                                header = json.loads(stream.readline())
                            if header.get("type") == "session":
                                self._paths.setdefault(header["session_id"], []).append(path)
                        except FileNotFoundError:
                            continue
            paths = self._paths.get(sid, [])
            if len(paths) > 1:
                raise ValueError(f"Multiple recordings for session: {sid}")
            if paths:
                path = paths[0]
                self.logs[sid] = RecordingLog(path)
            else:
                timestamp = (now or datetime.now(timezone.utc)).astimezone(BEIJING_TIME)
                path = self.directory / (timestamp.strftime("%Y%m%dT%H%M%S.%f")[:-3] + "__" + sid)
                session = {"session_id": sid, "reasoning_parser": self.reasoning_parser,
                           "task": task, "created_at": timestamp.isoformat(timespec="microseconds")}
                if metadata is not None:
                    session["metadata"] = metadata
                self.logs[sid] = RecordingLog(path, session)
                self._paths[sid] = [path]
        return self.logs[sid]

    def record(self, sid, messages, tools, response, turn):
        with self._lock:
            self._record(sid, messages, tools, response, turn,
                         progress_after=getattr(turn, "progress_after", None))

    def model_turn(self, sid, messages, tools, response, turn):
        if self.wait_for_progress or response.get("tool_calls"):
            self.stage_turn(sid, messages, tools, response, turn)
        else:
            self.record(sid, messages, tools, response, turn)

    def stage_turn(self, sid, messages, tools, response, turn):
        """Hold one model response until its tools have completed; no disk IO."""
        with self._lock:
            if sid in self._pending_turns:
                raise ValueError("Previous turn has not been recorded")
            self._pending_turns[sid] = {**copy.deepcopy({"messages": messages, "tools": tools,
                                                       "response": response}), "turn": turn}

    def complete_turn(self, sid, progress, *, tool_results=None):
        """Commit the pending response, progress and any completed tool replies."""
        with self._lock:
            if pending := self._pending_turns.get(sid):
                if "progress_after" not in pending:
                    # A failed write may be retried, but its progress belongs
                    # to this boundary, never to a later turn's movements.
                    pending["progress_after"] = ({key: copy.deepcopy(progress.get(key)) for key in (
                        "initialized", "state_error", "metrics", "peak_progress", "num_steps", "num_moves")}
                        if progress is not None else None)
                if tool_results is not None and "tool_results" not in pending:
                    turn_id, replies = tool_results
                    if turn_id == getattr(pending["turn"], "turn_id", None) and replies:
                        pending["tool_results"] = replies
                self._record(sid, **pending)
                del self._pending_turns[sid]

    def _record(self, sid, messages, tools, response, turn, *, progress_after=None, tool_results=()):
        now = datetime.now(timezone.utc).astimezone(BEIJING_TIME)
        weight_versions = list(getattr(turn, "weight_versions", ()) or ())
        log = self._log(sid, now=now)
        number = log.count + 1
        raw_output = (self.tokenizer.decode(turn.output_ids, skip_special_tokens=False)
                      if turn.output_ids and (self.keep_raw_output or self.reasoning_parser) else "")
        record = {
            "recording_version": TURN_TOOL_RESULTS_VERSION,
            "session_id": sid, "turn": number,
            "turn_id": getattr(turn, "turn_id", number),
            "recorded_at": now.isoformat(timespec="microseconds"),
            "weight_versions": weight_versions,
            "conversations": [*messages, response], "tools": tools,
            "tool_results": tool_results,
            "system_prompts": list(getattr(turn, "recorded_system_prompts", ()) or ()),
            "prompt_tokens": len(turn.prompt_ids), "output_tokens": len(turn.output_ids),
            "finish_reason": turn.finish_reason,
            "progress_after": copy.deepcopy(progress_after),
            "thinking": None,
            "reasoning_parser": self.reasoning_parser,
        }
        if getattr(turn, "thinking_budget_metadata", None) is not None:
            record["thinking_budget"] = dict(turn.thinking_budget_metadata)
            record["forced_output_indices"] = list(turn.forced_output_indices)
        if self.reasoning_parser:
            try:
                from slime.agent.parsing import parse_model_output

                # Match the adapter's reasoning parser, without re-parsing tools.
                # Keep thinking separate from messages used for prompt replay.
                record["thinking"] = parse_model_output(
                    raw_output, tools_schema=None, tool_parser_name=None,
                    reasoning_parser_name=self.reasoning_parser,
                ).reasoning if raw_output else ""
            except Exception as exc:
                # Preserve the conversation and raw output even if parsing fails.
                record["thinking_error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("Could not record thinking (sid=%s, turn=%s)", sid, number)
        if self.keep_raw_output or "thinking_error" in record:
            record["raw_output"] = raw_output
        log.record(record)
        self._notify_summary(log)

    def finalize(self, sid, metadata):
        if not isinstance(metadata, dict):
            raise ValueError("Final result must be an object")
        with self._lock:
            progress = metadata.get("robot_result") or metadata.get("robot_progress")
            if not metadata.get("robot_result") and not (progress or {}).get("terminal"):
                progress = None
            self.complete_turn(sid, progress)
            log = self._log(sid)
            log.finalize(metadata)
            self._notify_summary(log)
            self.logs.pop(sid, None)


def relative_episode_path(value):
    if (not isinstance(value, str) or not value or value in {".", ".."}
            or "/" in value or "\\" in value or "\x00" in value):
        raise ValueError("Episode path must be a single directory name")
    return value


def validate_summary(summary):
    if (type(summary.get("completed")) is not bool
            or any(type(summary.get(key)) is not int or summary[key] < 0
                   for key in ("turns", "committed_bytes"))):
        raise ValueError("Invalid episode summary counters or completion state")
    revision = summary.get("summary_revision")
    if revision is not None and (type(revision) is not int or revision < 0):
        raise ValueError("summary_revision must be a nonnegative integer")
    relative_episode_path(summary.get("relative_path"))
    for key in ("created_at", "updated_at"):
        value = summary.get(key)
        if not isinstance(value, str) or datetime.fromisoformat(value).tzinfo is None:
            raise ValueError(f"{key} requires an ISO timestamp with timezone")


def load_snapshot(path):
    snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(snapshot, dict) or snapshot.get("schema_version") != SNAPSHOT_VERSION
            or type(snapshot.get("revision")) is not int or snapshot["revision"] < 0
            or not isinstance(snapshot.get("episodes"), dict)
            or not isinstance(snapshot.get("published_at"), str)):
        raise ValueError("Invalid episode summary snapshot")
    for episode_id, summary in snapshot["episodes"].items():
        if not isinstance(summary, dict) or not episode_id or summary.get("session_id") != episode_id:
            raise ValueError("Invalid episode in summary snapshot")
        validate_summary(summary)
    return snapshot


class EpisodeIndexer:
    """One owner per run. Updates never perform filesystem I/O."""

    def __init__(self, directory, sync_interval=DEFAULT_SYNC_INTERVAL):
        if isinstance(sync_interval, bool) or not math.isfinite(sync_interval) or sync_interval <= 0:
            raise ValueError("Summary sync interval must be positive and finite")
        self.directory = Path(directory).resolve()
        self.path = self.directory / SNAPSHOT_NAME
        self.sync_interval = float(sync_interval)
        self._lock, self._flush_lock = RLock(), Lock()
        self._stop = Event()
        self._episodes = {}
        self._revision = 0
        self._published_revision = -1
        self._published_at = None
        self._last_error = None
        self._closed = False
        self._restore()
        self._thread = Thread(target=self._sync_loop, name="episode-summary-sync", daemon=True)
        self._thread.start()

    def _restore(self):
        try:
            snapshot = load_snapshot(self.path)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError):
            logger.exception("Rebuilding invalid summary snapshot: %s", self.path)
        else:
            self._episodes = snapshot["episodes"]
            self._revision = self._published_revision = snapshot["revision"]
            self._published_at = snapshot["published_at"]
        # Replay committed logs once at startup, including per-turn progress.
        if not self.directory.exists():
            return
        with os.scandir(self.directory) as entries:
            paths = [Path(entry.path) for entry in entries if entry.is_dir(follow_symlinks=False)]
        for folder in sorted(paths):
            try:
                summary = read_summary(folder)
                previous = self._episodes.get(summary["session_id"])
                if previous and previous["relative_path"] != folder.name:
                    if summary.get("updated_at", "") <= previous.get("updated_at", ""):
                        continue
                    self._episodes.pop(summary["session_id"])
                self.update_episode(summary["session_id"], {**summary, "relative_path": folder.name})
            except FileNotFoundError:
                continue
            except (OSError, ValueError, TypeError, KeyError):
                logger.exception("Could not recover episode summary: %s", folder)

    def update_episode(self, episode_id, metrics):
        """Apply recorder summaries, rejecting stale revisions and late updates."""
        relative_episode_path(episode_id)
        if not isinstance(metrics, dict):
            raise ValueError("Episode metrics must be an object")
        # Detach caller-owned nested values, and reject non-JSON/NaN payloads
        # before they could poison every subsequent periodic snapshot.
        metrics = json.loads(json.dumps(metrics, ensure_ascii=False, allow_nan=False))
        if metrics.get("session_id", episode_id) != episode_id:
            raise ValueError("Episode ID does not match summary session_id")
        revision = metrics.get("summary_revision")
        if revision is not None and (type(revision) is not int or revision < 0):
            raise ValueError("summary_revision must be a nonnegative integer")
        with self._lock:
            if self._closed:
                raise RuntimeError("Summary store is closed")
            previous = self._episodes.get(episode_id)
            if previous is not None:
                if revision is not None and revision <= previous.get("summary_revision", -1):
                    return False
                # A late turn must not reopen or alter a final result.
                if previous["completed"] and not metrics.get("completed", False):
                    return False
                if metrics.get("relative_path", previous["relative_path"]) != previous["relative_path"]:
                    raise ValueError("Episode directory cannot change")
            timestamp = now()
            summary = {"session_id": episode_id, "relative_path": episode_id,
                       "created_at": timestamp, "updated_at": timestamp, "completed": False, "task_success": None,
                       "turns": 0, "committed_bytes": 0, **(previous or {}), **metrics}
            if previous:
                summary["updated_at"] = max(previous["updated_at"], summary["updated_at"])
            if "updated_at" not in metrics:
                summary["updated_at"] = timestamp
            validate_summary(summary)
            if summary == previous:
                return False
            self._episodes[episode_id] = summary
            self._revision += 1
            return True

    def get_episode(self, episode_id):
        with self._lock:
            return copy.deepcopy(self._episodes.get(episode_id))

    def status(self):
        with self._lock:
            return {"directory": str(self.directory), "episodes": len(self._episodes),
                    "revision": self._revision, "published_revision": self._published_revision,
                    "published_at": self._published_at, "last_error": self._last_error,
                    "sync_interval": self.sync_interval}

    def flush(self):
        # Serialize publication separately so slow NAS writes don't block update_episode.
        with self._flush_lock:
            with self._lock:
                if self._revision == self._published_revision:
                    return self._published_revision
                snapshot = {"schema_version": SNAPSHOT_VERSION, "revision": self._revision,
                            "published_at": now(), "sync_interval": self.sync_interval,
                            "episodes": copy.deepcopy(self._episodes)}
            try:
                write_json(self.path, snapshot)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                raise
            with self._lock:
                self._published_revision = snapshot["revision"]
                self._published_at = snapshot["published_at"]
                self._last_error = None
            return snapshot["revision"]

    def _sync_loop(self):
        while not self._stop.wait(self.sync_interval):
            try:
                self.flush()
            except Exception:
                logger.exception("Could not publish episode summaries; will retry: %s", self.path)

    def close(self):
        with self._lock:
            self._closed = True
        self._stop.set()
        self._thread.join()
        return self.flush()
