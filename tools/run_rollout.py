"""Evaluate fixed JSONL tasks using Codex and isolated simulator MCP services."""

import argparse
import asyncio
import math
from pathlib import Path

from neso.rollout.evaluate import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory; never overwrite results")
    parser.add_argument("--adapter-url", help="Neso adapter URL; omit to use Codex's OpenAI provider")
    parser.add_argument("--model", default="Neso")
    parser.add_argument("--reasoning-effort", help="Codex model_reasoning_effort; 27B: low/medium/xhigh; 4B: medium")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--auth-file", type=Path, help="Explicit Codex auth.json to copy into each temporary private home")
    parser.add_argument("--simulator-python", help="Otherwise use LIBERO_PY_EXECUTABLE / ROBODOJO_PY_EXECUTABLE")
    parser.add_argument("--pipeline", choices=("raw", "triangulation", "rgbd-grounding"))
    parser.add_argument("--repeat", type=int, default=1, help="Repeat each fixed initial state (does not change seeds)")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float,
                        help="Optional per-episode seconds; default: unlimited for LIBERO, 1800 for RoboDojo")
    parser.add_argument("--seed", type=int, default=1234, help="Task-prompt template selection seed")
    parser.add_argument("--tool-timeout", type=float, default=300,
                        help="Codex MCP call and geometry plugin transport timeout in seconds")
    parser.add_argument("--context-length", type=int, default=65536)
    args = parser.parse_args()
    if args.adapter_url and args.reasoning_effort is not None:
        from neso.agent.adapters import REASONING_EFFORTS
        if args.reasoning_effort not in REASONING_EFFORTS:
            parser.error("Neso --reasoning-effort must be low, medium, or xhigh (4B supports medium only)")
    if (args.repeat < 1 or args.concurrency < 1 or args.context_length < 1
            or (args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0))
            or not math.isfinite(args.tool_timeout) or not 0 < args.tool_timeout <= 3600):
        parser.error("Counts/context must be positive; timeouts must be finite; tool timeout must be <= 3600")
    try:
        if not args.adapter_url and args.model == "Neso":
            parser.error("Provide --adapter-url for a Neso checkpoint or --model for the OpenAI provider")
        raise SystemExit(asyncio.run(run(args)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
