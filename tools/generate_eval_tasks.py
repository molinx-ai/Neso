"""Export fixed LIBERO evaluation tasks from the installed benchmark catalog."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial"],
                        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--init-states", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--pipeline", choices=["raw", "triangulation", "rgbd-grounding"], default="raw")
    args = parser.parse_args()
    if len(set(args.suites)) != len(args.suites) or len(set(args.init_states)) != len(args.init_states):
        parser.error("Suites and initial states must not contain duplicates")
    if any(index < 0 for index in args.init_states):
        parser.error("Initial states must be nonnegative")
    from neso.environments.backends.libero import Libero, numpy_safe_globals
    rows = []
    for suite in args.suites:
        catalog = Libero._task_suite(suite)
        for task_index, name in enumerate(catalog.get_task_names()):
            with numpy_safe_globals():
                states = catalog.get_task_init_states(task_index)
            if max(args.init_states) >= len(states):
                parser.error(f"{suite}/{name} has only {len(states)} initial states")
            prompt = catalog.get_task(task_index).language
            for init_state in args.init_states:
                rows.append({"prompt": prompt, "metadata": {"pipeline": args.pipeline, "robot": {
                    "environment": "libero", "init_kwargs": {"suite": suite, "task": name},
                    "reset_kwargs": {"init_state": init_state}}}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} episodes to {args.output}")


if __name__ == "__main__":
    main()
