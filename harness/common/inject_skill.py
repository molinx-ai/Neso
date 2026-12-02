"""Send the installed Skill to Codex as SessionStart context."""

import json
from pathlib import Path
import sys


def main(skill_path):
    try:
        body = skill_path.read_bytes().decode("utf-8")
        if not body.strip():
            raise ValueError("Skill is empty")
    except (OSError, ValueError) as error:
        print(json.dumps({
            "continue": False,
            "stopReason": f"Could not load {skill_path.parent.name} Skill ({type(error).__name__})",
        }))
        return
    print(json.dumps({
        "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": body},
    }))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
