"""Verify sealed plugins before a local Codex session."""
import hashlib
import json
from pathlib import Path

def package_files(directory):
    """Verify before copying; never import plugin code into the trainer."""
    root = Path(directory)
    manifest = json.loads((root / "runtime_manifest.json").read_text())
    receipt = json.loads((root / "package_receipt.json").read_text())
    identity = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()
    if identity != manifest["runtime_sha256"] or identity != receipt["runtime_sha256"]:
        raise ValueError("Plugin runtime identity mismatch")
    expected = {**manifest["files"],
                ".agents/plugins/marketplace.json": receipt["marketplace_sha256"]}
    for name, digest in expected.items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or not path.is_file() or not path.resolve().is_relative_to(root.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError("Plugin file changed: " + name)
    for name in receipt.get("skill_paths", {}).values():
        if name not in manifest["files"] or (root / name).stat().st_size > 8000:
            raise ValueError("Native skill must be sealed and fit the verified 8000-byte delivery limit: " + name)
    return receipt, sorted(set(expected) | {"runtime_manifest.json", "package_receipt.json"})
