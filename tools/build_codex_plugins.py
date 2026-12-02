"""Build portable native Codex plugin packages without importing Neso."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.plugin_build import build_marketplace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New marketplace output directory')
    parser.add_argument('plugins', nargs='*', help='Registered plugin IDs; defaults to all plugins')
    args = parser.parse_args()
    print(build_marketplace(args.output, args.plugins or None))


if __name__ == '__main__':
    main()
