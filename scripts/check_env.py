"""Report which credentials are configured, without printing their values.

Usage:  python scripts/check_env.py
Exit code 0 if all required credentials are set, 1 otherwise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import credential_status, load_settings  # noqa: E402


def main() -> int:
    status = credential_status(load_settings())
    for name, is_set in status.items():
        print(f"{name:<16} {'set' if is_set else 'NOT SET'}")
    missing = [n for n, ok in status.items() if not ok]
    if missing:
        print(f"\nMissing: {', '.join(missing)} — copy .env.example to .env and fill them in.")
        return 1
    print("\nAll required credentials are set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
