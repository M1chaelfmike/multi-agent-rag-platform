"""Explicit maintenance command for upgrading a committed Bootstrap database."""

import argparse
import asyncio
import sys

from app.db.bootstrap_runtime import upgrade_committed
from app.db.bootstrap_store import BootstrapError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="Exact committed database name")
    parser.add_argument("--expected-revision", required=True, help="Expected current Alembic revision")
    args = parser.parse_args()
    try:
        revision = asyncio.run(upgrade_committed(args.database, args.expected_revision))
    except BootstrapError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError:
        print("BOOTSTRAP_INVALID", file=sys.stderr)
        return 1
    print(f"DATABASE_READY revision={revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
