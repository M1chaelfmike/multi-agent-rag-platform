"""Local managed V5 identity operations. Passwords are accepted only on a terminal."""
import argparse
import asyncio
from getpass import getpass, GetPassWarning
import sys
import warnings

from pydantic import SecretStr

from app.db.bootstrap_runtime import bootstrap_store, managed_manager, postgres
from app.db.bootstrap_store import V5_APP
from app.repositories.identity import IdentityRepository
from app.services.authentication import manage
from app.services.user_admin import initialize_super_admin


async def execute(action, subject, password, name=None):
    store = bootstrap_store()
    target, _ = store.load()
    target.require_role(V5_APP)
    manager = managed_manager()
    try:
        if (await postgres.inspect_read_only(manager.engine)).state != "DATABASE_READY":
            raise RuntimeError("Database unavailable")
        async with manager.session_factory() as db:
            if action == "prune":
                async with db.begin():
                    await IdentityRepository(db).prune()
            elif action == "init-super-admin":
                await initialize_super_admin(db, subject, name, password)
            else:
                await manage(db, action, subject, password)
    finally:
        await manager.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["create", "disable", "password", "init-super-admin", "prune"],
    )
    parser.add_argument("subject", nargs="?")
    parser.add_argument("--name", help="Display name for init-super-admin")
    args = parser.parse_args()
    if bool(args.subject) != (args.action != "prune"):
        parser.error("Only prune omits the subject")
    if args.action == "init-super-admin" and not (args.name and args.name.strip()):
        parser.error("init-super-admin requires --name")
    if args.name and args.action != "init-super-admin":
        parser.error("--name is only valid for init-super-admin")
    password = None
    try:
        if args.action in {"create", "password", "init-super-admin"}:
            if not sys.stdin.isatty():
                raise ValueError("Interactive terminal required")
            warnings.simplefilter("error", GetPassWarning)
            password = SecretStr(getpass("Password (12-256 characters): "))
            if password != SecretStr(getpass("Confirm password: ")):
                raise ValueError("Confirmation failed")
        asyncio.run(execute(args.action, args.subject, password, args.name))
    except Exception:
        sys.exit("Identity operation failed")
    print("Identity operation completed")


if __name__ == "__main__":
    main()
