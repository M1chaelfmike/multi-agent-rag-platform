"""First-login enforcement. PG cases need a fresh explicitly isolated validation DB."""
from io import BytesIO
import os
import secrets

import pytest
from sqlalchemy import text

from app.api.authentication import COOKIE
from app.repositories.identity import INITIAL_SCRYPT_V1, SCRYPT_V1
from app.services import authentication as auth, initial_accounts as initial
from tests.test_v5_user_admin import (
    SESSION, USERS, integration, password, signed_in,
)


def test_protected_password_input_is_single_line_and_never_accepts_a_terminal():
    raw = secrets.token_urlsafe(20).encode()
    assert initial.read_password(BytesIO(raw + b"\r\n")).get_secret_value().encode() == raw
    with pytest.raises(initial.InitializationError):
        initial.read_password(BytesIO(raw + b"\n" + raw))
    terminal = BytesIO(raw)
    terminal.isatty = lambda: True
    with pytest.raises(initial.InitializationError):
        initial.read_password(terminal)
    with pytest.raises(ValueError):
        initial.read_password(BytesIO(b""))


@pytest.mark.asyncio
async def test_regular_password_and_initial_verifiers_remain_distinct():
    secret = password()
    normal = await auth.password_verifier(secret)
    temporary = await auth.password_verifier(secret, initial=True)
    assert normal[0] == SCRYPT_V1 and temporary[0] == INITIAL_SCRYPT_V1
    assert len(normal) == len(temporary) == 49
    assert normal[1:17] != temporary[1:17]
    for stored in (normal, temporary):
        assert await auth.verify_password(secret, stored)
        assert not await auth.verify_password(password(), stored)
    assert not await auth.verify_password(secret, b"\x00" + normal[1:])


@pytest.mark.skipif(
    os.getenv("CDP_TEST_INITIAL_ACCOUNTS") != "1"
    or os.getenv("CDP_S12_TEST_DATABASE") != "cdp_v5_s6_check"
    or not os.getenv("CDP_USER_ADMIN_TEST_CREDENTIALS"),
    reason="Requires a fresh isolated PG17 and explicit temporary credentials",
)
@integration
async def test_three_initial_accounts_must_rotate_before_use(factory):
    secret = password()
    async with factory.begin() as db:
        await initial.initialize(db, secret)
        salts, hashes = (await db.execute(text("""
            SELECT count(DISTINCT substring(password_hash FROM 2 FOR 16)),
                   count(DISTINCT password_hash) FROM local_credentials
        """))).one()
        assert salts == hashes == 3
        assert await initial.rotation_pending(db)
    with pytest.raises(initial.InitializationError, match="FRESH_DATABASE_REQUIRED"):
        async with factory.begin() as db:
            await initial.initialize(db, password())

    for subject, name, role in initial.ACCOUNTS:
        async with signed_in(factory, subject, secret) as http:
            session = (await http.get(SESSION)).json()
            assert (session["employee_id"], session["name"], session["role"]) == (subject, name, role)
            assert session["password_change_required"] is True
            for path in (USERS, "/api/v1/auth/me", "/api/v1/models/registry"):
                denied = await http.get(path)
                assert denied.status_code == 403 and denied.json()["detail"] == "PASSWORD_CHANGE_REQUIRED"
            token = http.cookies[COOKIE]
            async with factory.begin() as db:
                assert await auth.resolve_context(db, token) is None
            async with factory() as db:
                assert await auth.authenticate(db, token) is None
            change_url = USERS + "/me/password"
            old = secret.get_secret_value()
            repeated = await http.post(change_url, json=dict(
                current_password=old, new_password=old, new_password_confirm=old,
            ))
            assert repeated.status_code == 400 and repeated.json()["detail"] == "INITIAL_PASSWORD_REUSED"
            replacement = password()
            new = replacement.get_secret_value()
            changed = await http.post(change_url, json=dict(
                current_password=old, new_password=new, new_password_confirm=new,
            ))
            assert changed.status_code == 204
            assert (await http.get(SESSION)).status_code == 401
        async with signed_in(factory, subject, replacement) as http:
            assert not (await http.get(SESSION)).json().get("password_change_required")
            assert (await http.get(USERS)).status_code == (403 if role == "USER" else 200)
            if role != "SUPER_ADMIN":
                assert (await http.get("/api/v1/models/registry")).status_code == 403
            assert (await http.post("/api/v1/auth/logout")).status_code == 204
        async with factory.begin() as db:
            assert await initial.rotation_pending(db) == (subject != "USER01")
