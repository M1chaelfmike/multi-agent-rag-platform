import pytest
from pydantic import SecretStr
from starlette.requests import Request

from app.api import authentication
from app.core.identity import IdentitySettings


@pytest.mark.asyncio
@pytest.mark.parametrize("browser_only", [True, False])
async def test_login_cookie_lifetime(monkeypatch, browser_only):
    async def fake_login(db, subject, password, ttl):
        assert ttl == (None if browser_only else 900)
        return SecretStr("test-token")

    async def receive():
        return {"type": "http.request", "body": b'{"subject":"reader","password":"test"}'}

    monkeypatch.setattr(authentication, "login", fake_login)
    monkeypatch.setattr(authentication, "_window", authentication.LoginWindow())
    request = Request({
        "type": "http", "method": "POST", "scheme": "https", "path": "/auth/login",
        "headers": [(b"host", b"localhost"), (b"origin", b"https://localhost"),
                    (b"x-cdp-csrf", b"1"), (b"content-type", b"application/json")],
    }, receive)
    settings = IdentitySettings(browser_session_only=browser_only, session_seconds=900)
    response = await authentication.sign_in(request, None, settings)
    cookie = response.headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("secure", "httponly", "samesite=strict", "path=/"))
    if browser_only:
        assert "max-age" not in cookie and "expires" not in cookie
    else:
        assert "max-age=900" in cookie

