"""The active version and its own verified parse must both reference an inline image."""
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from app.services import markdown_images as images

NAME = "a" * 64 + ".jpg"
TAG = f'<td><img src="images/{NAME}"></td>'.encode()
BODY = b"\xff\xd8\xff\xe0" + b"jpeg content"


def packed(parts):
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for key, value in parts.items():
            archive.writestr(key, value)
    return out.getvalue()


def resolve(monkeypatch, markdown=TAG, folder="paper/vlm", body=BODY):
    inner = packed({"paper/vlm/paper.md": markdown, folder + "/images/" + NAME: body})
    outer = packed({"result.zip": inner})
    proof = SimpleNamespace(check=lambda: None)
    monkeypatch.setattr(images.versions, "read", lambda *_: (outer, proof))
    return images.read_local_image(None, None, NAME)


def test_owned_table_member(monkeypatch):
    assert images.local_reference(TAG, NAME)
    assert resolve(monkeypatch) == BODY


@pytest.mark.parametrize("body", [
    b"images/" + NAME.encode(), b"<!--" + TAG + b"-->",
    TAG.replace(b"images/", b"https://example.invalid/images/"),
    TAG.replace(b"images/", b"../images/"), TAG.replace(b"src", b"data-src"),
    TAG.replace(b"a" * 64, b"b" * 64),
])
def test_unowned_reference(monkeypatch, body):
    assert not images.local_reference(body, NAME)
    with pytest.raises(LookupError):
        resolve(monkeypatch, markdown=body)


def test_wrong_member_or_type(monkeypatch):
    with pytest.raises(LookupError):
        resolve(monkeypatch, folder="different")
    with pytest.raises(LookupError):
        resolve(monkeypatch, body=b"<html>")
    assert not images.local_reference(TAG, "../" + NAME)
