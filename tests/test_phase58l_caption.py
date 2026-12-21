import pytest

from app.services.caption_checkpoint import CaptionCheckpoint


def test_encrypted_resume_is_image_and_run_scoped(tmp_path):
    c = CaptionCheckpoint(tmp_path, b"x"*32, b"run-1")
    c.write("image", "private caption")
    c.write("image", "another")
    assert b"private" not in c.path("image").read_bytes()
    assert CaptionCheckpoint(tmp_path, b"x"*32, b"run-1").read("image") == "private caption"
    assert CaptionCheckpoint(tmp_path, b"x"*32, b"run-2").read("image") is None
    c.path("other").write_bytes(c.path("image").read_bytes())
    with pytest.raises(ValueError):
        c.read("other")
    with pytest.raises(ValueError):
        CaptionCheckpoint(tmp_path, b"y"*32, b"run-1").read("image")
    c.discard(["image", "other"])
    assert not list(tmp_path.iterdir())
