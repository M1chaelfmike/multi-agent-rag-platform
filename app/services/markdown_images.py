"""Read table illustrations retained inside an immutable MinerU parse bundle."""
from html.parser import HTMLParser
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from app.repositories import versions
from app.services.parse_bundle import LIMIT


class _Sources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.paths.add(dict(attrs).get("src"))


def local_reference(markdown: bytes, filename: str) -> bool:
    if not re.fullmatch(r"[a-f0-9]{64}\.(?:png|jpe?g|webp)", filename):
        return False
    path = "images/" + filename
    if path.encode() not in markdown:
        return False
    parser = _Sources()
    parser.feed(markdown.decode("utf8"))
    parser.close()
    return path in parser.paths


def _member(archive, name):
    item, = [i for i in archive.infolist() if i.filename == name]
    if item.orig_filename != name or not 0 < item.file_size <= LIMIT:
        raise LookupError
    return archive.read(item)


def read_local_image(bundles, parse, filename):
    # Local names identify archive members, not necessarily the SHA of encoded JPEGs.
    # versions.read verifies the bytes of the entire parse against its pinned digest.
    data, proof = versions.read(bundles, parse)
    try:
        with ZipFile(BytesIO(data)) as envelope:
            payload = _member(envelope, "result.zip")
        with ZipFile(BytesIO(payload)) as result:
            md, = [n for n in result.namelist() if n.endswith(".md")]
            if not local_reference(_member(result, md), filename):
                raise LookupError
            member = str(PurePosixPath(md).parent / "images" / filename)
            image = _member(result, member)
    except (ValueError, BadZipFile, ZlibError, RuntimeError, EOFError) as exc:
        raise LookupError from exc
    ext = filename.rsplit(".", 1)[1]
    magic = {"jpg": b"\xff\xd8\xff", "jpeg": b"\xff\xd8\xff", "png": b"\x89PNG\r\n\x1a\n", "webp": b"RIFF"}
    if not image.startswith(magic[ext]) or (ext == "webp" and image[8:12] != b"WEBP"):
        raise LookupError
    proof.check()
    return image
