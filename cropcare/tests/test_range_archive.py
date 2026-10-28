import io
import zipfile
from types import SimpleNamespace

import pytest
from cropcare.range_archive import RangeArchive


class Response:
    def __init__(self, content, status, content_range):
        self.status_code = status
        self.headers = {"Content-Range": content_range}
        self.raw = io.BytesIO(content)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


def test_actual_zip_member_crc_using_only_ranges_and_budget(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("class/one.txt", b"leaf evidence")
        archive.writestr("class/other.txt", b"other image")
    content = buffer.getvalue()
    calls = []

    def get(url, headers, **kwargs):
        start, end = map(int, headers["Range"][6:].split("-"))
        calls.append((start, end))
        return Response(
            content[start : end + 1], 206, f"bytes {start}-{end}/{len(content)}"
        )

    monkeypatch.setattr(
        "cropcare.range_archive.requests.Session",
        lambda: SimpleNamespace(get=get, close=lambda: None),
    )
    with RangeArchive("https://example.org/pinned.zip", len(content), 8192) as stream:
        with zipfile.ZipFile(stream) as archive:
            assert archive.read("class/one.txt") == b"leaf evidence"
        assert stream.transferred == sum(end - start + 1 for start, end in calls)
        assert stream.requests
        stream.seek(0)
        assert stream.tell() == 0
        stream.max_bytes = stream.transferred + 1
        with pytest.raises(ValueError, match="budget"):
            stream.read(2)


@pytest.mark.parametrize(
    "status,header,body,message",
    [
        (200, "bytes 0-2/10", b"abc", "honor"),
        (206, "bytes 0-2/11", b"abc", "length changed"),
        (206, "bytes 0-2/10", b"ab", "body length"),
        (206, "bytes 0-2/10", b"abcd", "body length"),
    ],
)
def test_range_server_must_match_exact_bounded_request(
    monkeypatch, status, header, body, message
):
    monkeypatch.setattr(
        "cropcare.range_archive.requests.Session",
        lambda: SimpleNamespace(
            get=lambda *a, **kw: Response(body, status, header), close=lambda: None
        ),
    )
    with RangeArchive("https://example.org/a.zip", 10) as stream:
        with pytest.raises(ValueError, match=message):
            stream.read(3)
        assert stream.position == 0 and stream.transferred == 0
