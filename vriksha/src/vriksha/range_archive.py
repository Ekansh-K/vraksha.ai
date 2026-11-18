"""Read bounded samples from a public ZIP without downloading the full archive."""

import io
import re

import requests


class RangeArchive(io.RawIOBase):
    """A seekable read-only HTTP range stream with a strict transfer budget."""

    def __init__(self, url, size, max_bytes=32 * 1024 * 1024):
        if size <= 0 or max_bytes <= 0:
            raise ValueError("Use a positive archive size and transfer budget")
        self.url, self.size, self.max_bytes = url, size, max_bytes
        self.position, self.transferred = 0, 0
        self.session = requests.Session()
        self.requests = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        target = (
            offset
            if whence == io.SEEK_SET
            else self.position + offset
            if whence == io.SEEK_CUR
            else self.size + offset
            if whence == io.SEEK_END
            else -1
        )
        if target < 0:
            raise ValueError("Invalid archive seek")
        self.position = target
        return target

    def read(self, size=-1):
        size = min(self.size - self.position, self.size if size < 0 else size)
        if size <= 0:
            return b""
        if self.transferred + size > self.max_bytes:
            raise ValueError("Archive sample exceeds the transfer budget")
        start, end = self.position, self.position + size - 1
        with self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(20, 40),
        ) as response:
            if response.status_code != 206:
                raise ValueError("Server did not honor bounded byte-range request")
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match or tuple(map(int, match.groups())) != (start, end, self.size):
                raise ValueError("Archive range or published length changed")
            # Bounded read also rejects a server that sends more than declared.
            content = response.raw.read(size + 1)
            if len(content) != size:
                raise ValueError("Archive range body length mismatch")
        self.transferred += size
        self.position += size
        self.requests.append({"start": start, "end": end, "bytes": size})
        return content

    def close(self):
        self.session.close()
        super().close()
