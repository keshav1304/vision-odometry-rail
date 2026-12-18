import io
import zipfile

import numpy as np
import pytest

from railvo.data.railbench import extract_member, speed_from_positions


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_extract_member_and_crc(method):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        z.writestr("a/first.png", b"x" * 100)
        z.writestr("a/second.png", b"hello" * 50)
        info = z.infolist()[1]
    blob = buf.getvalue()[info.header_offset :]
    assert extract_member(blob, info) == b"hello" * 50
    bad = bytearray(blob)
    bad[45] ^= 0xFF
    with pytest.raises(Exception):  # noqa: B017 - zlib.error or OSError, depending on the method
        extract_member(bytes(bad), info)


def test_speed_from_positions():
    t = np.arange(0, 3, 0.1)
    xyz = np.column_stack([3 * t, -4 * t, 0 * t])
    assert np.allclose(speed_from_positions(t, xyz, 0.5), 5)


def test_download_retries_when_the_server_hangs_up(monkeypatch):
    import http.client
    import io

    from railvo.data import railbench

    class Reply(io.BytesIO):
        status = 206

    replies = [http.client.IncompleteRead(b"ab", 2), Reply(b"abcd")]

    def urlopen(*_, **__):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(railbench.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(railbench.time, "sleep", lambda _: None)
    assert railbench._get("http://x", 0, 4) == b"abcd"
