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
