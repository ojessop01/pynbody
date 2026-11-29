import errno
import os

import numpy as np
import pytest

from pynbody.util.bulk_read import direct

needs_direct_io = pytest.mark.skipif(not (hasattr(os, 'O_DIRECT') and hasattr(os, 'preadv')),
                                     reason="Direct I/O is not available")


@pytest.fixture
def data_file(tmp_path):
    """A file whose size is not a multiple of the block size, and what it holds"""
    data = np.random.default_rng(1).integers(0, 256, 100_003, dtype=np.uint8).tobytes()
    path = tmp_path / "data"
    path.write_bytes(data)
    return str(path), data


def _check_reads(f, data):
    for offset, nbytes in [(0, 4), (0, len(data)), (1, 8), (4095, 2), (4096, 4096), (5000, 60_001),
                           (len(data) - 3, 3), (len(data) - 5000, 5000)]:
        f.seek(offset)
        assert f.tell() == offset
        buf = bytearray(nbytes)
        assert f.readinto(buf) == nbytes
        assert buf == data[offset:offset + nbytes]
        f.seek(offset)
        assert f.read(nbytes) == data[offset:offset + nbytes]
    # reading past the end gives what there is, as for any file
    f.seek(len(data) - 10)
    assert f.read(100) == data[-10:]
    assert f.read(100) == b""
    f.seek(len(data) + 10_000)
    assert f.read(4) == b""
    f.seek(-7, os.SEEK_END)
    assert f.read() == data[-7:]


@pytest.mark.parametrize("max_request_nbytes", [8192, 8 * 1024 * 1024])
def test_reads_from_any_offset(data_file, monkeypatch, max_request_nbytes):
    monkeypatch.setattr(direct, "_max_request_nbytes", max(max_request_nbytes, 2 * direct._alignment))
    path, data = data_file
    with direct.open_direct(path) as f:
        assert f.name == path
        _check_reads(f, data)
    assert f.closed


@needs_direct_io
def test_falls_back_if_file_cannot_be_opened_for_direct_io(data_file, monkeypatch):
    path, data = data_file

    def fail(path):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(direct, "_DirectFile", fail)
    with direct.open_direct(path) as f:
        _check_reads(f, data)


@needs_direct_io
def test_falls_back_if_file_cannot_be_read_with_direct_io(data_file, monkeypatch):
    import fcntl
    path, data = data_file
    preadv = os.preadv
    refused = []

    def preadv_without_direct_io(fd, buffers, offset):
        if not refused:
            refused.append(offset)
            raise OSError(errno.EINVAL, "Invalid argument")
        assert not fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
        return preadv(fd, buffers, offset)

    monkeypatch.setattr(os, "preadv", preadv_without_direct_io)
    with direct.open_direct(path) as f:
        _check_reads(f, data)
    assert len(refused) == 1


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        direct.open_direct(str(tmp_path / "missing"))
