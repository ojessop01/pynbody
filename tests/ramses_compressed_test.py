import os
import shutil
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

import pynbody
from pynbody.snapshot.ramses import _compressed, compress_output, decompress_output

zstandard = pytest.importorskip("zstandard")

# (output_00080 has no RT file, so pynbody warns about how it takes its times)
pytestmark = pytest.mark.filterwarnings("ignore:Assumed times to be in conformal units:UserWarning")

_output = "testdata/ramses/output_00080"
_binary = "testdata/ramses/output_00080/hydro_00080.out00001"


@pytest.fixture
def small_frames(monkeypatch):
    """Frames small enough that reads of the test files cross many of them"""
    monkeypatch.setattr(_compressed, "frame_nbytes", 4096)


@pytest.mark.parametrize("length", [0, 7, 64, 1001])
def test_shuffle_round_trip(length):
    data = np.random.default_rng(length).integers(0, 256, length, dtype=np.uint8).tobytes()
    shuffled = _compressed._shuffle(data, 8)
    assert _compressed._unshuffle(shuffled, 8).tobytes() == data
    # the first bytes of the shuffled data are the first byte of each element
    npt.assert_array_equal(shuffled[:length // 8], np.frombuffer(data, np.uint8)[:length // 8 * 8:8])


@pytest.mark.parametrize("shuffle", [False, True])
def test_reads_match_original(tmp_path, small_frames, shuffle):
    original = Path(_binary).read_bytes()
    target = tmp_path / "f"
    assert _compressed.compress_file(_binary, target, shuffle=shuffle) == _compressed._uncompressed_hash(_binary)
    assert _compressed.is_compressed(target) and not _compressed.is_compressed(_binary)
    assert os.path.getsize(target) < len(original)
    rng = np.random.default_rng(1)
    with _compressed.open_binary(target) as f:
        assert f.size() == len(original)
        for _ in range(200):
            start, n = int(rng.integers(0, len(original))), int(rng.integers(0, len(original) // 3))
            f.seek(start)
            buf = np.empty(n, dtype=np.uint8)
            got = f.readinto(memoryview(buf))
            assert buf[:got].tobytes() == original[start:start + n]
            f.seek(start)
            assert f.read(n) == original[start:start + n]
        f.seek(-3, os.SEEK_END)
        assert f.read() == original[-3:]


def test_unshuffled_files_are_ordinary_zstd(tmp_path):
    """Without shuffling, decompressing the file with any zstd decoder gives the original"""
    _compressed.compress_file(_binary, tmp_path / "f", shuffle=False)
    with open(tmp_path / "f", 'rb') as f:
        restored = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()
    assert restored == Path(_binary).read_bytes()


def test_other_zstd_files_are_refused(tmp_path):
    with open(_binary, 'rb') as i, open(tmp_path / "f", 'wb') as o:
        zstandard.ZstdCompressor().copy_stream(i, o)
    with pytest.raises(OSError, match="not by pynbody"):
        _compressed.open_binary(tmp_path / "f")


def test_damaged_file_is_not_read(tmp_path, small_frames):
    target = tmp_path / "f"
    _compressed.compress_file(_binary, target)
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0xff
    target.write_bytes(bytes(data))
    with pytest.raises(OSError, match="damaged"):
        with _compressed.open_binary(target) as f:
            f.read()


def _same_arrays(f, g):
    for fam, keys in (("g", ("rho", "p", "vel", "pos", "smooth")), ("dm", ("pos", "vel", "mass", "iord")),
                      ("s", ("pos", "mass", "tform"))):
        for k in keys:
            npt.assert_array_equal(getattr(f, fam)[k], getattr(g, fam)[k], err_msg=f"{fam}/{k}")


def test_compress_and_decompress_output(tmp_path, small_frames):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    names = [n for n in os.listdir(work) if _compressed.binary_file.search(n)]
    parts = {n: (work / n).read_bytes() for n in names if n.startswith("part_")}

    summary = compress_output(work, exclude=("part_",), threads=4)
    assert summary['files'] == len(names) - len(parts)
    assert summary['bytes_after'] < summary['bytes_before']
    for n in names:
        assert _compressed.is_compressed(work / n) == (n not in parts), n
    assert all((work / n).read_bytes() == b for n, b in parts.items())
    assert sorted(os.listdir(work)) == sorted(os.listdir(_output))  # (no temporary files left)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))
    # partial loads read byte ranges, which decompress only the frames covering them
    npt.assert_array_equal(pynbody.load(_output, cpus=[2, 3]).g['rho'], pynbody.load(str(work), cpus=[2, 3]).g['rho'])

    # compressing again leaves compressed files as they are
    sizes = {n: os.path.getsize(work / n) for n in names}
    compress_output(work, exclude=("part_",), threads=4)
    assert {n: os.path.getsize(work / n) for n in names} == sizes

    decompress_output(work, threads=4)
    for n in names:
        assert (work / n).read_bytes() == Path(_output, n).read_bytes(), n
