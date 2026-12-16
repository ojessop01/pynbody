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


@pytest.mark.parametrize("element", [2, 4, 8])
@pytest.mark.parametrize("length", [0, 7, 64, 1001])
def test_shuffle_round_trip(element, length):
    data = np.random.default_rng(length).integers(0, 256, length, dtype=np.uint8).tobytes()
    shuffled = _compressed._shuffle(data, element)
    assert len(shuffled) == length
    assert _compressed._unshuffle(shuffled, element).tobytes() == data
    if length >= 2 * element:
        # the first bytes of the shuffled data are the first byte of each element
        whole = length // element
        npt.assert_array_equal(shuffled[:whole], np.frombuffer(data, np.uint8)[:whole * element:element])


def _check_random_reads(path, original, seed=1):
    rng = np.random.default_rng(seed)
    with _compressed.open_binary(path) as f:
        assert f.size() == len(original)
        for _ in range(200):
            start = int(rng.integers(0, len(original)))
            n = int(rng.integers(0, len(original) // 3))
            f.seek(start)
            buf = np.empty(n, dtype=np.uint8)
            got = f.readinto(memoryview(buf))
            assert got == len(original[start:start + n])
            assert buf[:got].tobytes() == original[start:start + n]
            f.seek(start)
            assert f.read(n) == original[start:start + n]
        f.seek(-3, os.SEEK_END)
        assert f.read() == original[-3:]


@pytest.mark.parametrize("shuffle", [0, 8])
@pytest.mark.parametrize("frame_nbytes", [4096, 1024 ** 2])
def test_pynbody_format_reads_match_original(tmp_path, shuffle, frame_nbytes):
    original = Path(_binary).read_bytes()
    target = tmp_path / "f"
    digest = _compressed.compress_file(_binary, target, level=3, shuffle=shuffle, frame_nbytes=frame_nbytes)
    assert _compressed.compression_of(target) == 'pynbody'
    assert digest == _compressed._hash_of(_binary) == _compressed._hash_of(target)
    assert os.path.getsize(target) < len(original)
    _check_random_reads(target, original)


def test_other_zstd_files_are_read(tmp_path):
    original = Path(_binary).read_bytes()
    _compressed.write_seekable(_binary, tmp_path / "seekable", frame_nbytes=4096)
    with open(_binary, 'rb') as i, open(tmp_path / "plain", 'wb') as o:
        zstandard.ZstdCompressor(level=3).copy_stream(i, o)
    assert _compressed.compression_of(tmp_path / "seekable") == 'seekable'
    assert _compressed.compression_of(tmp_path / "plain") == 'plain'
    assert _compressed.compression_of(_binary) is None
    _check_random_reads(tmp_path / "seekable", original)
    _check_random_reads(tmp_path / "plain", original)


def test_unshuffled_files_are_restored_by_zstd_frames_alone(tmp_path):
    """Without shuffling, the frames are ordinary zstd frames: decompressing them all gives the original"""
    target = tmp_path / "f"
    _compressed.compress_file(_binary, target, shuffle=0)
    with open(target, 'rb') as f:
        restored = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()
    assert restored == Path(_binary).read_bytes()


def _same_arrays(f, g):
    for fam, keys in (("g", ("rho", "p", "vel", "pos", "smooth")), ("dm", ("pos", "vel", "mass", "iord")),
                      ("s", ("pos", "mass", "tform"))):
        for k in keys:
            npt.assert_array_equal(getattr(f, fam)[k], getattr(g, fam)[k], err_msg=f"{fam}/{k}")


@pytest.mark.parametrize("shuffle", [0, 8])
def test_compressed_copy_loads_the_same(tmp_path, shuffle):
    dest = tmp_path / "output_00080"
    summary = compress_output(_output, dest, shuffle=shuffle, frame_nbytes=64 * 1024, threads=4)
    names = [n for n in os.listdir(_output) if _compressed.binary_file.search(n)]
    assert summary['files'] == len(names)
    assert summary['bytes_after'] < summary['bytes_before']
    assert all(_compressed.compression_of(dest / n) == 'pynbody' for n in names)
    assert sorted(os.listdir(dest)) == sorted(os.listdir(_output))
    _same_arrays(pynbody.load(_output), pynbody.load(str(dest)))
    # partial loads read byte ranges, which decompress only the frames covering them
    f, g = pynbody.load(_output, cpus=[2, 3]), pynbody.load(str(dest), cpus=[2, 3])
    npt.assert_array_equal(f.g['rho'], g.g['rho'])


def test_compress_and_decompress_in_place(tmp_path):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    part_before = {n: Path(work / n).read_bytes() for n in os.listdir(work) if n.startswith("part_")}
    compress_output(work, in_place=True, exclude=("part_",), threads=4)
    names = [n for n in os.listdir(_output) if _compressed.binary_file.search(n)]
    for n in names:
        expected = None if n.startswith("part_") else 'pynbody'
        assert _compressed.compression_of(work / n) == expected, n
    assert not any(n.endswith('.pynbody-zstd-tmp') for n in os.listdir(work))
    assert all(Path(work / n).read_bytes() == b for n, b in part_before.items())
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))
    # compressing again leaves compressed files as they are
    sizes = {n: os.path.getsize(work / n) for n in names}
    again = compress_output(work, in_place=True, exclude=("part_",), threads=4)
    assert again['bytes_before'] == again['bytes_after'] == sum(s for n, s in sizes.items()
                                                                 if not n.startswith("part_"))
    assert {n: os.path.getsize(work / n) for n in names} == sizes
    decompress_output(work, in_place=True, threads=4)
    for n in names:
        assert Path(work / n).read_bytes() == Path(_output, n).read_bytes(), n


def test_damaged_file_is_not_read(tmp_path):
    target = tmp_path / "f"
    _compressed.compress_file(_binary, target, frame_nbytes=4096)
    data = bytearray(Path(target).read_bytes())
    data[len(data) // 2] ^= 0xff
    target.write_bytes(bytes(data))
    with pytest.raises(OSError, match="damaged"):
        with _compressed.open_binary(target) as f:
            f.read()


def test_output_arguments_are_checked(tmp_path):
    with pytest.raises(ValueError):
        compress_output(_output)
    with pytest.raises(ValueError):
        compress_output(_output, tmp_path / "x", in_place=True)
    (tmp_path / "exists").mkdir()
    with pytest.raises(FileExistsError):
        compress_output(_output, tmp_path / "exists")
