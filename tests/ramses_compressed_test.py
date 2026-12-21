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
    monkeypatch.setattr(_compressed, "record_frame_nbytes", 1024)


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


def _records(path):
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return pynbody.snapshot.ramses._kernels.records(data, 0, len(data))


def test_frames_start_at_records(tmp_path, small_frames):
    """Frames start where the data of each long record starts, so reading one variable decompresses little else;
    a file that is not a sequence of Fortran records is cut at fixed intervals"""
    _compressed.compress_file(_binary, tmp_path / "f")
    with _compressed.open_binary(tmp_path / "f") as f:
        starts = set(f._start.tolist())
        assert np.diff(f._start).max() <= 4096 + 1024 + 16  # (a short record may end a frame)
    long_records = [int(start) for start, n in _records(_binary) if n >= 1024]
    assert long_records and all(start in starts for start in long_records)

    noise = np.random.default_rng(0).integers(0, 256, 10_000, dtype=np.uint8).tobytes()
    (tmp_path / "noise").write_bytes(noise)
    _compressed.compress_file(tmp_path / "noise", tmp_path / "noise.z")
    with _compressed.open_binary(tmp_path / "noise.z") as f:
        assert f._start.tolist() == [0, 0, 4096, 8192, 10_000] and f.read() == noise


@pytest.mark.parametrize("gap", [0, 10 ** 6])
def test_fetch_and_expand_match_reads(tmp_path, small_frames, gap):
    """Fetching frames (an input thread's work) then expanding them (a decoding thread's) gives the same buffer as
    reading the byte ranges of the uncompressed file"""
    from pynbody.snapshot.ramses import _execute
    _compressed.compress_file(_binary, tmp_path / "f")
    size = os.path.getsize(_binary)
    rng = np.random.default_rng(2)
    offsets = np.sort(rng.choice(size - 5000, 40, replace=False))
    lengths = rng.integers(1, 5000, 40)
    reads = np.stack([offsets, lengths, np.concatenate(([0], np.cumsum(lengths)[:-1]))], axis=1)
    with open(_binary, 'rb') as f:
        expected = _execute.read_into(f, reads.tolist(), int(lengths.sum()))
    with _compressed.open_binary(tmp_path / "f") as f:
        fetched = f.fetch(reads, gap)
    assert fetched.nbytes < size
    npt.assert_array_equal(fetched.expand(int(lengths.sum())), expected)
    assert _execute.read_gap([str(tmp_path / "f")]) == 0
    assert _execute.read_gap([_binary]) > 0


def _compressed_copy(tmp_path, **kwargs):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    compress_output(work, threads=4, **kwargs)
    return work


def test_decompression_happens_on_decoding_threads(tmp_path, small_frames, monkeypatch):
    """Planned reads decompress on the decoding threads, which pynbody.thread_limit governs, never on the input
    threads (the header of a file is read by the calling thread)"""
    import threading

    from pynbody.snapshot.ramses import _execute
    work = _compressed_copy(tmp_path)
    monkeypatch.setitem(_execute.config, 'parallel-read', 4)
    monkeypatch.setitem(_execute.config, 'io-threads', 2)
    monkeypatch.setattr(_execute, 'job_nbytes', 16 * 1024)  # (so that the test files make several jobs)
    names = []
    decompress = _compressed._decompress_frames
    monkeypatch.setattr(_compressed, "_decompress_frames",
                        lambda *args: names.append(threading.current_thread().name) or decompress(*args))
    f = pynbody.load(str(work))
    names.clear()  # (opening reads the AMR headers through the file object; only loads are planned reads)
    with pynbody.thread_limit(2):
        npt.assert_array_equal(f.g['rho'], pynbody.load(_output).g['rho'])
    assert any(n.startswith("pynbody-decode") for n in names)
    assert not any(n.startswith("pynbody-input") for n in names)


@pytest.mark.filterwarnings(r"ignore:Namelist file either not found.*:UserWarning")
@pytest.mark.parametrize("trim", [True, False])
def test_take_region_on_compressed_output(tmp_path, trim):
    work = _compressed_copy(tmp_path)
    full = pynbody.load(_output)
    for centre in (full.g['pos'][100], full.dm['pos'][1000]):
        region = pynbody.filt.Sphere(0.05 * full._info['boxlen'], np.asarray(centre))
        f = pynbody.load(_output, take_region=region, trim_to_region=trim)
        g = pynbody.load(str(work), take_region=region, trim_to_region=trim)
        assert len(f.g) > 0 and (len(f.g), len(f.dm), len(f.s)) == (len(g.g), len(g.dm), len(g.s))
        for fam, key in (("g", "pos"), ("g", "rho"), ("dm", "iord"), ("dm", "pos"), ("s", "pos")):
            if len(getattr(f, fam)):
                npt.assert_array_equal(getattr(f, fam)[key], getattr(g, fam)[key], err_msg=f"{fam}/{key}")


def _check_each_file_original_or_compressed(work):
    """Every binary file is either the original or a compressed file that decompresses to it"""
    for n in os.listdir(work):
        if _compressed.binary_file.search(n):
            assert _compressed._uncompressed_hash(work / n) == _compressed._uncompressed_hash(Path(_output, n)), n


def test_interrupted_compression_leaves_whole_files(tmp_path, small_frames, monkeypatch):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    calls = []
    compress_file = _compressed.compress_file

    def failing(*args):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("interrupted")
        return compress_file(*args)

    monkeypatch.setattr(_compressed, "compress_file", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        compress_output(work, threads=2)
    monkeypatch.setattr(_compressed, "compress_file", compress_file)
    names = [n for n in os.listdir(work) if _compressed.binary_file.search(n)]
    assert 0 < sum(_compressed.is_compressed(work / n) for n in names) < len(names)
    assert not any(n.endswith(_compressed.temporary_suffix) for n in os.listdir(work))
    _check_each_file_original_or_compressed(work)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))  # (a partly compressed output reads too)
    compress_output(work, threads=2)
    assert all(_compressed.is_compressed(work / n) for n in names)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))


def _compress_in_subprocess(work, level=3):
    import subprocess
    import sys
    code = ("import sys; from pynbody.snapshot.ramses import _compressed as c; "
            "c.frame_nbytes = 4096; c.record_frame_nbytes = 1024; "
            f"c.compress_output(sys.argv[1], level={level}, threads=2)")
    return subprocess.Popen([sys.executable, "-c", code, str(work)])


def test_killed_compression_leaves_whole_files(tmp_path):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    process = _compress_in_subprocess(work, level=19)
    try:
        process.wait(timeout=3)
    except Exception:
        process.kill()
        process.wait()
    _check_each_file_original_or_compressed(work)
    # (a process killed outright may leave temporary files, which nothing reads)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))
    compress_output(work, threads=4)
    _check_each_file_original_or_compressed(work)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))


def test_two_processes_compressing_at_once(tmp_path):
    """Each file ends up compressed once, whichever process gets to it"""
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    processes = [_compress_in_subprocess(work) for _ in range(2)]
    assert [p.wait(timeout=600) for p in processes] == [0, 0]
    names = [n for n in os.listdir(work) if _compressed.binary_file.search(n)]
    assert all(_compressed.is_compressed(work / n) for n in names)
    assert not any(n.endswith(_compressed.temporary_suffix) for n in os.listdir(work))
    _check_each_file_original_or_compressed(work)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason="needs file permissions that apply")
def test_unwritable_output(tmp_path):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    names = [n for n in os.listdir(work) if _compressed.binary_file.search(n)]
    # read-only files in a writable directory are compressed, and stay read-only
    for n in names:
        os.chmod(work / n, 0o444)
    compress_output(work, threads=4)
    assert all(_compressed.is_compressed(work / n) and (os.stat(work / n).st_mode & 0o777) == 0o444 for n in names)
    decompress_output(work, threads=4)
    # an unwritable directory is refused, and left as it was
    os.chmod(work, 0o555)
    try:
        with pytest.raises(PermissionError):
            compress_output(work, threads=4)
        assert not any(_compressed.is_compressed(work / n) for n in names)
        assert sorted(os.listdir(work)) == sorted(os.listdir(_output))
    finally:
        os.chmod(work, 0o755)


def test_frame_cache_reuses_frames_and_stays_bounded(tmp_path, small_frames, monkeypatch):
    _compressed.compress_file(_binary, tmp_path / "f")
    decompressed = []
    decompress = _compressed._decompress_frames
    monkeypatch.setattr(_compressed, "_decompress_frames",
                        lambda dctx, frames, *args: decompressed.extend(frames) or decompress(dctx, frames, *args))
    monkeypatch.setattr(_compressed, "_frame_cache", __import__("collections").OrderedDict())
    monkeypatch.setattr(_compressed, "_frame_cache_used", 0)
    reads = np.array([[100, 20_000, 0]])
    with _compressed.open_binary(tmp_path / "f") as f:
        first = f.fetch(reads).expand(20_000)
        n = len(decompressed)
        assert n > 1
        npt.assert_array_equal(f.fetch(reads).expand(20_000), first)  # (the same frames, from the cache)
        assert len(decompressed) == n
        # the cache keeps at most frame_cache_nbytes of frames
        monkeypatch.setattr(_compressed, "frame_cache_nbytes", 3 * 4096)
        f.seek(0)
        assert f.read() == Path(_binary).read_bytes()
        assert _compressed._frame_cache_used <= 3 * 4096
