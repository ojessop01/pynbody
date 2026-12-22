import os
import shutil
import threading
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

import pynbody
from pynbody.snapshot.ramses import (
    _compressed,
    _execute,
    compress_output,
    decompress_output,
)

pytest.importorskip("zstandard")

pytestmark = pytest.mark.filterwarnings("ignore:Assumed times to be in conformal units:UserWarning")

_output = "testdata/ramses/output_00080"
_binary = "testdata/ramses/output_00080/hydro_00080.out00001"


@pytest.fixture
def small_frames(monkeypatch):
    """Frames small enough that reads of the test files cross many of them"""
    monkeypatch.setattr(_compressed, "frame_nbytes", 16 * 1024)
    monkeypatch.setattr(_compressed, "record_frame_nbytes", 2048)
    monkeypatch.setattr(_compressed, "shared_frame_nbytes", 4096)


@pytest.fixture
def compressed_copy(tmp_path, small_frames):
    work = tmp_path / "output_00080"
    shutil.copytree(_output, work)
    return work


def _binaries(path):
    return [n for n in os.listdir(path) if _compressed.binary_file.search(n)]


def _same_arrays(f, g):
    for fam, keys in (("g", ("rho", "p", "vel", "pos")), ("dm", ("pos", "vel", "mass", "iord")),
                      ("s", ("pos", "mass"))):
        for k in keys:
            npt.assert_array_equal(getattr(f, fam)[k], getattr(g, fam)[k], err_msg=f"{fam}/{k}")


@pytest.mark.parametrize("shuffle", [False, True])
def test_reads_match_original(tmp_path, small_frames, shuffle):
    original = Path(_binary).read_bytes()
    _compressed.compress_file(_binary, tmp_path / "f", shuffle=shuffle)
    assert os.path.getsize(tmp_path / "f") < len(original)
    rng = np.random.default_rng(1)
    with _compressed.open_binary(tmp_path / "f") as f:
        for _ in range(200):
            start, n = int(rng.integers(0, len(original))), int(rng.integers(0, len(original) // 3))
            f.seek(start)
            assert f.read(n) == original[start:start + n]


def test_compressed_output_loads_the_same(compressed_copy):
    work = compressed_copy
    parts = {n: (work / n).read_bytes() for n in _binaries(work) if n.startswith("part_")}
    summary = compress_output(work, exclude=("part_",), threads=4)
    assert summary['bytes_after'] < summary['bytes_before']
    assert all(_compressed.is_compressed(work / n) == (n not in parts) for n in _binaries(work))
    assert all((work / n).read_bytes() == b for n, b in parts.items())
    assert sorted(os.listdir(work)) == sorted(os.listdir(_output))

    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))
    npt.assert_array_equal(pynbody.load(_output, cpus=[2, 3]).g['rho'], pynbody.load(str(work), cpus=[2, 3]).g['rho'])
    full = pynbody.load(_output)
    region = pynbody.filt.Sphere(0.05 * full._info['boxlen'], np.asarray(full.g['pos'][100]))
    npt.assert_array_equal(pynbody.load(_output, take_region=region).g['rho'],
                           pynbody.load(str(work), take_region=region).g['rho'])

    sizes = {n: os.path.getsize(work / n) for n in _binaries(work)}
    compress_output(work, exclude=("part_",), threads=4)
    assert {n: os.path.getsize(work / n) for n in _binaries(work)} == sizes

    decompress_output(work, threads=4)
    assert all((work / n).read_bytes() == Path(_output, n).read_bytes() for n in _binaries(work))


def test_damaged_file_is_not_read(compressed_copy):
    """Damage raises ValueError, rather than OSError, which lazy loading takes to mean that an array is not on disk"""
    compress_output(compressed_copy, threads=4)
    f = pynbody.load(str(compressed_copy))
    path = compressed_copy / "hydro_00080.out00001"
    original = path.read_bytes()
    changed = bytearray(original)
    changed[len(changed) // 2] ^= 0xff
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="damaged"):
        with _compressed.open_binary(path) as binary:
            binary.read()
    path.write_bytes(original[:len(original) // 2])
    with pytest.raises(ValueError, match="damaged"):
        f.g['p']


def test_interrupted_compression_leaves_whole_files(compressed_copy, monkeypatch):
    work = compressed_copy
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
    assert sorted(os.listdir(work)) == sorted(os.listdir(_output))
    assert 0 < sum(_compressed.is_compressed(work / n) for n in _binaries(work)) < len(_binaries(work))
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))
    compress_output(work, threads=2)
    _same_arrays(pynbody.load(_output), pynbody.load(str(work)))


def test_decompression_happens_on_decoding_threads(compressed_copy, monkeypatch):
    """Planned reads decompress on the decoding threads, which pynbody.thread_limit governs"""
    compress_output(compressed_copy, threads=4)
    monkeypatch.setitem(_execute.config, 'parallel-read', 4)
    monkeypatch.setitem(_execute.config, 'io-threads', 2)
    monkeypatch.setattr(_execute, 'job_nbytes', 16 * 1024)  # (so that the test files make several jobs)
    names = []
    expand = _compressed.CompressedFile.expand
    monkeypatch.setattr(_compressed.CompressedFile, "expand",
                        lambda *args: names.append(threading.current_thread().name) or expand(*args))
    f = pynbody.load(str(compressed_copy))
    names.clear()
    with pynbody.thread_limit(2):
        npt.assert_array_equal(f.g['rho'], pynbody.load(_output).g['rho'])
    assert any(n.startswith("pynbody-decode") for n in names)
    assert not any(n.startswith("pynbody-input") for n in names)
