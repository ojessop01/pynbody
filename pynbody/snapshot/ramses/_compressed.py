"""Compressing RAMSES outputs with zstd, and reading them compressed.

:func:`compress_output` compresses the binary files of an output in place, and :func:`decompress_output` restores
them. A compressed file keeps its name and is recognised by its first bytes, so an output may mix compressed and
uncompressed files; :func:`open_binary` opens either kind as a file of its uncompressed bytes.

Files are written in the zstd seekable format: independent zstd frames, then a table of their sizes, so that a read
decompresses only the frames it needs. Frames start where Fortran records start, so that reading one variable
decompresses little of the others. A skippable frame at the start records the format version and whether the bytes of
each frame were shuffled (regrouped by position within 8-byte elements, as HDF5's shuffle filter does), which makes
double-precision data compress better. Every frame carries a checksum.

Planned reads are split between the reader's threads: input threads fetch the compressed frames
(:meth:`CompressedFile.fetch`), and decoding threads decompress them and copy out the bytes wanted
(:meth:`CompressedFile.expand`), without holding the GIL.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import os
import re
import shutil
import struct
import tempfile
import threading

import numpy as np

from . import _kernels as kernels

binary_file = re.compile(r'\.out\d{5}$')
"""The names of the binary files of a RAMSES output, which are compressed"""

frame_nbytes = 256 * 1024
"""About the most uncompressed data in a frame"""

record_frame_nbytes = 4 * 1024
"""Fortran records at least this long start a frame of their own; shorter ones share frames"""

frame_cache_nbytes = 64 * 1024 ** 2
"""How much decompressed data to keep, since neighbouring pieces of a file often need the same frame"""

_frame_cache = collections.OrderedDict()  # (file identity, frame index) -> decompressed frame, least recent first
_frame_cache_used = 0
_frame_cache_lock = threading.Lock()

_shuffle_nbytes = 8
_header_magic = struct.pack('<I', 0x184D2A50)  # (a skippable frame, which zstd decoders skip)
_header = struct.Struct('<8sBBHI')  # identifier, format version, shuffle element size (0: none), reserved, frame size
_header_id, _header_version = b'PYNBODYZ', 1
_seek_table_magic = 0x184D2A5E
_footer = struct.Struct('<IBI')  # number of frames, seek table descriptor, seekable magic number
_seekable_magic = 0x8F92EAB1


def _zstandard():
    try:
        import zstandard
    except ImportError as e:
        raise ImportError("Compressed RAMSES files need the zstandard package (pip install zstandard)") from e
    return zstandard


def is_compressed(path) -> bool:
    with open(path, 'rb') as f:
        return f.read(4) == _header_magic


def open_binary(path):
    """Open a RAMSES binary file for reading its uncompressed bytes, whether or not it is compressed"""
    f = open(path, 'rb')
    start = f.read(4)
    f.seek(0)
    if start != _header_magic:
        return f
    try:
        return CompressedFile(f)
    except BaseException:
        f.close()
        raise


def _shuffle(data, element: int):
    """Regroup the bytes of *data* by their position in each *element*-byte element"""
    a = np.frombuffer(data, dtype=np.uint8)
    n = len(a) // element * element
    out = np.empty_like(a)
    out[:n].reshape(element, n // element)[:] = a[:n].reshape(n // element, element).T
    out[n:] = a[n:]
    return out


def _decompress_frames(dctx, frames: list, nbytes: list, name: str) -> list:
    """Decompress zstd frames in one call, which does not hold the GIL"""
    try:
        out = dctx.multi_decompress_to_buffer(frames, decompressed_sizes=np.asarray(nbytes, np.uint64).tobytes())
    except _zstandard().ZstdError as e:
        raise OSError(f"{name} is damaged: a frame cannot be decompressed ({e})") from e
    return [np.frombuffer(out[k], dtype=np.uint8) for k in range(len(frames))]


class CompressedFile(io.RawIOBase):
    """A file written by :func:`compress_file`, read as its uncompressed bytes"""

    def __init__(self, f):
        super().__init__()
        self._f = f
        self._pos = 0
        compressed, uncompressed, self._shuffle = self._read_tables()
        self._compressed_start = np.concatenate(([0], np.cumsum(compressed)))
        self._start = np.concatenate(([0], np.cumsum(uncompressed)))
        st = os.fstat(f.fileno())
        self._identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)  # (for the frame cache)

    def _read_tables(self):
        f = self._f
        f.seek(4)
        header_nbytes, = struct.unpack('<I', f.read(4))
        identifier, version, shuffle, _, _ = _header.unpack(f.read(_header.size))
        if identifier != _header_id:
            raise OSError(f"{self.name} is not a file compressed by pynbody")
        if version > _header_version:
            raise OSError(f"{self.name} was compressed by a newer version of pynbody (format {version})")
        size = f.seek(0, os.SEEK_END)
        f.seek(size - _footer.size)
        n_frames, _, magic = _footer.unpack(f.read(_footer.size))
        table_nbytes = 8 * n_frames + _footer.size
        f.seek(size - table_nbytes - 8)
        frame_magic, frame_size = struct.unpack('<II', f.read(8))
        if magic != _seekable_magic or frame_magic != _seek_table_magic or frame_size != table_nbytes:
            raise OSError(f"{self.name} is damaged: its seek table cannot be read")
        entries = np.frombuffer(f.read(8 * n_frames), dtype=np.uint32).reshape(n_frames, 2).astype(np.int64)
        # (the header frame is the first in the table, holding no data)
        if entries[:, 0].sum() + table_nbytes + 8 != size or entries[0, 0] != 8 + header_nbytes:
            raise OSError(f"{self.name} is damaged: its seek table does not match its length")
        return entries[:, 0], entries[:, 1], shuffle

    @property
    def name(self):
        return self._f.name

    def size(self) -> int:
        return int(self._start[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        self._pos = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self.size()}[whence] + offset
        return self._pos

    def readinto(self, b):
        view = memoryview(b).cast('B')
        n = max(min(len(view), self.size() - self._pos), 0)
        if n:
            reads = [[self._pos, n, 0]]
            view[:n] = self.expand(self.fetch(reads), reads, n)
        self._pos += n
        return n

    def fetch(self, reads, gap: int = 0) -> dict:
        """Read, without decompressing them, the frames covering the byte ranges *reads* (rows of offset, number of
        bytes, where in the buffer), reading frames less than *gap* compressed bytes apart in one go. Returns the
        compressed frames by index, for :meth:`expand`."""
        reads = np.asarray(reads, dtype=np.int64).reshape(-1, 3)
        reads = reads[reads[:, 1] > 0]
        if len(reads) and (reads[:, 0] + reads[:, 1]).max() > self.size():
            raise ValueError(f"{self.name} is shorter than expected")
        n_frames = len(self._start) - 1
        marks = np.zeros(n_frames + 1, dtype=np.int64)
        np.add.at(marks, np.searchsorted(self._start, reads[:, 0], side='right') - 1, 1)
        np.add.at(marks, np.searchsorted(self._start, reads[:, 0] + reads[:, 1], side='left'), -1)
        needed = np.flatnonzero(np.cumsum(marks)[:n_frames] > 0)
        starts, ends = self._compressed_start[needed], self._compressed_start[needed + 1]
        new_read = np.ones(len(needed), dtype=bool)
        new_read[1:] = starts[1:] - ends[:-1] > gap
        groups = list(np.flatnonzero(new_read)) + [len(needed)]
        frames = {}
        for g0, g1 in zip(groups[:-1], groups[1:]):
            c0, c1 = int(starts[g0]), int(ends[g1 - 1])
            self._f.seek(c0)
            data = memoryview(self._f.read(c1 - c0))
            if len(data) != c1 - c0:
                raise ValueError(f"{self.name} is shorter than its seek table says")
            for i, a, b in zip(needed[g0:g1].tolist(), (starts[g0:g1] - c0).tolist(), (ends[g0:g1] - c0).tolist()):
                frames[i] = data[a:b]
        return frames

    def expand(self, frames: dict, reads, nbytes: int) -> np.ndarray:
        """Decompress the *frames* fetched for the byte ranges *reads* (or take them from the cache), and copy out the
        ranges into a buffer of *nbytes*, as :func:`._execute.read_into` lays them out. Called by the decoding threads;
        the decompression and copying do not hold the GIL."""
        global _frame_cache_used
        indices = sorted(frames)
        found = {}
        with _frame_cache_lock:
            for i in indices:
                if (frame := _frame_cache.get((self._identity, i))) is not None:
                    _frame_cache.move_to_end((self._identity, i))
                    found[i] = frame
        missing = [i for i in indices if i not in found]
        if missing:
            new = _decompress_frames(_zstandard().ZstdDecompressor(), [frames[i] for i in missing],
                                     [int(self._start[i + 1] - self._start[i]) for i in missing], self.name)
            found.update(zip(missing, new))
            with _frame_cache_lock:
                for i, frame in zip(missing, new):
                    if (self._identity, i) not in _frame_cache:
                        _frame_cache[(self._identity, i)] = frame
                        _frame_cache_used += len(frame)
                while _frame_cache_used > frame_cache_nbytes:
                    _frame_cache_used -= len(_frame_cache.popitem(last=False)[1])
        buf = np.empty(nbytes, dtype=np.uint8)
        kernels.expand_frames([found[i] for i in indices], np.ascontiguousarray(self._start[indices], dtype=np.int64),
                              np.asarray(reads, dtype=np.int64).reshape(-1, 3), buf, self._shuffle)
        return buf

    def close(self):
        if not self.closed:
            self._f.close()
        super().close()


def _frame_starts(f, size: int) -> list[int]:
    """Where frames should start: where each Fortran record of at least :data:`record_frame_nbytes` starts, or a
    shorter one once the frame holds :data:`frame_nbytes`, and every :data:`frame_nbytes` within long records; or every
    :data:`frame_nbytes`, if the file is not a sequence of Fortran records"""
    starts, pos = [0], 0
    try:
        while pos < size:
            f.seek(pos)
            buf = np.frombuffer(f.read(min(64 * 1024 ** 2, size - pos)), dtype=np.uint8)
            table = kernels.records(buf, 0, len(buf) // 8 + 1)
            if len(table) == 0:  # (a record longer than what was read)
                n = int(buf[:4].view(np.int32)[0]) if len(buf) >= 4 else -1
                f.seek(pos + 4 + max(n, 0))
                if n < 0 or pos + 8 + n > size or f.read(4) != buf[:4].tobytes():
                    raise ValueError("Not a sequence of Fortran records")
                table = np.array([[4, n]], dtype=np.int64)
            for data, n in (table + [pos, 0]).tolist():
                if (n >= record_frame_nbytes or data - starts[-1] >= frame_nbytes) and data > starts[-1]:
                    starts.append(data)
                starts.extend(range(data + frame_nbytes, data + n, frame_nbytes))
            pos += int(table[-1, 0] + table[-1, 1]) + 4
    except ValueError:
        return list(range(0, max(size, 1), frame_nbytes))
    return starts


def compress_file(source, destination, level: int = 3, shuffle: bool = True) -> bytes | None:
    """Compress *source* to *destination*, returning a hash of its bytes; or None, writing nothing, if *source* is
    already compressed"""
    cctx = _zstandard().ZstdCompressor(level=level, write_checksum=True, write_content_size=True)
    element = _shuffle_nbytes if shuffle else 0
    digest = hashlib.blake2b(digest_size=16)
    header = _header.pack(_header_id, _header_version, element, 0, frame_nbytes)
    sizes = [(8 + len(header), 0)]
    with open(source, 'rb') as src:
        if src.read(4) == _header_magic:  # (checked on this descriptor, in case another process just compressed it)
            return None
        size = os.fstat(src.fileno()).st_size
        bounds = _frame_starts(src, size) + [size]
        src.seek(0)
        with open(destination, 'wb') as dst:
            dst.write(_header_magic + struct.pack('<I', len(header)) + header)
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b > a:
                    chunk = src.read(b - a)
                    digest.update(chunk)
                    frame = cctx.compress(memoryview(_shuffle(chunk, element)) if element else chunk)
                    dst.write(frame)
                    sizes.append((len(frame), len(chunk)))
            table = b''.join(struct.pack('<II', *s) for s in sizes) + _footer.pack(len(sizes), 0, _seekable_magic)
            dst.write(struct.pack('<II', _seek_table_magic, len(table)) + table)
    return digest.digest()


def _uncompressed_hash(path) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    with open_binary(path) as f:
        while chunk := f.read(4 * frame_nbytes):
            digest.update(chunk)
    return digest.digest()


def _replace_each(path, exclude, threads, write):
    """For each binary file of *path* not starting with *exclude*, call write(file, temporary) and, if it returns
    True, rename the temporary file over the file, keeping its permissions"""
    path = os.fspath(path)
    names = [n for n in sorted(os.listdir(path)) if binary_file.search(n) and not n.startswith(tuple(exclude))]

    def one(name):
        file = os.path.join(path, name)
        before = os.path.getsize(file)
        fd, temporary = tempfile.mkstemp(prefix=name + '.', suffix='.pynbody-zstd-tmp', dir=path)
        os.close(fd)
        try:
            if write(file, temporary):
                shutil.copystat(file, temporary)
                os.replace(temporary, file)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        return before, os.path.getsize(file)

    with concurrent.futures.ThreadPoolExecutor(threads or min(len(os.sched_getaffinity(0)), 32)) as ex:
        sizes = list(ex.map(one, names))
    return {'files': len(names), 'bytes_before': sum(s[0] for s in sizes), 'bytes_after': sum(s[1] for s in sizes)}


def compress_output(path, *, level: int = 3, shuffle: bool = True, exclude=(), threads: int | None = None) -> dict:
    """Compress the binary files of the RAMSES output *path* in place, for reading by pynbody.

    Each file is checked to decompress to its original bytes before it replaces it, so an interruption leaves every
    file original or complete, and compressing again finishes the job. Files already compressed are left as they are.
    Other programs cannot read compressed files; :func:`decompress_output` restores them.

    Parameters
    ----------
    path : str
        The output directory, as given to :func:`pynbody.load`.
    level : int
        The zstd compression level. Higher levels than the default compress RAMSES files little more, and much more
        slowly.
    shuffle : bool
        Regroup the bytes of each 8-byte element before compressing, which makes double-precision data compress better.
    exclude : sequence of str
        File name prefixes not to compress, e.g. ``('rt_',)``.
    threads : int, optional
        How many files to compress at once (by default, the CPUs available, at most 32).

    Returns
    -------
    dict
        The number of files, and their bytes before and after.
    """

    def write(file, temporary):
        digest = compress_file(file, temporary, level, shuffle)
        if digest is not None and _uncompressed_hash(temporary) != digest:
            raise OSError(f"Compressing {file} failed: the result does not decompress to the original")
        return digest is not None

    return _replace_each(path, exclude, threads, write)


def decompress_output(path, *, threads: int | None = None) -> dict:
    """Restore, in place, the original files of an output compressed by :func:`compress_output`"""

    def write(file, temporary):
        with open_binary(file) as f, open(temporary, 'wb') as dst:
            if not isinstance(f, CompressedFile):
                return False
            while chunk := f.read(4 * frame_nbytes):
                dst.write(chunk)
        return True

    return _replace_each(path, (), threads, write)
