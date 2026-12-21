"""Compressing RAMSES outputs with zstd, and reading them compressed.

:func:`compress_output` compresses the binary files of an output in place, and :func:`decompress_output` restores
them for programs that cannot read them compressed. A compressed file keeps its name and is recognised by its first
bytes, so an output may mix compressed and uncompressed files. :func:`open_binary` opens any RAMSES binary file as an
object that reads its uncompressed bytes, with the calls the reader makes of a file, so nothing else in the reader
needs to know; for planned reads, the input threads only fetch the compressed frames that each piece needs
(:meth:`CompressedFile.fetch`), and the decoding threads decompress them (:meth:`Fetched.expand`).

Files are written in the zstd seekable format (zstd's ``contrib/seekable_format``): independent zstd frames, each of at
most about :data:`frame_nbytes` of uncompressed data, and a table of their sizes at the end, so a read decompresses
only the frames covering the bytes it needs. A frame starts where the data of each long Fortran record starts (see
:data:`record_frame_nbytes`), so that reading one variable of a hydro-like file decompresses little of the others. A
skippable frame at the start records the format version and whether each frame's bytes were *shuffled* before
compression (the bytes of each 8-byte element regrouped by their position in it, as HDF5's shuffle filter does), which
makes double-precision data compress better. Every frame carries a zstd checksum, so a damaged file raises OSError
rather than being read.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import logging
import os
import re
import shutil
import struct
import tempfile
import threading

import numpy as np

from . import _kernels as kernels

logger = logging.getLogger('pynbody.snapshot.ramses._compressed')

binary_file = re.compile(r'\.out\d{5}$')
"""What the names of the binary files of a RAMSES output (those compressed) end with"""

frame_nbytes = 256 * 1024
"""About the most uncompressed data a frame of a file being compressed holds (reads decompress whole frames)"""

record_frame_nbytes = 4 * 1024
"""Fortran records at least this long start a frame of their own, so that reading one variable of a hydro-like file
decompresses little of the others; shorter records share frames"""

temporary_suffix = '.pynbody-zstd-tmp'
"""What the names of the files written beside those being compressed or decompressed end with"""

frame_cache_nbytes = 64 * 1024 ** 2
"""How much decompressed data to keep for reuse: neighbouring pieces of a file often need the same frame, and are
decoded at about the same time, by any thread"""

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
_zstd_magic = b'\x28\xb5\x2f\xfd'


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
    if start == _header_magic:
        try:
            return CompressedFile(f)
        except BaseException:
            f.close()
            raise
    if start == _zstd_magic:
        f.close()
        raise OSError(f"{path} is compressed with zstd but not by pynbody; decompress it (zstd -d), then use "
                      f"pynbody.snapshot.ramses.compress_output")
    return f


def _shuffle(data, element: int):
    """Regroup the bytes of *data* by their position in each *element*-byte element (bytes after the last whole
    element are left as they are)"""
    a = np.frombuffer(data, dtype=np.uint8)
    n = len(a) // element * element
    out = np.empty_like(a)
    out[:n].reshape(element, n // element)[:] = a[:n].reshape(n // element, element).T
    out[n:] = a[n:]
    return out


def _unshuffle(data, element: int):
    a = np.frombuffer(data, dtype=np.uint8)
    n = len(a) // element * element
    out = np.empty_like(a)
    out[:n].reshape(n // element, element)[:] = a[:n].reshape(element, n // element).T
    out[n:] = a[n:]
    return out


def _decompress_frames(dctx, frames: list, nbytes: list, name: str) -> list:
    """Decompress zstd frames (bytes-like objects) holding *nbytes* bytes each, in one call that does not hold the
    GIL; the results are left shuffled, if they were"""
    if not frames:
        return []
    try:
        out = dctx.multi_decompress_to_buffer(frames, decompressed_sizes=np.asarray(nbytes, np.uint64).tobytes())
    except _zstandard().ZstdError as e:
        raise OSError(f"{name} is damaged: a frame cannot be decompressed ({e})") from e
    return [np.frombuffer(out[k], dtype=np.uint8) for k in range(len(frames))]


def _decompressed(file, indices: list, compressed) -> list:
    """The decompressed (still shuffled) frames *indices* of *file* (a CompressedFile or Fetched), from the cache
    where they are there; compressed(missing) gives the compressed bytes of the frames that are not, which are then
    decompressed together and kept"""
    global _frame_cache_used
    found = {}
    with _frame_cache_lock:
        for i in indices:
            frame = _frame_cache.get((file._identity, i))
            if frame is not None:
                _frame_cache.move_to_end((file._identity, i))
                found[i] = frame
    missing = [i for i in indices if i not in found]
    if missing:
        new = _decompress_frames(_zstandard().ZstdDecompressor(), compressed(missing),
                                 [int(file._start[i + 1] - file._start[i]) for i in missing], file.name)
        found.update(zip(missing, new))
        with _frame_cache_lock:
            for i, frame in zip(missing, new):
                if (file._identity, i) not in _frame_cache and len(frame) <= frame_cache_nbytes:
                    _frame_cache[(file._identity, i)] = frame
                    _frame_cache_used += len(frame)
            while _frame_cache_used > frame_cache_nbytes:
                _frame_cache_used -= len(_frame_cache.popitem(last=False)[1])
    return [found[i] for i in indices]


class CompressedFile(io.RawIOBase):
    """A file written by :func:`compress_file`, read as its uncompressed bytes, decompressing only the frames that
    reads need"""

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
        pos = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self.size()}[whence] + offset
        if pos < 0:
            raise ValueError("Negative seek position")
        self._pos = pos
        return pos

    def readinto(self, b):
        """Read up to len(b) bytes into b, fewer only at the end of the file"""
        view = memoryview(b).cast('B')
        pos, end = self._pos, min(self._pos + len(view), self.size())
        if end <= pos:
            return 0
        # (frames holding no data, such as the header frame, start where the next does and are skipped)
        first = int(np.searchsorted(self._start, pos, side='right')) - 1
        last = int(np.searchsorted(self._start, end, side='left')) - 1
        at = 0
        for i, frame in zip(range(first, last + 1), self._frames(first, last)):
            a, b = max(pos - int(self._start[i]), 0), min(end - int(self._start[i]), len(frame))
            view[at:at + b - a] = frame[a:b]
            at += b - a
        self._pos += at
        return at

    def read(self, size=-1):
        if size is None or size < 0:
            size = max(self.size() - self._pos, 0)
        buf = bytearray(size)
        del buf[self.readinto(buf):]
        return bytes(buf)

    def _frames(self, first, last):
        """The decompressed, unshuffled frames first..last (from the cache where possible)"""
        def compressed(missing):
            c0, c1 = int(self._compressed_start[missing[0]]), int(self._compressed_start[missing[-1] + 1])
            self._f.seek(c0)
            data = memoryview(self._f.read(c1 - c0))
            return [data[self._compressed_start[i] - c0:self._compressed_start[i + 1] - c0] for i in missing]

        frames = _decompressed(self, list(range(first, last + 1)), compressed)
        return [_unshuffle(frame, self._shuffle) for frame in frames] if self._shuffle else frames

    def fetch(self, reads, gap: int = 0) -> Fetched:
        """Read, without decompressing them, the frames covering the byte ranges *reads* (rows of uncompressed offset,
        number of bytes, where in the buffer), reading frames less than *gap* compressed bytes apart in one go"""
        reads = np.asarray(reads, dtype=np.int64).reshape(-1, 3)
        reads = reads[reads[:, 1] > 0]
        if len(reads) and (reads[:, 0] + reads[:, 1]).max() > self.size():
            raise ValueError(f"{self.name} is shorter than expected")
        n_frames = len(self._start) - 1
        first = np.searchsorted(self._start, reads[:, 0], side='right') - 1
        last = np.searchsorted(self._start, reads[:, 0] + reads[:, 1], side='left') - 1
        marks = np.zeros(n_frames + 1, dtype=np.int64)
        np.add.at(marks, first, 1)
        np.add.at(marks, last + 1, -1)
        needed = np.flatnonzero(np.cumsum(marks)[:n_frames] > 0)
        frames = {}
        if len(needed):
            starts, ends = self._compressed_start[needed], self._compressed_start[needed + 1]
            new_read = np.ones(len(needed), dtype=bool)
            new_read[1:] = starts[1:] - ends[:-1] > gap
            groups = list(np.flatnonzero(new_read)) + [len(needed)]
            for g0, g1 in zip(groups[:-1], groups[1:]):
                c0, c1 = int(starts[g0]), int(ends[g1 - 1])
                self._f.seek(c0)
                data = memoryview(self._f.read(c1 - c0))
                if len(data) != c1 - c0:
                    raise ValueError(f"{self.name} is shorter than its seek table says")
                for i, a, b in zip(needed[g0:g1].tolist(), (starts[g0:g1] - c0).tolist(), (ends[g0:g1] - c0).tolist()):
                    frames[i] = data[a:b]
        return Fetched(self, reads, frames)

    def close(self):
        if not self.closed:
            self._f.close()
        super().close()


class Fetched:
    """The compressed frames that some byte ranges of a :class:`CompressedFile` need, as fetched by
    :meth:`CompressedFile.fetch`; :meth:`expand` decompresses them into a buffer laid out as by
    :func:`._execute.read_into`"""

    def __init__(self, file: CompressedFile, reads: np.ndarray, frames: dict):
        self.name = file.name
        self._identity = file._identity
        self._start = file._start
        self._shuffle = file._shuffle
        self._reads = reads
        self._frames = frames

    @property
    def nbytes(self) -> int:
        return sum(len(v) for v in self._frames.values())

    def expand(self, nbytes: int) -> np.ndarray:
        """Decompress the frames (in one call, or from the cache) and copy the byte ranges from them, unshuffling as
        they are copied (in a kernel, straight from the decompressed frames), so that little is done while
        holding the GIL"""
        buf = np.empty(nbytes, dtype=np.uint8)
        if not self._frames:
            return buf
        indices = sorted(self._frames)
        frames = _decompressed(self, indices, lambda missing: [self._frames[i] for i in missing])
        kernels.expand_frames(frames, np.ascontiguousarray(self._start[indices], dtype=np.int64),
                              np.ascontiguousarray(self._reads, dtype=np.int64), buf, self._shuffle)
        return buf


def _frame_starts(f, size: int) -> list[int]:
    """Where the frames of a file of *size* bytes should start: where the data of each Fortran record of at least
    :data:`record_frame_nbytes` starts, or of a shorter one once the current frame holds :data:`frame_nbytes`, and every
    :data:`frame_nbytes` within long records. A file that is not a sequence of Fortran records is cut every
    :data:`frame_nbytes`."""
    window = 64 * 1024 ** 2
    starts = [0]
    pos = 0
    try:
        while pos < size:
            f.seek(pos)
            buf = np.frombuffer(f.read(min(window, size - pos)), dtype=np.uint8)
            table = kernels.records(buf, 0, len(buf) // 8 + 1)
            if len(table) == 0:  # (a record longer than the window)
                n = int(buf[:4].view(np.int32)[0]) if len(buf) >= 4 else -1
                f.seek(pos + 4 + max(n, 0))
                if n < 0 or pos + 8 + n > size or f.read(4) != buf[:4].tobytes():
                    raise ValueError("Not a sequence of Fortran records")
                table = np.array([[4, n]], dtype=np.int64)
            for data, n in (table + [pos, 0]).tolist():
                if n >= record_frame_nbytes or data - starts[-1] >= frame_nbytes:
                    if data > starts[-1]:
                        starts.append(data)
                starts.extend(range(data + frame_nbytes, data + n, frame_nbytes))
            pos += int(table[-1, 0] + table[-1, 1]) + 4
    except ValueError:
        return list(range(0, max(size, 1), frame_nbytes))
    return starts


def compress_file(source, destination, level: int = 3, shuffle: bool = True) -> bytes | None:
    """Compress *source* to *destination* (see the module docstring), returning a hash of the uncompressed bytes; or
    None, writing nothing, if *source* is already compressed"""
    cctx = _zstandard().ZstdCompressor(level=level, write_checksum=True, write_content_size=True)
    element = _shuffle_nbytes if shuffle else 0
    digest = hashlib.blake2b(digest_size=16)
    header = _header.pack(_header_id, _header_version, element, 0, frame_nbytes)
    sizes = [(8 + len(header), 0)]
    with open(source, 'rb') as src:
        # (checked on the file being compressed, so that one replaced by another process meanwhile is not compressed
        # twice)
        if src.read(4) == _header_magic:
            return None
        size = os.fstat(src.fileno()).st_size
        bounds = _frame_starts(src, size) + [size]
        with open(destination, 'wb') as dst:
            dst.write(_header_magic + struct.pack('<I', len(header)) + header)
            src.seek(0)
            for a, b in zip(bounds[:-1], bounds[1:]):
                if b <= a:
                    continue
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
    """Run write(file, temporary) for each binary file of the output *path* (except those whose names start with
    *exclude*) on *threads* threads, then rename each temporary over its file, keeping the file's permissions and
    group; returns the number of files and their bytes before and after"""
    path = os.fspath(path)
    names = [n for n in sorted(os.listdir(path)) if binary_file.search(n) and not n.startswith(tuple(exclude))]

    def one(name):
        file = os.path.join(path, name)
        before = os.path.getsize(file)
        # (a name of its own, so that processes working on the same output at once do not write to the same file)
        fd, temporary = tempfile.mkstemp(prefix=name + '.', suffix=temporary_suffix, dir=path)
        os.close(fd)
        try:
            if not write(file, temporary):
                return before, before
            shutil.copystat(file, temporary)
            gid = os.stat(file).st_gid
            if os.stat(temporary).st_gid != gid:
                try:
                    os.chown(temporary, -1, gid)
                except PermissionError:
                    logger.warning("Could not give %s the group of the original file", file)
            os.replace(temporary, file)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        return before, os.path.getsize(file)

    threads = threads or min(len(os.sched_getaffinity(0)), 32)
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:  # (zstandard and hashlib release the GIL)
        sizes = list(ex.map(one, names))
    return {'files': len(names), 'bytes_before': sum(s[0] for s in sizes), 'bytes_after': sum(s[1] for s in sizes)}


def compress_output(path, *, level: int = 3, shuffle: bool = True, exclude=(), threads: int | None = None) -> dict:
    """Compress the binary files (``*.outNNNNN``) of the RAMSES output *path* in place with zstd, for reading by
    pynbody.

    Each file is written beside the original, checked to decompress to exactly the original bytes, and only then
    renamed over it, keeping its permissions and group. An interruption therefore leaves every file either original
    or complete, and the output can be compressed again to finish; a process killed outright may also leave a file
    ending ``.pynbody-zstd-tmp``, which can be deleted. Files already compressed are left as they are, including by
    several processes compressing the same output at once. Programs other than pynbody cannot read compressed files;
    :func:`decompress_output` restores them.

    Parameters
    ----------
    path : str
        The output directory, as given to :func:`pynbody.load`.
    level : int
        The zstd compression level (1 to 22). Level 3, zstd's default, compresses RAMSES files almost as much as the
        highest levels and tens of times faster; reading speed hardly depends on it.
    shuffle : bool
        Regroup the bytes of each 8-byte element before compressing, which makes RAMSES's double-precision data
        compress better.
    exclude : sequence of str
        File name prefixes not to compress (e.g. ``('rt_',)``).
    threads : int, optional
        How many files to compress at once (by default, the CPUs available, at most 32).

    Returns
    -------
    dict
        The number of files, and their bytes before and after.
    """

    def write(file, temporary):
        digest = compress_file(file, temporary, level, shuffle)
        if digest is None:
            return False
        if _uncompressed_hash(temporary) != digest:
            raise OSError(f"Compressing {file} failed: the result does not decompress to the original")
        return True

    return _replace_each(path, exclude, threads, write)


def decompress_output(path, *, threads: int | None = None) -> dict:
    """Restore, in place, the original files of an output compressed by :func:`compress_output` (keeping their
    permissions and group)"""

    def write(file, temporary):
        with open_binary(file) as f:
            if not isinstance(f, CompressedFile):
                return False
            with open(temporary, 'wb') as dst:
                while chunk := f.read(4 * frame_nbytes):
                    dst.write(chunk)
        return True

    return _replace_each(path, (), threads, write)
