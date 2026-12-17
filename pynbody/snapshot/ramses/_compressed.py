"""Compressing RAMSES outputs with zstd, and reading them compressed.

:func:`compress_output` compresses the binary files of an output in place, and :func:`decompress_output` restores
them for programs that cannot read them compressed. A compressed file keeps its name and is recognised by its first
bytes, so an output may mix compressed and uncompressed files. :func:`open_binary` opens any RAMSES binary file as an
object that reads its uncompressed bytes, with the calls the reader makes of a file, so nothing else in the reader
needs to know.

Files are written in the zstd seekable format (zstd's ``contrib/seekable_format``): independent zstd frames, each of
:data:`frame_nbytes` of uncompressed data, and a table of their sizes at the end, so a read decompresses only the
frames covering the bytes it needs. A skippable frame at the start records the format version and whether each
frame's bytes were *shuffled* before compression (the bytes of each 8-byte element regrouped by their position in it,
as HDF5's shuffle filter does), which makes double-precision data compress better. Every frame carries a zstd
checksum, so a damaged file raises OSError rather than being read.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import logging
import os
import re
import shutil
import struct

import numpy as np

logger = logging.getLogger('pynbody.snapshot.ramses._compressed')

binary_file = re.compile(r'\.out\d{5}$')
"""What the names of the binary files of a RAMSES output (those compressed) end with"""

frame_nbytes = 1024 ** 2
"""How much uncompressed data each frame of a file being compressed holds (reads decompress whole frames)"""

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


class CompressedFile(io.RawIOBase):
    """A file written by :func:`compress_file`, read as its uncompressed bytes, decompressing only the frames that
    reads need"""

    def __init__(self, f):
        super().__init__()
        self._f = f
        self._pos = 0
        self._decompressor = _zstandard().ZstdDecompressor()
        compressed, uncompressed, self._shuffle = self._read_tables()
        self._compressed_start = np.concatenate(([0], np.cumsum(compressed)))
        self._start = np.concatenate(([0], np.cumsum(uncompressed)))
        self._cached = (-1, b'')  # (the last frame decompressed, its contents)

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
        """Decompress frames first..last, reading their compressed bytes at once"""
        cached_index, cached = self._cached
        if first == last == cached_index:
            return [cached]
        c0, c1 = int(self._compressed_start[first]), int(self._compressed_start[last + 1])
        self._f.seek(c0)
        compressed = memoryview(self._f.read(c1 - c0))
        frames = [cached if i == cached_index else
                  self._decompress(compressed[self._compressed_start[i] - c0:self._compressed_start[i + 1] - c0], i)
                  for i in range(first, last + 1)]
        self._cached = (last, frames[-1])
        return frames

    def _decompress(self, compressed, i):
        try:
            frame = self._decompressor.decompress(compressed,
                                                  max_output_size=int(self._start[i + 1] - self._start[i]))
        except _zstandard().ZstdError as e:
            raise OSError(f"{self.name} is damaged: frame {i} cannot be decompressed ({e})") from e
        return _unshuffle(frame, self._shuffle) if self._shuffle else frame

    def close(self):
        if not self.closed:
            self._f.close()
        super().close()


def compress_file(source, destination, level: int = 3, shuffle: bool = True) -> bytes:
    """Compress *source* to *destination* (see the module docstring), returning a hash of the uncompressed bytes"""
    cctx = _zstandard().ZstdCompressor(level=level, write_checksum=True, write_content_size=True)
    element = _shuffle_nbytes if shuffle else 0
    digest = hashlib.blake2b(digest_size=16)
    header = _header.pack(_header_id, _header_version, element, 0, frame_nbytes)
    sizes = [(8 + len(header), 0)]
    with open(source, 'rb') as src, open(destination, 'wb') as dst:
        dst.write(_header_magic + struct.pack('<I', len(header)) + header)
        while chunk := src.read(frame_nbytes):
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
    *exclude*) on *threads* threads, then rename each temporary over its file; returns (bytes before, after)"""
    path = os.fspath(path)
    names = [n for n in sorted(os.listdir(path)) if binary_file.search(n) and not n.startswith(tuple(exclude))]

    def one(name):
        file = os.path.join(path, name)
        before, temporary = os.path.getsize(file), file + '.pynbody-zstd-tmp'
        try:
            if not write(file, temporary):
                return before, before
            shutil.copystat(file, temporary)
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
    renamed over it, so an interruption leaves every file either original or complete. Files already compressed are
    left as they are. Programs other than pynbody cannot read compressed files; :func:`decompress_output` restores
    them.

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
        if is_compressed(file):
            return False
        if compress_file(file, temporary, level, shuffle) != _uncompressed_hash(temporary):
            raise OSError(f"Compressing {file} failed: the result does not decompress to the original")
        return True

    return _replace_each(path, exclude, threads, write)


def decompress_output(path, *, threads: int | None = None) -> dict:
    """Restore, in place, the original files of an output compressed by :func:`compress_output`"""

    def write(file, temporary):
        if not is_compressed(file):
            return False
        with open_binary(file) as f, open(temporary, 'wb') as dst:
            while chunk := f.read(4 * frame_nbytes):
                dst.write(chunk)
        return True

    return _replace_each(path, (), threads, write)
