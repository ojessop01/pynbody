"""Compressing RAMSES outputs with zstd, and reading them compressed.

A compressed file keeps its name and is recognised by what it starts with, so an output may mix compressed and
uncompressed files. :func:`open_binary` opens any RAMSES binary file as an object that reads its *uncompressed* bytes,
with the calls the reader makes of a file (``read``, ``readinto``, ``seek``, ``tell``, ``name``, ``close``), so nothing
else in the reader needs to know. :func:`compress_output` compresses the binary files of an output (in place, or into a
copy), and :func:`decompress_output` restores them, for programs that cannot read them compressed.

Three kinds of compressed file are read:

* **pynbody's own**, as :func:`compress_output` writes: the zstd seekable format (zstd's ``contrib/seekable_format``),
  i.e. independent zstd frames, each of a fixed amount of uncompressed data (1 MiB by default), and a seek table at the
  end, preceded by a small skippable frame saying how the file was written. The bytes of each frame may be *shuffled*
  before compression, regrouping the bytes of each element by their position in it (as HDF5's shuffle filter does),
  which makes floating-point data compress better. A read decompresses only the frames covering the bytes asked for.
  Frames carry zstd checksums, so damage is detected rather than read. ``zstd -d`` decompresses these files, but gives
  the shuffled bytes if they were shuffled; :func:`decompress_output` restores the originals.
* **Seekable**, in the plain zstd seekable format (without pynbody's header frame), read in the same way.
* **Plain**, as written by the ``zstd`` command line tool: one stream, decompressed from its start as far as each read
  needs; a read before the current position starts again from the beginning of the file.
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

zstd_magic = b'\x28\xb5\x2f\xfd'
_skippable_seek_table_magic = 0x184D2A5E
_header_magic = 0x184D2A50  # (a skippable frame; zstd allows any of 0x184D2A50 to 0x184D2A5F)
_seekable_magic = 0x8F92EAB1
_footer = struct.Struct('<IBI')  # number of frames, seek table descriptor, seekable magic number
_header = struct.Struct('<8sBBHI')  # identifier, format version, shuffle element size (0: none), reserved, frame size
_header_id = b'PYNBODYZ'
_header_version = 1

binary_file = re.compile(r'\.out\d{5}$')
"""What the names of the binary files of a RAMSES output (those compressed) end with"""

default_frame_nbytes = 1024 ** 2


def _zstandard():
    try:
        import zstandard
    except ImportError as e:
        raise ImportError("Compressed RAMSES files need the zstandard package (pip install zstandard)") from e
    return zstandard


# Opening files ---------------------------------------------------------------------------------------------------


def open_binary(path: str):
    """Open a RAMSES binary file for reading its uncompressed bytes, whether or not it is compressed"""
    f = open(path, 'rb')
    try:
        start = f.read(4)
        f.seek(0)
        if start != zstd_magic and start != struct.pack('<I', _header_magic):
            return f
        table = _read_seek_table(f)
        if table is not None:
            return SeekableZstdFile(f, *table)
        if start == zstd_magic:
            return PlainZstdFile(f)
        raise ValueError(f"{path} starts as a compressed file but its seek table cannot be read")
    except BaseException:
        f.close()
        raise


def compression_of(path: str) -> str | None:
    """How the file *path* is compressed: 'pynbody', 'seekable', 'plain', or None if it is not"""
    with open(path, 'rb') as f:
        start = f.read(4)
        if start == struct.pack('<I', _header_magic):
            return 'pynbody'
        if start != zstd_magic:
            return None
        return 'seekable' if _read_seek_table(f) is not None else 'plain'


def _read_seek_table(f):
    """(compressed sizes, uncompressed sizes, shuffle element size) of the frames of a file in the zstd seekable
    format, or None if it does not end in a seek table"""
    size = f.seek(0, os.SEEK_END)
    if size < _footer.size + 8:
        return None
    f.seek(size - _footer.size)
    n_frames, descriptor, magic = _footer.unpack(f.read(_footer.size))
    if magic != _seekable_magic or descriptor & 0x7c:  # (reserved bits must be zero)
        return None
    entry_nbytes = 12 if descriptor & 0x80 else 8
    table_nbytes = n_frames * entry_nbytes + _footer.size
    if size < table_nbytes + 8:
        return None
    f.seek(size - table_nbytes - 8)
    frame_magic, frame_nbytes = struct.unpack('<II', f.read(8))
    if frame_magic != _skippable_seek_table_magic or frame_nbytes != table_nbytes:
        return None
    entries = np.frombuffer(f.read(n_frames * entry_nbytes), dtype=np.uint32).reshape(n_frames, entry_nbytes // 4)
    compressed, uncompressed = entries[:, 0].astype(np.int64), entries[:, 1].astype(np.int64)
    if compressed.sum() + table_nbytes + 8 != size:
        return None
    shuffle = 0
    f.seek(0)
    if f.read(4) == struct.pack('<I', _header_magic):
        # pynbody's header frame, the first frame in the table (holding no data)
        f.seek(4)
        header_nbytes, = struct.unpack('<I', f.read(4))
        identifier, version, shuffle, _, _ = _header.unpack(f.read(_header.size))
        if (identifier != _header_id or n_frames == 0 or compressed[0] != 8 + header_nbytes
                or uncompressed[0] != 0):
            return None
        if version > _header_version:
            raise ValueError(f"{f.name} was compressed by a newer version of pynbody (format {version})")
    f.seek(0)
    return compressed, uncompressed, shuffle


def _shuffle(data, element: int):
    """Regroup the bytes of *data* by their position in each *element*-byte element (any bytes after the last whole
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


class _ZstdFileBase(io.RawIOBase):
    """What the reader asks of a file, over its uncompressed bytes; subclasses implement _fill and size"""

    def __init__(self, f):
        super().__init__()
        self._f = f
        self._pos = 0

    @property
    def name(self):
        return self._f.name

    def size(self) -> int:
        """The number of bytes in the file once decompressed"""
        raise NotImplementedError

    def _fill(self, view, pos: int) -> int:
        """Fill *view* with the decompressed bytes from *pos*, returning how many there were (fewer only at the end)"""
        raise NotImplementedError

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            pos = offset
        elif whence == os.SEEK_CUR:
            pos = self._pos + offset
        elif whence == os.SEEK_END:
            pos = self.size() + offset
        else:
            raise ValueError(f"Invalid whence {whence}")
        if pos < 0:
            raise ValueError("Negative seek position")
        self._pos = pos
        return pos

    def readinto(self, b):
        """Read up to len(b) bytes into b, fewer only at the end of the file"""
        view = memoryview(b).cast('B')
        n = self._fill(view, self._pos)
        self._pos += n
        return n

    def read(self, size=-1):
        if size is None or size < 0:
            size = max(self.size() - self._pos, 0)
        buf = bytearray(size)
        n = self.readinto(buf)
        del buf[n:]
        return bytes(buf)

    def close(self):
        if not self.closed:
            self._f.close()
        super().close()


class SeekableZstdFile(_ZstdFileBase):
    """A file in the zstd seekable format, decompressing only the frames that reads need"""

    def __init__(self, f, compressed_nbytes, uncompressed_nbytes, shuffle=0):
        super().__init__(f)
        self._decompressor = _zstandard().ZstdDecompressor()
        self._compressed_start = np.concatenate(([0], np.cumsum(compressed_nbytes)))
        self._start = np.concatenate(([0], np.cumsum(uncompressed_nbytes)))
        self._shuffle = shuffle
        self._cached = (-1, None)  # (the last frame decompressed, its contents)

    def size(self):
        return int(self._start[-1])

    def _decompress(self, compressed, i):
        try:
            frame = self._decompressor.decompress(compressed,
                                                  max_output_size=int(self._start[i + 1] - self._start[i]))
        except _zstandard().ZstdError as e:
            raise OSError(f"{self.name} is damaged: frame {i} cannot be decompressed ({e})") from e
        return _unshuffle(frame, self._shuffle) if self._shuffle > 1 else frame

    def _frames(self, first, last):
        """Decompress frames first..last, reading their compressed bytes at once"""
        cached_index, cached = self._cached
        if first == last and cached_index == first and cached is not None:
            return [cached]
        c0, c1 = int(self._compressed_start[first]), int(self._compressed_start[last + 1])
        self._f.seek(c0)
        compressed = memoryview(self._f.read(c1 - c0))
        if len(compressed) != c1 - c0:
            raise ValueError(f"{self.name} is shorter than its seek table says")
        frames = []
        for i in range(first, last + 1):
            if i == cached_index and cached is not None:
                frames.append(cached)
            else:
                a, b = int(self._compressed_start[i]) - c0, int(self._compressed_start[i + 1]) - c0
                frames.append(self._decompress(compressed[a:b], i))
        self._cached = (last, frames[-1])
        return frames

    def _fill(self, view, pos):
        end = min(pos + len(view), self.size())
        if end <= pos:
            return 0
        # (frames holding no data, such as pynbody's header frame, share their start with the next and are skipped)
        first = int(np.searchsorted(self._start, pos, side='right')) - 1
        last = int(np.searchsorted(self._start, end, side='left')) - 1
        at = 0
        for i, frame in zip(range(first, last + 1), self._frames(first, last)):
            a = max(pos - int(self._start[i]), 0)
            b = min(end - int(self._start[i]), len(frame))
            if b > a:
                view[at:at + b - a] = frame[a:b]
                at += b - a
        return at


class PlainZstdFile(_ZstdFileBase):
    """A file compressed as one zstd stream, decompressed from its start as far as reads need"""

    _skip_nbytes = 4 * 1024 ** 2

    def __init__(self, f):
        super().__init__(f)
        self._size = None
        self._restart()

    def _restart(self):
        self._f.seek(0)
        self._stream = _zstandard().ZstdDecompressor().stream_reader(self._f, read_size=1024 ** 2,
                                                                      read_across_frames=True, closefd=False)
        self._stream_pos = 0

    def size(self):
        if self._size is None:
            # (counted by decompressing it all: the size in a frame header covers only that frame, and a file may
            # hold several; the reader itself never asks)
            self._restart()
            n = 0
            scratch = bytearray(self._skip_nbytes)
            while (got := self._stream.readinto(scratch)) > 0:
                n += got
            self._size = n
            self._restart()
        return self._size

    def _fill(self, view, pos):
        if pos < self._stream_pos:
            self._restart()
        if pos > self._stream_pos:
            scratch = bytearray(min(self._skip_nbytes, pos - self._stream_pos))
            while self._stream_pos < pos:
                got = self._stream.readinto(memoryview(scratch)[:pos - self._stream_pos])
                if got == 0:
                    return 0
                self._stream_pos += got
        at = 0
        while at < len(view):
            got = self._stream.readinto(view[at:])
            if got == 0:
                break
            at += got
        self._stream_pos += at
        return at


# Writing files ---------------------------------------------------------------------------------------------------


def compress_file(source: str, destination: str, level: int = 3, shuffle: int = 8,
                  frame_nbytes: int = default_frame_nbytes) -> bytes:
    """Compress *source* to *destination* in pynbody's format (see the module docstring), returning a hash of the
    uncompressed bytes. *shuffle* is the element size in bytes whose bytes are regrouped (0 or 1 for none)."""
    zstandard = _zstandard()
    shuffle = 0 if shuffle in (None, 0, 1, False) else int(shuffle)
    if shuffle and frame_nbytes % shuffle:
        raise ValueError("frame_nbytes must be a multiple of the shuffle element size")
    cctx = zstandard.ZstdCompressor(level=level, write_checksum=True, write_content_size=True)
    digest = hashlib.blake2b(digest_size=16)
    header = _header.pack(_header_id, _header_version, shuffle, 0, frame_nbytes)
    entries = [(8 + len(header), 0)]
    with open(source, 'rb') as src, open(destination, 'wb') as dst:
        dst.write(struct.pack('<II', _header_magic, len(header)) + header)
        while chunk := src.read(frame_nbytes):
            digest.update(chunk)
            frame = cctx.compress(memoryview(_shuffle(chunk, shuffle)) if shuffle else chunk)
            dst.write(frame)
            entries.append((len(frame), len(chunk)))
        table = b''.join(struct.pack('<II', c, u) for c, u in entries)
        table += _footer.pack(len(entries), 0, _seekable_magic)
        dst.write(struct.pack('<II', _skippable_seek_table_magic, len(table)) + table)
    return digest.digest()


def _hash_of(path: str, nbytes: int = 4 * 1024 ** 2) -> bytes:
    """A hash of the uncompressed bytes of a (compressed or uncompressed) RAMSES file"""
    digest = hashlib.blake2b(digest_size=16)
    with open_binary(path) as f:
        while chunk := f.read(nbytes):
            digest.update(chunk)
    return digest.digest()


def decompress_file(source: str, destination: str, nbytes: int = 4 * 1024 ** 2):
    """Write the uncompressed bytes of the (compressed) file *source* to *destination*"""
    with open_binary(source) as f, open(destination, 'wb') as dst:
        while chunk := f.read(nbytes):
            dst.write(chunk)


def write_seekable(source: str, destination: str, level: int = 3, frame_nbytes: int = default_frame_nbytes,
                   threads: int = 1):
    """Compress *source* to *destination* in the plain zstd seekable format (no pynbody header, no shuffling), which
    other zstd seekable readers understand too"""
    zstandard = _zstandard()

    def compress(chunk):
        return zstandard.ZstdCompressor(level=level, write_content_size=True).compress(chunk)

    entries = []
    with open(source, 'rb') as src, open(destination, 'wb') as dst:
        chunks = iter(lambda: src.read(frame_nbytes), b'')
        executor = concurrent.futures.ThreadPoolExecutor(threads) if threads > 1 else None
        try:
            for chunk_frame in (executor.map(compress, chunks) if executor else map(compress, chunks)):
                dst.write(chunk_frame)
                entries.append((len(chunk_frame), zstandard.get_frame_parameters(chunk_frame).content_size))
        finally:
            if executor:
                executor.shutdown()
        table = b''.join(struct.pack('<II', c, u) for c, u in entries)
        table += _footer.pack(len(entries), 0, _seekable_magic)
        dst.write(struct.pack('<II', _skippable_seek_table_magic, len(table)) + table)


# Whole outputs ---------------------------------------------------------------------------------------------------


def _default_threads():
    try:
        return max(min(len(os.sched_getaffinity(0)), 32), 1)
    except (AttributeError, OSError):
        return max(min(os.cpu_count() or 1, 32), 1)


def _plan_output(path, dest, in_place, exclude):
    path = os.fspath(path)
    if not os.path.isdir(path):
        raise OSError(f"{path} is not a directory")
    if (dest is None) == (not in_place):
        raise ValueError("Give either dest (a new directory for the copy) or in_place=True")
    if dest is not None:
        dest = os.fspath(dest)
        if os.path.exists(dest):
            raise FileExistsError(f"{dest} already exists")
    names = sorted(os.listdir(path))
    exclude = tuple(exclude)
    binaries = [n for n in names if binary_file.search(n) and os.path.isfile(os.path.join(path, n))
                and not n.startswith(exclude)]
    return path, dest, names, binaries


def _run_over_files(path, dest, names, binaries, work, threads, description):
    """Copy what is not processed into *dest* (if given), then run work(source, target, name) for each binary file on
    *threads* threads, returning the results by name"""
    if dest is not None:
        os.makedirs(dest)
        for n in names:
            if n not in binaries:
                s = os.path.join(path, n)
                (shutil.copytree if os.path.isdir(s) else shutil.copy2)(s, os.path.join(dest, n))
    threads = threads or _default_threads()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(threads) as ex:  # (zstandard and hashlib release the GIL)
        futures = {ex.submit(work, n): n for n in binaries}
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
    logger.info("%s %d files of %s", description, len(binaries), path)
    return results


def compress_output(path, dest=None, *, in_place: bool = False, level: int = 3, shuffle: int = 8,
                    frame_nbytes: int = default_frame_nbytes, exclude=(), threads: int | None = None,
                    verify: bool = True) -> dict:
    """Compress the binary files (``*.outNNNNN``) of the RAMSES output *path* with zstd, for reading by pynbody.

    Parameters
    ----------
    path : str
        The output directory, as given to :func:`pynbody.load`.
    dest : str, optional
        A new directory to write a compressed copy into (text files are copied unchanged). Give this, or
        ``in_place=True``.
    in_place : bool
        Replace each file of *path* by its compressed version. Each is written beside the original, checked (if
        *verify*), and only then renamed over it, so an interruption leaves every file either original or complete.
    level : int
        The zstd compression level (1 to 22). Level 3, zstd's default, compresses RAMSES files almost as much as the
        highest levels and tens of times faster; reading speed hardly depends on it.
    shuffle : int
        Regroup the bytes of each element of this many bytes before compressing (0 for none). 8 suits RAMSES's
        double-precision data, and makes it compress noticeably better. Shuffled files need pynbody (or
        :func:`decompress_output`) to restore; unshuffled ones can be restored with ``zstd -d``.
    frame_nbytes : int
        How much uncompressed data each independent frame holds: reads decompress whole frames.
    exclude : sequence of str
        File name prefixes not to compress (e.g. ``('rt_',)``).
    threads : int, optional
        How many files to compress at once (by default, the CPUs available, at most 32).
    verify : bool
        Check that each compressed file decompresses to exactly the original bytes before it is kept.

    Returns
    -------
    dict
        Bytes before and after, overall and by kind of file (the prefix of the file name).

    Files that are already compressed are left as they are (or copied, into *dest*).
    """
    path, dest, names, binaries = _plan_output(path, dest, in_place, exclude)

    def work(n):
        source = os.path.join(path, n)
        target = os.path.join(dest, n) if dest is not None else source + '.pynbody-zstd-tmp'
        before = os.path.getsize(source)
        if compression_of(source) is not None:
            if dest is not None:
                shutil.copy2(source, target)
            return before, before
        try:
            digest = compress_file(source, target, level=level, shuffle=shuffle, frame_nbytes=frame_nbytes)
            if verify and _hash_of(target) != digest:
                raise OSError(f"Compressed {source} does not decompress to the original")
            shutil.copystat(source, target)
            if in_place:
                os.replace(target, source)
        except BaseException:
            if in_place and os.path.exists(target):
                os.remove(target)
            raise
        return before, os.path.getsize(source if in_place else target)

    results = _run_over_files(path, dest, names, binaries, work, threads, "Compressed")
    return _summary(results)


def decompress_output(path, dest=None, *, in_place: bool = False, threads: int | None = None) -> dict:
    """Restore the original, uncompressed files of an output compressed by :func:`compress_output` (or with the zstd
    tool), into a new directory *dest* or, with ``in_place=True``, over the compressed files (each written beside
    it first, then renamed over it). Files that are not compressed are left as they are (or copied, into *dest*)."""
    path, dest, names, binaries = _plan_output(path, dest, in_place, ())

    def work(n):
        source = os.path.join(path, n)
        target = os.path.join(dest, n) if dest is not None else source + '.pynbody-zstd-tmp'
        before = os.path.getsize(source)
        if compression_of(source) is None:
            if dest is not None:
                shutil.copy2(source, target)
            return before, before
        try:
            decompress_file(source, target)
            shutil.copystat(source, target)
            if in_place:
                os.replace(target, source)
        except BaseException:
            if in_place and os.path.exists(target):
                os.remove(target)
            raise
        return before, os.path.getsize(source if in_place else target)

    results = _run_over_files(path, dest, names, binaries, work, threads, "Decompressed")
    return _summary(results)


def _summary(results):
    by_kind = {}
    for n, (before, after) in sorted(results.items()):
        k = by_kind.setdefault(n.split('_')[0], {'files': 0, 'bytes_before': 0, 'bytes_after': 0})
        k['files'] += 1
        k['bytes_before'] += before
        k['bytes_after'] += after
    for k in by_kind.values():
        k['ratio'] = k['bytes_before'] / max(k['bytes_after'], 1)
    total_before = sum(k['bytes_before'] for k in by_kind.values())
    total_after = sum(k['bytes_after'] for k in by_kind.values())
    return {'files': len(results), 'bytes_before': total_before, 'bytes_after': total_after,
            'ratio': total_before / max(total_after, 1), 'by_kind': by_kind}
