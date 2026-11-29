"""Reading files with direct I/O, which bypasses the operating system's page cache.

Readers that read scattered parts of a file can be slowed by the read-ahead of a parallel filesystem, which fetches
much that is not wanted. Direct I/O reads only what is asked for (rounded out to whole blocks). But nothing is cached,
so reading the same data again takes as long as it did the first time.
"""

from __future__ import annotations

import errno
import io
import logging
import mmap
import os

import numpy as np

logger = logging.getLogger('pynbody.util.bulk_read')

# Direct reads must start and end at multiples of the block size of the device, in the file and in memory
_alignment = max(mmap.PAGESIZE, 4096)

# The most read in one request, which bounds the memory each open file takes
_max_request_nbytes = 8 * 1024 * 1024


class _DirectFile(io.RawIOBase):
    """A file read with direct I/O, from any offset and into any buffer.

    What is asked for is rounded out to whole blocks, read into aligned memory, and copied from there. If it turns
    out when reading that direct I/O is not supported, the rest of the file is read through the page cache."""

    def __init__(self, path: str):
        self._fd = None
        self._fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self.name = path
        self._pos = 0
        self._blocks = np.empty(0, dtype=np.uint8)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self._pos
        elif whence == os.SEEK_END:
            offset += os.fstat(self._fd).st_size
        if offset < 0:
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        self._pos = offset
        return offset

    def readinto(self, buffer):
        out = np.frombuffer(buffer, dtype=np.uint8)
        if len(out) == 0:
            return 0
        skip = self._pos % _alignment
        n = min(len(out), _max_request_nbytes - skip)
        nbytes = -(-(skip + n) // _alignment) * _alignment
        if len(self._blocks) < nbytes:
            self._blocks = np.frombuffer(mmap.mmap(-1, nbytes), dtype=np.uint8)  # (which is aligned to a page)
        nread = self._read_blocks(self._blocks[:nbytes], self._pos - skip)
        n = max(min(n, nread - skip), 0)  # (less than asked for at the end of the file)
        out[:n] = self._blocks[skip:skip + n]
        self._pos += n
        return n

    def _read_blocks(self, blocks, offset):
        try:
            return os.preadv(self._fd, [blocks], offset)
        except OSError as e:
            if e.errno != errno.EINVAL:
                raise
        # some filesystems allow a file to be opened for direct I/O, but not to be read with it
        import fcntl
        logger.debug("Direct I/O is not supported for %s", self.name)
        fcntl.fcntl(self._fd, fcntl.F_SETFL, fcntl.fcntl(self._fd, fcntl.F_GETFL) & ~os.O_DIRECT)
        return os.preadv(self._fd, [blocks], offset)

    def close(self):
        if not self.closed:
            try:
                if self._fd is not None:
                    os.close(self._fd)
            finally:
                self._fd = None
                super().close()


def open_direct(path: str) -> io.BufferedReader:
    """Open a file to be read (in binary) with direct I/O, or as usual if that is not supported, as on macOS,
    Windows and some filesystems"""
    if hasattr(os, 'O_DIRECT') and hasattr(os, 'preadv'):
        try:
            return io.BufferedReader(_DirectFile(path))
        except OSError as e:
            if e.errno != errno.EINVAL:
                raise
            logger.debug("Direct I/O is not supported for %s", path)
    return open(path, 'rb')
