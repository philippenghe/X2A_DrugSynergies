"""A minimal FlatBuffers and Arrow IPC (Feather v2) reader, in pure Python.

Written because pyarrow is not always available. It covers only what this
lab needs: flat tables, columns of type Int, FloatingPoint, Bool, Utf8,
LargeUtf8 and Binary, and LZ4_FRAME compression or no compression.
"""
import struct

u16 = lambda b, p: struct.unpack_from("<H", b, p)[0]
i16 = lambda b, p: struct.unpack_from("<h", b, p)[0]
i32 = lambda b, p: struct.unpack_from("<i", b, p)[0]
u32 = lambda b, p: struct.unpack_from("<I", b, p)[0]
i64 = lambda b, p: struct.unpack_from("<q", b, p)[0]


class Table:
    __slots__ = ("buf", "pos", "vt")

    def __init__(self, buf, pos):
        self.buf, self.pos = buf, pos
        self.vt = pos - i32(buf, pos)          # the soffset points backwards

    def off(self, field):
        """Give the offset of the field, or 0 if the field is absent."""
        vt_size = u16(self.buf, self.vt)
        slot = 4 + field * 2
        if slot >= vt_size:
            return 0
        return u16(self.buf, self.vt + slot)

    # --- scalars -----------------------------------------------------------
    def i8(self, field, default=0):
        o = self.off(field)
        return self.buf[self.pos + o] if o else default

    def short(self, field, default=0):
        o = self.off(field)
        return i16(self.buf, self.pos + o) if o else default

    def int32(self, field, default=0):
        o = self.off(field)
        return i32(self.buf, self.pos + o) if o else default

    def long(self, field, default=0):
        o = self.off(field)
        return i64(self.buf, self.pos + o) if o else default

    def bool_(self, field, default=False):
        o = self.off(field)
        return bool(self.buf[self.pos + o]) if o else default

    # --- compound values ---------------------------------------------------
    def table(self, field):
        o = self.off(field)
        if not o:
            return None
        p = self.pos + o
        return Table(self.buf, p + u32(self.buf, p))

    def string(self, field):
        o = self.off(field)
        if not o:
            return None
        p = self.pos + o
        p += u32(self.buf, p)
        n = u32(self.buf, p)
        return self.buf[p + 4:p + 4 + n].decode("utf-8")

    def vector(self, field):
        """Give (position of the first item, number of items)."""
        o = self.off(field)
        if not o:
            return (0, 0)
        p = self.pos + o
        p += u32(self.buf, p)
        return (p + 4, u32(self.buf, p))

    def vector_tables(self, field):
        start, n = self.vector(field)
        out = []
        for k in range(n):
            p = start + k * 4
            out.append(Table(self.buf, p + u32(self.buf, p)))
        return out


# --- LZ4 -------------------------------------------------------------------

def _lz4_block_into(src, out):
    """Decompress one LZ4 block and add the result to `out`.

    A match can point before the start of the current block. The blocks of a
    frame are linked by default, so they share the window. This is the reason
    why the function writes into a common buffer.
    """
    i, n = 0, len(src)
    while i < n:
        token = src[i]; i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]; i += lit
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8); i += 2
        ml = token & 0x0F
        if ml == 15:
            while True:
                b = src[i]; i += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        start = len(out) - offset
        if start < 0:
            raise ValueError(f"LZ4 match out of range (offset {offset})")
        if offset >= ml:
            out += out[start:start + ml]
        else:                                   # overlap: one byte at a time
            for k in range(ml):
                out.append(out[start + k])


def lz4_frame_decompress(src):
    """Decompress an LZ4 frame (magic number 0x184D2204)."""
    if struct.unpack_from("<I", src, 0)[0] != 0x184D2204:
        raise ValueError("this is not an LZ4 frame")
    p = 4
    flg, bd = src[p], src[p + 1]; p += 2
    if flg & 0x08:                              # the content size is present
        p += 8
    if flg & 0x01:                              # a dictionary identifier is present
        p += 4
    p += 1                                      # header checksum
    block_checksum = bool(flg & 0x10)
    out = bytearray()
    while True:
        size = struct.unpack_from("<I", src, p)[0]; p += 4
        if size == 0:                           # end mark
            break
        uncompressed = bool(size & 0x80000000)
        size &= 0x7FFFFFFF
        block = src[p:p + size]; p += size
        if block_checksum:
            p += 4
        if uncompressed:
            out += block
        else:
            _lz4_block_into(block, out)
    return bytes(out)


def arrow_decompress(raw):
    """Read a compressed Arrow buffer: an int64 size, then the LZ4 frame."""
    size = i64(raw, 0)
    if size == -1:                              # the buffer is not compressed after all
        return raw[8:]
    body = raw[8:]
    return lz4_frame_decompress(body) if size > 0 else b""
