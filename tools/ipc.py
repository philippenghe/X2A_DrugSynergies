"""Read an Arrow IPC / Feather v2 file into numpy columns."""
import struct
import numpy as np
from fb import Table, i32, u32, i64, arrow_decompress

TYPE_NAMES = {0: "NONE", 1: "Null", 2: "Int", 3: "FloatingPoint", 4: "Binary",
              5: "Utf8", 6: "Bool", 7: "Decimal", 8: "Date", 9: "Time",
              10: "Timestamp", 11: "Interval", 12: "List", 13: "Struct",
              14: "Union", 15: "FixedSizeBinary", 16: "FixedSizeList",
              17: "Map", 18: "Duration", 19: "LargeBinary", 20: "LargeUtf8",
              21: "LargeList"}


def _root(buf, pos):
    return Table(buf, pos + u32(buf, pos))


def read_footer(buf):
    footer_size = i32(buf, len(buf) - 10)
    footer = _root(buf, len(buf) - 10 - footer_size)
    schema = footer.table(1)
    start, n = footer.vector(3)                      # recordBatches: struct Block
    batches = [(i64(buf, start + k * 24),            # offset
                i32(buf, start + k * 24 + 8),        # metaDataLength
                i64(buf, start + k * 24 + 16))       # bodyLength
               for k in range(n)]
    dstart, dn = footer.vector(2)
    dicts = [(i64(buf, dstart + k * 24), i32(buf, dstart + k * 24 + 8),
              i64(buf, dstart + k * 24 + 16)) for k in range(dn)]
    return schema, batches, dicts


def describe_schema(schema):
    out = []
    for f in schema.vector_tables(1):
        tt = f.i8(2)
        t = f.table(3)
        detail = ""
        if tt == 2 and t:
            detail = f"int{t.int32(0)}{'' if t.bool_(1) else 'u'}"
        elif tt == 3 and t:
            detail = {0: "half", 1: "float", 2: "double"}.get(t.short(0), "?")
        out.append({"name": f.string(0), "nullable": f.bool_(1),
                    "type": TYPE_NAMES.get(tt, tt), "detail": detail,
                    "dictionary": f.table(4) is not None,
                    "n_children": f.vector(5)[1]})
    return out


def read_message(buf, offset, meta_len):
    """One message = [continuation][size][flatbuffer][padding][body]."""
    p = offset
    if u32(buf, p) == 0xFFFFFFFF:
        p += 4
    size = i32(buf, p); p += 4
    msg = _root(buf, p)
    body = p + size
    body += (-body) % 8
    return msg, body


def read_record_batch(buf, offset, meta_len):
    msg, body_start = read_message(buf, offset, meta_len)
    assert msg.i8(1) == 3, f"header_type attendu 3 (RecordBatch), obtenu {msg.i8(1)}"
    rb = msg.table(2)
    n_rows = rb.long(0)
    nstart, nn = rb.vector(1)
    nodes = [(i64(buf, nstart + k * 16), i64(buf, nstart + k * 16 + 8))
             for k in range(nn)]
    bstart, bn = rb.vector(2)
    buffers = [(i64(buf, bstart + k * 16), i64(buf, bstart + k * 16 + 8))
               for k in range(bn)]
    comp = rb.table(3)
    codec = comp.i8(0) if comp is not None else None
    return n_rows, nodes, buffers, codec, body_start


def get_buffer(buf, body_start, spec, codec):
    off, length = spec
    raw = buf[body_start + off: body_start + off + length]
    if codec is None or length == 0:
        return raw
    return arrow_decompress(raw)


def read_feather(path):
    """Read a Feather v2 file and give a dict of column name -> data."""
    import pathlib
    buf = pathlib.Path(path).read_bytes()
    schema, batches, dicts = read_footer(buf)
    if dicts:
        raise NotImplementedError("dictionary-encoded columns are not supported")
    fields = describe_schema(schema)
    if len(batches) != 1:
        raise NotImplementedError(f"{len(batches)} batches; only one is supported")

    n_rows, nodes, buffers, codec, body = read_record_batch(buf, *batches[0][:2])
    get = lambda k: get_buffer(buf, body, buffers[k], codec)

    cols, b = {}, 0
    for f, (node_len, null_count) in zip(fields, nodes):
        t = f["type"]
        if t in ("Utf8", "Binary", "LargeUtf8", "LargeBinary"):
            _validity = get(b); offs = get(b + 1); data = get(b + 2); b += 3
            dt = np.int64 if t.startswith("Large") else np.int32
            o = np.frombuffer(offs, dtype=dt, count=node_len + 1)
            vals = [data[o[i]:o[i + 1]].decode("utf-8") for i in range(node_len)]
            cols[f["name"]] = np.array(vals, dtype=object)
        elif t == "Int":
            _validity = get(b); data = get(b + 1); b += 2
            width = int(f["detail"].replace("int", "").replace("u", "") or 64)
            signed = not f["detail"].endswith("u")
            dt = np.dtype(f"{'i' if signed else 'u'}{width // 8}")
            cols[f["name"]] = np.frombuffer(data, dtype=dt, count=node_len).copy()
        elif t == "FloatingPoint":
            _validity = get(b); data = get(b + 1); b += 2
            dt = {"half": np.float16, "float": np.float32, "double": np.float64}[f["detail"]]
            cols[f["name"]] = np.frombuffer(data, dtype=dt, count=node_len).copy()
        elif t == "Bool":
            _validity = get(b); data = get(b + 1); b += 2
            bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
            cols[f["name"]] = bits[:node_len].astype(bool)
        else:
            raise NotImplementedError(f"type {t} (column {f['name']})")
    assert b == len(buffers), f"used {b} buffers of {len(buffers)}"
    return cols, n_rows
