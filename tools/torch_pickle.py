"""Load a pickle that holds PyTorch tensors, without PyTorch.

The two functions that the pickle of a tensor uses
(`torch.storage._load_from_bytes` and `torch._utils._rebuild_tensor_v2`) are
replaced by numpy equivalents.
"""
import io
import pickle
import struct

import numpy as np

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64,
           "HalfStorage": np.float16, "LongStorage": np.int64,
           "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8,
           "BoolStorage": np.bool_}


class _StorageName(str):
    """Mark a torch.*Storage class found in the inner pickle."""


def _load_storage_from_bytes(blob):
    """Read the legacy format of torch.save and give the storage arrays."""
    f = io.BytesIO(blob)
    pickle.load(f)                       # magic number
    pickle.load(f)                       # protocol version
    pickle.load(f)                       # system information

    seen = {}

    class Inner(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch" and name.endswith("Storage"):
                return _StorageName(name)
            return super().find_class(module, name)

        def persistent_load(self, pid):
            # pid = ('storage', <Storage class>, key, location, number of items)
            _, storage_type, key, _location, numel = pid[:5]
            seen[key] = (str(storage_type), numel)
            return key

    root_key = Inner(f).load()
    keys = pickle.load(f)

    arrays = {}
    for key in keys:
        numel = struct.unpack("<q", f.read(8))[0]
        dtype = np.dtype(_DTYPES[seen[key][0]])
        arrays[key] = np.frombuffer(f.read(numel * dtype.itemsize),
                                    dtype=dtype).copy()
    return arrays[root_key] if root_key in arrays else arrays


def _rebuild_tensor_v2(storage, storage_offset, size, stride,
                       requires_grad=False, backward_hooks=None,
                       metadata=None):
    a = np.asarray(storage)
    n = int(np.prod(size)) if len(size) else 1
    a = a[storage_offset:storage_offset + n]
    return a.reshape(tuple(size))


class TorchFreeUnpickler(pickle.Unpickler):
    _MAP = {("torch.storage", "_load_from_bytes"): _load_storage_from_bytes,
            ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
            ("torch._utils", "_rebuild_tensor"): _rebuild_tensor_v2}

    def find_class(self, module, name):
        if (module, name) in self._MAP:
            return self._MAP[(module, name)]
        if module.startswith("torch"):
            raise NotImplementedError(f"unsupported torch object: {module}.{name}")
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as f:
        return TorchFreeUnpickler(f).load()
