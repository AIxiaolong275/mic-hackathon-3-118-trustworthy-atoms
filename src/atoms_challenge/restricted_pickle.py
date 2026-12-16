"""Allowlisted numpy/pandas reconstruction, only for checksum-pinned source data.

This rejects arbitrary Python globals. It is not a resource-exhaustion sandbox:
only load the pinned, verified upstream files. Prepared NPZ files use allow_pickle=False.
"""

import builtins
import collections
import importlib
import io
import pickle

import numpy as np

PANDAS = {
    ("pandas.core.frame", "DataFrame"),
    ("pandas", "DataFrame"),
    ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"),
    ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas", "Index"),
    ("pandas", "RangeIndex"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, file, allow_pandas=False):
        super().__init__(file)
        self.allow_pandas = allow_pandas

    def find_class(self, module, name):
        if module == "builtins" and name in {
            "dict",
            "list",
            "tuple",
            "set",
            "frozenset",
            "complex",
            "slice",
        }:
            return getattr(builtins, name)
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {
            "_reconstruct",
            "scalar",
        }:
            return getattr(
                importlib.import_module(
                    "numpy._core.multiarray"
                    if hasattr(np, "_core")
                    else "numpy.core.multiarray"
                ),
                name,
            )
        if (
            module in {"numpy.core.numeric", "numpy._core.numeric"}
            and name == "_frombuffer"
        ):
            return getattr(
                importlib.import_module(
                    "numpy._core.numeric"
                    if hasattr(np, "_core")
                    else "numpy.core.numeric"
                ),
                name,
            )
        # NumPy 2 can pickle dtype classes under numpy.dtypes.
        if (
            module == "numpy.dtypes"
            and name.endswith("DType")
            and hasattr(np, "dtypes")
        ):
            candidate = getattr(np.dtypes, name, None)
            if isinstance(candidate, type) and issubclass(candidate, np.dtype):
                return candidate
        if self.allow_pandas and (module, name) in PANDAS:
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def load(file, allow_pandas=False):
    return RestrictedUnpickler(file, allow_pandas=allow_pandas).load()


def load_names(data):
    """Pandas HDF metadata column names are pickled lists; no arbitrary loads."""
    if isinstance(data, (bytes, bytearray, np.bytes_)):
        data = load(io.BytesIO(bytes(data)))
    if not isinstance(data, (list, tuple, np.ndarray)):
        raise ValueError("HDF column names are not a sequence")
    return [x.decode() if isinstance(x, bytes) else str(x) for x in data]
