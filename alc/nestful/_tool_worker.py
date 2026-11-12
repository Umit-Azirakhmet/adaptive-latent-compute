"""Subprocess worker that executes NESTful tool functions (see :mod:`alc.nestful.sandbox`).

Protocol over stdin/stdout: 8-byte big-endian length + pickle payload, both ways.
Request: ``(func_file_path, module_name, func_name, args)``; reply ``("ok", value)`` or
``("err", "Type: message")``. Tool modules are re-executed per call (upstream semantics). Tool code that prints is redirected to stderr so it cannot
corrupt the protocol stream. Bytecode writing is disabled so vendor dirs stay pristine.
"""

from __future__ import annotations

import importlib.util
import os
import pickle
import struct
import sys

sys.dont_write_bytecode = True


def _read_exact(fh, n):
    buf = b""
    while len(buf) < n:
        chunk = fh.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def main() -> None:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)  # anything the tools print goes to stderr
    sys.stdout = sys.stderr
    proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    while True:
        try:
            (n,) = struct.unpack(">Q", _read_exact(proto_in, 8))
            path, mod_name, func_name, args = pickle.loads(_read_exact(proto_in, n))
        except EOFError:
            return
        try:
            # Re-execute the tool module on every call, exactly like the Task A / upstream
            # executor: some tools seed a module-level RNG, so caching the module would make
            # repeated calls return different values.
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            reply = ("ok", getattr(mod, func_name)(*args))
            payload = pickle.dumps(reply)
        except BaseException as e:  # noqa: BLE001 - report every tool failure
            payload = pickle.dumps(("err", f"{type(e).__name__}: {e}"))
        proto_out.write(struct.pack(">Q", len(payload)) + payload)


if __name__ == "__main__":
    main()
