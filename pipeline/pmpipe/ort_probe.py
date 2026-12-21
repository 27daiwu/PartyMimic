#!/usr/bin/env python3
"""Stdlib-only child process: report the ONNX Runtime install of this Python.

Printed as one ``PM_ORT_PROBE_JSON=...`` line for ``pmpipe.ortlib.probe``.  The C++
development build consumes the resolved library path and checks that the runtime
implements the C API version required by the bundled headers.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ortlib import MARKER, find_library  # noqa: E402


def emit(**kw):
    print(MARKER + json.dumps(kw, ensure_ascii=False))


def fail(message: str, **kw):
    emit(ok=False, error=message, python=sys.executable, python_version=platform.python_version(), **kw)
    return 1


def main() -> int:
    api_required = int(sys.argv[1]) if len(sys.argv) > 1 else None
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        return fail("onnxruntime is not installed in this Python environment")
    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    try:
        package_version = importlib.metadata.version("onnxruntime")
    except importlib.metadata.PackageNotFoundError:
        package_version = None

    library = find_library(root, package_version)
    if library is None:
        return fail(f"no usable libonnxruntime.so* under {root} (installed onnxruntime {package_version or 'unknown'})",
                    root=str(root), package_version=package_version)

    # Load through the C API only: the returned OrtApiBase is valid for the lifetime of the handle.
    class OrtApiBase(ctypes.Structure):
        _fields_ = [
            ("GetApi", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)),
            ("GetVersionString", ctypes.CFUNCTYPE(ctypes.c_char_p)),
        ]

    mode = getattr(os, "RTLD_NOW", 0) | getattr(os, "RTLD_LOCAL", 0)
    try:
        lib = ctypes.CDLL(str(library), mode=mode)
    except OSError as ex:
        return fail(f"cannot load {library}: {ex}", root=str(root), package_version=package_version,
                    capi=str(library.parent), library=str(library), library_name=library.name)
    try:
        fn = lib.OrtGetApiBase
        fn.restype = ctypes.POINTER(OrtApiBase)
        fn.argtypes = []
        base_ptr = fn()
        if not base_ptr:
            return fail(f"{library} returned a null OrtApiBase", root=str(root), package_version=package_version,
                        capi=str(library.parent), library=str(library), library_name=library.name)
        base = base_ptr.contents
        raw_version = base.GetVersionString()
        runtime_version = raw_version.decode("utf-8", "replace") if raw_version else ""
        api_supported = None
        if api_required is not None:
            api_supported = bool(base.GetApi(api_required))
            if not api_supported:
                return fail(f"onnxruntime {runtime_version or package_version} does not implement C API version {api_required} "
                            f"required by the bundled headers (upgrade onnxruntime)", root=str(root), package_version=package_version,
                            version=runtime_version or package_version, capi=str(library.parent), library=str(library), library_name=library.name,
                            api_required=api_required, api_supported=False)
    except AttributeError as ex:
        return fail(f"{library} does not export the ONNX Runtime C API ({ex})", root=str(root), package_version=package_version,
                    capi=str(library.parent), library=str(library), library_name=library.name)

    emit(ok=True, python=sys.executable, python_version=platform.python_version(), package_version=package_version,
         version=runtime_version or package_version, root=str(root), capi=str(library.parent), library=str(library),
         library_name=library.name, api_required=api_required, api_supported=api_supported)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as ex:  # never make the caller parse a traceback instead of the JSON marker
        sys.exit(fail(f"{type(ex).__name__}: {ex}"))
