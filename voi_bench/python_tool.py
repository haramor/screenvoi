"""Persistent per-episode numerical Python in a credential-free subprocess.

This allowlisted computational subset is not an OS security sandbox. Standard-library
numerics are always available; the optional numerics extra adds bounded NumPy/SciPy APIs.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import importlib.util
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time

SPEC = {"name": "python", "description": "Run a Python calculation. Variables, functions and imports persist "
        "within this episode and reset between episodes. Use print() to return results. "
        "Imports: math, statistics, itertools, functools, collections, fractions, decimal, random. "
        "No files, network, reflection or private attributes. Time and output are limited. "
        "A timeout or worker crash resets state and is reported explicitly.",
        "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}
MODULES = {"math", "statistics", "itertools", "functools", "collections", "fractions", "decimal", "random"}
BUILTINS = {"abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "format",
            "frozenset", "int", "isinstance", "issubclass", "len", "list", "map", "max", "min", "next",
            "pow", "print", "range", "repr", "reversed", "round", "set", "slice", "sorted", "str",
            "sum", "tuple", "zip", "Exception", "ValueError", "TypeError", "ZeroDivisionError",
            "ImportError", "NameError", "RuntimeError", "ArithmeticError"}
REFLECTIVE_PREFIXES = ("gi_", "cr_", "ag_", "f_", "tb_", "co_")
BLOCKED_ATTRIBUTES = {"format", "format_map", "tofile", "dump", "dumps", "ctypes", "data", "base", "setfield", "getfield"}
NUMPY_EXPORTS = ("array", "asarray", "arange", "linspace", "zeros", "ones", "mean", "var", "std",
                 "sum", "max", "min", "exp", "log", "sqrt", "dot", "clip", "where", "abs", "round",
                 "pi", "inf", "nan", "isfinite", "isclose", "allclose", "concatenate", "stack", "float64", "int64",
                 "maximum", "minimum", "argmax", "argmin", "zeros_like", "ones_like", "unique", "cumsum", "prod")
NORMAL_EXPORTS = ("cdf", "sf", "pdf", "ppf", "isf", "logpdf", "logcdf", "logsf", "mean", "var", "std", "interval")


def available_libraries():
    libraries = {name: "stdlib" for name in sorted(MODULES)}
    for name in ("numpy", "scipy"):
        if importlib.util.find_spec(name) is not None:
            try:
                libraries[name] = version(name)
            except PackageNotFoundError:
                libraries[name] = "unknown"
    return libraries


def tool_spec():
    spec = copy.deepcopy(SPEC)
    libraries = available_libraries()
    if "numpy" in libraries:
        spec["description"] += " NumPy is available as a numerical subset (arrays, reductions and basic math; no I/O)."
    if "scipy" in libraries:
        spec["description"] += " scipy.stats.norm is available (normal PDF/CDF/quantiles and frozen distributions)."
    return spec


def validate(code):
    if not isinstance(code, str) or len(code) > 50000:
        raise ValueError("code must be a string of at most 50000 characters")
    tree = ast.parse(code)
    allowed = MODULES | {"numpy", "scipy", "scipy.stats"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            raise ValueError(f"unsupported syntax: {type(node).__name__}")
        # A bare `_` (throwaway loop/unpacking variable) is an ordinary name; anything else starting with "_"
        # could reach dunder machinery, so it stays blocked and the message names it.
        if isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            raise ValueError(f"private names are unavailable ({node.id!r}); rename it without a leading underscore")
        if isinstance(node, ast.Attribute) and (node.attr.startswith(("_",) + REFLECTIVE_PREFIXES) or node.attr in BLOCKED_ATTRIBUTES):
            raise ValueError("private, frame or code attributes, file/memory and reflective attributes are unavailable; use f-strings")
        if isinstance(node, ast.Import):
            if any(n.name not in allowed or (n.asname or "").startswith("_") for n in node.names):
                raise ValueError("import is not in the numerical module allowlist")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in allowed or any(n.name.startswith("_") or
                    (n.asname or "").startswith("_") or n.name == "*" for n in node.names):
                raise ValueError("import is not in the numerical module allowlist")
    return tree


@dataclass
class PythonResult:
    output: str
    error: bool
    elapsed_seconds: float
    error_type: str | None = None
    execution_seconds: float | None = None
    cpu_seconds: float | None = None
    state_reset: bool = False
    session_generation: int = 0


class PythonSession:
    """One lazy worker per episode. Handled Python exceptions preserve partial state.

    Parent-enforced wall limits cover startup, IPC and execution. Timeouts/crashes kill
    the worker; a later call starts a new generation, with the reset visible to the model.
    """
    def __init__(self):
        self.libraries = available_libraries()
        self._process = None
        self._work = None
        self._closed = False
        self.generation = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _start(self):
        self._work = tempfile.TemporaryDirectory(prefix="voi-python-")
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).resolve()), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=self._work.name, bufsize=0,
                env={"PATH": os.defpath, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            self.generation += 1
        except Exception:
            self._stop()
            raise

    def _stop(self):
        proc, self._process = self._process, None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()
        if self._work is not None:
            self._work.cleanup()
            self._work = None

    def close(self):
        self._stop()
        self._closed = True

    def execute(self, code, timeout=10):
        started = time.monotonic()
        def result(output, error=True, **kwargs):
            return PythonResult(output, error, time.monotonic() - started,
                                session_generation=self.generation, **kwargs)
        if self._closed:
            raise RuntimeError("Python session is closed")
        try:
            validate(code)
        except (SyntaxError, ValueError) as exc:
            return result(f"Python error: {exc}", error_type=type(exc).__name__)
        except (MemoryError, RecursionError) as exc:
            return result("Python error: the code is too deeply nested to parse.", error_type=type(exc).__name__)
        if timeout <= 0:
            return result("Python time limit exceeded before execution; state unchanged.", error_type="TimeoutError")
        deadline = started + timeout
        try:
            if self._process is None:
                self._start()
            proc = self._process
            outgoing = json.dumps({"code": code}).encode() + b"\n"
            response = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdin, selectors.EVENT_WRITE)
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError()
                    for key, _ in selector.select(remaining):
                        if key.fileobj is proc.stdin:
                            try:
                                sent = os.write(proc.stdin.fileno(), outgoing)
                            except BlockingIOError:
                                continue
                            outgoing = outgoing[sent:]
                            if not outgoing:
                                selector.unregister(proc.stdin)
                        else:
                            try:
                                chunk = os.read(proc.stdout.fileno(), 65536)
                            except BlockingIOError:
                                continue
                            if not chunk:
                                raise ChildProcessError()
                            response.extend(chunk)
                            if len(response) > 256000:
                                raise ValueError("worker response limit exceeded")
                            if b"\n" in response:
                                payload = json.loads(response)
                                return result(payload["output"], payload["error"],
                                              error_type=payload["error_type"],
                                              execution_seconds=payload["execution_seconds"],
                                              cpu_seconds=payload["cpu_seconds"])
        except (TimeoutError, ChildProcessError, OSError, ValueError) as exc:
            self._stop()
            reason = "Python time limit exceeded" if isinstance(exc, TimeoutError) else "Python worker failed or exceeded a resource limit"
            return result(reason + ". Scratchpad state was reset; redefine variables before continuing.",
                          error_type=type(exc).__name__, state_reset=True)


def calculate(code, timeout=10):
    """One-shot compatibility helper; agent episodes use PythonSession instead."""
    with PythonSession() as session:
        result = session.execute(code, timeout)
        return result.output, result.error


def _worker():
    import builtins
    import contextlib
    import importlib
    import resource
    import types

    sys.dont_write_bytecode = True
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        limit = (2048 if any(importlib.util.find_spec(p) for p in ("numpy", "scipy")) else 512) * 1024**2
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    modules = {}
    for name in MODULES:
        module = importlib.import_module(name)
        exports = getattr(module, "__all__", [k for k in vars(module) if not k.startswith("_")])
        modules[name] = types.SimpleNamespace(**{k: getattr(module, k) for k in exports
            if not k.startswith("_") and not isinstance(getattr(module, k), types.ModuleType)})
    real_import = builtins.__import__
    def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
        # Import scientific packages only when requested; simple arithmetic should
        # not spend its call budget initializing NumPy/SciPy.
        if not level and name == "numpy" and name not in modules and importlib.util.find_spec("numpy") is not None:
            np = importlib.import_module("numpy")
            modules["numpy"] = types.SimpleNamespace(**{k: getattr(np, k) for k in NUMPY_EXPORTS})
        if not level and name in {"scipy", "scipy.stats"} and "scipy" not in modules and importlib.util.find_spec("scipy") is not None:
            stats = importlib.import_module("scipy.stats")
            class Normal:
                def __init__(self, distribution):
                    self._distribution = distribution
                    for method in NORMAL_EXPORTS:
                        setattr(self, method, getattr(distribution, method))
                def __call__(self, *args, **kwargs):
                    return Normal(self._distribution(*args, **kwargs))
            modules["scipy.stats"] = types.SimpleNamespace(norm=Normal(stats.norm))
            modules["scipy"] = types.SimpleNamespace(stats=modules["scipy.stats"])
        # NumPy's C array methods (a.sum(), a.mean(), ...) import numpy._core._methods through the calling
        # frame's __import__, i.e. this function. User code cannot reach it with such a name: the AST check only
        # allows `import` of the names in `allowed`, and `__import__` itself is a private name. So a NumPy/SciPy
        # submodule name here is an internal import and goes to the real importer.
        if not level and name.startswith(("numpy.", "scipy.")) and name not in {"scipy.stats"} and "numpy" in modules:
            return real_import(name, globals, locals, fromlist, level)
        if level or name not in modules:
            raise ImportError(f"{name} is unavailable. Optional NumPy/SciPy require the numerics extra; only documented numerical APIs are exposed.")
        return modules[name.split(".")[0]] if "." in name and not fromlist else modules[name]

    safe = {name: getattr(builtins, name) for name in BUILTINS}
    safe["__import__"] = limited_import
    scope = {"__builtins__": safe}
    for line in sys.stdin.buffer:
        payload = json.loads(line)
        output, size = [], 0
        class Writer:
            def write(self, s):
                nonlocal size
                room = 16000 - size
                if room > 0:
                    output.append(s[:room])
                    size += min(len(s), room)
                if len(s) > room:
                    raise ValueError("Python output limit exceeded")
                return len(s)
            def flush(self):
                pass
        started, cpu_start = time.monotonic(), time.process_time()
        error_type = None
        hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
        soft = math.ceil(cpu_start + 10)
        resource.setrlimit(resource.RLIMIT_CPU, (min(soft, hard) if hard != resource.RLIM_INFINITY else soft, hard))
        try:
            tree = validate(payload["code"])
            with contextlib.redirect_stdout(Writer()), contextlib.redirect_stderr(Writer()):
                exec(compile(tree, "<calculation>", "exec"), scope)
        except BaseException as exc:
            error_type = type(exc).__name__
            output.append(f"\n{error_type}: {str(exc)[:1000]}")
        resource.setrlimit(resource.RLIMIT_CPU, (hard, hard))
        print(json.dumps({"output": "".join(output) or "(no output; use print)", "error": error_type is not None,
                          "error_type": error_type, "execution_seconds": time.monotonic() - started,
                          "cpu_seconds": time.process_time() - cpu_start}), flush=True)


if __name__ == "__main__":
    _worker()
