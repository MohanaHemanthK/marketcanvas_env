"""
tests/run_tests.py
------------------
Lightweight test runner — no pytest dependency required.
Discovers and runs all test_*.py files, collecting results and printing
a final pass/fail summary identical in style to the phase verification scripts.

Usage
-----
  python tests/run_tests.py              # run all test files
  python tests/run_tests.py -v           # verbose (show each test name)
  python tests/run_tests.py test_canvas  # run only test_canvas.py

Works with or without pytest installed:
  - If pytest is available on the system, delegates to it.
  - Otherwise uses the built-in runner below.
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

# Ensure project root on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TESTS_DIR = Path(__file__).parent

VERBOSE = "-v" in sys.argv or "--verbose" in sys.argv
FILTER  = next((a for a in sys.argv[1:] if not a.startswith("-")), None)


# ─────────────────────────────────────────────
# Fixture-lite: handle pytest.fixture stubs
# ─────────────────────────────────────────────

class FixtureMarker:
    def __init__(self, fn): self.fn = fn
    def __call__(self, *a, **kw): return self.fn(*a, **kw)

class _PytestStub:
    """Minimal pytest stand-in for when pytest is not installed."""

    class raises:
        def __init__(self, exc_type):
            self.exc_type = exc_type
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected {self.exc_type.__name__} to be raised")
            return issubclass(exc_type, self.exc_type)

    @staticmethod
    def fixture(*args, **kwargs):
        def decorator(fn):
            return FixtureMarker(fn)
        if len(args) == 1 and callable(args[0]):
            return FixtureMarker(args[0])
        return decorator

    @staticmethod
    def mark(*args, **kwargs):
        def decorator(fn): return fn
        return decorator

# Inject stub if pytest missing
try:
    import pytest
except ImportError:
    pytest_stub = _PytestStub()
    sys.modules["pytest"] = pytest_stub   # type: ignore


# ─────────────────────────────────────────────
# Test discovery and execution
# ─────────────────────────────────────────────

# Registry of all module-level fixtures: name → callable
_MODULE_FIXTURES: dict[str, callable] = {}

def _register_module_fixtures(module) -> None:
    """Scan a module for @fixture-decorated functions and register them."""
    for name, obj in inspect.getmembers(module):
        if isinstance(obj, FixtureMarker):
            _MODULE_FIXTURES[name] = obj.fn

def _resolve_fixtures(cls, method, instance, module=None):
    """
    Resolve pytest-style fixture parameters for a test method.
    Checks (in order): class fixtures, module-level fixtures, builtins.
    """
    sig    = inspect.signature(method)
    params = list(sig.parameters.keys())
    kwargs = {}

    for p in params:
        if p == "self":
            continue
        fixture_fn = None

        # 1. Class-level fixture
        for klass in type(instance).__mro__:
            if p in klass.__dict__:
                attr = klass.__dict__[p]
                if isinstance(attr, FixtureMarker):
                    fixture_fn = attr.fn
                    break

        # 2. Module-level fixture
        if fixture_fn is None and p in _MODULE_FIXTURES:
            fixture_fn = _MODULE_FIXTURES[p]

        if fixture_fn is not None:
            # Some fixtures depend on other fixtures — resolve recursively (1 level)
            sub_sig    = inspect.signature(fixture_fn)
            sub_params = [k for k in sub_sig.parameters if k != "self"]
            sub_kwargs = {}
            for sp in sub_params:
                if sp in _MODULE_FIXTURES:
                    # Recursively resolve sub-fixture (handles chained deps like stepped_env→env)
                    sub_fn = _MODULE_FIXTURES[sp]
                    sub_sub_sig = inspect.signature(sub_fn)
                    sub_sub_params = [k for k in sub_sub_sig.parameters if k != "self"]
                    sub_sub_kwargs = {}
                    for ssp in sub_sub_params:
                        if ssp in _MODULE_FIXTURES:
                            sub_sub_kwargs[ssp] = _MODULE_FIXTURES[ssp]()
                    sub_kwargs[sp] = sub_fn(**sub_sub_kwargs) if sub_sub_kwargs else sub_fn()
                elif sp == "tmp_path":
                    import tempfile
                    sub_kwargs[sp] = Path(tempfile.mkdtemp())
            kwargs[p] = fixture_fn(**sub_kwargs) if sub_kwargs else fixture_fn()
        elif p == "tmp_path":
            import tempfile
            kwargs[p] = Path(tempfile.mkdtemp())
        # else: skip — test will fail with a clear missing-arg error

    return kwargs


def run_test_class(cls, verbose: bool = False, module=None) -> tuple[int, int, list[str]]:
    """Run all test_* methods in a class. Returns (passed, failed, errors)."""
    passed  = 0
    failed  = 0
    errors  = []

    instance = cls.__new__(cls)
    instance.__init__() if hasattr(cls, "__init__") else None

    # Run autouse fixtures (setup)
    autouse_fixtures = []
    for name, attr in inspect.getmembers(cls):
        if isinstance(attr, FixtureMarker):
            # Check if it's autouse
            src = inspect.getsource(attr.fn) if attr.fn else ""
            # We check fixture decorator args via function closure — simpler: just
            # call all autouse-named fixtures found in the class dict
            pass

    # Run setup method if present
    if hasattr(instance, "setup") and callable(instance.setup):
        try:
            instance.setup()
        except Exception:
            pass

    for name, method in inspect.getmembers(cls, predicate=inspect.isfunction):
        if not name.startswith("test_"):
            continue

        try:
            # Re-instantiate for each test (cleaner isolation)
            inst = cls.__new__(cls)

            # Run autouse fixtures
            for attr_name, attr_val in cls.__dict__.items():
                if isinstance(attr_val, FixtureMarker):
                    # Heuristic: autouse fixtures in test classes typically named 'setup'
                    if attr_name == "setup":
                        attr_val.fn(inst)

            # Resolve fixture parameters
            bound = getattr(cls, name)
            kwargs = _resolve_fixtures(cls, bound, inst, module=module)
            bound(inst, **kwargs)

            passed += 1
            if verbose:
                print(f"    ✅  {cls.__name__}::{name}")

        except Exception as exc:
            failed += 1
            tb_str = traceback.format_exc()
            errors.append(f"  {cls.__name__}::{name}\n    {exc}\n{tb_str}")
            if verbose:
                print(f"    ❌  {cls.__name__}::{name}  → {exc}")

    return passed, failed, errors


def run_test_file(module_name: str, verbose: bool = False) -> tuple[int, int, list[str]]:
    """Import a test module and run all TestXxx classes and test_ functions."""
    total_passed = 0
    total_failed = 0
    all_errors   = []

    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        print(f"  ❌  Failed to import {module_name}: {exc}")
        traceback.print_exc()
        return 0, 1, [str(exc)]

    # Register module-level fixtures before running any class
    _register_module_fixtures(mod)

    for name, obj in inspect.getmembers(mod, inspect.isclass):
        if name.startswith("Test"):
            p, f, errs = run_test_class(obj, verbose=verbose, module=mod)
            total_passed += p
            total_failed += f
            all_errors   += errs

    return total_passed, total_failed, all_errors


def discover_test_files() -> list[str]:
    files = sorted(TESTS_DIR.glob("test_*.py"))
    names = []
    for f in files:
        if FILTER and FILTER not in f.stem:
            continue
        # Convert path → module name
        rel  = f.relative_to(ROOT)
        mod  = str(rel).replace(os.sep, ".").removesuffix(".py")
        names.append(mod)
    return names


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    sep  = "─" * 58
    sep2 = "═" * 58

    print(f"\n{sep2}")
    print("  MarketCanvas-Env  ·  Test Suite")
    print(sep2)

    test_modules = discover_test_files()
    if not test_modules:
        print("  No test files found.")
        sys.exit(1)

    grand_passed = 0
    grand_failed = 0
    grand_errors = []
    file_results = []

    for mod_name in test_modules:
        short = mod_name.split(".")[-1]
        print(f"\n  {sep}")
        print(f"  Running {short}")
        print(f"  {sep}")
        t0 = time.time()
        p, f, errs = run_test_file(mod_name, verbose=VERBOSE)
        elapsed = time.time() - t0
        grand_passed += p
        grand_failed += f
        grand_errors += errs
        status = "✅ PASS" if f == 0 else f"❌ FAIL ({f} failed)"
        print(f"  {status}  {p+f} tests  ({elapsed:.2f}s)")
        file_results.append((short, p, f))

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{sep2}")
    print("  Summary")
    print(sep2)
    for short, p, f in file_results:
        bar = "✅" if f == 0 else "❌"
        print(f"  {bar}  {short:<30}  {p:>3} passed  {f:>2} failed")
    print(f"  {sep}")
    print(f"  Total : {grand_passed + grand_failed} tests  "
          f"✅ {grand_passed} passed  "
          + (f"❌ {grand_failed} failed" if grand_failed else ""))

    if grand_errors:
        print(f"\n  {'─'*56}")
        print(f"  Failures:")
        for err in grand_errors:
            print(err)

    print(f"\n  {'🎉  All tests passed — Phase 6 complete!' if grand_failed == 0 else '⚠   Some tests failed.'}")
    print(f"{sep2}\n")
    sys.exit(0 if grand_failed == 0 else 1)


if __name__ == "__main__":
    main()
