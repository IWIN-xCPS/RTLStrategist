"""Sandboxed workflow executor powered by RestrictedPython.

Contract: generated workflow code must expose a top-level ``run(spec, runtime)``
function. Only approved ``runtime.*`` calls and standard pure built-ins are
permitted; imports, file I/O, network access, eval, and exec are blocked.
"""
from __future__ import annotations

import ast
from typing import Any, Callable

try:
    from RestrictedPython import compile_restricted, safe_builtins
    from RestrictedPython.Eval import default_guarded_getitem
    from RestrictedPython.Guards import (
        guarded_iter_unpack_sequence,
        guarded_unpack_sequence,
        safer_getattr,
    )
    from RestrictedPython.PrintCollector import PrintCollector

    _HAS_RESTRICTED = True
except ImportError:
    _HAS_RESTRICTED = False
    compile_restricted = None  # type: ignore[assignment]
    safe_builtins = None  # type: ignore[assignment]
    safer_getattr = None  # type: ignore[assignment]
    PrintCollector = None  # type: ignore[assignment]


_INPLACE_OPS = {
    "+=": lambda a, b: a + b, "-=": lambda a, b: a - b,
    "*=": lambda a, b: a * b, "/=": lambda a, b: a / b,
    "//=": lambda a, b: a // b, "%=": lambda a, b: a % b,
    "**=": lambda a, b: a ** b,
    "<<=": lambda a, b: a << b, ">>=": lambda a, b: a >> b,
    "|=": lambda a, b: a | b, "&=": lambda a, b: a & b, "^=": lambda a, b: a ^ b,
}


def _inplacevar_(op: str, x, y):
    fn = _INPLACE_OPS.get(op)
    if fn is None:
        raise SandboxError(f"unsupported inplace op: {op}")
    return fn(x, y)


_FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__",
    "ExceptionGroup", "BaseExceptionGroup",
}


class SandboxError(Exception):
    pass


def static_check(workflow_code: str) -> None:
    """Run AST-level static validation: block imports and unsafe builtins."""
    try:
        tree = ast.parse(workflow_code)
    except SyntaxError as e:
        raise SandboxError(f"syntax error: {e}") from e

    for node in ast.walk(tree):
        if hasattr(ast, "TryStar") and isinstance(node, ast.TryStar):
            raise SandboxError("except* (TryStar) is not allowed")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SandboxError("import statements are not allowed")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise SandboxError(f"forbidden name: {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise SandboxError(f"dunder attribute access forbidden: {node.attr}")
            if node.attr.startswith("_"):
                raise SandboxError(f"private attribute access forbidden: {node.attr}")
            if node.attr in {"format", "format_map"}:
                raise SandboxError(f"unsafe formatting method forbidden: {node.attr}")

    has_run = any(
        isinstance(n, ast.FunctionDef) and n.name == "run"
        for n in tree.body
    )
    if not has_run:
        raise SandboxError("workflow must define `def run(spec, runtime): ...`")

    # Loading must only define functions. Executable statements belong in run(),
    # where runtime budgets and the action guard are already active.
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            raise SandboxError("only plain function definitions are permitted at module scope")
        args = node.args
        parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
        if node.returns or any(arg and arg.annotation for arg in parameters):
            raise SandboxError("workflow annotations cannot execute at load time")
        if any(value is not None and not isinstance(value, ast.Constant)
               for value in [*args.defaults, *args.kw_defaults]):
            raise SandboxError("workflow defaults must be constants")



_MISSING = object()


def _guarded_getattr(obj: Any, name: str, default: Any = _MISSING) -> Any:
    if safer_getattr is None:
        raise SandboxError("RestrictedPython is required for workflow execution")
    val = safer_getattr(obj, name, _MISSING)
    if val is _MISSING:
        if default is not _MISSING:
            return default
        raise AttributeError(f"{type(obj).__name__} object has no attribute {name!r}")
    return val


def _safe_write(obj: Any) -> Any:
    if isinstance(obj, (dict, list, set)):
        return obj
    raise SandboxError(f"attribute/item write forbidden on {type(obj).__name__}")


def _make_safe_globals() -> dict[str, Any]:
    if not _HAS_RESTRICTED or safe_builtins is None or compile_restricted is None:
        raise SandboxError("RestrictedPython is required for workflow execution")
    exception_types = {
        "Exception": Exception,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "ValueError": ValueError,
    }
    builtins = dict(safe_builtins)
    builtins.update(exception_types)
    for name, fn in {
        "min": min,
        "max": max,
        "enumerate": enumerate,
        "sum": sum,
        "any": any,
        "all": all,
        "list": list,
        "dict": dict,
        "set": set,
        "sorted": sorted,
        "len": len,
        "range": range,
        "zip": zip,
        "abs": abs,
        "round": round,
        "bool": bool,
        "int": int,
        "float": float,
        "str": str,
        "tuple": tuple,
    }.items():
        builtins[name] = fn
    g: dict[str, Any] = {"__builtins__": builtins}
    g["_getitem_"] = default_guarded_getitem
    g["_getiter_"] = iter
    g["_iter_unpack_sequence_"] = guarded_iter_unpack_sequence
    g["_unpack_sequence_"] = guarded_unpack_sequence
    g["_getattr_"] = _guarded_getattr
    g["_write_"] = _safe_write
    g["_inplacevar_"] = _inplacevar_
    g["_print_"] = PrintCollector
    return g


def load_workflow(workflow_code: str) -> Callable[[Any, Any], Any]:
    """Validate, compile, and return the workflow ``run`` callable."""
    static_check(workflow_code)
    if not _HAS_RESTRICTED or compile_restricted is None:
        raise SandboxError("RestrictedPython is required for workflow execution")
    g = _make_safe_globals()
    try:
        byte_code = compile_restricted(workflow_code, "<workflow>", "exec")
    except Exception as e:
        raise SandboxError(f"compile failed: {e!r}") from e
    try:
        exec(byte_code, g)  # noqa: S102 — RestrictedPython confines builtins
    except Exception as e:
        raise SandboxError(f"workflow load failed: {e!r}") from e
    run = g.get("run")
    if not callable(run):
        raise SandboxError("`run` is not callable")
    return run


# ---------------------------------------------------------------------------
# Pre-execution dry-run with mock runtime — catch UnboundLocalError /
# AttributeError / NameError / typos in `runtime.*` before real LLM calls.
# ---------------------------------------------------------------------------

class _MockSimResult:
    __slots__ = ("pass_rate", "failed_tests", "error_msg", "waveform_vcd", "log")
    def __init__(self):
        self.pass_rate = 1.0
        self.failed_tests: list = []
        self.error_msg = None
        self.waveform_vcd = None
        self.log = ""


class _MockSynthResult:
    __slots__ = ("success", "error_msg", "cells_count", "estimated_area", "log")
    def __init__(self):
        self.success = True
        self.error_msg = None
        self.cells_count: dict = {}
        self.estimated_area = 0.0
        self.log = ""


class _MockCEX:
    __slots__ = ("property_name", "cycle", "signal_values")
    def __init__(self):
        self.property_name = "p"
        self.cycle = 0
        self.signal_values: dict = {}


class _MockBMCResult:
    __slots__ = ("proven", "counterexamples", "timed_out", "error_msg", "log")
    def __init__(self):
        self.proven = True
        self.counterexamples: list = []  # empty so `if bmc.counterexamples:` skips CEX branches
        self.timed_out: list = []
        self.error_msg = None
        self.log = ""


class _MockLocalizationHint:
    __slots__ = ("suspect_signals", "suspect_lines", "suspect_cycles", "natural_language_hint")
    def __init__(self):
        self.suspect_signals: list = []
        self.suspect_lines: list = []
        self.suspect_cycles: list = []
        self.natural_language_hint = "mock"


class _MockSubmoduleSpec:
    # Matches SubmoduleSpec fields (name/description/inputs/outputs/estimated_complexity).
    __slots__ = ("name", "description", "inputs", "outputs", "estimated_complexity")
    def __init__(self, name="sub"):
        self.name = name
        self.description = ""
        self.inputs: list = []
        self.outputs: list = []
        self.estimated_complexity = "medium"


class _MockDesignPlan:
    __slots__ = ("submodules", "integration_strategy")
    def __init__(self):
        # Non-empty (>=2) so dry-run enters decomposition loops (`for sm in plan.submodules`).
        self.submodules: list = [_MockSubmoduleSpec("sub0"), _MockSubmoduleSpec("sub1")]
        self.integration_strategy = "mock"


class _MockDesigner:
    def generate(self, spec_text, plan=None, constraints=None, in_context_rtls=None):
        del spec_text, plan, constraints, in_context_rtls
        return "module foo(); endmodule"
    def refine(self, rtl, feedback, cex_hint=None):
        del feedback, cex_hint
        return rtl


class _MockSimulator:
    def run(self, rtl, testbench, timeout_sec=60):
        return _MockSimResult()


class _MockSynthesizer:
    def synth(self, rtl, target_freq_mhz=None, liberty_file=None):
        del rtl, target_freq_mhz, liberty_file
        return _MockSynthResult()


class _MockFormal:
    def bmc(self, rtl, sva, depth=20, timeout_sec=300):
        del rtl, sva, depth, timeout_sec
        return _MockBMCResult()
    def induction(self, rtl, sva, timeout_sec=300):
        del rtl, sva, timeout_sec
        return _MockBMCResult()


class _MockSVAWriter:
    def from_spec(self, spec_text, module_signature="", n_properties=5):
        del spec_text, module_signature, n_properties
        return []  # empty so optional SVA loops can skip cleanly
    def write(self, spec, rtl=""):
        del spec, rtl
        return ""


class _MockLocalizer:
    def from_cex(self, cex, rtl):
        del cex, rtl
        return _MockLocalizationHint()
    def from_sim_failure(self, sim, rtl, tb, **kwargs):
        del sim, rtl, tb, kwargs
        return _MockLocalizationHint()
    def from_vcd_diff(self, *args, **kwargs):
        del args, kwargs
        return _MockLocalizationHint()


class _MockDecomposer:
    # Matches DesignDecomposerAgent.decompose(self, spec, max_submodules=5) so dry-run
    # catches invalid keyword arguments such as decompose(spec_text=...).
    def decompose(self, spec, max_submodules=5):
        return _MockDesignPlan()


class _MockRuntime:
    def __init__(self):
        self.designer = _MockDesigner()
        self.simulator = _MockSimulator()
        self.synthesizer = _MockSynthesizer()
        self.formal = _MockFormal()
        self.sva_writer = _MockSVAWriter()
        self.localizer = _MockLocalizer()
        self.decomposer = _MockDecomposer()
        self.planner = self.decomposer
    def record_rtl(self, rtl):
        return None
    def merge_rtl_parts(self, parts):
        return "\n".join(parts)


_MOCK_SPEC = {
    "task_id": "mock",
    "description": "mock spec",
    "module_signature": "module foo(); endmodule",
    "testbench": "module tb(); endmodule",  # non-None so `if tb is not None:` branches execute
    "reference_rtl": None,
    "metadata": {},
}


def dry_run_with_mock(workflow_code: str) -> str | None:
    """Execute a workflow once against the mock runtime.

    Returns ``None`` on clean execution or an error description on runtime/type bugs
    (``UnboundLocalError``, ``NameError``, ``AttributeError``, ``TypeError``, etc.).
    """
    try:
        run = load_workflow(workflow_code)
    except SandboxError:
        raise
    try:
        _ = run(_MOCK_SPEC, _MockRuntime())
        return None
    except SandboxError:
        raise
    except (UnboundLocalError, NameError, AttributeError, TypeError) as e:
        return f"{type(e).__name__}: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
