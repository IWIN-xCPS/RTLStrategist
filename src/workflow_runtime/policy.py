"""Runtime enforcement for the validated WorkflowSpec action schedule."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class PolicyDenied(PermissionError):
    """Raised before a worker is called when the action is not authorized."""


_VALID_ACTIONS = frozenset({
    "interface_contract", "decomposition", "design", "simulation",
    "waveform_localize_refine", "synthesis_check", "formal_check",
})

_ACTION_BY_PROXY = {
    "designer": "design",
    "simulator": "simulation",
    "synthesizer": "synthesis_check",
    "formal": "formal_check",
    "sva_writer": "formal_check",
    "localizer": "waveform_localize_refine",
    "decomposer": "decomposition",
    "planner": "decomposition",
}


def _schedule(spec: Any) -> tuple[str, ...]:
    if spec is None:
        return ()
    if isinstance(spec, dict):
        values = spec.get("tool_schedule") or ()
    else:
        values = getattr(spec, "tool_schedule", ())
    return tuple(str(value) for value in values)


@dataclass(frozen=True)
class ExecutionPolicy:
    allowed_actions: frozenset[str]
    max_calls: int | None = None
    parent_id: str = "root"
    decision_callback: Callable[..., None] | None = None

    @classmethod
    def from_workflow_spec(
        cls,
        spec: Any,
        *,
        max_calls: int | None = None,
        parent: "ExecutionPolicy | None" = None,
        decision_callback: Callable[..., None] | None = None,
    ) -> "ExecutionPolicy":
        raw_actions = _schedule(spec)
        if not raw_actions:
            raise PolicyDenied("formal execution requires a validated tool_schedule")
        if any(not action.strip() for action in raw_actions):
            raise PolicyDenied("tool_schedule actions must be non-empty strings")
        if len(raw_actions) != len(set(raw_actions)):
            raise PolicyDenied("tool_schedule contains duplicate actions")
        unknown = sorted(set(raw_actions) - _VALID_ACTIONS)
        if unknown:
            raise PolicyDenied(f"tool_schedule contains unknown actions: {unknown}")
        actions = frozenset(raw_actions)
        if parent is not None:
            actions = actions.intersection(parent.allowed_actions)
            if not actions:
                raise PolicyDenied("child policy has no actions after parent intersection")
        if max_calls is not None and (type(max_calls) is not int or max_calls < 1):
            raise PolicyDenied("formal execution requires max_calls >= 1")
        return cls(
            actions,
            int(max_calls) if max_calls is not None else None,
            parent_id=parent.parent_id if parent else "root",
            decision_callback=decision_callback,
        )

    def require(self, action: str, *, subject: str) -> None:
        allowed = action in self.allowed_actions
        if self.decision_callback is not None:
            self.decision_callback(
                "policy_decision", action=action, subject=subject,
                decision="allow" if allowed else "deny", parent_id=self.parent_id,
            )
        if not allowed:
            raise PolicyDenied(f"action denied by workflow policy: {action} ({subject})")

    def child(self, requested: set[str], *, parent_id: str) -> "ExecutionPolicy":
        actions = frozenset(requested).intersection(self.allowed_actions)
        return ExecutionPolicy(actions, self.max_calls, parent_id=parent_id, decision_callback=self.decision_callback)


class ActionGuard:
    """Transparent proxy that checks an action before each allowed callable method."""

    def __init__(
        self,
        inner: Any,
        *,
        action: str,
        policy: ExecutionPolicy,
        name: str,
        allowed_methods: frozenset[str] | set[str] | None = None,
    ) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_action", action)
        object.__setattr__(self, "_policy", policy)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_allowed_methods", frozenset(allowed_methods) if allowed_methods is not None else None)

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
            raise AttributeError(f"blocked private attribute {name!r}")
        return object.__getattribute__(self, name)

    def __getattr__(self, name: str) -> Any:
        guard_name = object.__getattribute__(self, "_name")
        allowed_methods = object.__getattribute__(self, "_allowed_methods")
        inner = object.__getattribute__(self, "_inner")
        policy = object.__getattribute__(self, "_policy")
        action = object.__getattribute__(self, "_action")
        if name.startswith("_"):
            raise AttributeError(f"{guard_name} does not expose private attribute {name!r}")
        if allowed_methods is not None and name not in allowed_methods:
            raise AttributeError(f"{guard_name} does not expose attribute {name!r}")
        attr = getattr(inner, name)
        if not callable(attr):
            raise AttributeError(f"{guard_name} does not expose non-callable attribute {name!r}")

        def guarded(*args, **kwargs):
            policy.require(action, subject=f"{guard_name}.{name}")
            return attr(*args, **kwargs)

        return guarded

