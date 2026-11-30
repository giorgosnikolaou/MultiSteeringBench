"""Decorated definitions, explicit registration, and signature-based construction."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import Any, overload

type Arguments = Mapping[str, Any] | Sequence[Any]
ArgumentValidator = Callable[[dict[str, Any]], Mapping[str, Any] | None]
_DEFINITION = "__multisteer_definition__"


@dataclass(frozen=True)
class Definition:
    name: str
    domain: str
    implementation: Callable
    injected: tuple[str, ...] = ()
    validate_args: ArgumentValidator | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise ValueError("handler names must be nonempty and trimmed")
        if not callable(self.implementation):
            raise TypeError("definitions require a callable implementation")

    @overload
    def resolve_args(self, args: Mapping[str, Any]) -> dict[str, Any]: ...

    @overload
    def resolve_args(self, args: Sequence[Any]) -> tuple[Any, ...]: ...

    def resolve_args(self, args: Arguments) -> dict[str, Any] | tuple[Any, ...]:
        """Bind configuration; copy supplied values and keyword-configuration defaults."""
        parameters = signature(self.implementation)
        if not isinstance(args, Mapping):
            try:
                parameters.bind(*args, **{key: None for key in self.injected})
            except TypeError as exc:
                raise ValueError(f"{self.name}: {exc}") from exc
            return deepcopy(tuple(args))
        supplied = dict(args)
        if reserved := supplied.keys() & set(self.injected):
            raise ValueError(
                f"{self.name}: runtime arguments cannot be configured: {sorted(reserved)}"
            )
        try:
            bound = parameters.bind(**{key: None for key in self.injected}, **supplied)
        except TypeError as exc:
            raise ValueError(f"{self.name}: {exc}") from exc
        bound.apply_defaults()
        resolved = {}
        for key, value in bound.arguments.items():
            if key in self.injected:
                continue
            kind = parameters.parameters[key].kind
            if kind == Parameter.VAR_KEYWORD:
                resolved.update(value)
            elif kind != Parameter.VAR_POSITIONAL:
                resolved[key] = value
        resolved = deepcopy(resolved)
        if self.validate_args is not None:
            validated = self.validate_args(resolved)
            if validated is not None:
                resolved = deepcopy(dict(validated))
        return resolved

    def create(self, args: Arguments, **runtime: Any):
        if isinstance(args, Mapping):
            return self.implementation(**args, **runtime)
        return self.implementation(*args, **runtime)


def attach_definition[T](implementation: T, definition: Definition) -> T:
    """Annotate the original object, preserving its signature, identity and class API."""
    if _DEFINITION in vars(implementation):
        raise ValueError("implementation already has a definition")
    setattr(implementation, _DEFINITION, definition)
    return implementation


def method(*, name: str):
    def decorate(implementation):
        return attach_definition(implementation, Definition(name, "method", implementation))

    return decorate


def dataset(*, name: str, validate_args: ArgumentValidator | None = None):
    def decorate(implementation):
        return attach_definition(
            implementation, Definition(name, "dataset", implementation, validate_args=validate_args)
        )

    return decorate


class Registry[T]:
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, Definition] = {}

    def register(self, implementation: Callable) -> None:
        definition = getattr(implementation, _DEFINITION, None)
        if (
            not isinstance(definition, Definition)
            or definition.implementation is not implementation
        ):
            raise ValueError(f"{self.kind} implementation must be decorated before registration")
        if definition.domain != self.kind:
            raise ValueError(f"cannot register a {definition.domain} in the {self.kind} registry")
        if definition.name in self._entries:
            raise ValueError(f"duplicate {self.kind} handler: {definition.name!r}")
        self._entries[definition.name] = definition

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))

    def definition(self, name: str) -> Definition:
        if name not in self._entries:
            raise ValueError(f"unknown {self.kind} handler {name!r}; available: {self.names}")
        return self._entries[name]

    @overload
    def validate(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]: ...

    @overload
    def validate(self, name: str, args: Sequence[Any]) -> tuple[Any, ...]: ...

    def validate(self, name: str, args: Arguments) -> dict[str, Any] | tuple[Any, ...]:
        return self.definition(name).resolve_args(args)

    def create(self, handler: str, args: Arguments, **runtime: Any) -> T:
        return self.definition(handler).create(self.validate(handler, args), **runtime)
