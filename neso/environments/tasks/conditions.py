"""Declarative current-state conditions, independent of reward budgets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Ref:
    id: str
    field: str = "satisfied"

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id or self.field not in {"satisfied", "eligible"}:
            raise ValueError("Conditions may reference satisfaction or eligibility, never credit")


@dataclass(frozen=True, init=False)
class All:
    terms: tuple

    def __init__(self, *terms):
        object.__setattr__(self, "terms", tuple(expression(term) for term in terms))


@dataclass(frozen=True, init=False)
class Any:
    terms: tuple

    def __init__(self, *terms):
        object.__setattr__(self, "terms", tuple(expression(term) for term in terms))


def expression(value):
    if isinstance(value, (Ref, All, Any)) or type(value) is bool:
        return value
    if isinstance(value, str):
        return Ref(value)
    if isinstance(value, tuple):
        return All(*value)
    raise ValueError(f"Invalid condition expression: {value!r}")


def references(value):
    value = expression(value)
    if isinstance(value, Ref):
        return {value.id}
    if isinstance(value, (All, Any)):
        return set().union(*(references(term) for term in value.terms))
    return set()


def evaluate(value, resolve):
    value = expression(value)
    if isinstance(value, Ref):
        return resolve(value)
    if isinstance(value, (All, Any)):
        # Read all terms so diagnostics do not depend on short-circuit order.
        values = [evaluate(term, resolve) for term in value.terms]
        return all(values) if isinstance(value, All) else any(values)
    return value


def restrict(value, allowed):
    """Evidence outside an objective's scope cannot contribute credit."""
    value = expression(value)
    if isinstance(value, Ref):
        return value if value.id in allowed else False
    if isinstance(value, (All, Any)):
        terms = tuple(restrict(term, allowed) for term in value.terms)
        decisive = False if isinstance(value, All) else True
        if any(term is decisive for term in terms):
            return decisive
        return type(value)(*(term for term in terms if type(term) is not bool))
    return value


def unmet(value, resolve):
    value = expression(value)
    if evaluate(value, resolve):
        return ()
    if isinstance(value, Ref):
        return (value.id,)
    if isinstance(value, (All, Any)):
        return tuple(dict.fromkeys(key for term in value.terms for key in unmet(term, resolve)))
    return ("false",)
