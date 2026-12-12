"""Shared error reporting for the independent export readers."""


class AuditError(ValueError):
    """An exported artifact disagrees with the source score or its format."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def compare(actual, expected, description):
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        raise AuditError(
            f"{description}: {missing.total()} missing, {extra.total()} extra. "
            f"Missing examples {list(missing.items())[:3]}; extra examples {list(extra.items())[:3]}."
        )
