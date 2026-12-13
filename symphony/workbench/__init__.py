"""Local prediction and publication workflow for Inverse Orchestra."""

from functools import wraps
from threading import RLock

# Historical acoustic readers use relative paths and process-global
# libraries. Workbench calls in one process must never overlap their setup.
_PROCESS = RLock()


def serialized(call):
    @wraps(call)
    def run(*args, **kwargs):
        with _PROCESS:
            return call(*args, **kwargs)

    return run
