from contextlib import contextmanager
from contextvars import ContextVar


_grad_enabled = ContextVar("grad_enabled", default=True)


def is_grad_enabled():
    return _grad_enabled.get()

@contextmanager
def no_grad():
    token = _grad_enabled.set(False)

    try:
        yield
    finally:
        _grad_enabled.reset(token)