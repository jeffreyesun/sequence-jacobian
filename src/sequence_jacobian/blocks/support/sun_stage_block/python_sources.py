"""The Python half of `python_sources.jl`: reads signatures and binds axis grids into callables."""
import functools
import inspect

import numpy as np


def declared_names(f):
    """The names `f` declares, in signature order."""
    params = inspect.signature(f).parameters
    overridden = [name for name in _bound_keywords(f) if name in params]
    if overridden:
        raise TypeError(f"{source_name(f)} binds {overridden} by keyword, which the call overrides; "
                        f"bind them positionally or wrap the function in a closure")
    return tuple(params)


def _bound_keywords(f):
    """The keywords a chain of `functools.partial` objects binds."""
    bound = {}
    while isinstance(f, functools.partial):
        bound.update(f.keywords)
        f = f.func
    return bound


def bind(f, grids, fields, whole, number):
    """
    `f` with the axis `grids` bound in, so only `env` and the levels of one call cross on each call;
    the env `fields` it declares are read out of `env`, which reaches `f` whole if `whole`. `number`
    passes a one-value answer through as it is, for Julia to convert.
    """
    axes = {name: np.asarray(grid) for name, grid in grids.items()}

    def at_env(env=None, **levels):
        crossing = {**axes, **levels}
        if env is not None:
            env = {k: v if isinstance(v, (int, float)) else np.asarray(v) for k, v in env.items()}
            crossing.update({field: env[field] for field in fields})
            if whole:
                crossing['env'] = env
        value = f(**crossing)
        return value if number else np.asarray(value, dtype=float)

    return at_env


def source_name(f):
    """How an error message names `f`: its qualified name and, where it has one, its file and line."""
    if isinstance(f, functools.partial):
        return f"a functools.partial of {source_name(f.func)}"
    name = getattr(f, '__qualname__', None) or getattr(f, '__name__', None) or repr(f)
    code = getattr(f, '__code__', None)
    if code is None:
        return f"the Python callable {name}"
    return f"the Python function `{name}` at {code.co_filename}:{code.co_firstlineno}"

