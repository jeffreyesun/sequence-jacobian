"""Julia with HouseholdStages loaded, started once per process on first use.

Importing this module without juliacall, the `julia` extra, raises ImportError. `sequence_jacobian`
does not import it, so the block is imported from `sequence_jacobian.blocks.sun_stage_block`.
"""

import importlib.util
import os

# Checked without importing, because importing juliacall starts Julia before `julia()` has
# registered HouseholdStages.
if importlib.util.find_spec("juliacall") is None:
    raise ImportError("juliacall is not installed; run pip install 'sequence-jacobian[julia]'")

_HOUSEHOLDSTAGES_UUID = "0c98d319-5992-4fdc-b5ff-08915dacd05b"
# The HouseholdStages release this integration is built against. It is registered here rather than
# in `juliapkg.json`, which holds the Julia version floor, because juliapkg would merge its `url` with
# a HOUSEHOLDSTAGES_PATH `path` into one package spec, which Pkg refuses.
_HOUSEHOLDSTAGES_PIN = {
    "url": "https://github.com/jeffreyesun/HouseholdStages.jl.git",
    "rev": "v0.4.0",
}
_ROUTES = ("it comes from {url} at {rev}, or from the checkout HOUSEHOLDSTAGES_PATH "
           "names").format(**_HOUSEHOLDSTAGES_PIN)
_HERE = os.path.dirname(os.path.abspath(__file__))
_main = None
_modules = {}


def julia():
    """
    The juliacall `Main` with HouseholdStages loaded, from the checkout `HOUSEHOLDSTAGES_PATH` names
    if it is set and from the pinned release otherwise.
    """
    global _main
    if _main is None:
        import juliapkg
        path = os.environ.get("HOUSEHOLDSTAGES_PATH")
        if path:
            if not os.path.isdir(path):
                raise ImportError(f"HOUSEHOLDSTAGES_PATH={path} is not a directory; point it at a "
                                  "HouseholdStages checkout")
            juliapkg.add("HouseholdStages", _HOUSEHOLDSTAGES_UUID, dev=True, path=os.path.abspath(path))
        else:
            juliapkg.add("HouseholdStages", _HOUSEHOLDSTAGES_UUID, **_HOUSEHOLDSTAGES_PIN)
        try:
            juliapkg.resolve()
        except Exception as e:
            raise ImportError(f"juliapkg could not install HouseholdStages; {_ROUTES}") from e
        from juliacall import Main
        try:
            Main.seval("using HouseholdStages")
        except Exception as e:
            raise ImportError(f"HouseholdStages did not load; {_ROUTES}") from e
        _main = Main
    return _main


def module(julia_file):
    """
    A Julia module holding the definitions in `julia_file`, included once per process, with
    `Main.SSJPythonSources` loaded first for the file to use.
    """
    path = os.path.abspath(julia_file)
    if path not in _modules:
        jl = julia()
        python_sources()
        mod = jl.seval("Module()")
        jl.Base.include(mod, path)
        _modules[path] = mod
    return _modules[path]


def python_sources():
    return _beside('python_sources.jl', 'SSJPythonSources')


def _beside(julia_file, module_name):
    """
    The module `module_name` from the `julia_file` beside this one, included once into `Main` so
    every model file can name it.
    """
    jl = julia()
    if not hasattr(jl, module_name):
        jl.Base.include(jl, os.path.join(_HERE, julia_file))
    return getattr(jl, module_name)


def adapter():
    return _beside('adapter.jl', 'SunStageBlockAdapter')


def cuda():
    """CUDA.jl, loaded into Julia on first use; the integration's install leaves it to the user."""
    jl = julia()
    jl.seval("import CUDA")
    return jl.CUDA
