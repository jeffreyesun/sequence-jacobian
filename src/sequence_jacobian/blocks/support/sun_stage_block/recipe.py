"""A HouseholdStages chain written in Python, as a recipe that `build_chain` walks into Julia objects.

Every name HouseholdStages exports is importable from here and called as the package calls it, the
call made when the chain is built: `ConsumptionSavingsStage(layout, axis='wealth',
β=calibrated('beta'), utility=CRRA(1))`. Nodes compose with `chain` and the package's `product`, and
moments, integrands and policies attach with `with_moments`. A Python callable in a keyword or a
moment is marked with `source` or `python_closure`, and a Julia closure with `julia_closure`.
"""

import functools

import numpy as np

from . import julia_runtime, python_sources


# The layout #

class GriddedLayout:
    """
    The state space a stage sits on, one keyword per axis, `GriddedLayout(wealth=..., income=...)`, or
    `(name, representation)` pairs, given first, for a name that is no Python identifier. Axis order is
    the order given and fixes the dimension order of every array on the layout.
    """

    def __init__(self, *pairs, **axes):
        self.axes = [*(tuple(pair) for pair in pairs), *axes.items()]
        self._julia_layout = None

    def axis_names(self):
        """The axis names, in order, read without building the Julia layout."""
        return tuple(str(name) for name, _ in self.axes)

    def _layout(self):
        """The package's `GriddedLayout`, built once so every stage on this layout shares it."""
        if self._julia_layout is None:
            names = [str(name) for name, _ in self.axes]
            reps = [_crossed(rep) for _, rep in self.axes]
            self._julia_layout = julia_runtime.adapter().gridded_layout(names, reps)
        return self._julia_layout


# The calibration slot #

def calibrated(name):
    """
    The calibration entry `name` in a scalar parameter slot, `β=calibrated('beta')`: the package's
    `FromEnv`, so the chain declares the field and the block takes it as an input. A matrix that moves
    with the calibration is a `source` instead, and a layout's grids cannot be calibrated.
    """
    return Node('FromEnv', (name,), {})


# The coercion layer #

def _crossed(value):
    """`value` as the Julia value it crosses as."""
    jl = julia_runtime.julia()
    if isinstance(value, str):
        return jl.Symbol(value)
    if isinstance(value, JuliaClosure):
        return value.form
    if isinstance(value, Node):
        return _built(value)
    if isinstance(value, GriddedLayout):
        return value._layout()
    if isinstance(value, np.generic):
        # A numpy scalar crosses as the Python number it holds, so a `float32` sets no precision.
        return value.item()
    if not isinstance(value, (np.ndarray, list, tuple)):
        return value
    array = np.asarray(value)
    if array.dtype.kind in 'SU' or (array.dtype == object and all(isinstance(v, str) for v in array.flat)):
        # Column-major traversal, so Julia's own `reshape` lays the names back where they were.
        names = jl.map(jl.Symbol, [str(v) for v in array.ravel(order='F')])
        return names if array.ndim < 2 else jl.reshape(names, *array.shape)
    element = {'b': jl.Bool, 'i': jl.Int, 'u': jl.Int}.get(array.dtype.kind, jl.Float64)
    return jl.convert(jl.Array[element, array.ndim], array)


# The source route #

class PythonSource:
    """
    A marked Python callable, the env fields `reads` names, and whether the package calls it per
    combination of its axes (`python_closure`) or seats it whole (`source`). A signature
    `declared_names` refuses is refused at the mark.
    """

    def __init__(self, f, reads=None, per_dependency=False):
        python_sources.declared_names(f)
        self.f = f
        self.reads = _reads_declared(reads)
        self.per_dependency = per_dependency

def source(f, *, reads=None):
    """
    Mark `f`, a Python callable, as a stage parameter or moment integrand; an unmarked one crosses as a
    constant and fails at the first fill.

    `f` declares the names it reads: layout axes, `before` and `after`, `cell` and `<axis>_next`, as
    `python_sources.jl` describes them, and env fields by their own names, as in
    `source(lambda wealth, r: ...)`. A callable taking `env` whole names its fields with
    `reads=('r', 'w')`. One that reads only layout axes, `before` and `after` is evaluated once and
    seated as a constant.
    """
    return PythonSource(f, reads)


def python_closure(f, *, reads=None):
    """
    Mark `f` as a parameter the package calls per combination of the axes it declares: the recipe
    spelling of `python_sources.jl`'s `python_closure`, with names and `reads=` as for `source`.
    """
    return PythonSource(f, reads, per_dependency=True)


def _reads_declared(reads):
    if reads is None:
        return None
    return (reads,) if isinstance(reads, str) else tuple(reads)


def seat_source(marked, layout, end_layout=None, axis=None):
    """
    The Julia value a marked callable becomes over `layout`, its names that are no axis there, or those
    `reads=` lists, read from `env`; a matrix block runs along `axis` onto `end_layout`.
    """
    sources = julia_runtime.python_sources()
    constructor = sources.python_closure if marked.per_dependency else sources.python_source
    return constructor(marked.f, layout, reads=marked.reads, axis=axis, end_layout=end_layout or layout)


# The stage nodes #

class Node:
    """
    A call of the HouseholdStages export `name` on `args` and `kwargs`, made when the chain is
    built; a stage's carries a moment menu.
    """

    def __init__(self, name, args, kwargs):
        self.name = name
        self.args = args
        self.kwargs = kwargs
        self.moments = []

    def with_moments(self, **menu):
        """
        Declare moments, integrands and policies on this node and return it.

        Declare each on the node it is measured at: the package routes a composite's `at_start`
        moment and `integrand` to its first component, and its `at_end` moment and `integrand(f,
        stage='last')` to its last, so an interior leaf's goes on that leaf.
        """
        self.moments.extend(menu.items())
        return self


def build_stage(node):
    args = [_crossed(arg) for arg in node.args]
    if node.name == 'chain':
        return functools.reduce(getattr(julia_runtime.julia(), "∘"), args)
    routed = _marked_keywords(node)
    crossed = {keyword: _crossed(value) for keyword, value in node.kwargs.items() if keyword not in routed}
    axis = _crossed(node.kwargs.get('axis'))
    seated = {keyword: seat_source(marked, args[0], args[-1], axis) for keyword, marked in routed.items()}
    return _exported_constructor(node.name)(*args, **crossed, **seated)


def _marked_keywords(node):
    return {keyword: value for keyword, value in node.kwargs.items()
            if isinstance(value, PythonSource)}


def _exported_constructor(name):
    jl = julia_runtime.julia()
    library = jl.HouseholdStages
    if not jl.Base.isexported(library, jl.Symbol(name)):
        raise AttributeError(f"HouseholdStages exports no `{name}`")
    return getattr(library, name)


def __getattr__(name):
    """A name HouseholdStages exports, as a factory of recipe nodes."""
    if name.startswith('_'):
        raise AttributeError(name)
    _exported_constructor(name)

    def stage(*args, **kwargs):
        return Node(name, args, kwargs)

    stage.__name__ = name
    stage.__qualname__ = name
    stage.__doc__ = f"A `{name}` node, its keywords passed to HouseholdStages' `{name}`."
    return stage


# Composition #

def chain(*nodes):
    """
    The stages of `nodes` one after another in time, as one stage: the package's `∘`. A chain among
    `nodes` contributes its components rather than nesting.
    """
    return Node('chain', nodes, {})


# The moment surface #

class Moment:
    """
    One declared moment: its side, its integrand, the axes `by` keeps, and for an integrand read
    unpaired, the `stage` of a chain it sits on. The integrand is an axis name, for that coordinate;
    a marked Python callable; or a value the package built, such as a Julia closure, which crosses
    untouched.
    """

    def __init__(self, side, integrand, by=(), stage=None):
        self.side = side
        self.integrand = integrand
        self.by = by
        self.stage = stage


def at_start(integrand, *, by=()):
    """
    A moment over the distribution entering the stage, the package's `at_start`; `by` names the axes
    its value keeps.
    """
    return Moment('start', integrand, _by_axes(by))


def at_end(integrand, *, by=()):
    """A moment over the distribution leaving the stage, the package's `at_end`."""
    return Moment('end', integrand, _by_axes(by))


def integrand(f, *, stage='first'):
    """
    An integrand tabulated over the start layout of the stage it sits on and read unpaired, the
    package's `integrand`; on a chain it sits on the first component, or with `stage='last'` the last.
    """
    return Moment('start' if stage == 'first' else 'end', f, stage=stage)


policy = integrand


def _by_axes(by):
    return (by,) if isinstance(by, str) else tuple(by)


# The build walk #

def build_chain(root):
    """
    The Julia stage `root` becomes, built bottom up with each node's moments attached. The recipe is
    left unchanged, so it builds any number of independent chains.
    """
    return _built(root)


def _built(node):
    return _with_moments(node, build_stage(node))


def _with_moments(node, stage):
    library = julia_runtime.julia().HouseholdStages
    for name, declared in node.moments:
        stage = library.with_moments(stage, **{name: moment_spec(declared, node, stage)})
    return stage


def moment_spec(declared, node, stage):
    """
    A declared moment as a `MomentSpec`, a marked integrand seated over the layout the package pairs or
    tabulates it on; one the package built crosses untouched.
    """
    if not isinstance(declared, Moment):
        return _crossed(declared)
    library = julia_runtime.julia().HouseholdStages
    integrand = declared.integrand
    if isinstance(integrand, PythonSource):
        integrand = seat_source(integrand, _seat_layout(declared, stage))
    if declared.stage is not None:
        return library.integrand(_crossed(integrand), stage=_crossed(declared.stage))
    keywords = {'by': _crossed(declared.by)} if declared.by else {}
    return (library.at_start if declared.side == 'start' else library.at_end)(_crossed(integrand), **keywords)


def _seat_layout(declared, stage):
    """The start layout of the leaf an integrand lands on, else the layout at the moment's side."""
    library = julia_runtime.julia().HouseholdStages
    if declared.stage == 'last':
        return library.start_layout(_last_leaf(stage))
    return (library.start_layout if declared.side == 'start' else library.end_layout)(stage)


def _last_leaf(stage):
    components = list(julia_runtime.julia().HouseholdStages.components(stage))
    return _last_leaf(components[-1]) if components else stage


# The env fields Julia closures read #

def julia_reads(node):
    """The env fields the marked Julia closures of a recipe read, which its built chain cannot report."""
    values = [*node.kwargs.values(), *(getattr(declared, 'integrand', None) for _, declared in node.moments)]
    fields = {field for value in values if isinstance(value, JuliaClosure) for field in value.reads}
    return fields.union(*(julia_reads(child) for child in node.args if isinstance(child, Node)))


# A closure written in Julia #

class JuliaClosure:
    """A marked Julia closure and the env fields it reads."""

    def __init__(self, form, reads):
        self.form = form
        self.reads = reads


def julia_closure(f, *, reads=None):
    """
    Mark `f`, a Julia closure, as a stage parameter or moment integrand reading the env fields `reads`,
    which join the block's inputs; an unmarked one declares none. It is also the spelling for a keyword
    the package calls with arguments of its own: `utility=julia_closure(jl.seval("(; c) -> log(c)"))`.
    """
    return JuliaClosure(f, _reads_declared(reads) or ())

