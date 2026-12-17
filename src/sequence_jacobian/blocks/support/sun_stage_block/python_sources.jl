# SSJPythonSources — Python callables as HouseholdStages parameters
#
# Three constructors seat a Python callable as a stage parameter or a moment integrand;
# `python_sources.py` is the Python half.
#
# A callable declares one parameter per name it reads. A layout axis arrives as its grid at layout
# rank, singleton on the other axes, so a numpy expression over the axes has the layout's shape; in a
# call the package makes per cell or per combination, it arrives as one level. `before` and `after`
# arrive as the operative axis's grid across the columns and down the rows of the `M[after, before]`
# block the callable returns. `env` and `cell` arrive as string-keyed dicts, `cell` carrying the
# cell's index along each axis, `V_end` and the leaf's persisted arrays. In an `at_start` moment
# integrand, `<axis>_next` is the position the leaf moves that axis to.
#
# A callable declaring `before` or `after` is one `M[after, before]` block along the constructor's
# `axis`; any other, one value per cell. A name listed in `reads` is an env field, passed from `env`;
# with `reads = nothing`, so is every name no axis and none of `env`, `cell`, `before`, `after` or an
# `<axis>_next`. A payload reports to `env_keys` the fields it declares and, if it takes `env` whole,
# every field `reads` lists, so `effective_env_slice` names what the callable reads.

module SSJPythonSources

using HouseholdStages
using HouseholdStages: RuntimePayload, Source
using PythonCall
import HouseholdStages: resolve, env_keys

export python_source, python_constant, python_closure


# The crossing

"One value as the Python number or array it crosses as; no method takes a dual number, as `SunStageBlock` documents."
_crossing(x::AbstractFloat)                  = Py(Float64(x))
_crossing(x::Integer)                        = Py(x)
_crossing(x::AbstractArray{<:AbstractFloat}) = Py(Array{Float64}(x))
_crossing(x::AbstractArray{<:Integer})       = Py(Array{Int}(x))

_mapping(nt::NamedTuple{Names}) where {Names} =
    pydict(; NamedTuple{Names}(map(_crossing, values(nt)))...)

_argument(x::NamedTuple) = _mapping(x)
_argument(x)             = _crossing(x)

_seated(r::Py) = pyconvert(Int, r.ndim) == 0 ? pyconvert(Float64, r.item()) :
                                              pyconvert(Array{Float64}, r)


# The payloads

"""
A Python callable the package seats whole through `resolve`; it is no `Function`, so the package never
calls it per cell. `Shape` is `:scalar` or `:matrix`, and `expect` is the layout size a scalar value
broadcasts to, and `reads` the fields it reports.
"""
struct PySource{Shape, N}
    f      :: Py
    expect :: NTuple{N, Int}
    name   :: String
    reads  :: Tuple{Vararg{FromEnv}}
end

env_keys(p::PySource) = env_keys(p.reads)

resolve(p::PySource{Shape}, env) where {Shape} =
    _conformal(Val(Shape), p.expect, p.name, _seated(p.f(_mapping(env))))

"A scalar value: a number, or an array that broadcasts to the layout size."
_conformal(::Val{:scalar}, expect, name, v::Real) = v
function _conformal(::Val{:scalar}, expect, name, A::AbstractArray)
    conforms = ndims(A) == length(expect) && all(d -> size(A, d) in (1, expect[d]), 1:ndims(A))
    conforms || error("$name returned an array of size $(size(A)), which does not broadcast to the " *
        "layout size $expect")
    return A
end

"A matrix value, `M[after, before]`, whose size the package's own fill checks."
_conformal(::Val{:matrix}, expect, name, A) = A

"""
A Python callable the package calls inside a `RuntimePayload`, with one `NamedTuple` of the names it
declared. `Shape` is `:cell` for a moment integrand, `:scalar` for one number per call and `:matrix`
for one block. The `RuntimePayload` around it reports `reads` through its captures.
"""
struct PyClosure{Shape}
    f     :: Py
    reads :: Tuple{Vararg{FromEnv}}
end

(p::PyClosure{Shape})(nt::NamedTuple{Names}) where {Shape, Names} =
    _answered(Val(Shape), p, p.f(; NamedTuple{Names}(map(_argument, values(nt)))...))

_answered(::Val{:cell}, ::PyClosure, r::Py) = pyconvert(Float64, r)

_answered(::Val{:scalar}, ::PyClosure, r::Py) = (v = pyconvert(Float64, r, nothing); v === nothing ? _seated(r) : v)

_answered(::Val{:matrix}, ::PyClosure, r::Py) = _seated(r)


# The Python half

const _PYTHON = Ref{Py}()

_python() = (isassigned(_PYTHON) || (_PYTHON[] = pyimport("sequence_jacobian.blocks.support.sun_stage_block.python_sources"));
             _PYTHON[])

_declared(f) = pyconvert(Vector{String}, _python().declared_names(f))

_name(f) = pyconvert(String, _python().source_name(f))

_bind(f, grids::NamedTuple, names, fields; number::Bool=false) =
    _python().bind(f, pydict(; grids...), fields, "env" in names, number)

"The names `f` declares that `reads` lists as env fields, or with `reads = nothing` that no seating serves."
_fields(names, layout, reads) = filter(n -> any(r -> String(r) == n, reads), names)
_fields(names, layout, ::Nothing) = filter(n -> !(n in _served(names, layout)), names)

"The fields a payload reports: every one `reads` lists if `f` takes `env` whole, else those it declares."
_reads(names, fields, reads) =
    Tuple(FromEnv.(Symbol.("env" in names && reads !== nothing ? collect(reads) : fields)))

_reads_env(names, fields) = "env" in names || !isempty(fields)


# The grids

_coordinates(layout::GriddedLayout, a::Symbol) = Array{Float64}(axis_grid(layout, a))

function _at_rank(layout::GriddedLayout, a::Symbol)
    g = _coordinates(layout, a)
    return reshape(g, ntuple(d -> d == axis_position(layout, a) ? length(g) : 1, length(axisnames(layout))))
end

_grid(n::AbstractString, start_layout::GriddedLayout, end_layout::GriddedLayout, axis) =
    n == "before" ? reshape(_coordinates(start_layout, axis), 1, :) :
    n == "after"  ? reshape(_coordinates(end_layout, axis), :, 1) :
                    _at_rank(start_layout, Symbol(n))

_ends(names) = Tuple(k for k in (:after, :before) if String(k) in names)

_dep_axes(names, layout::GriddedLayout) = Tuple(a for a in axisnames(layout) if String(a) in names)

_bound(names, layout::GriddedLayout) = (_ends(names)..., _dep_axes(names, layout)...)

_grids(bound::Tuple, start_layout::GriddedLayout, end_layout::GriddedLayout, axis) =
    NamedTuple{bound}(map(n -> _crossing(_grid(String(n), start_layout, end_layout, axis)), bound))


# The vocabulary

_pairwise(names) = any(in(("before", "after")), names)

_cell_names(names, layout::GriddedLayout) =
    filter(n -> n == "cell" || n in string.(axisnames(layout), "_next"), names)

_served(names, layout::GriddedLayout) =
    ("env", "before", "after", _cell_names(names, layout)..., String.(axisnames(layout))...)

"A name no seating serves is refused: a parameter of that name with a default would silently keep it."
function _assert_known(f, names, layout::GriddedLayout, fields)
    unknown = filter(n -> !(n in fields || n in _served(names, layout)), names)
    isempty(unknown) || error("$(_name(f)) declares $unknown, which name no axis of the layout and " *
        "none of `env`, `cell`, `before`, `after` or an `<axis>_next`")
end

"Refuse a whole-array block declaring a layout axis, which numpy would broadcast into the one block."
function _assert_one_block(f, names, layout::GriddedLayout)
    dep = _pairwise(names) ? filter(n -> Symbol(n) in axisnames(layout), names) : empty(names)
    isempty(dep) || error("$(_name(f)) declares $dep beside `before` and `after`; a block that " *
        "varies along an axis needs `python_closure`")
end

_shape(names) = _pairwise(names) ? :matrix : :scalar


# The three constructors

"A moment integrand reading `cell` or `<axis>_next`, which the package calls once per cell."
function _cell_integrand(f, names, layout::GriddedLayout, fields, reads)
    return RuntimePayload(PyClosure{:cell}(_bind(f, (;), names, fields; number = true), _reads(names, fields, reads)),
                          (_dep_axes(names, layout)..., Symbol.(_cell_names(names, layout))...),
                          _reads_env(names, fields))
end

"""
A Python callable declaring `env` or a field of `reads`, which the package asks for a value whenever
`env` moves. One reading `cell` or `<axis>_next` is a moment integrand instead, and one reading
neither the calibration nor a cell is a `python_constant`.
"""
function python_source(f, layout::GriddedLayout; axis::Union{Symbol, Nothing}=nothing,
                       end_layout::GriddedLayout=layout, reads=())
    names = _declared(f)
    fields = _fields(names, layout, reads)
    _assert_known(f, names, layout, fields)
    _assert_one_block(f, names, layout)
    isempty(_cell_names(names, layout)) || return _cell_integrand(f, names, layout, fields, reads)
    _reads_env(names, fields) || return python_constant(f, layout; axis, end_layout)
    shape = _shape(names)
    bound = _bind(f, _grids(_bound(names, layout), layout, end_layout, axis), names, fields)
    return Source{shape, (), true}(PySource{shape, length(axisnames(layout))}(bound, layout_size(layout), _name(f),
                                                                           _reads(names, fields, reads)))
end

"""
The array a Python callable that declares no `env` evaluates to over the grids of `layout`, seated as
a constant.
"""
function python_constant(f, layout::GriddedLayout; axis::Union{Symbol, Nothing}=nothing,
                         end_layout::GriddedLayout=layout)
    names = _declared(f)
    _assert_known(f, names, layout, ())
    _assert_one_block(f, names, layout)
    return _conformal(Val(_shape(names)), layout_size(layout), _name(f),
                      _seated(_bind(f, _grids(_bound(names, layout), layout, end_layout, axis), names, ())()))
end

"""
A Python callable the package calls once per combination of the layout axes it declares, `env` or a
field of `reads` among the names marking that it reads the calibration. It is for a keyword the package evaluates per
combination, such as `ExogenousExit`'s `survival`; a `python_source` there fails with an arithmetic
error.
"""
function python_closure(f, layout::GriddedLayout;
                        axis::Union{Symbol, Nothing}=nothing, end_layout::GriddedLayout=layout, reads=())
    names = _declared(f)
    fields = _fields(names, layout, reads)
    _assert_known(f, names, layout, fields)
    shape = _shape(names)
    bound = _bind(f, _grids(_ends(names), layout, end_layout, axis), names, fields; number = shape === :scalar)
    return Source{shape}(RuntimePayload(PyClosure{shape}(bound, _reads(names, fields, reads)), _dep_axes(names, layout),
                                        _reads_env(names, fields)))
end

end # module
