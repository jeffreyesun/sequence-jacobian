# SunStageBlockAdapter — an adapter between SunStageBlock and HouseholdStages
#
# Translates HouseholdStages' API into functions taking and returning `Dict`s, strings and plain
# arrays, so the block holds no Julia object but the stage; `gridded_layout` builds the layouts
# `recipe.py` composes.

module SunStageBlockAdapter

using HouseholdStages


# Layouts

"A `GriddedLayout` over the axis `names` and `reps`, paired here since a `Pair` reaches Python as a `Tuple`."
gridded_layout(names, reps) = GriddedLayout((Symbol(n) => r for (n, r) in zip(names, reps))...)


# Names and conversions

"The env fields `hh` reports reading, through `FromEnv` markers and Python sources."
env_names(hh::AbstractStage) = String[String(k) for k in effective_env_slice(hh)]

"Whether `hh` holds a Python callable, which takes no dual numbers."
holds_python(hh::AbstractStage) = occursin("SSJPythonSources.", string(typeof(hh)))

"The names of the scalar moments, the only ones the derivative services take."
scalar_moment_names(hh::AbstractStage) =
    String[String(k) for (k, v) in pairs(HouseholdStages.moments(hh)) if v isa Number]

"The names of the moments keeping an axis and of the integrands, which the block carries beside `V` and `D`."
array_names(hh::AbstractStage) = String[String(k) for (k, v) in pairs(_reported(hh)) if !(v isa Number)]

_reported(hh::AbstractStage) = merge(HouseholdStages.moments(hh), integrands(hh))

"The env's fields as Symbols in sorted order, so the NamedTuple over them has a stable type."
_env_fields(env::AbstractDict) = Tuple(Symbol.(sort!(collect(String.(keys(env))))))

function make_env(env::AbstractDict)
    fields = _env_fields(env)
    return NamedTuple{fields}(Tuple(_julia(env[String(f)]) for f in fields))
end

_julia(v::Number)        = Float64(v)
_julia(v::AbstractArray) = Array{Float64}(v)

_scalar_moments(m::NamedTuple) = Dict(k => v for (k, v) in pairs(m) if v isa Number)

_moments(m::NamedTuple) = Dict(String(k) => Float64(v) for (k, v) in _scalar_moments(m))

_arrays(m::NamedTuple) = Dict(String(k) => Array{Float64}(v) for (k, v) in pairs(m) if !(v isa Number))

_moment_paths(ms::AbstractVector) =
    Dict(String(k) => [Float64(m[k]) for m in ms] for k in keys(_scalar_moments(first(ms))))

_step(h) = h === nothing ? (;) : (; h)

_pair_kwargs(inputs, outputs; options...) =
    (; inputs = Tuple(Symbol.(inputs)), outputs = Tuple(Symbol.(outputs)), options...)

"A driver's result, keyed `(input, output)` or bare for one pair, as `[output][input]`."
function _by_output_input(res, inputs, outputs)
    by_pair = res isa AbstractDict ? res : Dict((Symbol(only(inputs)), Symbol(only(outputs))) => res)
    return Dict(o => Dict(i => Array(by_pair[(Symbol(i), Symbol(o))]) for i in inputs) for o in outputs)
end


# The operations

_assert_seat_shape(what::AbstractString, A::AbstractArray, buffer::AbstractArray) =
    size(A) == size(buffer) || throw(ArgumentError(
        "seat!: $what has shape $(size(A)), but the block's buffer has shape $(size(buffer)); " *
        "seat a steady state this block solved"))

"Put a steady state's `V` and `Λ` back in the block's buffers whole, so a device buffer fills in one transfer."
function seat!(hh::AbstractStage, V::AbstractArray, Λ::AbstractArray)
    _assert_seat_shape("V", V, V_start_buffer(hh))
    _assert_seat_shape("Λ", Λ, Λ_end_buffer(hh))
    copyto!(V_start_buffer(hh), Array(V))
    copyto!(Λ_end_buffer(hh),   Array(Λ))
    return nothing
end

"The steady state at `env`, solved to the tolerance the derivative services check a seated one against."
function steady_state!(hh::AbstractStage, env::AbstractDict)
    (; V, Λ, moments) = solve_steady_state_given_env!(hh, make_env(env); vfi_tol = SS_PRECONDITION_TOL,
                                                      lambda_tol = SS_PRECONDITION_TOL)
    return Dict("V" => Array(V), "D" => Array(Λ), "moments" => _moments(moments), "arrays" => _arrays(_reported(hh)))
end

"Sequence-space Jacobians `[output][input]` over `T` periods at the steady state of `env`."
function jacobians(hh::AbstractStage, env::AbstractDict, T::Int, inputs, outputs;
                   mode::AbstractString = "fd", h = nothing, method::AbstractString = "sweep",
                   generator::AbstractString = "tangent", tol = nothing, envelope_tol = nothing)
    method in ("sweep", "envelope") || throw(ArgumentError("jacobians: unknown method \"$method\"; the methods are \"sweep\" and \"envelope\""))
    J = method == "sweep" ?
        compute_fake_news_ssj(hh, make_env(env), T; _pair_kwargs(inputs, outputs; mode = Symbol(mode), _step(h)...)...) :
        envelope_fake_news(hh, make_env(env), T; _pair_kwargs(inputs, outputs; generator = Symbol(generator), tol, envelope_tol)...).J
    return _by_output_input(J, inputs, outputs)
end

"Fake-news matrices `[output][input]` over `T` periods at the steady state of `env`."
function fake_news(hh::AbstractStage, env::AbstractDict, T::Int, inputs, outputs;
                   mode::AbstractString = "fd", h = nothing)
    F = compute_fake_news_matrix(hh, make_env(env), T; _pair_kwargs(inputs, outputs; mode = Symbol(mode), _step(h)...)...)
    return _by_output_input(F, inputs, outputs)
end

"Perfect-foresight paths along `env_path` from `Λ_0` to `V_T`, `V` and the distribution `D` stacked date first."
function transition!(hh::AbstractStage, env_path::AbstractDict, Λ_0::AbstractArray, V_T::AbstractArray)
    levels = Dict(String(k) => Array{Float64}(v) for (k, v) in env_path)
    T = maximum(length, values(levels))
    envs = [make_env(Dict(k => l[t] for (k, l) in levels)) for t in 1:T]
    (; V_path, Λ_path, moments_path) = solve_transition_given_env_path!(hh, envs; Λ_0 = Array(Λ_0), V_T = Array(V_T))
    return Dict("moments" => _moment_paths(moments_path),
                "V" => Array(stack(V_path[1:T]; dims = 1)), "D" => Array(stack(Λ_path[2:T+1]; dims = 1)))
end

end # module SunStageBlockAdapter
