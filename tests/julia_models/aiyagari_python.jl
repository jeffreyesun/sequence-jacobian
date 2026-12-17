##########################################################
# Julia blocks whose parameters are written in Python    #
##########################################################
#
# Twinned builders: each pair builds the Aiyagari chain of `aiyagari.jl` twice, once with one parameter
# seated by `Main.SSJPythonSources` and once with it written in Julia. The income transition is
# parameterised by `env.p` and asymmetric in the two income levels, so a matrix seated transposed
# does not conserve mass and its twin comparison fails.

using HouseholdStages
using Main.SSJPythonSources

"The wealth × income layout the twins share."
twin_layout(; nw::Int=30, wmax::Real=12.0) =
    GriddedLayout(:wealth => GriddedContinuous(0.0, wmax, nw), :income => Discrete([0.5, 1.5]))

"""
The chain both halves of a twin build: an income shock over `transition`, the budget map
`wealth_post`, and a consumption-savings choice carrying `integrand` as its interior moment `C`.
"""
function twin_chain(layout, transition, wealth_post, integrand)
    shock   = MarkovStage(layout; axis=:income, transition_matrix=transition)
    receipt = WealthChangeStage(layout; wealth_post, axis=:wealth)
    saves   = ConsumptionSavingsStage(layout; β=0.96, utility=(; c) -> log(c), axis=:wealth)
    leaf    = integrand === nothing ? saves : with_moments(saves; C=at_start(integrand))
    return with_moments(shock ∘ receipt ∘ leaf; K_supplied=at_end(:wealth))
end

"Cash on hand after interest and wages."
priced_budget() = (; wealth, income, env) -> (1 + env.r) * wealth + env.w * income

"The chance of leaving an income level rising in the level itself, `env.p` setting the scale."
julia_transition() = (; before, after, env) -> before == after ? 1 - env.p * before : env.p * before

"The all-Julia chain, twin to the scalar-source and matrix-source routes."
native_twin(; kwargs...) = twin_chain(twin_layout(; kwargs...), julia_transition(), priced_budget(), nothing)

"The chain whose budget map is a Python function of the layout's axes and `env`."
python_budget_twin(f; kwargs...) =
    (l = twin_layout(; kwargs...); twin_chain(l, julia_transition(), python_source(f, l), nothing))

"The chain whose income transition is a Python function of `before`, `after` and `env`."
python_transition_twin(f; kwargs...) =
    (l = twin_layout(; kwargs...); twin_chain(l, python_source(f, l; axis=:income), priced_budget(), nothing))

"The all-Julia chain carrying the interior consumption moment."
native_cell_twin(; kwargs...) = twin_chain(twin_layout(; kwargs...), julia_transition(), priced_budget(),
                                           consumption())

"The chain whose interior consumption moment is a Python integrand reading `cell`."
python_cell_twin(f; kwargs...) =
    (l = twin_layout(; kwargs...); twin_chain(l, julia_transition(), priced_budget(), python_source(f, l)))
