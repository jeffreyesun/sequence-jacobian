##################################
# Julia blocks for SunStageBlock #
##################################
#
# The three-stage chain of the HouseholdStages.jl test suite: an income shock, receipt of interest
# and wages, and a consumption-savings choice, reporting the aggregate wealth the toolkit's
# Krusell-Smith closure clears against capital. Prices reach the chain through an env-reading
# closure, so the block is told its inputs are `r` and `w`.

using HouseholdStages

"The income shock, price receipt, and consumption-savings stages on a wealth × income layout."
function aiyagari_stages(; nw::Int=30, wmax::Real=12.0)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, wmax, nw), :income => Discrete([0.5, 1.5]))
    P = [0.7 0.3; 0.3 0.7]                  # row-stochastic, `P[from, to]`; the kernel is `K[to, from]`
    shock   = MarkovStage(layout; axis=:income, transition_matrix=P')
    receipt = WealthChangeStage(layout;
        wealth_post=(; wealth, income, env) -> (1 + env.r) * wealth + env.w * income, axis=:wealth)
    saves   = ConsumptionSavingsStage(layout; β=0.96, utility=(; c) -> log(c), axis=:wealth)
    return (; layout, shock, receipt, saves)
end

"The Aiyagari chain with the `K_supplied = ∫ wealth dΛ` moment attached."
function aiyagari_household(; kwargs...)
    (; shock, receipt, saves) = aiyagari_stages(; kwargs...)
    return with_moments(shock ∘ receipt ∘ saves; K_supplied=at_end(:wealth))
end

"The Aiyagari chain also reporting aggregate consumption, an interior moment on the savings leaf."
function consumption_household(; kwargs...)
    (; shock, receipt, saves) = aiyagari_stages(; kwargs...)
    consuming = with_moments(saves; C=at_start(consumption()))
    return with_moments(shock ∘ receipt ∘ consuming; K_supplied=at_end(:wealth))
end

"The Aiyagari chain closed by a value scaling read from `env.scale`, declaring that one env field statically."
function declared_household(; kwargs...)
    (; layout, shock, receipt, saves) = aiyagari_stages(; kwargs...)
    scaling = PointwiseScaleStage(layout; backward=FromEnv(:scale))
    return with_moments(shock ∘ receipt ∘ saves ∘ scaling;
        K_supplied=at_end(:wealth), Y=at_end(:income))
end

"""
A bare leaf as a block: one stage moving each cell to `0.5x + env.r`, so `x_mean` is `2 env.r` at rest
and `∂x_mean_t/∂r_s` is exactly `0.5^(t - s)` at `t ≥ s`.
"""
function contracting_leaf(; nx::Int=25, xmax::Real=4.0)
    layout = GriddedLayout(:x => GriddedContinuous(0.0, xmax, nx))
    mover  = DeterministicContinuousStage(layout; axis=:x, destination=(; x, env) -> 0.5x + env.r)
    return moments_at_end(mover; x_mean=:x)
end

"The Aiyagari chain carrying consumption split by income, a `by` moment whose value keeps an axis, and the savings policy."
function by_income_household(; kwargs...)
    (; shock, receipt, saves) = aiyagari_stages(; kwargs...)
    consuming = with_moments(saves;
        C_by_income=at_start(consumption(); by=:income), savings=policy(:wealth_next))
    return with_moments(shock ∘ receipt ∘ consuming; K_supplied=at_end(:wealth))
end

"The Aiyagari chain whose only moment keeps an axis, so it reports no scalar moment."
function only_by_household(; kwargs...)
    (; shock, receipt, saves) = aiyagari_stages(; kwargs...)
    return shock ∘ receipt ∘ with_moments(saves;
        C_by_income=at_start(consumption(); by=:income))
end

"One factor of `grouped_households`: an Aiyagari chain with income persistence `P`, carrying `:group` at size 1."
function aiyagari_factor(P; nw::Int=12, wmax::Real=6.0)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, wmax, nw), :income => Discrete([0.5, 1.5]),
                           :group => Discrete([1]))
    return MarkovStage(layout; axis=:income, transition_matrix=P') ∘
           WealthChangeStage(layout;
               wealth_post=(; wealth, income, env) -> (1 + env.r) * wealth + env.w * income, axis=:wealth) ∘
           ConsumptionSavingsStage(layout; β=0.96, utility=(; c) -> log(c), axis=:wealth)
end

"Two Aiyagari factors differing in income persistence, joined on `:group` by `⊕`."
grouped_households(; kwargs...) =
    moments_at_end(product(aiyagari_factor([0.7 0.3; 0.3 0.7]; kwargs...),
                           aiyagari_factor([0.9 0.1; 0.1 0.9]; kwargs...); axis=:group);
                   K_supplied=:wealth)
