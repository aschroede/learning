using POMDPTools
using POMDPModels
using Random
using Distributions

# ---------------------Belief Type-------------------
struct MyDiscreteBelief{P<:POMDP, S}
    pomdp::P
    state_list::Vector{S}
    b::Vector{Float64}  # Two states [0.7, 0.3] means S1 = 0.7, S2 = 0.3?
end


# ---------------------Updater-----------------------

# This should store a distribution over discrete states - use SparseCat?
# QUESTION: SparseCat and DiscreteBelief not the same?
# Typically the updater itself does not hold the belief?
struct MyDiscreteUpdater{P<:POMDP} <: POMDPs.Updater
    pomdp::P
end

function POMDPs.initialize_belief(up::MyDiscreteUpdater, d::BoolDistribution)

    # Convert BoolDistribution to type expected by MyDiscreteUpdater
    pomdp = up.pomdp
    state_list = (POMDPModels.states(pomdp))
    state_list = [i for i in state_list] # Convert to vector

    b = Vector{Float64}(undef, length(state_list))

    for (i, state) in enumerate(state_list)
        b[i] = pdf(d, state)
    end

    initial_belief = MyDiscreteBelief(pomdp, state_list, b)

    return initial_belief
end

function POMDPs.update(up::MyDiscreteUpdater, belief::MyDiscreteBelief, a, o)

    pomdp = up.pomdp
    b = belief.b

    b′ = similar(b)

    S = POMDPModels.states(pomdp)

    for (i′, s′) in enumerate(S)

        # O is of type Bool, but need to index with number...
        po = obs_weight(pomdp, nothing, a, s′, o) # P(o|s′,a)?
        b′[i′] = po * sum[POMDPModels.transition(pomdp, state, a)[i′]*prob for (state, prob) in enumerate(b)]
    end

    normalize(b′, 1)
    return b′

end


# ---------------------Simulate-----------------------

pomdp = BabyPOMDP()
policy = RandomPolicy(pomdp, rng=MersenneTwister(1))
updater = MyDiscreteUpdater(pomdp)



for b in stepthrough(pomdp, policy, updater, "b", rng=MersenneTwister(2), max_steps=5)
    @show b
end