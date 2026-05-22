# ===================================================
# Crying Baby POMDP
#
# Purpose of File: To code exact belief update and particle belief update
# and test on the Crying Baby POMDP
#
# The simulation runs 10 steps of belief updates and the exact update should
# closely math particle belief update.
#
# Reference: Algorithms for Decision Making Mykel J. Kochenderfer, Tim A. Wheeler, Kyle H. Wray
# Chapter 19 Beliefs. Crying baby POMDP specification in appendix F.7
# ===================================================

using POMDPs
using POMDPModels
using StatsBase


S = [:sated, :hungry]
A = [:feed, :sing, :ignore]
O = [:crying, :quiet]

function transition(s, a)
    if s==:sated && a==:feed
        return [1.0, 0.0]
    elseif s==:sated && a==:sing
        return [0.9, 0.1]
    elseif s==:sated && a==:ignore
        return [0.9, 0.1]
    elseif s==:hungry && a==:feed
        return [1.0, 0.0]
    elseif s==:hungry && a==:sing
        return [0.0, 1.0]
    elseif s==:hungry && a==:ignore
        return [0.0, 1.0]
    end
end


function observation(s′, a)
    s=s′
    if s==:sated && a==:feed
        return [0.1, 0.9]
    elseif s==:sated && a==:sing
        return [0.0, 1.0]
    elseif s==:sated && a==:ignore
        return [0.1, 0.9]
    elseif s==:hungry && a==:feed
        return [0.8, 0.2]
    elseif s==:hungry && a==:sing
        return [0.9, 0.1]
    elseif s==:hungry && a==:ignore
        return [0.8, 0.2]
    end
end




"""
updateBelief(b, a, o)

Updates a discrete belief exactly.

Implements equation 19.7 from Kerchenderfer (Algorithms for Decision Making, 2022) for an exact belief update.
b′(s′) = O(o|a,s′)∑_{s} T(s′|s,a)b(s)

Inputs:
  b :: Vector{Float64}   # belief over states b[i] = P(s_i). Sums to 1.
  a :: actionType        # action is one of [:feed, :sing, :ignore]
  o :: observationType   # observation of type [:crying, :quiet]

Returns:
  b′ :: Vector{Float64}  # updated belief over next states b′[i] = P(s′_i | b, a, o). Sums to one.
"""
function updateBelief(b::Vector{Float64}, a, o)

    b′ = similar(b)

    for (s′_idx, s′) in enumerate(S)

        # TODO: don't really like this findfirst stuff..
        o_idx = findfirst(==(o), O)
        prob_o = observation(s′,a)[o_idx]

        total = 0
        for (s_idx, s_prob) in enumerate(b)
            s=S[s_idx]
            prob_s′ = transition(s,a)[s′_idx]
            total += prob_s′ * s_prob
        end
        b′[s′_idx] = prob_o*total
    end

    # Normalize
    b′ ./= sum(b′)
    @assert sum(b′) ≈ 1

    return b′
end



struct ParticleFilterBelief{S}
    particles::Vector{S}    # Contains a list of particles (states), which can be duplicated
end

"""
updateParticleFilterBelief(b::ParticleFilterBelief, a, O)

Implements algorithm 19.6 from Kerchenderfer (Algorithms for Decision Making, 2022) for an particle belief update.

Inputs:
  b :: ParticleFilterBelief   # Struct containing a vector of particles
  a :: Symbol                 # action
  o :: Symbol                 # observation

Returns:
  b′ :: ParticleFilterBelief  # Updated vector of particles
"""
function updateParticleFilterBelief(b::ParticleFilterBelief, a, o)

    # ----------- Propogate States ---------------
    next_states = similar(b.particles)

    for (i,s) in enumerate(b.particles)
        next_state_dist = transition(s,a)
        next_states[i] = sample(S, Weights(next_state_dist), 1)[1]
    end

    # The following comments are for an example to visualise what is happening.
    # next_states = [S1, S1, S2, S2] with indices [1, 2, 3, 4]

    # ----------- Get Weights -----------------
    weights = Vector{Float64}(undef, length(next_states))

    for (i,s′) in enumerate(next_states)
        o_idx = findfirst(==(o), O)
        weights[i] = observation(s′, a)[o_idx]
    end

    # weights = [0.8, 0.8, 0.4, 0.4]. weights[i] = Pr(o|s′_i,a). Un-normalized

    # Normalize weights explicitly
    weights ./= sum(weights)
    @assert sum(weights) ≈ 1

    # weights = [1/3, 1/3, 1/6, 1/6]

    # ----------- Resample -----------------

    # Note that Weights will internally normalize weights if they are not provided normalized already
    new_particle_indices = sample(1:length(next_states), Weights(weights), length(next_states))

    # new_particle_indices = [1, 2, 1, 4] -> indices into the next_states vector

    new_particles = next_states[new_particle_indices]

    # new_particles = [S1, S1, S1, S2]

    return ParticleFilterBelief(new_particles)
end

function convertParticleBeliefToProbabilityDistribution(b::ParticleFilterBelief)
    probDist = zeros(length(S))

    for (i, state) in enumerate(b.particles)
        state_idx = findfirst(==(state), S)
        probDist[state_idx] += 1
    end

    probDist = [probDist[i]/sum(probDist) for (i,_) in enumerate(S)]
    return probDist
end


# ------------- Multi Step Simulation ------------


function run_simulation(s, b_init_discrete, b_particles_init, num_steps)
    b_discrete = b_init_discrete
    b_particles = b_particles_init

    for i in 1:num_steps

        println("Step $i (discrete): b=$b_discrete")
        println("Step $i (particle): b=$(convertParticleBeliefToProbabilityDistribution(b_particles))")

        a = rand(A);
        s′ = sample(S, Weights(transition(s,a)))
        o = sample(O, Weights(observation(s′, a)))

        println("Step $i: a=$a, o=$o")

        b_discrete = updateBelief(b_discrete, a, o)
        b_particles = updateParticleFilterBelief(b_particles, a, o)

        s = s′
    end
end


num_steps = 10
b_discrete = [0.5, 0.5]

initial_particles = sample(S,2000)
b_particles = ParticleFilterBelief(initial_particles)

run_simulation(:hungry, b_discrete, b_particles, num_steps)