# --------------------------------------------------------------------------------------------
# Explicit (central difference) time stepping of a solid model.
# --------------------------------------------------------------------------------------------

"""
    ExplicitSolid(model; dt = nothing, mass_scale = 1.0)

Central-difference time stepping state of a [`PlasticSolidModel`](@ref) with a positive
density: displacements `u`, velocities `v`, net forces `f`, the lumped masses `mass` and the
external forces `fext` (set them before each step). With `dt` given, the masses are scaled so that
`dt` is stable for the body on its own (the factor is `mass_scale`, at least 1); otherwise
`mass_scale` is applied as given. A large factor turns the body into a slower one: check
[`kinetic_energy`](@ref) against the work done.

Prescribed velocities ([`prescribe!`](@ref), [`fix!`](@ref)) act on dofs; their reactions are read
with [`reaction`](@ref). [`step!`](@ref) advances one step.
"""
mutable struct ExplicitSolid{M<:PlasticSolidModel}
    model::M
    u::Vector{Float64}
    v::Vector{Float64}
    f::Vector{Float64}
    fint::Vector{Float64}
    fext::Vector{Float64}
    mass::Vector{Float64}
    mass_scale::Float64
    constraints::Vector{Tuple{Vector{Int},Any}}
    reactions::Vector{Float64}
    t::Float64
    step::Int
end

function ExplicitSolid(model::PlasticSolidModel; dt = nothing, mass_scale::Real = 1.0)
    model.density > 0 || throw(ArgumentError("explicit stepping needs a model with a positive density"))
    scale = dt === nothing ? float(mass_scale) : max(1.0, (dt / (0.8 * critical_timestep(model)))^2)
    n = ndofs(model.dh)
    return ExplicitSolid(model, zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), scale .* lumped_mass(model), scale,
                         Tuple{Vector{Int},Any}[], Float64[], 0.0, 0)
end

"prescribe the velocity history `velocity(t)` on `dofs`; returns the constraint id"
function prescribe!(es::ExplicitSolid, dofs, velocity)
    push!(es.constraints, (collect(Int, dofs), velocity)); push!(es.reactions, 0.0)
    return length(es.constraints)
end
"fix `dofs` (zero velocity); returns the constraint id"
fix!(es::ExplicitSolid, dofs) = prescribe!(es, dofs, t -> 0.0)
"total reaction of constraint `id` at the last step (force applied by the support on the body)"
reaction(es::ExplicitSolid, id::Int) = es.reactions[id]
kinetic_energy(es::ExplicitSolid) = 0.5 * sum(es.mass[i] * es.v[i]^2 for i in eachindex(es.v))

"""
    step!(es::ExplicitSolid, dt; damping = 0.0)

One central-difference step: internal forces at the current displacements (states committed),
velocities, prescribed velocities with their reactions, displacements. `damping` is a mass
proportional viscous coefficient (1/s).
"""
function step!(es::ExplicitSolid, dt; damping::Real = 0.0)
    internal_force!(es.fint, es.model, es.u)
    commit!(es.model)
    u, v, f, m = es.u, es.v, es.f, es.mass
    @inbounds for i in eachindex(u)
        f[i] = es.fext[i] - es.fint[i]
    end
    t = es.t
    # reactions of the prescribed dofs from their old velocities: m a = f − damping m v + R
    @inbounds for (ic, (dofs, vel)) in enumerate(es.constraints)
        vp = vel(t + dt / 2); R = 0.0
        for d in dofs
            R += m[d] * ((vp - v[d]) / dt + damping * v[d]) - f[d]
        end
        es.reactions[ic] = R
    end
    @inbounds for i in eachindex(u)
        v[i] += dt * (f[i] / m[i] - damping * v[i])
    end
    @inbounds for (dofs, vel) in es.constraints
        vp = vel(t + dt / 2)
        for d in dofs; v[d] = vp; end
    end
    @inbounds for i in eachindex(u); u[i] += dt * v[i]; end
    es.t += dt; es.step += 1
    return es
end
