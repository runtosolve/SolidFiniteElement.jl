# --------------------------------------------------------------------------------------------
# Three-dimensional J2 (von Mises) plasticity with isotropic hardening.
#
# Stress and strain are symmetric second-order tensors (Tensors.jl). The yield function is
# f = q − σ_y(ε̄p) with q = sqrt(3/2 s:s) the von Mises stress, s the deviatoric stress and ε̄p the
# equivalent plastic strain; the associated flow rule gives Δεp = Δγ sqrt(3/2) n, n = s/|s|, and
# Δε̄p = Δγ. The return mapping is the radial return of Simo & Hughes (1998, Box 3.2) written for a
# piecewise-linear hardening curve, with the algorithmically consistent tangent.
# --------------------------------------------------------------------------------------------

"""
    IsotropicHardening(εp, σ)
    IsotropicHardening(σy)
    IsotropicHardening(σy, H; εp_max = 10.0)

Piecewise-linear isotropic hardening curve: true (von Mises) yield stress `σ[i]` at equivalent
plastic strain `εp[i]`, with `εp[1] == 0` so that `σ[1]` is the initial yield stress. Between the
points the yield stress is interpolated linearly; beyond the last point it is constant (perfectly
plastic), the same convention as the ABAQUS `*PLASTIC` table. `IsotropicHardening(σy)` is
elastic–perfectly plastic and `IsotropicHardening(σy, H)` is linear hardening with plastic modulus
`H` up to `εp_max`. The same curve type as in the shell element packages.
"""
struct IsotropicHardening
    εp::Vector{Float64}
    σ::Vector{Float64}
    function IsotropicHardening(εp, σ)
        n = length(εp)
        n == length(σ) && n ≥ 1 || throw(ArgumentError("εp and σ must have the same nonzero length"))
        εp[1] == 0 || throw(ArgumentError("the first plastic strain must be 0 (initial yield)"))
        all(diff(εp) .> 0) || throw(ArgumentError("plastic strains must be strictly increasing"))
        all(σ .> 0) || throw(ArgumentError("yield stresses must be positive"))
        return new(collect(Float64, εp), collect(Float64, σ))
    end
end

IsotropicHardening(σy::Real) = IsotropicHardening([0.0], [float(σy)])

function IsotropicHardening(σy::Real, H::Real; εp_max = 10.0)
    H == 0 && return IsotropicHardening(σy)
    H > 0 || throw(ArgumentError("the plastic modulus H must be nonnegative"))
    return IsotropicHardening([0.0, float(εp_max)], [float(σy), float(σy + H * εp_max)])
end

"""
    yield_stress(h::IsotropicHardening, ε̄p) -> (σy, H)

Yield stress and plastic modulus `H = dσy/dε̄p` at the equivalent plastic strain `ε̄p`.
"""
function yield_stress(h::IsotropicHardening, ε̄p)
    εp = h.εp; σ = h.σ
    n = length(εp)
    (n == 1 || ε̄p >= εp[end]) && return σ[end], 0.0
    i = clamp(searchsortedlast(εp, ε̄p), 1, n - 1)
    H = (σ[i+1] - σ[i]) / (εp[i+1] - εp[i])
    return σ[i] + H * (ε̄p - εp[i]), H
end

const I2 = one(SymmetricTensor{2,3,Float64})
const I4 = one(SymmetricTensor{4,3,Float64})      # symmetric fourth-order identity
const IoI = otimes(I2, I2)
const IDEV = I4 - IoI / 3

"""
    J2Solid(E, ν, hardening::IsotropicHardening)
    J2Solid(E, ν, σy)
    J2Solid(E, ν)

Linear elastic – von Mises plastic material with isotropic hardening; without a hardening curve
the material is linear elastic. `κ` and `μ` are the bulk and shear moduli, `C` the elastic tensor.
"""
struct J2Solid
    E::Float64
    ν::Float64
    hardening::Union{Nothing,IsotropicHardening}
    κ::Float64
    μ::Float64
    C::SymmetricTensor{4,3,Float64,36}
end

function J2Solid(E, ν, hardening::Union{Nothing,IsotropicHardening})
    E > 0 || throw(ArgumentError("E must be positive"))
    0 <= ν < 0.5 || throw(ArgumentError("ν must satisfy 0 ≤ ν < 0.5"))
    κ = E / (3(1 - 2ν)); μ = E / (2(1 + ν))
    return J2Solid(float(E), float(ν), hardening, κ, μ, κ * IoI + 2μ * IDEV)
end
J2Solid(E, ν) = J2Solid(E, ν, nothing)
J2Solid(E, ν, σy::Real) = J2Solid(E, ν, IsotropicHardening(σy))

"""
    PointState(εp, ε̄p)

Plastic state of one integration point: plastic strain tensor `εp` and equivalent plastic strain `ε̄p`.
"""
struct PointState
    εp::SymmetricTensor{2,3,Float64,6}
    ε̄p::Float64
end
PointState() = PointState(zero(SymmetricTensor{2,3,Float64}), 0.0)

"von Mises stress `sqrt(3/2 s:s)` of a stress tensor"
von_mises(σ::SymmetricTensor{2,3}) = (s = dev(σ); sqrt(max(1.5 * (s ⊡ s), 0.0)))

"""
    return_mapping(mat::J2Solid, ε, state::PointState) -> (σ, Cep, new_state)

Stress, consistent elastic–plastic tangent `dσ/dε` and updated state for the total strain `ε`
(a `SymmetricTensor{2,3}`) starting from the converged `state`. Elastic steps return the elastic
`C`. For linear hardening the plastic multiplier is found in one step; for a piecewise-linear
curve a safeguarded Newton iteration crosses the segments.
"""
function return_mapping(mat::J2Solid, ε::SymmetricTensor{2,3}, st::PointState; tol = 1e-12, maxiter = 60)
    σtr = mat.C ⊡ (ε - st.εp)
    mat.hardening === nothing && return σtr, mat.C, st
    s = dev(σtr)
    ns = sqrt(s ⊡ s)
    q = sqrt(1.5) * ns
    σy0, _ = yield_stress(mat.hardening, st.ε̄p)
    q <= σy0 * (1 + 1e-12) && return σtr, mat.C, st
    μ = mat.μ
    # r(Δγ) = q − 3μ Δγ − σy(ε̄p + Δγ), decreasing in Δγ; Newton from 0 with a bracket safeguard
    Δγ = 0.0; lo = 0.0; hi = Inf; H = 0.0
    for it in 1:maxiter
        σy, H = yield_stress(mat.hardening, st.ε̄p + Δγ)
        r = q - 3μ * Δγ - σy
        abs(r) <= tol * σy0 && break
        r > 0 ? (lo = Δγ) : (hi = Δγ)
        Δγ_new = Δγ + r / (3μ + H)
        (lo < Δγ_new < hi) || (Δγ_new = isfinite(hi) ? 0.5 * (lo + hi) : 2 * max(Δγ, 1e-16))
        Δγ = Δγ_new
        it == maxiter && @warn "return_mapping: no convergence, |r|/σy = $(abs(r) / σy0)"
    end
    _, H = yield_stress(mat.hardening, st.ε̄p + Δγ)
    n = s / ns
    Δγs = sqrt(1.5) * Δγ                      # |Δεp|
    σ = σtr - 2μ * Δγs * n
    θ = 1 - 2μ * Δγs / ns
    θ̄ = 1 / (1 + H / (3μ)) - (1 - θ)
    Cep = mat.κ * IoI + 2μ * θ * IDEV - 2μ * θ̄ * otimes(n, n)
    return σ, Cep, PointState(st.εp + Δγs * n, st.ε̄p + Δγ)
end
