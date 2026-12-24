# --------------------------------------------------------------------------------------------
# Elastic–plastic solid model on a Ferrite mesh: element evaluation, assembly, results.
# --------------------------------------------------------------------------------------------

"""
    SolidElementData

Converged and pending (latest evaluation) integration point states of one cell.
"""
struct SolidElementData
    states::Vector{PointState}
    pending::Vector{PointState}
end

"""
    PlasticSolidModel(dh, mat::J2Solid; qr_order = 2, bbar = true, density = 0.0)

Elastic–plastic solid model on the mesh of the DofHandler `dh`, which carries one vector field
`:u` interpolated with the cells' own Lagrange functions (`Ferrite.geometric_interpolation` of
the cell type: 8-node hexahedra, 4- or 10-node tetrahedra, ...). `qr_order` is the Gauss rule
(2 → 2×2×2 points on a hexahedron). With `bbar = true` the volumetric strain of each element is
replaced by its element average (B-bar, Hughes 1980), which keeps low-order elements from
locking in plastic flow; it is ignored for elements with one integration point. `density`
(tonne/mm³ with N–mm–s units) is used by [`lumped_mass`](@ref) and [`critical_timestep`](@ref).

Use [`assemble_internal!`](@ref) for the internal force vector and tangent stiffness,
[`internal_force!`](@ref) for the forces alone, [`solve_nonlinear`](@ref) for an incremental
analysis, [`ExplicitSolid`](@ref) for explicit time stepping and [`element_results`](@ref) for
stresses.
"""
struct PlasticSolidModel{CV<:CellValues}
    dh::DofHandler
    mat::J2Solid
    cv::CV
    elements::Vector{SolidElementData}
    bbar::Bool
    density::Float64
    nbf::Int
    nq::Int
    fe::Vector{Float64}
    ke::Matrix{Float64}
    ue::Vector{Float64}
    Ē::Matrix{SymmetricTensor{2,3,Float64,6}}   # strain of each dof at each quadrature point
    D::Vector{SymmetricTensor{2,3,Float64,6}}
    Ḡ::Vector{Tensor{2,3,Float64,9}}
end

function PlasticSolidModel(dh::DofHandler, mat::J2Solid; qr_order::Int = 2, bbar::Bool = true, density::Real = 0.0)
    grid = dh.grid
    Ferrite.getspatialdim(grid) == 3 || throw(ArgumentError("PlasticSolidModel needs a three-dimensional grid"))
    ip = Ferrite.geometric_interpolation(getcelltype(grid))
    qr = QuadratureRule{Ferrite.getrefshape(ip)}(qr_order)
    cv = CellValues(qr, ip^3, ip)
    nq = getnquadpoints(cv); nbf = getnbasefunctions(cv)
    elements = [SolidElementData([PointState() for _ in 1:nq], [PointState() for _ in 1:nq]) for _ in 1:getncells(grid)]
    return PlasticSolidModel(dh, mat, cv, elements, bbar && nq > 1, float(density), nbf, nq,
                             zeros(nbf), zeros(nbf, nbf), zeros(nbf), fill(zero(SymmetricTensor{2,3,Float64}), nbf, nq),
                             fill(zero(SymmetricTensor{2,3,Float64}), nbf), fill(zero(Tensor{2,3,Float64}), nbf))
end

# strain–displacement tensors of the current (reinitialised) cell: Ē[k, q] is the strain produced at
# quadrature point q by a unit value of cell dof k
function _strain_operators!(model::PlasticSolidModel)
    cv = model.cv; nbf = model.nbf; nq = model.nq; Ē = model.Ē
    if model.bbar
        Ḡ = model.Ḡ; fill!(Ḡ, zero(Tensor{2,3,Float64})); V = 0.0
        for q in 1:nq
            w = getdetJdV(cv, q); V += w
            for k in 1:nbf; Ḡ[k] += w * shape_gradient(cv, q, k); end
        end
        for q in 1:nq, k in 1:nbf
            G = shape_gradient(cv, q, k)
            Ē[k, q] = symmetric(G) + ((tr(Ḡ[k]) / V - tr(G)) / 3) * I2
        end
    else
        for q in 1:nq, k in 1:nbf
            Ē[k, q] = shape_symmetric_gradient(cv, q, k)
        end
    end
    return Ē
end

# internal force (and tangent) of one cell; the pending states of the cell are updated
function _element!(model::PlasticSolidModel, el::SolidElementData, cell, u::AbstractVector; tangent::Bool)
    cv = model.cv; nbf = model.nbf; nq = model.nq
    reinit!(cv, cell)
    cd = celldofs(cell); ue = model.ue; fe = model.fe; ke = model.ke; Ē = model.Ē; D = model.D
    @inbounds for k in 1:nbf; ue[k] = u[cd[k]]; end
    _strain_operators!(model)
    fill!(fe, 0.0); tangent && fill!(ke, 0.0)
    @inbounds for q in 1:nq
        w = getdetJdV(cv, q)
        ε = zero(SymmetricTensor{2,3,Float64})
        for k in 1:nbf; ε += ue[k] * Ē[k, q]; end
        σ, Cep, st = return_mapping(model.mat, ε, el.states[q])
        el.pending[q] = st
        for k in 1:nbf; fe[k] += w * (Ē[k, q] ⊡ σ); end
        if tangent
            for j in 1:nbf; D[j] = Cep ⊡ Ē[j, q]; end
            for j in 1:nbf, i in 1:nbf
                ke[i, j] += w * (Ē[i, q] ⊡ D[j])
            end
        end
    end
    return fe, ke
end

"""
    assemble_internal!(K, f, model::PlasticSolidModel, u)

Assemble the global internal force vector `f` and tangent stiffness `K` for the solution `u`
(Ferrite dof order of `model.dh`). The integration point states of this evaluation are kept as
pending until [`commit!`](@ref).
"""
function assemble_internal!(K, f, model::PlasticSolidModel, u::AbstractVector)
    assembler = start_assemble(K, f)
    for cell in CellIterator(model.dh)
        fe, ke = _element!(model, model.elements[cellid(cell)], cell, u; tangent = true)
        assemble!(assembler, celldofs(cell), ke, fe)
    end
    return K, f
end

"""
    internal_force!(f, model::PlasticSolidModel, u)

The global internal force vector alone (for explicit time stepping). States are pending until
[`commit!`](@ref).
"""
function internal_force!(f, model::PlasticSolidModel, u::AbstractVector)
    nth = Threads.nthreads(); nc = getncells(model.dh.grid)
    if nth == 1 || nc < 64
        fill!(f, 0.0)
        for cell in CellIterator(model.dh)
            fe, _ = _element!(model, model.elements[cellid(cell)], cell, u; tangent = false)
            cd = celldofs(cell)
            @inbounds for k in 1:model.nbf; f[cd[k]] += fe[k]; end
        end
        return f
    end
    # threads: each has its own scratch copy of the model and its own force vector, summed at the end
    ws = _workspaces(model, nth, length(f))
    bounds = round.(Int, range(0, nc; length = nth + 1))
    Threads.@threads :static for t in 1:nth
        mt, ft, cc = ws[t]
        fill!(ft, 0.0)
        for c in bounds[t]+1:bounds[t+1]
            reinit!(cc, c)
            fe, _ = _element!(mt, model.elements[c], cc, u; tangent = false)
            cd = celldofs(cc)
            @inbounds for k in 1:model.nbf; ft[cd[k]] += fe[k]; end
        end
    end
    fill!(f, 0.0)
    for t in 1:nth; f .+= ws[t][2]; end
    return f
end

const _WORKSPACES = IdDict{PlasticSolidModel,Any}()
function _workspaces(model::PlasticSolidModel, nth::Int, n::Int)
    ws = get(_WORKSPACES, model, nothing)
    (ws !== nothing && length(ws) == nth && length(ws[1][2]) == n) && return ws
    _WORKSPACES[model] =
        [(PlasticSolidModel(model.dh, model.mat, copy(model.cv), model.elements, model.bbar, model.density, model.nbf, model.nq,
                            zeros(model.nbf), zeros(model.nbf, model.nbf), zeros(model.nbf), fill(zero(SymmetricTensor{2,3,Float64}), model.nbf, model.nq),
                            fill(zero(SymmetricTensor{2,3,Float64}), model.nbf), fill(zero(Tensor{2,3,Float64}), model.nbf)),
          zeros(n), CellCache(model.dh)) for _ in 1:nth]
end

"accept the pending integration point states of the latest evaluation as converged"
function commit!(model::PlasticSolidModel)
    for el in model.elements; copyto!(el.states, el.pending); end
    return model
end

"discard the pending states (after a step cutback)"
function restore!(model::PlasticSolidModel)
    for el in model.elements; copyto!(el.pending, el.states); end
    return model
end

"""
    element_results(model::PlasticSolidModel, u)

Results at the integration points of every cell for the solution `u`: a vector over cells of
vectors of named tuples `(x, σ, ε, ε̄p, von_mises)` with the global coordinates of the point, the
stress and total strain tensors, the equivalent plastic strain and the von Mises stress, evaluated
from the committed states. Nothing is modified.
"""
function element_results(model::PlasticSolidModel, u::AbstractVector)
    cv = model.cv; nbf = model.nbf; nq = model.nq; Ē = model.Ē; ue = model.ue
    out = Vector{Vector{NamedTuple}}(undef, getncells(model.dh.grid))
    for cell in CellIterator(model.dh)
        el = model.elements[cellid(cell)]
        reinit!(cv, cell); cd = celldofs(cell)
        for k in 1:nbf; ue[k] = u[cd[k]]; end
        _strain_operators!(model)
        x = getcoordinates(cell)
        res = NamedTuple[]
        for q in 1:nq
            ε = zero(SymmetricTensor{2,3,Float64})
            for k in 1:nbf; ε += ue[k] * Ē[k, q]; end
            σ, _, st = return_mapping(model.mat, ε, el.states[q])
            push!(res, (; x = spatial_coordinate(cv, q, x), σ, ε, ε̄p = st.ε̄p, von_mises = von_mises(σ)))
        end
        out[cellid(cell)] = res
    end
    return out
end

"""
    lumped_mass(model::PlasticSolidModel; ρ = model.density)

Diagonal mass per dof by the HRZ (row-sum of squares) lumping, scaled to the mass of each
element; with `ρ = 0` the density is 1 (the unit-density mass used by the artificial damping of
[`solve_nonlinear`](@ref)).
"""
function lumped_mass(model::PlasticSolidModel; ρ::Real = model.density)
    ρ = ρ > 0 ? float(ρ) : 1.0
    cv = model.cv; nbf = model.nbf; nq = model.nq
    m = zeros(ndofs(model.dh)); d = zeros(nbf)
    for cell in CellIterator(model.dh)
        reinit!(cv, cell); V = 0.0; fill!(d, 0.0)
        for q in 1:nq
            w = getdetJdV(cv, q); V += w
            for k in 1:nbf; N = shape_value(cv, q, k); d[k] += w * (N ⋅ N); end
        end
        s = 3ρ * V / sum(d)
        cd = celldofs(cell)
        for k in 1:nbf; m[cd[k]] += s * d[k]; end
    end
    return m
end

"""
    critical_timestep(model::PlasticSolidModel; ρ = model.density)

Central-difference stability limit `ℓ / c_d` with `ℓ` the shortest node-to-node distance of any
cell and `c_d = sqrt((κ + 4μ/3) / ρ)` the dilatational wave speed.
"""
function critical_timestep(model::PlasticSolidModel; ρ::Real = model.density)
    ρ > 0 || throw(ArgumentError("the model needs a positive density"))
    c = sqrt((model.mat.κ + 4model.mat.μ / 3) / ρ)
    ℓ = Inf
    for cell in CellIterator(model.dh)
        x = getcoordinates(cell)
        for i in eachindex(x), j in i+1:length(x)
            ℓ = min(ℓ, norm(x[i] - x[j]))
        end
    end
    return ℓ / c
end

"""
    node_dofs(dh) -> Matrix{Int}

`dofs[a, n]`: the global dof of component `a` of the field `:u` at grid node `n` (0 where the
node carries no dof).
"""
function node_dofs(dh::DofHandler)
    grid = dh.grid
    dofs = zeros(Int, 3, getnnodes(grid))
    for cell in CellIterator(dh)
        cd = celldofs(cell)
        for (i, n) in enumerate(cell.nodes), a in 1:3
            dofs[a, n] = cd[3(i - 1) + a]
        end
    end
    return dofs
end
