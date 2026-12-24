# Verification of SolidFiniteElement.jl
#
# 1. Material: hardening curve interpolation, elastic step, plastic step on the yield surface,
#    consistent tangent against central finite differences, pure shear against the closed form.
# 2. Patch test on a distorted hexahedral mesh: a linear displacement field on the boundary gives
#    the exact interior displacements and a uniform stress (with and without B-bar).
# 3. A bar in tension follows the hardening curve exactly (hexahedra and tetrahedra).
# 4. Elastic cantilever against Timoshenko beam theory.
# 5. Explicit stepping: a bar pulled and held settles on the static force; energy balance.

using SolidFiniteElement, Ferrite, Tensors, LinearAlgebra, Test
const SFE = SolidFiniteElement

const HARD = IsotropicHardening([0.0, 0.002, 0.02, 0.1], [586.0, 610.0, 700.0, 793.0])   # MPa, ~ESR-3037 5/8 in anchor steel
const E = 200e3; const ν = 0.3

function solid_dh(grid)
    ip = Ferrite.geometric_interpolation(getcelltype(grid))
    dh = DofHandler(grid); add!(dh, :u, ip^3); close!(dh)
    return dh
end
nodes_on(grid, pred) = findall(n -> pred(n.x), grid.nodes)

@testset "SolidFiniteElement" begin

@testset "J2 return mapping" begin
    @test yield_stress(HARD, 0.0) == (586.0, (610.0 - 586.0) / 0.002)
    @test yield_stress(HARD, 0.02)[1] ≈ 700.0
    @test yield_stress(HARD, 0.5) == (793.0, 0.0)
    @test yield_stress(IsotropicHardening(50.0, 1000.0), 0.01) == (60.0, 1000.0)
    mat = J2Solid(E, ν, HARD)
    ε = SymmetricTensor{2,3}((1e-3, 2e-4, -3e-4, 0.0, 0.0, 5e-4))
    σ, C, st = return_mapping(mat, ε, PointState())
    @test C == mat.C && st.ε̄p == 0 && σ ≈ mat.C ⊡ ε
    # plastic step: on the hardened yield surface, consistent tangent = finite differences, symmetric
    st0 = PointState(SymmetricTensor{2,3}((2e-3, -1e-3, -1e-3, 0.0, 0.0, 1e-3)), 0.004)
    ε0 = SymmetricTensor{2,3}((8e-3, -2e-3, -2e-3, 1e-3, 0.0, 3e-3))
    σ0, Cep, st1 = return_mapping(mat, ε0, st0)
    @test von_mises(σ0) ≈ yield_stress(HARD, st1.ε̄p)[1] rtol = 1e-10
    @test st1.ε̄p > st0.ε̄p
    @test tr(st1.εp - st0.εp) ≈ 0 atol = 1e-15          # plastic incompressibility
    h = 1e-7
    for (i, j) in ((1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (1, 3))
        dε = SymmetricTensor{2,3}((a, b) -> ((a == i && b == j) || (a == j && b == i)) ? h : 0.0)
        σp = return_mapping(mat, ε0 + dε, st0)[1]; σm = return_mapping(mat, ε0 - dε, st0)[1]
        fd = (σp - σm) / (2h)
        @test maximum(abs, fd - (i == j ? Cep[:, :, i, j] : Cep[:, :, i, j] + Cep[:, :, j, i])) < 1e-4 * E
    end
    # pure shear with linear hardening: τ = μ (γ − γp), γp = (3μγ − √3 fy) / (3μ + H) after yield
    lin = J2Solid(E, ν, IsotropicHardening(400.0, 5000.0)); μ = lin.μ
    st = PointState(); τ = 0.0
    for k in 1:200
        γ = 0.02k / 200
        σ, _, st = return_mapping(lin, SymmetricTensor{2,3}((0.0, γ / 2, 0.0, 0.0, 0.0, 0.0)), st)
        τ = σ[1, 2]
        γp = max(0.0, (3μ * γ - sqrt(3) * 400.0) / (3μ + 5000.0))
        @test τ ≈ μ * (γ - γp) rtol = 1e-9
    end
    @test τ > 400 / sqrt(3)
end

@testset "patch test on a distorted hexahedral mesh" begin
    grid = generate_grid(Hexahedron, (2, 2, 2), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0))
    nodes = copy(grid.nodes)
    for (i, n) in enumerate(nodes)
        x = n.x
        all(0 < c < 1 for c in x) && (nodes[i] = Ferrite.Node(x + Vec(0.11, -0.07, 0.09)))
    end
    grid = Grid(grid.cells, nodes; facetsets = Ferrite.getfacetsets(grid))
    A = Tensor{2,3}((1e-3, 2e-4, -1e-4, 3e-4, -5e-4, 2e-4, 1e-4, 4e-4, 6e-4))
    boundary = Set(n for fs in values(Ferrite.getfacetsets(grid)) for f in fs for n in Ferrite.facets(grid.cells[f.idx[1]])[f.idx[2]])
    interior = setdiff(1:getnnodes(grid), boundary)
    @test length(interior) == 1
    for bbar in (true, false)
        dh = solid_dh(grid); model = PlasticSolidModel(dh, J2Solid(E, ν, HARD); bbar)
        ch = ConstraintHandler(dh); add!(ch, Dirichlet(:u, boundary, (x, t) -> t * (A ⋅ x), [1, 2, 3])); close!(ch)
        r = solve_nonlinear(model, ch; Δt = 1.0, Δt_max = 1.0)
        nd = node_dofs(dh); i = interior[1]
        @test [r.u[nd[a, i]] for a in 1:3] ≈ collect(A ⋅ grid.nodes[i].x) atol = 1e-12
        σref = J2Solid(E, ν).C ⊡ symmetric(A)
        for res in element_results(model, r.u), p in res
            @test p.σ ≈ σref atol = 1e-9 * E
            @test p.ε̄p == 0
        end
    end
end

function tension_bar(celltype, n, Lz; δ, steps)
    grid = generate_grid(celltype, (1, 1, n), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, Lz))
    dh = solid_dh(grid); model = PlasticSolidModel(dh, J2Solid(E, ν, HARD))
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> 0.0, 3))
    add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> 0.0, 1))
    add!(ch, Dirichlet(:u, getfacetset(grid, "front"), (x, t) -> 0.0, 2))
    add!(ch, Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> δ * t, 3))
    close!(ch)
    nd = node_dofs(dh); top = nd[3, nodes_on(grid, x -> x[3] > Lz - 1e-9)]
    r = solve_nonlinear(model, ch; reaction_dofs = top, Δt = 1 / steps, Δt_max = 1 / steps, rtol = 1e-10)
    return r, model
end

@testset "bar in tension follows the hardening curve" begin
    for (celltype, n) in ((Hexahedron, 4), (Tetrahedron, 4))
        r, model = tension_bar(celltype, n, 4.0; δ = 4.0 * 0.03, steps = 30)
        @test r.converged && all(<=(6), r.iterations[2:end])
        for (k, t) in enumerate(r.t)
            k == 1 && continue
            ε = 0.03t; σ = r.P[k]                     # area 1
            # elastic until fy, then σ = σy(εp) with εp = ε − σ/E: invert the piecewise-linear curve
            σref = E * ε
            if σref > HARD.σ[1]
                lo, hi = HARD.σ[1], E * ε
                for _ in 1:200
                    s = (lo + hi) / 2
                    yield_stress(HARD, ε - s / E)[1] > s ? (lo = s) : (hi = s)
                end
                σref = (lo + hi) / 2
            end
            @test σ ≈ σref rtol = 1e-7
        end
        res = element_results(model, r.u)
        @test all(p -> isapprox(p.σ[3, 3], r.P[end]; rtol = 1e-7), Iterators.flatten(res))
        @test all(p -> abs(p.σ[1, 1]) < 1e-6 * r.P[end], Iterators.flatten(res))
    end
end

@testset "elastic cantilever vs Timoshenko" begin
    L, b, h = 100.0, 10.0, 10.0; P = 1000.0
    grid = generate_grid(Hexahedron, (40, 4, 4), Vec(0.0, 0.0, 0.0), Vec(L, b, h))
    dh = solid_dh(grid); model = PlasticSolidModel(dh, J2Solid(E, ν))
    ch = ConstraintHandler(dh); add!(ch, Dirichlet(:u, getfacetset(grid, "left"), (x, t) -> zero(Vec{3}), [1, 2, 3])); close!(ch)
    nd = node_dofs(dh); tip = nodes_on(grid, x -> x[1] > L - 1e-9)
    fext = zeros(ndofs(dh)); for n in tip; fext[nd[3, n]] = -P / length(tip); end
    r = solve_nonlinear(model, ch; f_ext = t -> t * fext, Δt = 1.0, Δt_max = 1.0)
    δ = -minimum(r.u[nd[3, n]] for n in tip)
    I = b * h^3 / 12; G = E / (2(1 + ν))
    δref = P * L^3 / (3E * I) + P * L / (5 / 6 * G * b * h)
    @test δ ≈ δref rtol = 0.03
end

@testset "explicit stepping: bar pulled and held" begin
    L = 20.0; A = 4.0
    grid = generate_grid(Hexahedron, (2, 2, 20), Vec(0.0, 0.0, 0.0), Vec(2.0, 2.0, L))
    dh = solid_dh(grid); model = PlasticSolidModel(dh, J2Solid(E, ν, HARD); density = 7.85e-9)
    dt = 0.8 * SFE.critical_timestep(model)
    es = ExplicitSolid(model; dt)
    @test es.mass_scale == 1.0
    @test sum(es.mass) ≈ 3 * 7.85e-9 * A * L
    nd = node_dofs(dh)
    SFE.fix!(es, nd[3, nodes_on(grid, x -> x[3] < 1e-9)])
    SFE.fix!(es, nd[1, nodes_on(grid, x -> x[1] < 1e-9)]); SFE.fix!(es, nd[2, nodes_on(grid, x -> x[2] < 1e-9)])
    δ = 0.01; T1 = 2e-5
    c = SFE.prescribe!(es, nd[3, nodes_on(grid, x -> x[3] > L - 1e-9)], t -> t < T1 ? δ / T1 : 0.0)
    W = 0.0; R = 0.0
    while es.t < T1 + 1.5e-4
        R0 = SFE.reaction(es, c); step!(es, dt; damping = es.t < T1 ? 0.0 : 2e5)
        R = SFE.reaction(es, c); es.t <= T1 + dt && (W += 0.5 * (R0 + R) * δ / T1 * dt)
    end
    @test R ≈ E * A * δ / L rtol = 0.01
    @test SFE.kinetic_energy(es) < 1e-3 * 0.5 * E * A * δ^2 / L
    @test W ≈ 0.5 * E * A * δ^2 / L rtol = 0.1          # work of the pull ≈ strain energy (plus the vibration damped out)
    σ = [p.σ[3, 3] for p in Iterators.flatten(element_results(model, es.u))]
    @test isapprox(maximum(σ), E * δ / L; rtol = 0.01) && isapprox(minimum(σ), E * δ / L; rtol = 0.01)
end
@testset "bodies of revolution and surface nodes" begin
    g = generate_grid(Hexahedron, (2, 2, 2), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 1.0))
    ids, n, A = surface_nodes(g)
    @test length(ids) == 26 && sum(A) ≈ 6.0
    @test all(k -> abs(maximum(abs, n[k])) ≈ 1 || abs(norm(n[k]) - 1) < 1e-12, eachindex(ids))
    corner = findfirst(i -> g.nodes[i].x ≈ Vec(0.0, 0.0, 0.0), ids)
    @test n[corner] ≈ Vec(-1.0, -1.0, -1.0) / sqrt(3)
    @test 0.1 < A[corner] < 0.5
    stud = headed_stud_grid(; r_shank = 8.0, r_head = 16.0, t_head = 8.0, embed = 40.0, above = 10.0, r_above = 6.0, h = 4.0)
    ip = Lagrange{RefHexahedron,1}(); cv = CellValues(QuadratureRule{RefHexahedron}(2), ip^3, ip)
    V = 0.0; dmin = Inf
    for c in CellIterator(stud)
        reinit!(cv, c)
        for q in 1:8; w = getdetJdV(cv, q); V += w; dmin = min(dmin, w); end
    end
    @test dmin > 0
    @test V ≈ π * (8^2 * 40 + 16^2 * 8 + 6^2 * 10) rtol = 0.04       # 16-gon approximation of the circle
    ids, n, A = surface_nodes(stud)
    r(i) = hypot(stud.nodes[i].x[1], stud.nodes[i].x[2])
    head = [k for (k, i) in enumerate(ids) if abs(stud.nodes[i].x[3]) < 1e-9 && 8.01 < r(i) < 15.9]   # head top, away from its edge
    @test length(head) == 16 && all(k -> n[k] ≈ Vec(0.0, 0.0, 1.0), head)
    edge = [k for (k, i) in enumerate(ids) if abs(stud.nodes[i].x[3]) < 1e-9 && r(i) > 15.9]           # edge nodes blend top and side
    @test length(edge) == 16 && all(k -> 0.6 < n[k][3] < 0.75, edge)
    shank = [k for (k, i) in enumerate(ids) if 10 < stud.nodes[i].x[3] < 30]
    @test all(k -> abs(n[k][3]) < 1e-12 && dot(n[k], Vec(stud.nodes[ids[k]].x[1], stud.nodes[ids[k]].x[2], 0.0)) / 8 > 0.98, shank)
    # a nut on the part above the surface: free underside and top, volume
    bolt = headed_stud_grid(; r_shank = 8.0, r_head = 16.0, t_head = 8.0, embed = 40.0, above = 30.0, h = 4.0, nut = (z = 10.0, t = 8.0, r = 20.0))
    V = 0.0; dmin = Inf
    for c in CellIterator(bolt)
        reinit!(cv, c)
        for q in 1:8; w = getdetJdV(cv, q); V += w; dmin = min(dmin, w); end
    end
    @test dmin > 0
    @test V ≈ π * (8^2 * 70 + 16^2 * 8 + (20^2 - 8^2) * 8) rtol = 0.04
    ids, n, A = surface_nodes(bolt)
    rb(i) = hypot(bolt.nodes[i].x[1], bolt.nodes[i].x[2])
    under = [k for (k, i) in enumerate(ids) if abs(bolt.nodes[i].x[3] - 50.0) < 1e-9 && 8.01 < rb(i) < 19.9]
    @test length(under) == 16 && all(k -> n[k] ≈ Vec(0.0, 0.0, -1.0), under)
    @test sum(A[k] for (k, i) in enumerate(ids) if abs(bolt.nodes[i].x[3] - 50.0) < 1e-9 && rb(i) > 8.01) ≈ π * (20^2 - 8^2) rtol = 0.04
end
@testset "threaded internal force" begin
    g = generate_grid(Hexahedron, (6, 5, 4), Vec(0.0, 0.0, 0.0), Vec(6.0, 5.0, 4.0))
    dh = DofHandler(g); add!(dh, :u, Lagrange{RefHexahedron,1}()^3); close!(dh)
    model = PlasticSolidModel(dh, J2Solid(200e3, 0.3, IsotropicHardening(300.0, 1000.0)))
    u = 0.01 .* sin.(0.37 .* (1:ndofs(dh)))                 # large enough to yield
    f1 = zeros(ndofs(dh)); SFE.internal_force!(f1, model, u)
    f2 = zeros(ndofs(dh))                                   # serial path, same states
    for cell in CellIterator(dh)
        fe, _ = SFE._element!(model, model.elements[cellid(cell)], cell, u; tangent = false)
        cd = celldofs(cell); for k in 1:model.nbf; f2[cd[k]] += fe[k]; end
    end
    @test f1 ≈ f2
    @test any(el -> any(st -> st.ε̄p > 0, el.pending), model.elements)
end
@testset "structured hex grid" begin
    xs = lines(10.0; h = 3.0, at = [4.0]); @test xs == [0.0, 2.0, 4.0, 7.0, 10.0]
    @test lines(1.0; h = 0.5) == [0.0, 0.5, 1.0] && lines(1.0; h = 10.0, at = [0.3, 1.0, 2.0]) == [0.0, 0.3, 1.0]
    @test lines(50.8; h = 3.0, at = [9.525])[end] == 50.8 && 9.525 in lines(50.8; h = 3.0, at = [9.525])
    # a 10 × 10 × 2 plate with a hole of radius 2 at its centre and a 4 × 4 wall of thickness 1 standing on it
    xs = lines(10.0; h = 1.0); zs = [0.0, 1.0, 2.0, 3.0, 4.0]
    keep(x, y, z) = z < 2 ? hypot(x - 5, y - 5) > 2 : (3 <= x <= 7 && 3 <= y <= 7 && !(4 <= x <= 6 && 4 <= y <= 6))
    g = structured_hex_grid(xs, xs, zs; keep)
    @test getncells(g) == 2 * (100 - 12) + 2 * 12
    @test all(c -> length(unique(c.nodes)) == 8, g.cells)
    @test length(g.nodes) == length(unique(n.x for n in g.nodes))
    under = [f for f in boundary_facets(g) if all(g.nodes[i].x[3] < 1e-9 for i in Ferrite.facets(g.cells[f[1]])[f[2]])]
    ids, n, A = surface_nodes(g; facets = under)
    @test sum(A) ≈ 100 - 12 && all(k -> n[k] ≈ Vec(0.0, 0.0, -1.0), eachindex(ids))   # underside: the plate less the hole cells
    @test_throws ArgumentError structured_hex_grid(xs, xs, zs; keep = (x, y, z) -> false)
end

end
