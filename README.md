# SolidFiniteElement.jl

Three-dimensional solid finite elements with J2 metal plasticity on a Ferrite.jl mesh: the solid
companion of TriShellFiniteElement.jl and QuadShellFiniteElement.jl, for anchors, bolts, thick
plates and steel embedded in concrete (with LDPM.jl through a bond package).

- Any 3D Ferrite cell: 8-node hexahedra, 4-node tetrahedra, quadratic tetrahedra and hexahedra;
  Gauss quadrature; B-bar (mean dilatation) treatment of the volumetric strain on low-order cells.
- Material `J2Solid(E, ν, IsotropicHardening(...))`: linear elastic, von Mises yield, piecewise
  linear isotropic hardening (ABAQUS `*PLASTIC` convention, the same curve as the shell packages),
  radial return with the consistent tangent. `J2Solid(E, ν)` is elastic.
- `PlasticSolidModel(dh, mat; qr_order, bbar, density)` with the shell-package interface
  `assemble_internal!(K, f, model, u)`, `commit!`, `restore!`, `element_results`, `lumped_mass`,
  and the shared `solve_nonlinear(model, ch; ...)` incremental solver.
- Explicit stepping: `internal_force!`, `critical_timestep`, `ExplicitSolid(model; dt)` (mass
  scaling to a target step), `prescribe!`, `fix!`, `reaction`, `step!`, `kinetic_energy`.

Small strain, small rotation. Units are whatever the mesh and material use (N, mm, s, MPa,
tonne/mm³ in the anchor work).

```julia
using SolidFiniteElement, Ferrite
grid = generate_grid(Hexahedron, (4, 4, 40), Vec(0.0, 0.0, 0.0), Vec(16.0, 16.0, 160.0))
dh = DofHandler(grid); add!(dh, :u, Lagrange{RefHexahedron,1}()^3); close!(dh)
mat = J2Solid(200e3, 0.3, IsotropicHardening(586.0, 2600.0))
model = PlasticSolidModel(dh, mat)
ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> zero(Vec{3}), [1, 2, 3]))
add!(ch, Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> 2.0t, 3))
close!(ch)
top = node_dofs(dh)[3, findall(n -> n.x[3] > 160 - 1e-9, grid.nodes)]
r = solve_nonlinear(model, ch; reaction_dofs = top, Δt = 0.02)
r.P   # tension force history
```

Tests: material (consistent tangent, closed-form pure shear), distorted-mesh patch test, bar in
tension against the hardening curve, Timoshenko cantilever, explicit bar.
