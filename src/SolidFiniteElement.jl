module SolidFiniteElement

# Solid (continuum) finite elements with metal plasticity, the companion of
# TriShellFiniteElement.jl and QuadShellFiniteElement.jl for three-dimensional bodies:
# anchors, bolts, plates too thick for a shell, and steel embedded in concrete.
#
# The element is any three-dimensional Ferrite cell (8-node hexahedra, 10-node tetrahedra, ...)
# with the displacement interpolated by the cell's own Lagrange functions and integrated with
# Gauss quadrature. The material is linear elastic – J2 (von Mises) plastic with a piecewise
# linear isotropic hardening curve, integrated by the radial return with the algorithmically
# consistent tangent (Simo & Hughes 1998, Box 3.2). Low-order elements use the B-bar (mean
# dilatation) treatment of the volumetric strain (Hughes 1980), which removes the volumetric
# locking of nearly incompressible plastic flow. Small strains, small rotations.
#
# The model offers the same interface as the shell packages (`assemble_internal!`, `commit!`,
# `restore!`, `element_results`, `lumped_mass`, `solve_nonlinear`), so it plugs into RunMyFEA
# and FastFEASolver the same way, plus `internal_force!` and `ExplicitSolid` for explicit
# (central difference) time stepping.

using Ferrite, LinearAlgebra, SparseArrays, Tensors

export IsotropicHardening, yield_stress, J2Solid, PointState, return_mapping, von_mises
export PlasticSolidModel, assemble_internal!, internal_force!, commit!, restore!, element_results,
       lumped_mass, node_dofs, solve_nonlinear
export ExplicitSolid, step!
# critical_timestep, fix!, prescribe!, reaction and kinetic_energy are not exported: LDPM.jl uses the
# same names for its lattice, and SteelConcreteBond.jl extends LDPM's to the solid.
export revolved_hex_grid, headed_stud_grid, structured_hex_grid, lines, boundary_facets, surface_nodes

include("plasticity.jl")
include("nonlinear.jl")
include("solver.jl")
include("explicit.jl")
include("grids.jl")

end
