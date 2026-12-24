# --------------------------------------------------------------------------------------------
# Hexahedral meshes of bodies of revolution (bolts, studs, bars) and their boundary.
# --------------------------------------------------------------------------------------------

# Nodes of one cross-section layer at unit radius: a 4 × 4 core square whose boundary nodes sit on
# the rays at 0°, 30°, 45°, 60°, 90°, … (16 rays), surrounded by `nr` ring layers of 16 nodes out to
# radius 1 and `extra` further ring layers out to radius `rout`. Returns the points (in the plane)
# and the quads of the cells; the first 25 + 16 nr points and cells are the inner disc, so that a
# layer with and without the extra rings share their inner node numbering.
function _disc_layer(nr::Int, extra::Int, rout::Float64, a::Float64)
    c = a * [-1.0, -tan(π / 6), 0.0, tan(π / 6), 1.0]           # core grid lines
    pts = Vector{NTuple{2,Float64}}(); id = Dict{Tuple{Int,Int},Int}()
    for j in 1:5, i in 1:5
        push!(pts, (c[i], c[j])); id[(i, j)] = length(pts)
    end
    quads = NTuple{4,Int}[]
    for j in 1:4, i in 1:4
        push!(quads, (id[(i, j)], id[(i+1, j)], id[(i+1, j+1)], id[(i, j+1)]))
    end
    # core boundary counter-clockwise from (a, 0)
    ring0 = [id[(5, 3)], id[(5, 4)], id[(5, 5)], id[(4, 5)], id[(3, 5)], id[(2, 5)], id[(1, 5)], id[(1, 4)],
             id[(1, 3)], id[(1, 2)], id[(1, 1)], id[(2, 1)], id[(3, 1)], id[(4, 1)], id[(5, 1)], id[(5, 2)]]
    θ = [atan(pts[k][2], pts[k][1]) for k in ring0]
    ρ0 = [hypot(pts[k]...) for k in ring0]
    prev = ring0
    radii = vcat([ρ0 .+ (1 .- ρ0) .* (j / nr) for j in 1:nr], [fill(1 + (rout - 1) * j / extra, 16) for j in 1:extra])
    for r in radii
        cur = Int[]
        for k in 1:16
            push!(pts, (r[k] * cos(θ[k]), r[k] * sin(θ[k]))); push!(cur, length(pts))
        end
        for k in 1:16
            k2 = mod1(k + 1, 16)
            push!(quads, (prev[k], cur[k], cur[k2], prev[k2]))
        end
        prev = cur
    end
    return pts, quads
end

"""
    revolved_hex_grid(z, r; r_out = nothing, nr = 2, extra = 0, core = 0.45, lengths = Dict())

Hexahedral mesh of a body of revolution about the z axis: cross-section layers at the heights `z`
(increasing), the `k`-th scaled to the radius `r[k]`; a layer with `r_out[k] > 0` (the head of a
stud, a nut) also carries `extra` ring layers out to `r_out[k]`. Two consecutive layers are joined
by the cells of the node set they share: the disc, or the whole section when both have the outer
rings. Each disc has a 4 × 4 core square of half-width `core × r` and `nr` rings of 16 nodes.
Cell sets are not created; use [`boundary_facets`](@ref) and the node coordinates to select faces.
"""
function revolved_hex_grid(z::AbstractVector, r::AbstractVector; r_out = nothing, nr::Int = 2, extra::Int = 2, core = 0.45)
    nz = length(z); nz == length(r) || throw(ArgumentError("z and r must have the same length"))
    issorted(z) || throw(ArgumentError("z must be increasing"))
    ro = r_out === nothing ? zeros(nz) : r_out
    nodes = Ferrite.Node{3,Float64}[]; cells = Hexahedron[]
    layer_ids = Vector{Vector{Int}}(undef, nz); layer_quads = Vector{Vector{NTuple{4,Int}}}(undef, nz)
    for k in 1:nz
        full = ro[k] > r[k]
        pts, quads = _disc_layer(nr, full ? extra : 0, full ? ro[k] / r[k] : 1.0, core)
        ids = Int[]
        for p in pts
            push!(nodes, Ferrite.Node(Vec(r[k] * p[1], r[k] * p[2], float(z[k])))); push!(ids, length(nodes))
        end
        layer_ids[k] = ids; layer_quads[k] = quads
    end
    for k in 1:nz-1
        nq = min(length(layer_quads[k]), length(layer_quads[k+1]))
        a = layer_ids[k]; b = layer_ids[k+1]
        for q in 1:nq
            (i1, i2, i3, i4) = layer_quads[k][q]
            push!(cells, Hexahedron((a[i1], a[i2], a[i3], a[i4], b[i1], b[i2], b[i3], b[i4])))
        end
    end
    return Grid(cells, nodes)
end

"""
    headed_stud_grid(; r_shank, r_head, t_head, embed, above = 0.0, r_above = r_shank, h = 2.5,
                     nut = nothing, nr = 2, extra = 2, origin = (0, 0, 0))

Hexahedral mesh of a headed stud standing along z with the top of the head at `origin[3]`: head of
radius `r_head` and thickness `t_head` below it, shank of radius `r_shank` and length `embed` above
it (to the concrete surface), and a further `above` of radius `r_above` (reduced for a threaded
rod) ending at the loaded end. `nut = (z = ..., t = ..., r = ...)` adds a nut (or nut and washer)
of radius `r` and thickness `t` whose underside is `z` above the concrete surface, part of the
same body; its underside and top are free faces. `h` is the target layer height.
"""
function headed_stud_grid(; r_shank, r_head, t_head, embed, above = 0.0, r_above = r_shank, h = 2.5, nut = nothing,
                          nr::Int = 2, extra::Int = 2, origin = (0.0, 0.0, 0.0))
    seg(z0, z1) = range(z0, z1; length = max(2, round(Int, (z1 - z0) / h) + 1))
    zh = seg(-t_head, 0.0); zs = seg(0.0, embed)
    z = Float64[]; r = Float64[]; ro = Float64[]
    append!(z, zh); append!(r, fill(r_shank, length(zh))); append!(ro, fill(r_head, length(zh)))
    append!(z, zs[2:end]); append!(r, fill(r_shank, length(zs) - 1)); append!(ro, zeros(length(zs) - 1))
    if above > 0
        bands = nut === nothing ? [(embed, embed + above, 0.0)] :
                [(embed, embed + nut.z, 0.0), (embed + nut.z, embed + nut.z + nut.t, float(nut.r)), (embed + nut.z + nut.t, embed + above, 0.0)]
        for (z0, z1, rn) in bands
            z1 > z0 + 1e-9 || continue
            za = seg(z0, z1)
            append!(z, za[2:end]); append!(r, fill(r_above, length(za) - 1)); append!(ro, fill(rn, length(za) - 1))
            rn > 0 && (ro[end-length(za)+1] = rn)          # the nut's underside layer carries the rings too
        end
    end
    grid = revolved_hex_grid(z, r; r_out = ro, nr, extra)
    o = Vec(float.(origin)...)
    nodes = [Ferrite.Node(n.x + o) for n in grid.nodes]
    return Grid(grid.cells, nodes)
end

"""
    structured_hex_grid(xs, ys, zs; keep = (x, y, z) -> true)

Hexahedral mesh on the tensor grid of the sorted coordinate lines `xs`, `ys`, `zs`, keeping the
cells whose centre `(x, y, z)` satisfies `keep`: a plate with holes, a plate with the walls of an
upright on it (one body with shared nodes), a block with a slot. Nodes used by no kept cell are
dropped. Node coordinates are the grid lines, so put the faces of a wall or the edges of a plate
on the lines.
"""
function structured_hex_grid(xs::AbstractVector, ys::AbstractVector, zs::AbstractVector; keep = (x, y, z) -> true)
    nx, ny, nz = length(xs), length(ys), length(zs)
    (nx >= 2 && ny >= 2 && nz >= 2) || throw(ArgumentError("at least two lines in every direction"))
    (issorted(xs) && issorted(ys) && issorted(zs)) || throw(ArgumentError("the coordinate lines must be sorted"))
    id = zeros(Int, nx, ny, nz)
    nodes = Ferrite.Node{3,Float64}[]
    node(i, j, k) = (id[i, j, k] == 0 && (push!(nodes, Ferrite.Node((xs[i], ys[j], zs[k]))); id[i, j, k] = length(nodes)); id[i, j, k])
    cells = Hexahedron[]
    for k in 1:nz-1, j in 1:ny-1, i in 1:nx-1
        keep((xs[i] + xs[i+1]) / 2, (ys[j] + ys[j+1]) / 2, (zs[k] + zs[k+1]) / 2) || continue
        push!(cells, Hexahedron((node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
                                 node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1))))
    end
    isempty(cells) && throw(ArgumentError("no cell kept"))
    return Grid(cells, nodes)
end

"""
    lines(L; h, at = Float64[])

Coordinate lines from `0` to `L`: the values `at` and the ends, with the gaps between them filled
at a spacing of at most `h` (equal within each gap).
"""
function lines(L; h, at = Float64[])
    pts = sort!(unique!(vcat(0.0, float(L), Float64[a for a in at if 0 < a < L])))
    out = [pts[1]]
    for k in 2:length(pts)
        n = max(1, ceil(Int, (pts[k] - pts[k-1]) / h - 1e-9))
        append!(out, pts[k-1] .+ (pts[k] - pts[k-1]) .* (1:n-1) ./ n)
        push!(out, pts[k])                                   # the given values exactly, so faces can be selected on them
    end
    return out
end

"""
    boundary_facets(grid) -> Vector{FacetIndex}

The facets of the grid that belong to one cell only.
"""
function boundary_facets(grid::Grid)
    count = Dict{Vector{Int},Tuple{Int,Int}}()
    seen = Dict{Vector{Int},Int}()
    for (c, cell) in enumerate(grid.cells), (f, nodes) in enumerate(Ferrite.facets(cell))
        key = sort!(collect(nodes))
        seen[key] = get(seen, key, 0) + 1
        count[key] = (c, f)
    end
    return [FacetIndex(cf...) for (key, cf) in count if seen[key] == 1]
end

"""
    surface_nodes(grid; facets = boundary_facets(grid)) -> (nodes, normals, areas)

Outward unit normals and tributary areas of the nodes on the given boundary facets (quadrilateral
facets split in two triangles, each contributing a third of its area to its nodes; the normal is
the area-weighted average).
"""
function surface_nodes(grid::Grid; facets = boundary_facets(grid))
    nvec = Dict{Int,Vec{3,Float64}}(); area = Dict{Int,Float64}()
    for fi in facets
        cell = grid.cells[fi[1]]; nodes = Ferrite.facets(cell)[fi[2]]
        x = [grid.nodes[n].x for n in nodes]
        tris = length(x) == 4 ? ((1, 2, 3), (1, 3, 4)) : ((1, 2, 3),)
        for (a, b, c) in tris
            an = 0.5 * (x[b] - x[a]) × (x[c] - x[a])     # area-weighted outward normal
            for i in (a, b, c)
                nvec[nodes[i]] = get(nvec, nodes[i], zero(Vec{3,Float64})) + an / 3
                area[nodes[i]] = get(area, nodes[i], 0.0) + norm(an) / 3
            end
        end
    end
    ids = sort!(collect(keys(nvec)))
    return ids, [nvec[i] / max(norm(nvec[i]), 1e-300) for i in ids], [area[i] for i in ids]
end
