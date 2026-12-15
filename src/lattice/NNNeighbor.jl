# NNNeighbor.jl — nth-nearest-neighbor hopping for 2D TBHamiltonians: finds the
# nn-th neighbor shell from H.geometry and adds its bonds as exact shift MPOs, with
# uniform, direction-dependent or position-dependent amplitudes.
#
# Entry points:
#   add_hopping_2D!(H, f; Lx, Ly, nn=1, ...)  - f: scalar, f(dx,dy,fs,ts),
#                                                f(n), f(ix,iy),
#                                                f(n,dx,dy,fs,ts),
#                                                f(ix,iy,dx,dy,fs,ts)
#   get_shell_disps(H, nn; Lx, Ly)             - inspect canonical displacements
# Internals:
#   _shift_mpo               - kinetic MPO for displacement (dx, dy) (shift times a QTCI validity
#                              mask; no caller since 0.3, kept for its golden cases — the builders
#                              take the exact automaton shifts of lattice/automata.jl)
#   _nth_shell_disps         - canonical displacement vectors for the nn-th shell
#   _check_bravais_layout    - rejects geometries that are not Bravais in the cell index
#   _resolve_layer_selection - the `layer` keyword of add_hopping_2D! as a list of layers
#
# Depends on: core/MPOTools.jl (_mpo_cutoff), core/Utils.jl (build_shift_mpo, get_diagonal_mpo, postpend_op,
# prepend_layer_projector), core/TBSystem.jl (TBHamiltonian, _pos_sites,
# _invalidate_cache!), lattice/geometry.jl (_resolve_2d_geometry),
# lattice/masks2d.jl (_row_break_mpo) and lattice/hopping2d.jl (generate_kin_u/d).

# ============================================================
# 1. Low-level shift MPO
# ============================================================

"""
    _shift_mpo(dx, dy, ku, kd, Id, brk_xp, Nx; apkw=(; cutoff=1e-8, maxdim=100)) -> MPO

Kinetic MPO that shifts the quantics unit-cell index by `dx + dy*Nx`.

- Builds the full linear displacement directly with `build_shift_mpo`.
- A source-cell mask removes bonds whose destination would leave the finite
  `2^Lx × 2^Ly` grid, including row wrap-arounds.

`ku`, `kd`, `Id`, `brk_xp` must be pre-built from the same `pos_sites` for
backward compatibility with the old call signature; the shift-MPO path only
uses `Id` to recover the site indices.
"""
function _shift_mpo(dx::Int, dy::Int,
                    ku::MPO, kd::MPO, Id::MPO, brk_xp::MPO,
                    Nx::Int;
                    apkw = (; cutoff=1e-8, maxdim=100))
    dx == 0 && dy == 0 && return Id

    sites = [siteind(Id, n) for n in 1:length(Id)]
    L = length(sites)
    Lx = Int(round(log2(Nx)))
    Ly = L - Lx
    Ny = 1 << Ly
    q = dx + dy * Nx
    q == 0 && return Id

    # No cell has a valid destination: return zero MPO without calling QTCI
    # (QTCI fails on an all-zero function)
    (abs(dx) >= Nx || abs(dy) >= Ny) && return 0.0 * Id

    K = q > 0 ?
        build_shift_mpo(sites, q, false) :
        swapprime(dag(build_shift_mpo(sites, -q, false)), 0, 1)

    valid_source = get_diagonal_mpo(L, sites,
        i -> begin
            n = round(Int, i) - 1
            ix = n % Nx
            iy = div(n, Nx)
            0 <= ix + dx < Nx && 0 <= iy + dy < Ny ? 1.0 : 0.0
        end;
        type=Float64)
    return apply(K, valid_source; apkw...)
end


# ============================================================
# 2. Shell detection on a small reference patch
# ============================================================

"""
    _nth_shell_disps(H, n, Lx) -> Vector{NTuple{4,Int}}

Return the canonical set of displacement tuples `(dx, dy, from_s, to_s)`
for the n-th nearest-neighbor shell of `H`.

Lattice vectors `a1`, `a2` and sublattice offsets are extracted from three
anchor cells and used to build a `(2n+3)^2` reference patch analytically.
This avoids large atom-index queries and only assumes `Lx, Ly >= 1`.

Only one member of each Hermitian-conjugate pair is returned, filtered by:

    dx > 0  OR  (dx=0 AND dy>0)  OR  (dx=dy=0 AND from_s < to_s)
"""
function _nth_shell_disps(H::TBHamiltonian, n::Int, Lx::Int)
    @assert !isnothing(H.geometry) "H.geometry must be set for add_hopping_2D!"

    Nx    = 2^Lx
    n_sub = !has_aux(H, :sublattice) ? 1 : aux_dim(H, :sublattice)

    # Extract lattice vectors from three cheap anchor cells.
    # Atom indices used: 1..n_sub (cell 0,0), n_sub+1..2*n_sub (cell 1,0),
    # n_sub*Nx+1..n_sub*(Nx+1) (cell 0,1), valid for Lx,Ly >= 1.
    base   = [H.geometry(alpha)           for alpha in 1:n_sub]  # cell (0,0)
    xshift = [H.geometry(n_sub   + alpha) for alpha in 1:n_sub]  # cell (1,0)
    yshift = [H.geometry(n_sub*Nx + alpha) for alpha in 1:n_sub] # cell (0,1)
    a1 = xshift[1] - base[1]
    a2 = yshift[1] - base[1]
    _check_bravais_layout(H, base, a1, a2, n_sub, Nx, 2^(H.L - Lx))

    Np   = 2n + 3
    ix_c = n + 1
    iy_c = n + 1

    # Build (2n+3)^2 reference patch positions analytically
    pos = Dict{NTuple{3,Int}, Vector{Float64}}()
    for ix in 0:Np-1, iy in 0:Np-1, alpha in 1:n_sub
        pos[(ix, iy, alpha)] = base[alpha] + ix * a1 + iy * a2
    end

    # Find the n-th shell distance
    all_dists = Float64[]
    for ix_t in 0:Np-1, iy_t in 0:Np-1, alpha in 1:n_sub, beta in 1:n_sub
        push!(all_dists, norm(pos[(ix_t, iy_t, beta)] - pos[(ix_c, iy_c, alpha)]))
    end
    unique_dists = sort(unique(round.(all_dists; digits=6)))
    filter!(d -> d > 1e-10, unique_dists)
    n <= length(unique_dists) ||
        error("Reference patch too small: cannot resolve shell n=$n (found only $(length(unique_dists)) shells).")
    d_shell = unique_dists[n]
    atol    = 1e-4

    # Collect canonical displacement tuples
    seen  = Set{NTuple{4,Int}}()
    disps = NTuple{4,Int}[]

    for ix_t in 0:Np-1, iy_t in 0:Np-1, from_s in 1:n_sub, to_s in 1:n_sub
        abs(norm(pos[(ix_t, iy_t, to_s)] - pos[(ix_c, iy_c, from_s)]) - d_shell) < atol ||
            continue
        dx = ix_t - ix_c
        dy = iy_t - iy_c

        is_canonical = dx > 0 ||
                       (dx == 0 && dy > 0) ||
                       (dx == 0 && dy == 0 && from_s < to_s)
        is_canonical || continue

        key = (dx, dy, from_s, to_s)
        key in seen && continue
        push!(seen, key);  push!(disps, key)
    end

    isempty(disps) && error("No displacements found for shell n=$n; check H.geometry.")
    return disps
end

# The shells of _nth_shell_disps are one displacement (dx, dy) per bond type, applied to
# every cell, which is right only when H.geometry is a Bravais lattice in the cell index:
# atom α of cell (ix, iy) at base[α] + ix a1 + iy a2. Checked on the first 4 × 4 cells and
# the far corners. The brick layouts of "triangular_2d" (odd rows shifted by 1/2) and
# "hex_2d" are not: there the neighbours of a site depend on the parity of its row (and,
# for hex_2d, column), e.g. the nn = 1 partners in the next row of triangular_2d are at
# dx ∈ {-1, 0} from even rows and dx ∈ {0, 1} from odd ones, which no set of (dx, dy)
# shifts reproduces.
function _check_bravais_layout(H::TBHamiltonian, base, a1, a2, n_sub::Int, Nx::Int, Ny::Int;
                               atol = 1e-6)
    tol   = atol * max(1.0, norm(a1), norm(a2))
    cells = unique(vcat(vec([(ix, iy) for ix in 0:min(Nx - 1, 3), iy in 0:min(Ny - 1, 3)]),
                        [(Nx - 1, 0), (0, Ny - 1), (Nx - 1, Ny - 1)]))
    for (ix, iy) in cells, α in 1:n_sub
        r    = H.geometry(n_sub * (ix + iy * Nx) + α)
        want = base[α] + ix * a1 + iy * a2
        norm(r - want) <= tol && continue
        error("add_hopping_2D!/get_shell_disps: H.geometry is not a Bravais lattice in " *
              "the cell index (atom $α of cell (ix, iy) = ($ix, $iy) is at $(r), not at " *
              "r(0, 0) + ix a1 + iy a2 = $(want)). Its neighbour shells differ between " *
              "even and odd rows or columns (as on the brick layouts of \"triangular_2d\" " *
              "and \"hex_2d\"), which one shift per (dx, dy) cannot express. Use " *
              "\"triangular_bravais\" or the sublattice \"honeycomb\", or pass Bravais " *
              "positions as `geometry`.")
    end
    return nothing
end


# ============================================================
# 3. Public API: add_hopping_2D!
# ============================================================

"""
    add_hopping_2D!(H, f; Lx, Ly, nn=1, layer=nothing,
                    lattice=nothing, geometry=nothing,
                    maxdim=nothing, tol=nothing) -> H

Add the `nn`-th nearest-neighbor hopping to a 2D `TBHamiltonian`.

**Arguments**
- `f`: hopping amplitude.  Six forms are accepted:
  - **`Number`**: uniform amplitude for every bond in the shell.
  - **`f(dx, dy, from_s, to_s)`**: direction-dependent scalar; called once per
    canonical displacement.  The Hermitian conjugate uses `conj(f(...))`.
    Call `get_shell_disps(H, nn; Lx, Ly)` to see which tuples will be passed.
  - **`f(n)`**: spatially varying amplitude as a function of the 0-based unit-cell
    index `n = ix + iy*Nx`.  The modulation MPO is built once via QTCI.
  - **`f(ix, iy)`**: same but with explicit 0-based 2D coordinates.
  - **`f(n, dx, dy, from_s, to_s)`**: direction- and position-dependent; a
    separate modulation MPO is built per displacement via QTCI.
  - **`f(ix, iy, dx, dy, from_s, to_s)`**: same but with explicit 2D coordinates.

  For spatially varying forms the modulation MPO `V` (built via `get_diagonal_mpo`)
  is applied at the **destination** of the forward hop: forward term uses
  `apply(V, K_fwd)`, the Hermitian conjugate uses `apply(K_bwd, dag(V))`.
- `Lx`, `Ly`: qubit factorisation of `H.L` into x-bits and y-bits (required).
- `layer`: for layered Hamiltonians, `nothing` applies the hopping to every
  layer, an integer targets one layer, and a collection targets those layers.
- `lattice` / `geometry`: optional geometry hints for layered Hamiltonians whose
  `H.geometry` is not set. `lattice` may be `:square`, `:triangular`, or
  `:honeycomb`; `geometry` may be either a function `i -> r_i` or a coordinate
  matrix with one row per position site, or per atom when `H` has a sublattice factor.
- `nn`: neighbor shell index (1 = nearest, 2 = next-nearest, etc.).
- `tol`: the cutoff of the sum (an exact sum, truncated once), by default `max(1e-12/D, 1e-26)`, D
  the dimension of the whole site space (see "Large systems" in [`get_Hamiltonian`](@ref)).
- `maxdim`: a cap on the bond dimension of the sum, none by default (`nothing`; until 0.3 the
  default 50 cut a Hamiltonian of larger bond dimension).

**Compatibility**
Works on the 2D geometries whose `H.geometry` is a Bravais lattice in the cell index
(atom `α` of cell `(ix, iy)` at `r_α + ix a₁ + iy a₂`):
- No explicit sublattice (`square_2d`, `triangular_bravais`): hopping added directly
  as a position-space kinetic MPO.
- Explicit sublattice (`honeycomb`, `honeycomb_nnn`, `kagome`, `lieb`, `dice`):
  each displacement is augmented with the sublattice transition matrix via
  `postpend_op`.
The brick layouts of `triangular_2d` and `hex_2d` (also used by `lattice=:triangular`
and `:honeycomb` here) are an error: their shells differ between even and odd rows,
which one shift per displacement cannot express.

**Complexity**
Shell detection uses a reference patch of `(2nn+3)²` unit cells — O(nn²) work,
independent of system size. A scalar or direction-dependent amplitude gives the whole shell
as one exact carry automaton (lattice/automata.jl: open per-axis shifts, no row-break mask,
every bond kept at any size); a spatially varying one multiplies its QTCI modulation
(O(2^L) function evaluations) into the exact shift of each displacement.

```julia
H = get_Hamiltonian("honeycomb_nnn", (t=1.0, t2=0.0); L=8, Lx=4, Ly=4)
add_hopping_2D!(H, 0.1; Lx=4, Ly=4, nn=3)

# Spatially modulated (Gaussian envelope on unit-cell index):
Nx = 2^4
add_hopping_2D!(H, n -> 0.1 * exp(-((n % Nx - Nx/2)^2)/50); Lx=4, Ly=4, nn=1)
```
"""
function add_hopping_2D!(H::TBHamiltonian, f;
                          Lx::Int,
                          Ly::Int,
                          nn::Int     = 1,
                          layer       = nothing,
                          lattice     = nothing,
                          geometry    = nothing,
                          maxdim::Union{Nothing,Integer} = nothing,
                          tol::Union{Nothing,Real} = nothing,
                          boundary::Symbol = :open)
    _in_layout(H) && return _layout_add_hopping_2D!(H, f; Lx, Ly, nn, layer, lattice, geometry,
                                                      maxdim, tol, boundary)
    boundary === :open ||
        throw(ArgumentError("add_hopping_2D!: boundary = :$boundary needs per-axis shifts, " *
                            "in the anti-mirror layout (to_layout(H, :auto)); the binary " *
                            "order is open"))
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_hopping_2D!")
    mdkw = maxdim === nothing ? (;) : (; maxdim)     # no cap unless one is given
    if has_aux(H, :layer)
        (!has_aux(H, :spin) && !has_aux(H, :nambu)) ||
            error("Layered add_hopping_2D! currently supports layer/position/sublattice Hamiltonians only.")

        pos_s  = _pos_sites(H)
        geom   = _resolve_2d_geometry(H, lattice, geometry, Lx, Ly)
        layers = _resolve_layer_selection(_aux_index(H, :layer), layer)
        term_sites = !has_aux(H, :sublattice) ? pos_s : [pos_s; _aux_index(H, :sublattice)]
        zero_mpo = !has_aux(H, :sublattice) ?
            0.0 * MPO(pos_s, "Id") :
            0.0 * postpend_op(MPO(pos_s, "Id"), _aux_index(H, :sublattice),
                               Matrix{Float64}(I, aux_dim(H, :sublattice), aux_dim(H, :sublattice)))

        H_layered_term = nothing
        for ell in layers
            H_pos = TBHamiltonian(H; sites=term_sites, mpo=copy(zero_mpo),
                                  geometry=geom, scale=0.0, center=0.0,
                                  layer_s=nothing, aux_side=:post)
            add_hopping_2D!(H_pos, f;
                            Lx=Lx, Ly=Ly, nn=nn,
                            maxdim=maxdim, tol=tol)
            term = prepend_layer_projector(H_pos.mpo, _aux_index(H, :layer), ell)
            H_layered_term = H_layered_term === nothing ? term : _dsum(H_layered_term, term)
        end

        H.mpo = _sum_terms(H.mpo, H_layered_term; cutoff = cut, maxdim)
        _invalidate_cache!(H)
        return H
    end

    layer === nothing ||
        error("add_hopping_2D!: `layer` was provided but H.layer_s is not set.")

    if H.geometry === nothing && (lattice !== nothing || geometry !== nothing)
        H.geometry = _resolve_2d_geometry(H, lattice, geometry, Lx, Ly)
    end

    apkw   = (; cutoff=cut, mdkw...)
    n_sub  = !has_aux(H, :sublattice) ? 1 : aux_dim(H, :sublattice)
    pos_s  = _pos_sites(H)
    Nx     = 2^Lx
    L      = H.L
    # generate_kin_u's check that H is on the binary 2^L register (it rejects a projected
    # position space), kept from the shift-and-mask build this replaces
    L == length(pos_s) && H.N == 2^L ||
        throw(ArgumentError("add_hopping_2D! needs a Hamiltonian on the 2^L binary register"))

    # The exact shift by (dx, dy) on the position bits: a carry automaton per axis, open
    # (lattice/automata.jl). Until 0.3 a shift of the linear index times a row-break mask,
    # multiplied at the cutoff, which lost carry classes at large sizes.
    lay_pos = _rowmajor_layout(Lx, Ly)
    shift(dx, dy) = _automaton_mpo(pos_s, lay_pos, [Lx, Ly],
                                   [_aut_hop([dx, dy], 1.0; hermitian = false)])

    disps  = _nth_shell_disps(H, nn, Lx)

    Ny     = 2^Ly
    max_dx = maximum(abs(dx) for (dx, _, _, _) in disps)
    max_dy = maximum(abs(dy) for (_, dy, _, _) in disps)
    max_dx < Nx || error("nn=$nn shell requires dx up to $max_dx but Nx=$Nx. Use Lx >=$(ceil(Int, log2(max_dx+1))).")
    max_dy < Ny || error("nn=$nn shell requires dy up to $max_dy but Ny=$Ny. Use Ly >=$(ceil(Int, log2(max_dy+1))).")

    # Detect callable signature (most-specific first to avoid false positives)
    fkind = if f isa Number
        :scalar
    elseif applicable(f, 0, 0, 0, 0, 1, 1)  # f(ix, iy, dx, dy, fs, ts)
        :pos2d_dir
    elseif applicable(f, 0, 0, 0, 1, 1)     # f(n, dx, dy, fs, ts)
        :pos1d_dir
    elseif applicable(f, 0, 0, 1, 1)        # f(dx, dy, fs, ts)
        :dir
    elseif applicable(f, 0, 0)              # f(ix, iy)
        :pos2d
    elseif applicable(f, 0)                 # f(n)
        :pos1d
    else
        error("Cannot determine f signature for add_hopping_2D!.\n" *
              "Supported: Number, f(dx,dy,fs,ts), f(n), f(ix,iy),\n" *
              "           f(n,dx,dy,fs,ts), f(ix,iy,dx,dy,fs,ts)")
    end

    if fkind === :scalar || fkind === :dir
        # The whole shell as one exact carry automaton: amp · S(dx, dy) ⊗ |to⟩⟨from| per
        # canonical displacement, plus its Hermitian conjugate.
        terms = [_aut_hop([dx, dy], fkind === :scalar ? f : f(dx, dy, from_s, to_s);
                          op = n_sub > 1 ? (to_s, from_s) : nothing, nsub = n_sub)
                 for (dx, dy, from_s, to_s) in disps]
        # (complex with a sublattice index, real or complex as the amplitudes without one: the
        # element types of the former build, whose sublattice matrices were ComplexF64)
        new_term = n_sub > 1 ?
            _automaton_mpo(Index[pos_s; _aux_index(H, :sublattice)],
                           _rowmajor_layout(Lx, Ly; nsub = n_sub), [Lx, Ly], terms; real = false) :
            _automaton_mpo(pos_s, lay_pos, [Lx, Ly], terms)
        H.mpo = _sum_terms(H.mpo, new_term; cutoff = cut, maxdim)
        _invalidate_cache!(H)
        return H
    end

    # Build position-only modulation MPO once (shared across all displacements)
    # Note: get_diagonal_mpo evaluates f at Float64 grid points (from range(1,2^L;length=2^L));
    # convert to Int so user lambdas can safely use ix/iy as array indices.
    V_shared = if fkind === :pos1d
        get_diagonal_mpo(L, pos_s, i -> f(round(Int,i) - 1); type=ComplexF64)
    elseif fkind === :pos2d
        get_diagonal_mpo(L, pos_s, i -> (n = round(Int,i)-1; f(n % Nx, div(n, Nx))); type=ComplexF64)
    else
        nothing
    end

    new_term = nothing
    for (dx, dy, from_s, to_s) in disps
        # Scalar amplitude and per-displacement spatial modulation MPO
        amp, V = if fkind === :scalar
            f, nothing
        elseif fkind === :dir
            f(dx, dy, from_s, to_s), nothing
        elseif fkind === :pos1d || fkind === :pos2d
            one(ComplexF64), V_shared
        elseif fkind === :pos1d_dir
            one(ComplexF64),
            get_diagonal_mpo(L, pos_s,
                i -> f(round(Int,i)-1, dx, dy, from_s, to_s); type=ComplexF64)
        else  # :pos2d_dir
            one(ComplexF64),
            get_diagonal_mpo(L, pos_s,
                i -> (n = round(Int,i)-1; f(n % Nx, div(n, Nx), dx, dy, from_s, to_s));
                type=ComplexF64)
        end

        K_fwd = shift( dx,  dy)
        K_bwd = shift(-dx, -dy)

        # Apply spatial modulation: V evaluated at destination of forward hop
        K_fwd_m = V === nothing ? K_fwd : apply(V,     K_fwd; apkw...)
        K_bwd_m = V === nothing ? K_bwd : apply(K_bwd, dag(V); apkw...)

        fwd, bwd = if !has_aux(H, :sublattice)
            amp * K_fwd_m, conj(amp) * K_bwd_m
        else
            M_fwd = zeros(ComplexF64, n_sub, n_sub);  M_fwd[to_s,   from_s] = 1
            M_bwd = zeros(ComplexF64, n_sub, n_sub);  M_bwd[from_s, to_s  ] = 1
            amp       * postpend_op(K_fwd_m, _aux_index(H, :sublattice), M_fwd),
            conj(amp) * postpend_op(K_bwd_m, _aux_index(H, :sublattice), M_bwd)
        end

        pair     = _dsum(fwd, bwd)
        # shells accumulate by exact sums, each truncated at the rule (bounded bonds)
        new_term = new_term === nothing ? pair : _sum_terms(new_term, pair; cutoff = cut)
    end

    H.mpo = _sum_terms(H.mpo, new_term; cutoff = cut, maxdim)
    _invalidate_cache!(H)
    return H
end

function _resolve_layer_selection(layer_s::Index, layer)
    n_layers = dim(layer_s)
    layers = if layer === nothing
        collect(1:n_layers)
    elseif layer isa Integer
        [Int(layer)]
    else
        Int.(collect(layer))
    end
    all(l -> 1 <= l <= n_layers, layers) ||
        error("layer selection $layers is outside 1:$n_layers.")
    return layers
end


# ============================================================
# 4. Displacement inspector: get_shell_disps
# ============================================================

"""
    get_shell_disps(H, nn; Lx, Ly) -> Vector{NTuple{4,Int}}

Print and return the canonical displacement tuples `(dx, dy, from_s, to_s)`
for the `nn`-th nearest-neighbor shell of `H`.

Use this before writing a direction-dependent amplitude function for
`add_hopping_2D!` to see exactly which tuples `f(dx, dy, from_s, to_s)`
will be called with.  The Hermitian-conjugate bond `(-dx, -dy, to_s, from_s)`
is handled automatically and is not listed here.

```julia
H = get_Hamiltonian("honeycomb", (t=1.0,); L=4, Lx=2, Ly=2)
get_shell_disps(H, 1; Lx=2, Ly=2)
# nn=1 shell: 3 canonical bond type(s)  [Nx=4, Ny=4]
#   #   dx  dy  from_s ->to_s
#   1     0    0       1 ->2
#   2     1    0       2 ->1
#   3     0    1       2 ->1

add_hopping_2D!(H, (dx, dy, fs, ts) -> dx == 0 && dy == 0 ? 1.2 : 0.9;
                Lx=2, Ly=2, nn=1)
```
"""
function get_shell_disps(H::TBHamiltonian, nn::Int; Lx::Int, Ly::Int)
    disps = _nth_shell_disps(H, nn, Lx)
    Nx    = 2^Lx
    Ny    = 2^Ly
    n_sub = !has_aux(H, :sublattice) ? 1 : aux_dim(H, :sublattice)

    println("nn=$nn shell: $(length(disps)) canonical bond type(s)  [Nx=$Nx, Ny=$Ny]")
    if n_sub > 1
        println("  #   dx  dy  from_s ->to_s")
    else
        println("  #   dx  dy")
    end
    for (k, (dx, dy, fs, ts)) in enumerate(disps)
        warn_x = abs(dx) >= Nx ? "  ->|dx| >=Nx, system too small" : ""
        warn_y = abs(dy) >= Ny ? "  ->|dy| >=Ny, system too small" : ""
        if n_sub > 1
            println("  $k  $(lpad(dx,4)) $(lpad(dy,4))      $fs ->$ts$warn_x$warn_y")
        else
            println("  $k  $(lpad(dx,4)) $(lpad(dy,4))$warn_x$warn_y")
        end
    end
    return disps
end



