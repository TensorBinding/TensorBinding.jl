# TJunction.jl — T/Y-junction Hamiltonians via a spin-1 (dim-3) chain-label index:
# three 1D chains meeting at a common site, and a triangular lattice of such
# junctions, each returned as a TBHamiltonian with the index as its sublattice factor.
#
# Entry points: add_tjunction!, tjunction_hamiltonian,
#   tjunction_lattice_hamiltonian, tjunction_index; _is_tjunction (the check of the
#   grid LDOS maps in solvers/kpm/ldos.jl and gpu/kpm.jl).
#
# Depends on: core/Utils.jl (postpend_op, prepend_op), core/MPOTools.jl
# (_site_projector_mpo, _sum_terms, _dsum), core/Hamiltonian.jl (kinetic_1d_nn), core/TBSystem.jl
# (TBHamiltonian, get_Hamiltonian, _pos_sites, _invalidate_cache!),
# lattice/geometry.jl (tjunction_positions) and lattice/automata.jl (_automaton_mpo, _aut_hop,
# _rowmajor_layout: the exact inter-cell shifts since 0.3; up to then NNNeighbor.jl's _shift_mpo).
#
# A T-junction (Y-junction) connects three 1D chains at a common site.
# The spin-1 index (dim-3) postpended to the MPO labels the branch:
#   state 1 ↔ |-1⟩ branch
#   state 2 ↔ | 0⟩ branch
#   state 3 ↔ |+1⟩ branch
#
# All three branches share the same intra-chain Hamiltonian.  The junction
# coupling is a 3×3 operator acting at a designated junction site.
#
# Site ordering after add_tjunction!:
#   [pos_qubits..., tj_s]    (tj_s = Index(3, "TJunction"))
#
# Atom index convention for H.geometry after add_tjunction! (matches kagome —
# branch-fast; tjunction_lattice_hamiltonian has its own, in its geometry step):
#   combined 1-indexed atom i:
#     n = (i-1) ÷ 3   (0-indexed chain position, 0…N-1)
#     s = (i-1) % 3 + 1   (branch: 1=|-1⟩, 2=|0⟩, 3=|+1⟩)
#   Total atoms: 3*N where N = 2^L.


# ============================================================
# 1. TJunction site index
# ============================================================

"""
    tjunction_index() -> Index

Create a dim-3 Index tagged "TJunction" for a Y/T-junction of three chains.
States: 1 = branch |-1⟩, 2 = branch |0⟩, 3 = branch |+1⟩.
"""
tjunction_index() = Index(3, "TJunction")

# A T-junction Hamiltonian (add_tjunction!, tjunction_hamiltonian,
# tjunction_lattice_hamiltonian): chains drawn in 2D, whose position register is not a
# row-major 2^Lx × 2^Ly grid, so grid, window, box and block LDOS maps do not apply. Its
# junction index is a site of its own (a fused factor has none: not a T-junction).
function _is_tjunction(H)
    s = _reg_own(getfield(H, :aux), :sublattice)
    return s !== nothing && hastags(s, "TJunction")
end


# ============================================================
# 2. add_tjunction! — in-place extension of an existing TBHamiltonian
# ============================================================

"""
    add_tjunction!(H, t_j; junction_site=0, coupling=nothing,
                   cutoff=nothing, maxdim=200) -> H

Extend a 1D `TBHamiltonian` to a T/Y-junction by postpending a dim-3
"TJunction" index.  The three states |1⟩≡|-1⟩, |2⟩≡|0⟩, |3⟩≡|+1⟩ label
three identical branches; all share the same intra-chain Hamiltonian.

A junction coupling is added at `junction_site` (0-indexed):

    H_TJ = I₃ ⊗ H_chain  +  J(t_j) ⊗ |junction_site⟩⟨junction_site|

The default 3×3 coupling matrix is the symmetric Y-junction:

    J = t_j * [0 1 1 ; 1 0 1 ; 1 1 0]

Pass a custom 3×3 matrix via `coupling` to override (e.g., for a linear
T-junction where only two of the three branches are mutually coupled).

**Requirements**: `H` must have no existing auxiliary indices
(spin, Nambu, layer, sublattice).

**Geometry**: `H.geometry` is set to a 2D Y-junction layout with the three
branches radiating at 0°, 120°, 240° from the origin (junction site).
See `tjunction_positions` for the atom index convention.

After the call, the sublattice factor of `H` holds the TJunction index and
`H.aux_side = :post`.  All caches are invalidated.

`cutoff` is the relative cutoff of the sum (an exact sum, truncated once). The default is
`max(1e-12/D, 1e-26)`, D = 3·2^L
(see "Large systems" in [`get_Hamiltonian`](@ref)), and at most a tenth of the junction's
share of `‖H‖²`: the junction is a single-site term weighing `≈ (t_j/t)²/2^L`, and up to
v0.2.0 the fixed `1e-8` removed a weak one entirely (`t_j = 0.02 t` at L = 16), leaving
three decoupled chains.

Examples
--------
```julia
H = get_Hamiltonian("chain_1d", 1.0; L=8)

# Symmetric Y-junction at the left end (site 0)
add_tjunction!(H, 0.5)

# Junction at the right end (site N-1)
H2 = get_Hamiltonian("chain_1d", 1.0; L=8)
add_tjunction!(H2, 0.5; junction_site=H2.N - 1)

# Linear T-junction: branch 1 ↔ 2 and 2 ↔ 3, but not 1 ↔ 3
H3 = get_Hamiltonian("chain_1d", 1.0; L=8)
add_tjunction!(H3, 0.5; coupling=[0 1 0; 1 0 1; 0 1 0])
```
"""
function add_tjunction!(H::TBHamiltonian, t_j;
                        junction_site::Int = 0,
                        coupling           = nothing,
                        cutoff::Union{Nothing,Real} = nothing,
                        maxdim::Int        = 200)
    _require_binary_site_order(H, "add_tjunction!")
    # the default max(1e-12/D, 1e-26), D the dimension of the 3-branch site space (core/
    # MPOTools.jl §7); capped below by the junction's weight once the term is built
    cut = _term_cutoff(cutoff, 3 * _site_space_dim(H.sites), "add_tjunction!"; keyword="cutoff")
    !has_aux(H, :sublattice) && !has_aux(H, :layer) &&
        !has_aux(H, :spin)   && !has_aux(H, :nambu) ||
        error("add_tjunction! requires H with no existing auxiliary indices " *
              "(spin, Nambu, layer, or sublattice).")

    0 <= junction_site < H.N ||
        error("junction_site=$junction_site is out of range [0, $(H.N-1)].")

    pos_s = _pos_sites(H)   # all L position-qubit indices
    tj_s  = tjunction_index()

    # --- Intra-chain: three identical copies of H via I₃ ----------------------
    H_intra = postpend_op(H.mpo, tj_s, Matrix{Float64}(I, 3, 3))

    # --- Junction coupling: J_mat ⊗ |junction_site><junction_site| ------------
    P_junc = _site_projector_mpo(H.L, pos_s, junction_site)
    J_mat  = isnothing(coupling) ?
             t_j * [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0] :
             coupling
    H_junc = postpend_op(P_junc, tj_s, J_mat)
    # The junction P ⊗ J is a single-site term of weight ‖H_junc‖²/‖H‖² ≈ (t_j/t)²/2^L,
    # its own singular vector: a relative cutoff above that removed it and left three
    # decoupled chains (t_j = 0.02 at L = 16 with 1e-8, t_j ≤ 0.18 t at L ≥ 22 with
    # 0.1/D). The default stays a tenth below it.
    # (t_j = 0 or a zero coupling matrix: no junction to keep, so no cap)
    if cutoff === nothing
        wj, wi = real(inner(H_junc, H_junc)), real(inner(H_intra, H_intra))
        wj > 0 && (cut = min(cut, 0.1 * wj / (wi + wj)))
    end

    # --- Geometry: 2D Y-junction, branches at 0°, 120°, 240° -----------------
    # Atom index convention (branch-fast):
    #   i (1-indexed) → n = (i-1)÷3 (chain pos, 0-indexed), s = (i-1)%3+1 (branch)
    #   position: d = n - junction_site (signed distance from junction along branch)
    rs = tjunction_positions(H.N, junction_site)
    H.geometry = let m = rs; i -> m[i, :]; end

    # --- Assemble and update struct -------------------------------------------
    H.mpo          = _sum_terms(H_intra, H_junc; cutoff = cut, maxdim)
    H.sites        = [pos_s; tj_s]
    _set_aux_index!(H, :sublattice, tj_s)
    H.aux_side     = :post
    _invalidate_cache!(H)
    return H
end


# ============================================================
# 3. tjunction_hamiltonian — standalone constructor
# ============================================================

"""
    tjunction_hamiltonian(L, t, t_j; junction_site=0, coupling=nothing,
                          boundary=:open, cutoff=nothing, maxdim=200)
        -> TBHamiltonian

Build a T/Y-junction Hamiltonian: three identical 1D nearest-neighbour chains
with hopping amplitude `t` meeting at a common junction site.

**Encoding** (`L+1` sites total):
- Sites 1…L : `L` position qubits (chain length = `2^L` per branch)
- Site  L+1 : dim-3 "TJunction" index (postpended), the sublattice factor (`aux_index(H, :sublattice)`)

**Chain-label states** (the values of the sublattice factor):
  1 ↔ branch |-1⟩,  2 ↔ branch |0⟩,  3 ↔ branch |+1⟩

**Geometry** (`H.geometry`): 2D Y-junction with branches at 0°, 120°, 240°
from the junction site (placed at the origin).  See `tjunction_positions`.

**Arguments**
- `L`            : number of position qubits (chain length = `2^L` per branch)
- `t`            : intra-chain NN hopping amplitude
- `t_j`          : junction coupling amplitude

**Keyword arguments**
- `junction_site` : 0-indexed site where the chains meet (default `0`, left end)
- `coupling`      : custom 3×3 coupling matrix (default: symmetric Y-junction
                    `t_j * [0 1 1; 1 0 1; 1 1 0]`)
- `boundary`      : `:open` (default) or `:periodic` for the intra-chain hoppings
- `cutoff`        : MPO truncation cutoff, by default that of [`add_tjunction!`](@ref)
                    (`max(1e-12/D, 1e-26)`, D = 3·2^L, kept below the junction's weight)
- `maxdim`        : maximum MPO bond dimension

Examples
--------
```julia
# Symmetric Y-junction, junction at left end (site 0)
H = tjunction_hamiltonian(8, 1.0, 0.5)

# Junction at the right end (site 2^L - 1)
H = tjunction_hamiltonian(8, 1.0, 0.5; junction_site=255)

# Linear T-junction (branches 1↔2 and 2↔3 only)
H = tjunction_hamiltonian(8, 1.0, 0.5; coupling=[0 1 0; 1 0 1; 0 1 0])
```
"""
function tjunction_hamiltonian(L::Int, t::Number, t_j::Number;
                                junction_site::Int = 0,
                                coupling           = nothing,
                                boundary::Symbol   = :open,
                                cutoff::Union{Nothing,Real} = nothing,
                                maxdim::Int        = 200)
    H = get_Hamiltonian("chain_1d", t; L=L, boundary=boundary, layout=:binary)
    add_tjunction!(H, t_j;
                   junction_site = junction_site,
                   coupling      = coupling,
                   cutoff        = cutoff,
                   maxdim        = maxdim)
    # Rough spectral scale: chain bandwidth + junction contribution
    j_scale = isnothing(coupling) ? abs(t_j) : maximum(abs.(coupling))
    H.scale = 2.5 * abs(t) + 2.0 * j_scale
    return H
end


# ============================================================
# 4. tjunction_lattice_hamiltonian — triangular lattice of T-junctions
# ============================================================

"""
    tjunction_lattice_hamiltonian(Lx, Ly, L, t, t_j, t_inter;
                                   junction_site=0, coupling=nothing,
                                   boundary=:open, cutoff=nothing, maxdim=200)
        -> TBHamiltonian

Build a triangular lattice of T/Y-junctions with `2^Lx × 2^Ly` unit cells,
where each unit cell is a T-junction with three arms of `2^L` sites.

**Site ordering** (`Lx + Ly + L + 1` sites total):
- Sites 1..Ly          : iy bits of the triangular lattice (MSB first)
- Sites Ly+1..Ly+Lx    : ix bits of the triangular lattice (MSB first)
- Sites Ly+Lx+1..Ly+Lx+L : chain position qubits within each arm (MSB first)
- Site  Ly+Lx+L+1      : dim-3 TJunction sublattice index (branch 1/2/3)

**Hamiltonian structure:**
1. *Intra-arm*: nearest-neighbor hopping `t` along each chain.
2. *Junction coupling*: `t_j * [0 1 1; 1 0 1; 1 1 0]` at `junction_site`
   (acts on the branch index at the shared chain site).
3. *Inter-cell*: hopping `t_inter` between the far end (`2^L - 1`) of one arm
   and the far end of the appropriate arm in the adjacent unit cell:
   - x-shift    (-1)  : arm 1 (330°) ↔ arm 3 (210°)
   - y-shift    (+Nx) : arm 3 (210°) ↔ arm 2 (90°)
   - diagonal (+Nx-1) : arm 2 (90°)  ↔ arm 1 (330°)

**Arguments**
- `Lx`, `Ly`   : log₂ of unit cell count along x and y
- `L`          : log₂ of sites per arm
- `t`          : intra-arm NN hopping amplitude (a complex `t` hops away from site 0 of the
                 arm, `conj(t)` towards it; 0.3.2)
- `t_j`        : junction coupling amplitude
- `t_inter`    : inter-unit-cell hopping amplitude at arm ends

**Keyword arguments**
- `junction_site` : 0-indexed junction position within each arm (default `0`)
- `coupling`      : custom 3×3 coupling matrix (overrides `t_j` default)
- `boundary`      : `:open` or `:periodic` for intra-arm hopping
- `cutoff`, `maxdim` : MPO truncation parameters: the parts are summed exactly and truncated
                      once, by default at `max(1e-12/D, 1e-26)`, D = 3·2^(Lx+Ly+L) (core/
                      MPOTools.jl §7; `1e-8` up to 0.2)

In the binary layout the sublattice factor (dim 3, `aux_index(H, :sublattice)`) holds the
TJunction index, the last site (`H.aux_side = :post`).
`H.L = Lx + Ly + L`, `H.N = 2^(Lx+Ly) * 2^L` (unit_cells × arm_length).

Examples
--------
```julia
# 4×4 triangular lattice of T-junctions, arms of length 8
H = tjunction_lattice_hamiltonian(2, 2, 3, 1.0, 0.5, 0.8)

# Weaker inter-cell coupling
H = tjunction_lattice_hamiltonian(2, 2, 3, 1.0, 0.5, 0.3; junction_site=0)
```
"""
function tjunction_lattice_hamiltonian(Lx::Int, Ly::Int, L::Int,
                                        t::Number, t_j::Number, t_inter::Number;
                                        junction_site::Int = 0,
                                        coupling           = nothing,
                                        boundary::Symbol   = :open,
                                        cutoff::Union{Nothing,Real} = nothing,
                                        maxdim::Int        = 200)
    Nx     = 2^Lx
    Llat   = Lx + Ly
    Nchain = 2^L
    Nlat   = 2^Llat
    # the rule of the term sums on the whole site space (core/MPOTools.jl §7), or a given
    # cutoff (used as given, also for the products)
    cut = _term_cutoff(cutoff, 3 * 2.0^(Llat + L), "tjunction_lattice_hamiltonian"; keyword = "cutoff")

    # site indices: [iy_bits(Ly)..., ix_bits(Lx)..., chain(L)..., tj_s]
    lat_sites   = siteinds("Qubit", Llat)
    chain_sites = siteinds("Qubit", L)
    tj_s        = tjunction_index()
    all_sites   = [lat_sites; chain_sites; tj_s]

    I2   = Float64[1 0; 0 1]
    I3   = Matrix{Float64}(I, 3, 3)
    apkw = (; cutoff=cut, maxdim=maxdim)

    # extend MPO on chain_sites to [lat_sites..., chain_sites] via prepend
    extend_chain(m) = (for ls in reverse(lat_sites); m = prepend_op(m, ls, I2); end; m)

    # extend MPO on lat_sites to [lat_sites..., chain_sites] via postpend
    extend_lat(m)   = (for cs in chain_sites;        m = postpend_op(m, cs, I2); end; m)

    # ── 1. Intra-arm hopping: I_lat ⊗ H_chain(t) ⊗ I_3 ──────────────────────
    H_chain     = _chain_hop_mpo(t, L, chain_sites; boundary=boundary)
    H_chain_ext = postpend_op(extend_chain(H_chain), tj_s, I3)

    # ── 2. Junction coupling: I_lat ⊗ P_junc ⊗ J_mat ────────────────────────
    P_junc = _site_projector_mpo(L, chain_sites, junction_site)
    J_mat  = isnothing(coupling) ?
             t_j * [0.0 1.0 1.0; 1.0 0.0 1.0; 1.0 1.0 0.0] :
             coupling
    H_junc_ext = postpend_op(extend_chain(P_junc), tj_s, J_mat)

    # ── 3. Inter-cell coupling: t_inter * K_d ⊗ P_end ⊗ |s><s| ─────────────
    # End-of-arm projector extended to [lat..., chain]
    P_end_lc = extend_chain(_site_projector_mpo(L, chain_sites, Nchain - 1))

    # The six inter-cell shifts on lat_sites, (ix, iy) → (ix + dx, iy + dy): exact open shifts,
    # one carry automaton per axis on the row-major register (lattice/automata.jl), as
    # add_hopping_2D! builds them since 0.3. Up to 0.3 a shift of the linear index times a
    # QTCI validity mask (_shift_mpo), whose random misses left one-directional wrap-around
    # bonds: a non-Hermitian H in 6 of 9 builds on 2^6 to 2^10 cells per side.
    lay_lat = _rowmajor_layout(Lx, Ly)
    lat_shift(dx, dy) = _automaton_mpo(lat_sites, lay_lat, [Lx, Ly],
                                       [_aut_hop([dx, dy], 1.0; hermitian = false)])
    K1, K2, K3 = lat_shift(-1, 0), lat_shift(0, 1), lat_shift(-1, 1)
    D1, D2, D3 = lat_shift(1, 0), lat_shift(0, -1), lat_shift(1, -1)

    # inter_hop: forward hop is K_f ⊗ P_end ⊗ |arm_dst><arm_src|; h.c. uses K_b
    function inter_hop(Kf, Kb, arm_dst, arm_src)
        KPf = apply(extend_lat(Kf), P_end_lc; apkw...)
        KPb = apply(extend_lat(Kb), P_end_lc; apkw...)
        H_f = t_inter        * postpend_op(KPf, tj_s, arm_dst, arm_src)
        H_b = conj(t_inter)  * postpend_op(KPb, tj_s, arm_src, arm_dst)
        return _dsum(H_f, H_b)
    end

    # ── 4. Assembly ───────────────────────────────────────────────────────────
    # Inter-cell bond assignment (arm angles 330°, 90°, 210°):
    #   x-shift    (-1)   : arm 3 (210°) [src] → arm 1 (330°) [dst at ix-1]
    #   y-shift    (+Nx)  : arm 2 (90°)  [src] → arm 3 (210°) [dst at iy+1]
    #   diagonal (+Nx-1)  : arm 2 (90°)  [src] → arm 1 (330°) [dst at ix-1,iy+1]
    H_total = _sum_terms((H_chain_ext, H_junc_ext,
                        inter_hop(K1, D1, 1, 3),
                        inter_hop(K2, D2, 3, 2),
                        inter_hop(K3, D3, 1, 2))...; cutoff = cut, maxdim)

    # ── 5. Geometry ───────────────────────────────────────────────────────────
    # ITensors column-major ordering (tj_s fastest, then chain LSB, ..., lat LSB, ...):
    #   k = i - 1
    #   tj_idx  = k % 3                     (0,1,2 → branch 1,2,3)
    #   chain_n = (k ÷ 3) % Nchain         (0-indexed chain position)
    #   lat_n   = k ÷ (3 * Nchain)         (= ix + iy * Nx, 0-indexed unit cell)
    #
    # Unit cell on triangular Bravais lattice (a1=(1,0), a2=(1/2,√3/2)):
    #   r_cell = [ix + iy*0.5, iy*√3/2]
    # Arm at angle θ = tj_idx * 2π/3, scaled so arm end ≈ 0.45 lattice units from cell:
    arm_scale = 0.45 / max(1, Nchain - 1 - junction_site)
    sq3_2     = sqrt(3) / 2

    rs = Matrix{Float64}(undef, 3 * Nchain * Nlat, 2)
    for i in 1:(3 * Nchain * Nlat)
        k        = i - 1
        tj_idx   = k % 3
        chain_n  = (k ÷ 3) % Nchain
        lat_n    = k ÷ (3 * Nchain)
        ix       = lat_n % Nx
        iy       = lat_n ÷ Nx
        θ        = [330.0, 90.0, 210.0][tj_idx + 1] * π / 180.0
        d        = (Float64(chain_n - junction_site) + 0.5) * arm_scale
        rs[i, :] = [ix + iy * 0.5, iy * sq3_2] + d * [cos(θ), sin(θ)]
    end

    j_scale = isnothing(coupling) ? abs(t_j) : maximum(abs.(coupling))
    scale   = 2.5 * abs(t) + 2.0 * j_scale + 2.0 * abs(t_inter)

    geom = let m = rs; i -> m[i, :]; end
    return TBHamiltonian(; L=Llat + L, N=Nlat * Nchain, sites=all_sites, mpo=H_total,
                         geometry=geom, scale, sublattice_s=tj_s, aux_side=:post)
end
