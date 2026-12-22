# sublattice.jl — lattices with an explicit sublattice index (kagome, Lieb,
# honeycomb, honeycomb NNN, dice/T3, SSH chain): the *_hamiltonian builders,
# each returning a TBHamiltonian with the sublattice site postpended
# (the sublattice factor, H.aux_side = :post). get_Hamiltonian("kagome", ...) and the
# other sublattice geometry names call them; the matching *_positions tables
# live in lattice/geometry.jl.
#
# Entry points: kagome_hamiltonian, lieb_hamiltonian,
#   honeycomb_sublattice_hamiltonian, honeycomb_nnn_hamiltonian,
#   dice_hamiltonian, ssh_sublattice_hamiltonian.
# Internals: _sublattice_automaton (the builders' common body) and _hermitian_intra (the
#   intra-cell matrix for complex amplitudes).
#
# Depends on: lattice/automata.jl (_automaton_mpo and the term lists of its §7) and
# core/TBSystem.jl (TBHamiltonian).
#
# Every builder is an exact carry automaton: the intra-cell matrix and one hop per bond
# type, summed exactly and minimised to the operator Schmidt ranks, so no row break or bond
# is lost at any size. Until v0.2.2 they summed shift MPOs times row masks, each partial sum
# compressed at `cutoff`, which lost the row breaks at 2^14 × 2^14 cells (see the
# CHANGELOG). A `cutoff` or `maxdim` given explicitly truncates the exact MPO.
#
# Every builder takes `layout = :auto` (the default since 0.3), `:binary`, `:chain` or `:antimirror`: in
# 2D `:auto`/`:antimirror` builds the same automaton natively in the anti-mirror digit order
# (y bits most significant first, the sublattice site, x bits least significant first).
#
# Split from the former lattice/2Dlattice_tk.jl.

# ============================================================
# 1. Shared pieces of the builders
# ============================================================

"""
    _sublattice_automaton(Lx, Ly, n_sub, tag, terms; cutoff, maxdim, scale, periodic=false,
                          real=:auto, layout=:binary, pos_sites=nothing, fname) -> TBHamiltonian

The TBHamiltonian of a multi-atom builder: the exact carry automaton of `terms`
(lattice/automata.jl, §7) on `Lx + Ly` new position qubits (row-major, `n = ix + iy·2^Lx`)
and a dimension-`n_sub` sublattice index tagged `tag`, postpended (`aux_side = :post`). Terms
with one displacement are a chain of `Lx` bits (`Ly = 0`). A `cutoff` given explicitly
truncates the MPO afterwards, and so does a `maxdim`; both `nothing` keep it exact.
`layout` is the `layout` keyword of the builder named `fname` (in its error messages):
`:auto` or `:antimirror` on a 2D register builds the same automaton natively in the
anti-mirror digit order (y bits most significant first, the sublattice site, x bits least
significant first); another target is converted from the binary build with `to_layout` at
`cutoff` and `maxdim`. `pos_sites` reuses given position indices (in label order).
"""
function _sublattice_automaton(Lx::Integer, Ly::Integer, n_sub::Integer, tag::AbstractString,
                               terms; cutoff, maxdim, scale, periodic = false,
                               real = :auto, layout = :binary, pos_sites = nothing,
                               fname::AbstractString = "the lattice builder")
    L = Lx + Ly
    pos_sites = pos_sites === nothing ? siteinds("Qubit", L) : collect(Index, pos_sites)
    sub_s = Index(n_sub, tag)
    nbits = all(t -> length(t.d) == 1, terms) ? [Lx] : [Lx, Ly]
    target = _builder_layout_target(layout, fname)
    if target in (:auto, :antimirror) && length(nbits) == 2 && Lx >= 1 && Ly >= 1
        # natively in the anti-mirror layout: the same automaton in its digit order (y bits
        # most significant first, the sublattice digit, x bits least significant first)
        lay = AntiMirrorLayout(Index[pos_sites; sub_s], Lx, Index[sub_s]; aux_names = [:sublattice])
        digits = Tuple{Int,Int}[[(2, j) for j in Ly-1:-1:0]; [(0, 0)]; [(1, j) for j in 0:Lx-1]]
        Ma = _automaton_mpo(lay.sites, digits, nbits, terms; periodic, real)
        _aut_truncated(Ma; cutoff, maxdim)
        return TBHamiltonian(; L, N = 2^L, sites = lay.sites, mpo = Ma, scale,
                             sublattice_s = sub_s, aux_side = :post, Lx, layout = lay)
    end
    all_sites = [pos_sites; sub_s]
    M = _automaton_mpo(all_sites, _rowmajor_layout(Lx, Ly; nsub = n_sub), nbits, terms;
                       periodic, real)
    _aut_truncated(M; cutoff, maxdim)                 # exact unless either is given
    # a 2D lattice records its row length (H.Lx); the chain (one register) leaves it unset
    H = TBHamiltonian(; L, N = 2^L, sites = all_sites, mpo = M, scale,
                      sublattice_s = sub_s, aux_side = :post,
                      Lx = length(nbits) == 2 ? Lx : nothing)
    # another layout that is not built natively (the chain layout of a chain, or a register
    # with Lx = 0): converted, keeping an explicit truncation
    return target === :binary ? H : to_layout(H, target; cutoff, maxdim)
end

# The Hermitian ComplexF64 intra-cell matrix with ⟨a|H|b⟩ = amp and ⟨b|H|a⟩ = conj(amp)
# for each `(a, b) => amp`, the orientation of the bonds (dx, dy, a, b) => amp. The builders
# now take it from _aut_intra_matrix (lattice/automata.jl); kept for the anti-mirror layout
# code, which reads it.
function _hermitian_intra(n_sub::Integer, bonds::Pair...)
    M = zeros(ComplexF64, n_sub, n_sub)
    for ((a, b), amp) in bonds
        M[a, b] += amp
        M[b, a] += conj(amp)
    end
    return M
end


# ============================================================
# 2. Kagome lattice
# ============================================================

"""
    kagome_hamiltonian(Lx, Ly, t=1.0; t_AB=t, t_AC=t, t_BC=t,
                       cutoff=nothing, maxdim=nothing, layout=:auto) -> TBHamiltonian

Build a kagomé tight-binding Hamiltonian as a `TBHamiltonian`.

**Encoding** (L+1 sites, L = Lx+Ly):
- Sites 1…L : position qubits for 2^L unit cells (row-major: n = ix + iy·2^Lx)
- Site  L+1 : dim-3 "Kagome" sublattice index A=1, B=2, C=3 (postpended)

**Bond amplitudes**

Each bond type controls both the intra-cell matrix entry and the matching
inter-cell hopping term along the corresponding lattice direction:

| Kwarg | Bond  | Intra-cell | Inter-cell direction       |
|-------|-------|------------|---------------------------|
| `t_AB`| A↔B   | yes        | x  (shift ±1)             |
| `t_AC`| A↔C   | yes        | y  (shift ±Nx)            |
| `t_BC`| B↔C   | yes        | diag (shift ±(Nx-1))      |

All three default to `t` (uniform kagomé).  For anisotropic / breathing kagomé
pass individual values:
```julia
H = kagome_hamiltonian(Lx, Ly; t_AB=1.0, t_AC=0.8, t_BC=0.6)
```
Amplitudes may be complex: every bond of a type, intra- or inter-cell, has
`⟨A|H|B⟩ = t_AB`, `⟨A|H|C⟩ = t_AC` or `⟨B|H|C⟩ = t_BC`, and the conjugate back.

**Flat band**: at `E = −2t` (uniform case); dispersive bands reach up to `+4t`.
Boundary wrapping is suppressed.  Real-space coordinates: `kagome_positions(Lx, Ly)`.
In the binary layout the sublattice factor (dim 3, `aux_index(H, :sublattice)`) is the
last site (`H.aux_side = :post`).
"""
function kagome_hamiltonian(Lx::Integer, Ly::Integer, t::Number = 1.0;
                             t_AB::Number = t,
                             t_AC::Number = t,
                             t_BC::Number = t,
                             cutoff::Union{Nothing,Real} = nothing,
                             maxdim::Union{Nothing,Integer} = nothing,
                             layout = _default_layout())
    # intra-cell A-B, A-C, B-C (complex: ⟨A|H|B⟩ = t_AB, …); B(r) → A(r + (1, 0)) with
    # t_AB, C(r) → A(r + (0, 1)) with t_AC, C(r) → B(r + (−1, 1)) with t_BC
    scale = 4.5 * max(abs(t_AB), abs(t_AC), abs(t_BC))
    return _sublattice_automaton(Lx, Ly, 3, "Kagome", _aut_kagome_terms(t_AB, t_AC, t_BC);
                                 cutoff, maxdim, scale, real = _aut_real_by_type(t_AB, t_AC, t_BC),
                                 layout, fname = "kagome_hamiltonian")
end


# ============================================================
# 3. Lieb lattice
# ============================================================

"""
    lieb_hamiltonian(Lx, Ly, t=1.0; t_AB=t, t_AC=t, cutoff=nothing, maxdim=nothing,
                       layout=:auto) -> TBHamiltonian

Build a Lieb tight-binding Hamiltonian as a `TBHamiltonian`.

**Encoding** (L+1 sites, L = Lx+Ly):
- Sites 1…L : position qubits for 2^L unit cells on a square Bravais lattice
- Site  L+1 : dim-3 "Lieb" sublattice index A=1 (corner), B=2 (x-edge), C=3 (y-edge)

**Bond amplitudes**

| Kwarg | Bond | Intra-cell | Inter-cell direction    |
|-------|------|------------|-------------------------|
| `t_AB`| A↔B  | yes        | x  (shift ±1)           |
| `t_AC`| A↔C  | yes        | y  (shift ±Nx)          |

No B-C bond exists (corner connects to edges only).  Both default to `t`.
```julia
H = lieb_hamiltonian(Lx, Ly; t_AB=1.0, t_AC=0.5)  # anisotropic Lieb
```
Amplitudes may be complex: every bond has `⟨A|H|B⟩ = t_AB` or `⟨A|H|C⟩ = t_AC`, and the
conjugate back.

**Flat band** at E=0; dispersive bands `±√(|f_B(k)|² + |f_C(k)|²)` with `|f_B| ≤ 2|t_AB|`,
`|f_C| ≤ 2|t_AC|`, reaching `±2√(t_AB² + t_AC²)` (`±2√2 t` uniform).
Real-space coordinates: `lieb_positions(Lx, Ly)`.
In the binary layout the sublattice factor (dim 3, `aux_index(H, :sublattice)`) is the
last site (`H.aux_side = :post`).
"""
function lieb_hamiltonian(Lx::Integer, Ly::Integer, t::Number = 1.0;
                           t_AB::Number = t,
                           t_AC::Number = t,
                           cutoff::Union{Nothing,Real} = nothing,
                           maxdim::Union{Nothing,Integer} = nothing,
                           layout = _default_layout())
    # intra-cell A-B (t_AB) and A-C (t_AC); B(r) → A(r + (1, 0)), C(r) → A(r + (0, 1))
    scale = 2.5 * max(abs(t_AB), abs(t_AC))
    return _sublattice_automaton(Lx, Ly, 3, "Lieb", _aut_lieb_terms(t_AB, t_AC);
                                 cutoff, maxdim, scale, real = _aut_real_by_type(t_AB, t_AC),
                                 layout, fname = "lieb_hamiltonian")
end


# ============================================================
# 4. Honeycomb lattice (NN, and NN + NNN)
# ============================================================

"""
    honeycomb_sublattice_hamiltonian(Lx, Ly, t=1.0; cutoff=nothing, maxdim=nothing,
                       layout=:auto) -> TBHamiltonian

Build a uniform honeycomb tight-binding Hamiltonian with an explicit 2-component
sublattice index, as a `TBHamiltonian`.

**Encoding** (L+1 sites total, L = Lx+Ly):
- Sites 1…L : L position qubits for 2^L unit cells on a triangular Bravais lattice
              (row-major: n = ix + iy·2^Lx)
- Site  L+1 : dim-2 "Honeycomb" sublattice index (A=1, B=2), postpended

**Hopping structure** (uniform amplitude `t`):

*Intra-cell* — one bond per unit cell:
  A-B  (same unit cell)

*Inter-cell*:
  x (shift +1 ): B(n) ↔ A(n+1)  — break at ix=Nx-1
  y (shift +Nx): B(n) ↔ A(n+Nx) — no x-break needed (pure y step)

The spectrum has two Dirac cones touching at E=0 (gapless for uniform t).
A complex `t` gives `⟨A|H|B⟩ = t` on every bond and `conj(t)` back.
Use `honeycomb_sublattice_positions(Lx, Ly)` for real-space atom coordinates.
In the binary layout the sublattice factor (`aux_index(H, :sublattice)`) is the last site
(`H.aux_side = :post`).
"""
function honeycomb_sublattice_hamiltonian(Lx::Integer, Ly::Integer, t::Number = 1.0;
                                           cutoff::Union{Nothing,Real} = nothing,
                                           maxdim::Union{Nothing,Integer} = nothing,
                                           layout = _default_layout())
    # intra-cell A-B (complex t: ⟨A|H|B⟩ = t); B(r) → A(r + (1, 0)) and A(r + (0, 1)).
    # Honeycomb spectrum: Dirac bands at ±3t bandwidth.
    return _sublattice_automaton(Lx, Ly, 2, "Honeycomb", _aut_honeycomb_terms(t);
                                 cutoff, maxdim, scale = 3.5 * abs(t), real = _aut_real_by_type(t),
                                 layout, fname = "honeycomb_sublattice_hamiltonian")
end


"""
    honeycomb_nnn_hamiltonian(Lx, Ly, t=1.0, t2=0.0; cutoff=nothing, maxdim=nothing,
                       layout=:auto) -> TBHamiltonian

Build a honeycomb tight-binding Hamiltonian with both nearest-neighbor (NN)
and next-nearest-neighbor (NNN) hopping, as a `TBHamiltonian`.

Encoding is identical to `honeycomb_sublattice_hamiltonian`: L+1 sites, with
the last site being the dim-2 sublattice index (A=1, B=2, postpended).

**Hopping structure**

*NN* (amplitude `t`): same three bonds as `honeycomb_sublattice_hamiltonian`
(intra-cell A↔B, x-shift B↔A, y-shift B↔A).

*NNN* (amplitude `t2`): connects same-sublattice atoms along the three
triangular Bravais directions.  The sublattice operator is the 2×2 identity
(both A↔A and B↔B hop with the same amplitude `t2`):

- x-direction (shift ±1):          A(n) ↔ A(n±1),  B(n) ↔ B(n±1)
- y-direction (shift ±Nx):         A(n) ↔ A(n±Nx), B(n) ↔ B(n±Nx)
- diagonal (shift ±(1−Nx)):        A(n) ↔ A(n±(1−Nx)), same for B

`t` and `t2` may be complex; `conj(t)` and `conj(t2)` are used for the backward hops
so that the Hamiltonian is Hermitian.  A complex `t2` is not C₃-symmetric: of the three
forward directions (1, 0), (0, 1) and (1, −1) (at 0°, 60° and −60°), the last two are C₃
partners of (−1, 0), the reverse of the first, so the bonds along (1, 0) carry the opposite
phase.
A real `t2` is symmetric. For Haldane-type NNN (sublattice-dependent phases) construct the
NN and NNN terms manually, or use the `"chernhex"` preset.
"""
function honeycomb_nnn_hamiltonian(Lx::Integer, Ly::Integer,
                                   t::Number = 1.0, t2::Number = 0.0;
                                   cutoff::Union{Nothing,Real} = nothing,
                                   maxdim::Union{Nothing,Integer} = nothing,
                                   layout = _default_layout())
    # the NN bonds of honeycomb_sublattice_hamiltonian, and the NNN bonds (1, 0), (0, 1),
    # (1, −1) with the sublattice operator I₂ (A→A and B→B with t2, conj(t2) back)
    return _sublattice_automaton(Lx, Ly, 2, "Honeycomb", _aut_honeycomb_nnn_terms(t, t2);
                                 cutoff, maxdim, scale = 3.5 * abs(t) + 3.5 * abs(t2),
                                 real = _aut_real_by_type(t, t2), layout,
                                 fname = "honeycomb_nnn_hamiltonian")
end


# ============================================================
# 5. Dice (T3) lattice
# ============================================================

"""
    dice_hamiltonian(Lx, Ly, t=1.0; t_AB=t, t_AC=t, cutoff=nothing, maxdim=nothing,
                       layout=:auto) -> TBHamiltonian

Build a dice (T3) tight-binding Hamiltonian as a `TBHamiltonian`.

**Encoding** (L+1 sites, L = Lx+Ly):
- Sites 1…L : position qubits for 2^L unit cells on a triangular Bravais lattice
- Site  L+1 : dim-3 "Dice" sublattice index A=1 (hub), B=2 (rim), C=3 (rim)

**Bond amplitudes**

The hub A has coordination 6 (three B neighbors, three C neighbors).
Each kwarg controls all bonds of that type (intra- and inter-cell):

| Kwarg | Bond | Intra-cell | Inter-cell directions              |
|-------|------|------------|-------------------------------------|
| `t_AB`| A↔B  | yes        | x (shift ±1), y (shift ±Nx)        |
| `t_AC`| A↔C  | no         | x, y, diagonal (shift ±(Nx+1))     |

Both default to `t` (uniform dice).
```julia
H = dice_hamiltonian(Lx, Ly; t_AB=1.0, t_AC=0.7)  # hub-to-B ≠ hub-to-C
```
Amplitudes may be complex: every bond has `⟨A|H|B⟩ = t_AB` or `⟨A|H|C⟩ = t_AC`, and the
conjugate back.

**Spectrum**: a flat band at E=0; dispersive bands `±√(|f_B(k)|² + |f_C(k)|²)`, with
`|f_B| ≤ 3|t_AB|` and `|f_C| ≤ 3|t_AC|` (three hub bonds each), reaching
`±3√(t_AB² + t_AC²)`, i.e. `±3√2 t` for uniform `t`.
Real-space coordinates: `dice_positions(Lx, Ly)`.
In the binary layout the sublattice factor (dim 3, `aux_index(H, :sublattice)`) is the
last site (`H.aux_side = :post`).
"""
function dice_hamiltonian(Lx::Integer, Ly::Integer, t::Number = 1.0;
                           t_AB::Number = t,
                           t_AC::Number = t,
                           cutoff::Union{Nothing,Real} = nothing,
                           maxdim::Union{Nothing,Integer} = nothing,
                           layout = _default_layout())
    # intra-cell A-B only (t_AB); B(r), C(r) → A(r + (1, 0)) and A(r + (0, 1)) with t_AB,
    # t_AC, and C(r) → A(r + (1, 1)) with t_AC
    scale = 4.5 * max(abs(t_AB), abs(t_AC))
    return _sublattice_automaton(Lx, Ly, 3, "Dice", _aut_dice_terms(t_AB, t_AC);
                                 cutoff, maxdim, scale, real = _aut_real_by_type(t_AB, t_AC),
                                 layout, fname = "dice_hamiltonian")
end


# ============================================================
# 6. SSH chain with explicit sublattice index
# ============================================================

"""
    ssh_sublattice_hamiltonian(L, t=1.0, d=0.0; cutoff=nothing, maxdim=nothing,
                       layout=:auto) -> TBHamiltonian

Build an SSH (Su-Schrieffer-Heeger) tight-binding Hamiltonian with an explicit
2-component sublattice index, as a `TBHamiltonian`.

**Encoding** (L+1 sites total):
- Sites 1…L : L position qubits for 2^L unit cells
- Site  L+1 : dim-2 "SSH" sublattice index (A=1, B=2), postpended

**Hopping structure**:
- *Intra-cell* (amplitude `t+d`): A↔B within each unit cell
- *Inter-cell* (amplitude `t-d`): B(n) ↔ A(n+1)

**Geometry** (unit cell width = 1, 1-indexed site `i` over `2·2^L` atoms):
- A atom in unit cell `n = (i-1)÷2`: position `[n]`
- B atom in unit cell `n`: position `[n + 0.5]`

`geometry_uc` returns `[n]` for every atom in unit cell `n` (same for A and B).

The chain has periodic boundary conditions (B(N-1) ↔ A(0) inter-cell bond from
the binary-increment wrap-around), consistent with all other QTT Hamiltonians.

The MPO is an exact carry automaton (`ComplexF64`): no bond is lost at any L. A `cutoff`
given explicitly truncates it afterwards (with `maxdim`), the value used as given (a warning
when it is large enough to drop single bonds, see "Large systems" in
[`get_Hamiltonian`](@ref)). `layout = :auto` (the default since 0.3) or `:chain` returns
it in the chain layout (see the Site Layouts page); `:binary` keeps the order of v0.2.
"""
function ssh_sublattice_hamiltonian(L::Integer, t::Number = 1.0, d::Number = 0.0;
                                    cutoff::Union{Nothing,Real} = nothing,
                                    maxdim::Union{Nothing,Integer} = nothing,
                                    layout = _default_layout())
    _builder_layout_target(layout, "ssh_sublattice_hamiltonian") === :antimirror &&
        throw(ArgumentError("ssh_sublattice_hamiltonian: a chain has no anti-mirror layout; " *
                            "use layout = :auto or :chain"))
    cut = cutoff === nothing ? nothing :
          _term_cutoff(cutoff, 2 * 2.0^L, "ssh_sublattice_hamiltonian"; keyword="cutoff")
    H = _ssh_sublattice_hamiltonian(L, t, d; cutoff=cut, maxdim=maxdim)
    # `layout = :auto` or `:chain`: the chain layout (the sublattice site after the bits)
    return _builder_layout(H, layout, "ssh_sublattice_hamiltonian"; cutoff = cut, maxdim)
end

# ssh_sublattice_hamiltonian with a resolved cutoff (`nothing`: exact; get_Hamiltonian
# resolves and warns about its own tol, then builds through here).
function _ssh_sublattice_hamiltonian(L::Integer, t::Number, d::Number;
                                     cutoff::Union{Nothing,Real}, maxdim::Union{Nothing,Integer})
    # intra-cell A(n)–B(n) with t + d ([0 t1; conj(t1) 0]); B(n) → A(n + 1) with t − d on a
    # periodic register (the B(N−1) → A(0) bond wraps around)
    t1, t2 = t + d, t - d
    H = _sublattice_automaton(L, 0, 2, "SSH", _aut_ssh_sublattice_terms(t, d);
                              cutoff, maxdim, scale = (abs(t1) + abs(t2)) * 1.1,
                              periodic = true, real = false)
    H.geometry    = i -> [Float64(div(i - 1, 2)) + 0.5 * ((i - 1) % 2)]
    H.geometry_uc = i -> [Float64(div(i - 1, 2))]
    return H
end
