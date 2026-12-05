# presets.jl — preset model Hamiltonians: the 1D HUniform/HSSH/HAAH chains and the 2D
# HUniform2D*, HChern8, H2DChernhex and HQC2Dsquare lattices. Each returns a bare MPO on
# Qubit sites it creates itself; core/ModelRegistry.jl builds them by name
# (build_hamiltonian("model_name", ...)) and get_Hamiltonian wraps the result in a
# TBHamiltonian.
#
# Every preset is an exact carry automaton (lattice/automata.jl, the term lists of its §7):
# per-axis shifts with their open boundaries, amplitude fields read at the target of each
# forward hop, single-digit conditions for the row selects, checkerboards, parities and
# domain walls, plane waves for the cosine fields. No QTCI and no truncation relative to
# ‖H‖: every matrix element is kept at any size. The bond dimensions are the operator
# Schmidt ranks, except for the plane-wave fields of HChern8 and HQC2Dsquare, whose slow
# waves have Schmidt components below the minimisation threshold: their exact χ reaches
# about 57 and 102 at large grids (elements good to ~1e-12), so these two are compressed by
# default at the rule of the term sums, max(1e-12/2^(Lx+Ly), 1e-26) (core/MPOTools.jl §7),
# which keeps every element to ~1e-11 at their ranks, 13 and 20 (`cutoff = nothing` keeps
# them exact). The
# MPOs are ComplexF64, as the former QTCI builds were. Until v0.2.2 the presets were built
# from QTCI amplitude profiles, shift MPOs and row masks, summed with fixed cutoffs, which
# dropped the bond across the middle of each row at large Lx (see the CHANGELOG).
#
# Entry points: HUniform, HSSH, HAAH, HUniform2Dsquare, HUniform2Dhex,
#   HUniform2Dtri, HUniform2Dtri_bravais, HChern8, H2DChernhex, HQC2Dsquare.
#
# Depends on: lattice/automata.jl (_automaton_mpo, the term lists, _aut_truncated,
# _aut_ignored_kw).
#
# Split from the former lattice/2Dlattice_tk.jl.

# The keywords tol_quantics and maxbonddim_quantics of the former QTCI builds are accepted
# and ignored (a warning when given); `cutoff`, where a preset had one, truncates the exact
# MPO when given (the value used as given) and is `nothing` (exact) by default, except for
# HChern8 and HQC2Dsquare (the size-aware rule of the term sums, core/MPOTools.jl §7).

# ============================================================
# 1. 1D preset chains
# ============================================================

"""
    HUniform(L, t; v=0, nn=1) -> MPO

Uniform-hopping tight-binding chain on 2^L sites (open), hops of reach `nn`, with a uniform
on-site potential `v` (`v = 0` leaves it out). An exact automaton. Until v0.2.2 the default
was `v = 1e-6`, which the truncation of the sum dropped (it is far below the hopping), so the
default chain had no on-site term; the default is now `v = 0`, the same operator, and a
given `v` is kept whatever its size.
"""
function HUniform(L::Integer, t;
                  v::Real             = 0.0,
                  nn::Integer         = 1,
                  tol_quantics        = nothing,
                  maxbonddim_quantics = nothing)
    _aut_ignored_kw("HUniform"; tol_quantics, maxbonddim_quantics)
    nn >= 1 || throw(ArgumentError("HUniform: nn must be ≥ 1, got $nn"))
    sites = siteinds("Qubit", L)
    return _automaton_mpo(sites, _chain_layout(L), [L], _aut_uniform_terms(t, v; nn); real = false)
end


"""
    HSSH(L, t, d; nn=1) -> MPO

SSH (Su-Schrieffer-Heeger) Hamiltonian: dimerized hopping, `t + d` on the hops into even
sites and `t - d` on those into odd ones (open chain, reach `nn`). An exact automaton.
"""
function HSSH(L::Integer, t, d;
              nn::Integer         = 1,
              tol_quantics        = nothing,
              maxbonddim_quantics = nothing)
    _aut_ignored_kw("HSSH"; tol_quantics, maxbonddim_quantics)
    nn >= 1 || throw(ArgumentError("HSSH: nn must be ≥ 1, got $nn"))
    sites = siteinds("Qubit", L)
    return _automaton_mpo(sites, _chain_layout(L), [L], _aut_ssh_terms(t, d; nn); real = false)
end


"""
    HAAH(L, V, phi, t; b=(1+√5)/2) -> MPO

Aubry–André–Harper quasicrystal:
    H = t * Σ c†_{i+1}c_i + V * cos(2π b i + φ) * n_i

An exact automaton: the cosine is the sum of two plane waves, exp(±i(2π b i + φ)), each a
product of one phase per bit, so the potential is exact at every site (to ~1e-14 against
the cosine evaluated in BigFloat at L = 60; the former build evaluated it in Float64 and
lost the phase at large i: 1.4e-6 off at L = 30, 0.12 at L = 45). A complex `V` or `phi`
gives the non-Hermitian cosine. `b` is a Float64, a dyadic rational m/2^52, so beyond
L = 52 the potential is periodic rather than quasiperiodic. `V = 0` leaves the on-site
term out.
"""
function HAAH(L::Integer, V, phi, t;
              b::Real             = (1 + sqrt(5)) / 2,
              tol_quantics        = nothing,
              maxbonddim_quantics = nothing)
    _aut_ignored_kw("HAAH"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", L)
    return _automaton_mpo(sites, _chain_layout(L), [L], _aut_aah_terms(V, phi, t; b); real = false)
end


# ============================================================
# 2. 2D preset lattices
# ============================================================

"""
    HUniform2Dsquare(Lx, Ly, t; cutoff=nothing) -> MPO

Uniform tight-binding Hamiltonian on a `2^Lx × 2^Ly` square lattice (row-major encoding
`n = ix + iy·2^Lx`, open boundaries): bonds `(1, 0)` and `(0, 1)`. An exact automaton
(bond dimension at most 4 at any size); `cutoff`, when given, truncates it.
"""
function HUniform2Dsquare(Lx::Integer, Ly::Integer, t;
                          cutoff              = nothing,
                          tol_quantics        = nothing,
                          maxbonddim_quantics = nothing)
    _aut_ignored_kw("HUniform2Dsquare"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_square_terms(t); real = false)
    return _aut_truncated(M; cutoff)
end


"""
    HUniform2Dhex(Lx, Ly, t; cutoff=nothing) -> MPO

Uniform tight-binding Hamiltonian on a `2^Lx × 2^Ly` hexagonal (brick-wall) lattice: the
`(1, 0)` bond from cells with `ix + iy` even (the checkerboard) and every `(0, 1)` bond. An
exact automaton; `cutoff`, when given, truncates it.
"""
function HUniform2Dhex(Lx::Integer, Ly::Integer, t;
                       cutoff              = nothing,
                       tol_quantics        = nothing,
                       maxbonddim_quantics = nothing)
    _aut_ignored_kw("HUniform2Dhex"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_hex_terms(t); real = false)
    return _aut_truncated(M; cutoff)
end


"""
    HUniform2Dtri(Lx, Ly, t; cutoff=nothing) -> MPO

Uniform tight-binding Hamiltonian on a `2^Lx × 2^Ly` triangular lattice (offset rows): the
bonds `(1, 0)` and `(0, 1)`, `(1, 1)` from the rows of odd `iy` and `(−1, 1)` from the rows
of even `iy`. An exact automaton; `cutoff`, when given, truncates it.
"""
function HUniform2Dtri(Lx::Integer, Ly::Integer, t;
                       cutoff              = nothing,
                       tol_quantics        = nothing,
                       maxbonddim_quantics = nothing)
    _aut_ignored_kw("HUniform2Dtri"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_tri_terms(t); real = false)
    return _aut_truncated(M; cutoff)
end


"""
    HUniform2Dtri_bravais(Lx, Ly, t; cutoff=nothing) -> MPO

Uniform tight-binding Hamiltonian on a `2^Lx × 2^Ly` triangular lattice with proper
Bravais vectors a1=(1,0), a2=(1/2,√3/2).  Exactly three bond types per unit cell:
(Δix, Δiy) = (+1, 0), (0, +1) and (+1, −1). An exact automaton; `cutoff`, when given,
truncates it.
"""
function HUniform2Dtri_bravais(Lx::Integer, Ly::Integer, t;
                                cutoff              = nothing,
                                tol_quantics        = nothing,
                                maxbonddim_quantics = nothing)
    _aut_ignored_kw("HUniform2Dtri_bravais"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_tri_bravais_terms(t);
                       real = false)
    return _aut_truncated(M; cutoff)
end


"""
    HChern8(Lx, Ly, V, t; a=5/64*2^Lx, t2=0.2t, cutoff=max(1e-12/2^(Lx+Ly), 1e-26)) -> MPO

8-fold "Chern mosaic" Hamiltonian: uniform intra-row hopping `t`, inter-row hopping
`(−1)^(x+1) t`, and diagonal hoppings modulated by a spatially varying 8-fold pattern
`f(R) = Σ_k i V t2 cos²(k·R)` over 4 rotated k-vectors of length `2π/a`, at the bond
midpoints. Without modulation (`V t2 = 0`) the diagonal terms are left out.

Built as an exact automaton (the cos² are sums of plane waves, elements good to
~1e-14·|t|), then compressed by default at `cutoff = max(1e-12/2^(Lx+Ly), 1e-26)`, the
size-aware rule of the term sums (core/MPOTools.jl §7), which keeps every matrix element to
about 1e-11 of the largest at any size: the automaton is not minimal (bond dimension about 57
at large grids, 41 at 2^10 × 2^10) and has 13 nonzero singular values per bond, the bond
dimension of the result. `cutoff = nothing` keeps the automaton, and a given value is used
as is. Until 0.3 the default was `min(1e-8, 0.1/2^max(Lx, Ly))`, 3e-4 off per element at
2^10 × 2^10 and 5e-2 at 2^20 × 2^20; the former QTCI build, capped by `get_Hamiltonian` at
15, was 1.2e-4 off (relative Frobenius) at 2^10 × 2^10.
"""
function HChern8(Lx::Integer, Ly::Integer, V, t;
                 a::Real             = 5/64 * 2^Lx,
                 t2::Real            = 0.2 * t,
                 cutoff              = _sum_cutoff(2.0^(Lx + Ly)),
                 tol_quantics        = nothing,
                 maxbonddim_quantics = nothing)
    _aut_ignored_kw("HChern8"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_chern8_terms(V, t; a, t2);
                       real = false)
    return _aut_truncated(M; cutoff)
end


"""
    H2DChernhex(Lx, Ly, t, t2, ms; uniformhaldane=false, uniformsemenoff=false,
                cutoff=nothing) -> MPO

Haldane Chern insulator on the brick-wall honeycomb of a `2^Lx × 2^Ly` grid: basis index
`x + 2^Lx y`, bonds `(x, y)–(x, y±1)` and `(x, y)–(x+1, y)` for even `x + y`, drawn as in
[`honeycomb_positions`](@ref).
- NN hopping `t`.
- NNN hopping `⟨i|H|j⟩ = -i T2(x, y) ν_ij`: the textbook, C3-symmetric Haldane term
  `T2 exp(i φ ν_ij)` at `φ = -π/2`, with `ν_ij = sign((d1 × d2)_z)` for the path `i → k → j`
  through the common neighbour `k`. In grid steps, `(0, +2)`, `(+1, -1)` and `(-1, -1)`
  share one sign and the opposite three the other.
- Semenoff mass: `-Ms(x, y)` on even `x + y`, `+Ms(x, y)` on odd `x + y`.
- By default `T2 = t2`, `Ms = ms` for `x < Nx/2` and `T2 = -t2`, `Ms = ms + 3.3√3 t2`
  for `x ≥ Nx/2`, a domain wall at `x = Nx/2` (the right half is trivial for small `ms`,
  since the critical mass is `3√3 |t2|`). `uniformhaldane=true` and `uniformsemenoff=true`
  make the fields uniform.
- A field that vanishes identically (`t = 0`; `t2 = 0`; `ms = 0` with `uniformsemenoff`
  or `t2 = 0`) contributes no term; with all three zero the result is the zero MPO.

An exact automaton: the parities and the wall are conditions on the lowest bits and on the
x MSB. `cutoff`, when given, truncates it.

With uniform fields and `t = 1` this is `get_Hamiltonian("haldane", (t2=t2, phi=-π/2,
M=ms))` on `honeycomb_positions(Lx + Ly; Lx=Lx)`, up to the gauge `c → -c` on odd `x + y`.
Its Dirac masses are `-ms ± 3√3 t2`, so it is a Chern insulator for `|ms| < 3√3 |t2|`.
At `t2 > 0` its Chern number is opposite to that of the `"haldane"` preset, and of the
manuscript's `build_APSOS_hamiltonian`, at `phi = π/2`. Earlier versions gave the vertical
NNN bonds `(0, ±2)` the wrong sign, which made the Dirac masses `-ms ± √3 t2`.
"""
function H2DChernhex(Lx::Integer, Ly::Integer, t, t2, ms;
                     uniformhaldane::Bool = false,
                     uniformsemenoff::Bool = false,
                     cutoff               = nothing,
                     tol_quantics         = nothing,
                     maxbonddim_quantics  = nothing)
    _aut_ignored_kw("H2DChernhex"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    terms = _aut_chernhex_terms(t, t2, ms; uniformhaldane, uniformsemenoff)
    isempty(terms) && return zero(ComplexF64) * MPO(sites, "Id")
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], terms; real = false)
    return _aut_truncated(M; cutoff)
end


"""
    HQC2Dsquare(Lx, Ly, t=1.0; cutoff=max(1e-12/2^(Lx+Ly), 1e-26)) -> MPO

Quasicrystal-modulated square lattice.  The hopping amplitude at each bond is evaluated
at the bond midpoint using an 8-fold modulation with two competing wavevectors
`b1 = 5√5 a/2` and `b2 = √3 Nx a/16`.

Built as an exact automaton (the cosines are sums of plane waves, elements good to
~1e-12·|t|), then compressed by default at `cutoff = max(1e-12/2^(Lx+Ly), 1e-26)`, the
size-aware rule of the term sums (core/MPOTools.jl §7), which keeps every matrix element to
about 1e-12 of the largest at any size, at bond dimension 20 (the automaton is not minimal:
χ 16 at 2^4 × 2^4, 56 at 2^8 × 2^8, about 100 from 2^10 × 2^10, with 20 nonzero singular
values). `cutoff = nothing` keeps the automaton, and a given value is used as is. Until 0.3
the default was `min(1e-8, 0.1/2^max(Lx, Ly))`, 1e-4 off per element at 2^10 × 2^10 and
2.5e-2 at 2^20 × 2^20; the former QTCI build, capped by `get_Hamiltonian` at 15, was off by
1.4e-3, 1.1e-2 and 5–7e-2 (relative Frobenius) at 2^4, 2^5 and 2^8–2^10 cells a side.
"""
function HQC2Dsquare(Lx::Integer, Ly::Integer, t::Real = 1.0;
                     cutoff              = _sum_cutoff(2.0^(Lx + Ly)),
                     tol_quantics        = nothing,
                     maxbonddim_quantics = nothing)
    _aut_ignored_kw("HQC2Dsquare"; tol_quantics, maxbonddim_quantics)
    sites = siteinds("Qubit", Lx + Ly)
    M = _automaton_mpo(sites, _rowmajor_layout(Lx, Ly), [Lx, Ly], _aut_qc2dsquare_terms(Lx, t);
                       real = false)
    return _aut_truncated(M; cutoff)
end
