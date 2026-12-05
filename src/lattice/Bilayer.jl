# Bilayer.jl — commensurate bilayer and multilayer tight-binding Hamiltonians,
# returned as a TBHamiltonian with a layer index. The interlayer coupling is built
# exactly (without TCI) for the lattice-commensurate stackings :AA and :Bernal, as
# products of the periodic ±1 shift operators (shift_mpo) and a sublattice mask MPO
# (get_diagonal_mpo). For general (e.g. twisted) interlayer couplings use
# lattice/Twisted.jl.
#
# Entry points: bilayer_hamiltonian, multilayer_hamiltonian, interlayer_mpo.
#
# Depends on: core/Utils.jl (shift_mpo, get_diagonal_mpo, fix_sites, postpend_op,
# prepend_layer_projector, prepend_layer_hopping), core/MPOTools.jl (_sum_terms, _dsum),
# core/TBSystem.jl (TBHamiltonian), lattice/geometry.jl
# (honeycomb_sublattice_positions), lattice/sublattice.jl
# (honeycomb_sublattice_hamiltonian) and lattice/Twisted.jl (monolayer_hamiltonian).
#
# Site encoding, as in Twisted.jl:
#   Site 1      : Layer index (a Qubit for bilayer_hamiltonian, dim = n_layers
#                 for multilayer_hamiltonian)
#   Sites 2…L+1 : L position qubits (quantics binary, row-major)
#
# With sublattice=true (:honeycomb only) the site order is:
#   Site 1        : Layer index
#   Sites 2...L+1 : L unit-cell position qubits
#   Site L+2      : Sublattice index (dim 2)


# ============================================================
# 1. Exact interlayer couplings and the sublattice=true helpers
# ============================================================

"""
    _bernal_interlayer_mpo(L, sites; t_inter=1.0, cutoff=max(1e-12/2^L, 1e-26)) -> MPO

Build the interlayer coupling MPO for Bernal (AB) stacking on a honeycomb
lattice.  In the quantics site ordering, sublattice-A sites have 1-based odd
indices and sublattice-B sites have 1-based even indices.

Bernal stacking places each A site in layer 1 directly above a B site in
layer 2 (the B site of the same unit cell, index A+1).  The interlayer
operator in position space is therefore

    V = t_inter K_u D_A + conj(t_inter) D_A K_d

where D_A is the A-sublattice projector and K_u/K_d are the ±1 shift
operators.  This is Hermitian for any t_inter.
"""
function _bernal_interlayer_mpo(L::Int, sites;
                                 t_inter::Number = 1.0,
                                 cutoff::Real    = _sum_cutoff(2.0^L))
    D_A = get_diagonal_mpo(L, sites, x -> Float64(isodd(Int(x))))
    K_u = shift_mpo(sites,  1; cyclic=true)
    K_d = shift_mpo(sites, -1; cyclic=true)
    V   = _sum_terms(t_inter * apply(K_u, D_A), conj(t_inter) * apply(D_A, K_d); cutoff)
    return V
end


"""
    _aa_interlayer_mpo(sites; t_inter=1.0) -> MPO

Build the interlayer coupling MPO for AA stacking: each site in layer 1
couples on-site to the same site in layer 2.  The coupling operator is
simply `t_inter * Identity`.
"""
_aa_interlayer_mpo(sites; t_inter::Number = 1.0) = t_inter * MPO(sites, "Id")

# V†, the interlayer operator of the backward layer hop |l⟩⟨k| of the layered builders.
# The :Bernal V (t K_u D_A + conj(t) D_A K_d) is Hermitian; the :AA V = t_inter · Id has
# the adjoint conj(t_inter) · Id, a different MPO only for a complex t_inter (for a real
# one V itself is returned, as the builders always used it).
_interlayer_adjoint(V::MPO, stacking::Symbol, t_inter::Number, sites) =
    stacking === :AA && !isreal(t_inter) ?
        _aa_interlayer_mpo(sites; t_inter=conj(t_inter)) : V

function _explicit_sublattice_monolayer(lattice::Symbol, Lx::Int, Ly::Int,
                                        pos_sites, sub_s;
                                        t::Number = 1.0,
                                        cutoff::Real = 1e-8,
                                        maxdim::Int = 200)
    lattice === :honeycomb ||
        error("sublattice=true is currently implemented for :honeycomb multilayers only.")
    # binary whatever the default layout: fix_sites below maps its sites by position
    H_mono = honeycomb_sublattice_hamiltonian(Lx, Ly, t; cutoff=cutoff, maxdim=maxdim,
                                              layout=:binary)
    fix_sites(H_mono.mpo, [pos_sites; sub_s])
    rs = honeycomb_sublattice_positions(Lx, Ly)
    geom = let m = rs
        i -> m[i, :]
    end
    Nx_uc = 2^Lx
    sq3_2 = sqrt(3) / 2
    geom_uc = let Nx = Nx_uc, sq3_2 = sq3_2
        i -> begin
            n_cell = (i - 1) ÷ 2
            ix = n_cell % Nx
            iy = n_cell ÷ Nx
            [ix + iy * 0.5, iy * sq3_2]
        end
    end
    return H_mono.mpo, geom, geom_uc
end

function _explicit_sublattice_interlayer_pair(lattice::Symbol, stacking::Symbol,
                                              pos_sites, sub_s, layer_s,
                                              k::Int, l::Int;
                                              t_inter::Number = 1.0,
                                              cutoff::Real = 1e-8)
    Id_pos = MPO(pos_sites, "Id")
    n_sub  = dim(sub_s)

    V_fwd, V_bwd = if stacking === :AA
        I_sub = Matrix{ComplexF64}(I, n_sub, n_sub)
        (postpend_op(Id_pos, sub_s, t_inter * I_sub),
         postpend_op(Id_pos, sub_s, conj(t_inter) * I_sub))

    elseif stacking === :Bernal
        lattice === :honeycomb ||
            error(":Bernal stacking is defined only for :honeycomb lattice; got :$lattice.")
        n_sub == 2 ||
            error(":Bernal stacking with sublattice=true requires a 2-component honeycomb sublattice.")
        lower_A_to_upper_B = zeros(ComplexF64, n_sub, n_sub)
        upper_B_to_lower_A = zeros(ComplexF64, n_sub, n_sub)
        lower_A_to_upper_B[2, 1] = t_inter
        upper_B_to_lower_A[1, 2] = conj(t_inter)
        (postpend_op(Id_pos, sub_s, lower_A_to_upper_B),
         postpend_op(Id_pos, sub_s, upper_B_to_lower_A))

    else
        error("Unknown stacking :$stacking.  Supported: :AA, :Bernal.")
    end

    # exact; the caller truncates the whole once (`cutoff` is accepted and unused)
    return _dsum(prepend_layer_hopping(V_fwd, layer_s, l, k),
                 prepend_layer_hopping(V_bwd, layer_s, k, l))
end


"""
    interlayer_mpo(lattice, stacking, Lx, Ly, sites;
                   t_inter=1.0, cutoff=nothing) -> MPO

Build the position-space interlayer coupling MPO for the given `stacking`.
The returned operator V already carries `t_inter`; the layered builders add

    H_inter = |k⟩⟨l| ⊗ V + |l⟩⟨k| ⊗ V†

for each pair of adjacent layers k, l (see `_interlayer_adjoint`).

**Supported stackings**
- `:AA`     — on-site (identity in position space); any lattice
- `:Bernal` — A₁↔B₂ coupling within each unit cell; `:honeycomb` only

For general (non-commensurate) interlayer functions, pass a function
`f(i,j)` to `hopping2MPO` directly and use `prepend_layer_hopping`.
"""
function interlayer_mpo(lattice::Symbol, stacking::Symbol,
                        Lx::Int, Ly::Int, sites;
                        t_inter::Number = 1.0,
                        cutoff::Union{Nothing,Real} = nothing)
    L = Lx + Ly
    cutoff = something(cutoff, _sum_cutoff(2.0^L))   # the rule of the term sums (MPOTools §7)

    if stacking === :AA
        return _aa_interlayer_mpo(sites; t_inter=t_inter)

    elseif stacking === :Bernal
        lattice === :honeycomb ||
            error(":Bernal stacking is defined only for :honeycomb lattice; " *
                  "got :$lattice.")
        return _bernal_interlayer_mpo(L, sites; t_inter=t_inter, cutoff=cutoff)

    else
        error("Unknown stacking :$stacking.  Supported: :AA, :Bernal.\n" *
              "For custom stackings supply a function f(i,j) to hopping2MPO.")
    end
end


# ============================================================
# 2. Bilayer Hamiltonian
# ============================================================

"""
    bilayer_hamiltonian(lattice, Lx, Ly;
        stacking=:AA, t_intra=1.0, t_inter=0.3, sublattice=false,
        cutoff=nothing, maxdim=200, layout=:auto) -> TBHamiltonian

Build a bilayer tight-binding Hamiltonian as a `TBHamiltonian`.

**Site encoding** (`L+1` sites total, `L = Lx + Ly`):
  - Site 1      : layer index (a `Qubit` site, dim = 2)
  - Sites 2…L+1 : `L` position qubits (quantics binary, row-major)
  - Site L+2    : with `sublattice=true` only, the dim-2 honeycomb sublattice index

**Arguments**
- `lattice`  : `:square`, `:triangular`, or `:honeycomb`
- `Lx`, `Ly` : each layer has `2^Lx × 2^Ly` sites (unit cells with `sublattice=true`)

**Keyword arguments**
- `stacking`   : `:AA` (on-site) or `:Bernal` (A₁↔B₂, honeycomb only)
- `t_intra`    : intra-layer NN hopping amplitude
- `t_inter`    : interlayer hopping amplitude
- `sublattice` : `true` builds each layer with an explicit sublattice index
                 (`honeycomb_sublattice_hamiltonian`); `:honeycomb` only
- `cutoff`     : MPO truncation cutoff
- `maxdim`     : maximum bond dimension of the final MPO
- `layout`     : the site layout of the result, `:auto` (the default since 0.3), `:binary`,
                 `:antimirror` or `:chain`, converted with [`to_layout`](@ref) at `cutoff` and
                 `maxdim`

The assembled Hamiltonian is

    H = Σₖ Pₖ ⊗ H_mono  +  |1⟩⟨2| ⊗ V + |2⟩⟨1| ⊗ V†

where V is the exact interlayer MPO for the chosen stacking (Hermitian for :Bernal,
`t_inter · Id` for :AA, so that a complex `t_inter` gives `conj(t_inter)` back).

Returns a `TBHamiltonian` with `H.Lx = Lx` and `H.scale = 0.0`, so the spectral bounds are
estimated on first use; no geometry is set, except with `sublattice=true`, where `H.geometry`
and `H.geometry_uc` follow `honeycomb_sublattice_positions`. In the binary layout
`H.sites = [layer_s; pos_sites]`, the layer factor first (`aux_index(H, :layer)`,
`H.aux_side = :pre`), and with `sublattice=true` `H.sites = [layer_s; pos_sites; sub_s]`,
the sublattice factor last.
"""
function bilayer_hamiltonian(
    lattice::Symbol, Lx::Int, Ly::Int;
    stacking::Symbol = :AA,
    t_intra::Number  = 1.0,
    t_inter::Number  = 0.3,
    sublattice::Bool = false,
    cutoff::Union{Nothing,Real} = nothing,
    maxdim::Int      = 200,
    layout           = _default_layout(),
)
    _builder_layout_target(layout, "the layered lattice builder")   # fails before the build
    L = Lx + Ly
    # the rule of the term sums on the stacked site space (core/MPOTools.jl §7), or a given
    # cutoff (used as given; it also truncates the monolayer and the conversion to a layout)
    cut = _term_cutoff(cutoff, (sublattice ? 4.0 : 2.0) * 2.0^L, "bilayer_hamiltonian"; keyword = "cutoff")

    if sublattice
        layer_s   = siteinds("Qubit", 1)[1]
        pos_sites = siteinds("Qubit", L)
        sub_s     = Index(2, "Honeycomb")
        ext_sites = [layer_s; pos_sites; sub_s]

        H_mono, geom, geom_uc =
            _explicit_sublattice_monolayer(lattice, Lx, Ly, pos_sites, sub_s;
                                           t=t_intra, cutoff=cut, maxdim=maxdim)
        H_intra = _dsum(prepend_layer_projector(H_mono, layer_s, 1),
                        prepend_layer_projector(H_mono, layer_s, 2))

        H_inter = _explicit_sublattice_interlayer_pair(lattice, stacking,
                                                       pos_sites, sub_s, layer_s,
                                                       1, 2;
                                                       t_inter=t_inter,
                                                       cutoff=cut)

        H_total = _sum_terms(H_intra, H_inter; cutoff = cut, maxdim)
        H = TBHamiltonian(; L, N=2^L, sites=ext_sites, mpo=H_total, geometry=geom,
                          geometry_uc=geom_uc, layer_s, sublattice_s=sub_s, Lx)
        return _builder_layout(H, layout, "the layered lattice builder"; cutoff = cut, maxdim)
    end

    # Layer encoded as a Qubit site (dim=2) so the full ext_sites vector
    # is all-Qubit — required for KPM_Tn / MPO(sites, "Id") to work.
    layer_s   = siteinds("Qubit", 1)[1]
    pos_sites = siteinds("Qubit", L)
    ext_sites = [layer_s; pos_sites]

    # Intralayer: P₁ ⊗ H_mono + P₂ ⊗ H_mono
    H_mono  = monolayer_hamiltonian(lattice, Lx, Ly, pos_sites;
                                    t=t_intra, cutoff=cut)
    H_intra = _dsum(prepend_layer_projector(H_mono, layer_s, 1),
                    prepend_layer_projector(H_mono, layer_s, 2))

    # Interlayer: |1⟩⟨2| ⊗ V + |2⟩⟨1| ⊗ V†  (V built exactly, no TCI)
    V = interlayer_mpo(lattice, stacking, Lx, Ly, pos_sites;
                       t_inter=t_inter, cutoff=cut)
    V_dag   = _interlayer_adjoint(V, stacking, t_inter, pos_sites)
    H_inter = _dsum(prepend_layer_hopping(V,     layer_s, 1, 2),
                    prepend_layer_hopping(V_dag, layer_s, 2, 1))

    H_total = _sum_terms(H_intra, H_inter; cutoff = cut, maxdim)
    # scale left at 0.0 → lazy DMRG estimation on first KPM_Tn call
    H = TBHamiltonian(; L, N=2^L, sites=ext_sites, mpo=H_total, layer_s, Lx)
    return _builder_layout(H, layout, "the layered lattice builder"; cutoff = cut, maxdim)
end


# ============================================================
# 3. Multilayer Hamiltonian (nearest-neighbour layers only)
# ============================================================

"""
    multilayer_hamiltonian(lattice, Lx, Ly, n_layers;
        stacking=:AA, t_intra=1.0, t_inter=0.3, sublattice=false,
        cutoff=nothing, maxdim=200, layout=:auto) -> TBHamiltonian

Generalisation of `bilayer_hamiltonian` to `n_layers` layers.
The same `stacking` and `t_inter` are used for every adjacent pair.

Returns a `TBHamiltonian` with the same site encoding and fields as
`bilayer_hamiltonian`, except that the layer index is a dim-`n_layers`
`"Layer"` index instead of a qubit.
"""
function multilayer_hamiltonian(
    lattice::Symbol, Lx::Int, Ly::Int, n_layers::Int;
    stacking::Symbol = :AA,
    t_intra::Number  = 1.0,
    t_inter::Number  = 0.3,
    sublattice::Bool = false,
    cutoff::Union{Nothing,Real} = nothing,
    maxdim::Int      = 200,
    layout           = _default_layout(),
)
    _builder_layout_target(layout, "the layered lattice builder")   # fails before the build
    n_layers ≥ 2 || error("Need at least 2 layers; got $n_layers.")
    L = Lx + Ly
    # the rule of the term sums on the stacked site space (core/MPOTools.jl §7), or a given
    # cutoff (used as given; it also truncates the monolayer and the conversion to a layout)
    cut = _term_cutoff(cutoff, (sublattice ? 2.0 : 1.0) * n_layers * 2.0^L, "multilayer_hamiltonian"; keyword = "cutoff")

    if sublattice
        layer_s   = Index(n_layers, "Layer")
        pos_sites = siteinds("Qubit", L)
        sub_s     = Index(2, "Honeycomb")
        ext_sites = [layer_s; pos_sites; sub_s]

        H_mono, geom, geom_uc =
            _explicit_sublattice_monolayer(lattice, Lx, Ly, pos_sites, sub_s;
                                           t=t_intra, cutoff=cut, maxdim=maxdim)
        H_intra = _dsum((prepend_layer_projector(H_mono, layer_s, k) for k in 1:n_layers)...)

        H_inter = _dsum((_explicit_sublattice_interlayer_pair(lattice, stacking,
                                                                 pos_sites, sub_s, layer_s,
                                                                 k, k + 1;
                                                                 t_inter=t_inter,
                                                                 cutoff=cut)
                            for k in 1:(n_layers - 1))...)

        H_total = _sum_terms(H_intra, H_inter; cutoff = cut, maxdim)
        H = TBHamiltonian(; L, N=2^L, sites=ext_sites, mpo=H_total, geometry=geom,
                          geometry_uc=geom_uc, layer_s, sublattice_s=sub_s, Lx)
        return _builder_layout(H, layout, "the layered lattice builder"; cutoff = cut, maxdim)
    end

    layer_s   = Index(n_layers, "Layer")
    pos_sites = siteinds("Qubit", L)
    ext_sites = [layer_s; pos_sites]

    # Intralayer
    H_mono  = monolayer_hamiltonian(lattice, Lx, Ly, pos_sites;
                                    t=t_intra, cutoff=cut)
    H_intra = _dsum((prepend_layer_projector(H_mono, layer_s, k) for k in 1:n_layers)...)

    # Interlayer: only adjacent layers k ↔ k+1
    V = interlayer_mpo(lattice, stacking, Lx, Ly, pos_sites;
                       t_inter=t_inter, cutoff=cut)
    V_dag = _interlayer_adjoint(V, stacking, t_inter, pos_sites)
    H_inter = _dsum((_dsum(prepend_layer_hopping(V,     layer_s, k,   k+1),
                          prepend_layer_hopping(V_dag, layer_s, k+1, k  ))
                        for k in 1:(n_layers - 1))...)

    H_total = _sum_terms(H_intra, H_inter; cutoff = cut, maxdim)
    # scale left at 0.0 → lazy DMRG estimation on first KPM_Tn call
    H = TBHamiltonian(; L, N=2^L, sites=ext_sites, mpo=H_total, layer_s, Lx)
    return _builder_layout(H, layout, "the layered lattice builder"; cutoff = cut, maxdim)
end
