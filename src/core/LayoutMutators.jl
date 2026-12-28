# core/LayoutMutators.jl — the model mutators on a Hamiltonian in a non-binary layout
#
# The public mutators (add_onsite!, add_spin!, add_zeeman!, add_soc!,
# add_superconductivity!, add_hopping_2D!) keep their v0.2 code for the binary and chain
# layouts and call the functions here for the others (the anti-mirror layout). Every term is
# built the same way:
#   1. its position part, from cell labels, in the binary order of the position sites
#      (`position_sites(H)`, most significant first) with the package's own builders
#      (get_diagonal_mpo, the hopping and pairing builders), or natively by per-axis
#      shifts (`axis_shift_mpo`);
#   2. brought to the chain order of the layout by adjacent swaps (exact up to the swap
#      cutoff; a diagonal or a shift has bond dimension 1–2, so nothing is lost);
#   3. given its auxiliary part with `aux_embed` (an operator on named factors, the
#      identity on the others), with the BdG structure on a Nambu register: τ_z ⊗ T for a
#      real T, P_p ⊗ T + P_h ⊗ (−T*) otherwise (the hole block of _nambu_normal_block);
#   4. summed into H.mpo at the mutator's cutoff.
# Adding a factor (add_spin!, add_superconductivity!) goes through _extend_factor
# (core/AuxExtend.jl): the centre block of the anti-mirror layout re-fused in canonical
# order, exactly.
#
# Contents: _chain_position_sites, _to_chain_positions, _layout_normal_term,
# _layout_add_term!, _layout_add_onsite!, _layout_add_spin!, _layout_add_zeeman!,
# _layout_add_soc!, _layout_add_superconductivity!, _layout_add_hopping_2D!.
#
# Depends on: Register, TBSystem, AuxDOF (_SPIN_OPS, _NAMBU_OPS), AuxPrimitives
# (aux_embed, position_sites), AuxExtend, BitOrder (AntiMirrorLayout, permute_mpo_sites),
# LayoutLattices (axis_shift_mpo), Utils (get_diagonal_mpo, shift_mpo).

# The position sites of H in chain order.
function _chain_position_sites(H::TBHamiltonian)
    auxset = Set(_reg_sites(getfield(H, :aux)))
    return Index[s for s in H.sites if !(s in auxset)]
end

# A position-space MPO on the binary order of H's position sites (position_sites(H)) in
# the chain order of H. Exact up to `cutoff` (the swap default keeps what an exact builder
# put in).
function _to_chain_positions(W::MPO, H::TBHamiltonian; cutoff::Real = _swap_cutoff(H.sites))
    target = _chain_position_sites(H)
    _chain_sites(W) == target && return W
    return _permute_matching(W, target; cutoff)       # the layout tag added (BitOrder)
end

const _PAULI = (x = ComplexF64[0 1; 1 0], y = ComplexF64[0 -im; im 0], z = ComplexF64[1 0; 0 -1])

# A normal-state term W (position, chain order) times the factor matrices `pairs`, on the
# register of H; on a Nambu register with the BdG hole block: τ_z ⊗ T when W and the
# matrices are real, P_p ⊗ T + P_h ⊗ (−T*) otherwise (as _nambu_normal_block), summed
# exactly (`cutoff` is accepted and unused: the term is truncated once when added).
function _layout_normal_term(H::TBHamiltonian, W::MPO, pairs::Vector; cutoff = nothing)
    has_aux(H, :nambu) || return aux_embed(W, H, pairs...)
    real_term = _mpo_is_real(W) && all(p -> isreal(last(p)), pairs)
    real_term && return aux_embed(W, H, pairs..., :nambu => Float64[1 0; 0 -1])
    Tp = aux_embed(W, H, pairs..., :nambu => Float64[1 0; 0 0])
    conj_pairs = [first(p) => conj(last(p)) for p in pairs]
    Th = aux_embed((-1) * dag(W), H, conj_pairs..., :nambu => Float64[0 0; 0 1])
    return _dsum(Tp, Th)
end

function _layout_add_term!(H::TBHamiltonian, term::MPO; cutoff::Real, maxdim)
    H.mpo = _sum_terms(H.mpo, term; cutoff, maxdim)      # core/MPOTools.jl §7
    _invalidate_cache!(H)
    return H
end

# The checks every layout mutator makes: every cell present, a one-particle register.
function _require_layout_mutable(H::TBHamiltonian, api::AbstractString)
    _is_binary_position_space(H) ||
        throw(ArgumentError("$api: the $(_layout_name(site_layout(H))) layout needs every " *
                            "cell of the register (the binary position space)"))
    site_layout(H) isa AntiMirrorLayout ||
        throw(ArgumentError("$api is not implemented in the $(_layout_name(site_layout(H))) layout"))
    return nothing
end

function _no_position_keyword(position, api::AbstractString)
    position === nothing && return nothing
    throw(ArgumentError("$api: in the anti-mirror layout the auxiliary factors sit at the " *
                        "centre of the chain; leave `position` out"))
end

# The 2D Rashba term and the p-wave pairings are built from the cell shifts (1, 0) and (0, 1)
# with the identity on any sublattice: the nearest-neighbour bonds of a square lattice. On
# another lattice (a sublattice factor, or Bravais vectors that are not orthogonal and of
# equal length in H.geometry) they would put the term on bonds that are not the lattice's.
function _require_square_lattice(H::TBHamiltonian, api::AbstractString)
    has_aux(H, :sublattice) &&
        throw(ArgumentError("$api is built on the square lattice (shifts along x and y); " *
                            "this Hamiltonian has a sublattice factor"))
    H.geometry === nothing &&
        throw(ArgumentError("$api is built on the square lattice; set H.geometry so that " *
                            "the lattice can be checked"))
    Nx = 2^H.Lx
    r0, r1, r2 = H.geometry(1), H.geometry(2), H.geometry(1 + Nx)
    a1, a2 = r1 .- r0, r2 .- r0
    n1, n2 = sqrt(sum(abs2, a1)), sqrt(sum(abs2, a2))
    (abs(sum(a1 .* a2)) <= 1e-8 * n1 * n2 && abs(n1 - n2) <= 1e-8 * n1) ||
        throw(ArgumentError("$api is built on the square lattice, and H.geometry is not " *
                            "square (Bravais vectors $a1, $a2)"))
    return nothing
end

# The diagonal of f in the binary order of the position sites (the cell-label forms of
# add_onsite!: a number, f(n), f(ix, iy) with Lx, a vector). With `allow_complex` a number or a
# function may have complex values (_diagonal_mpo_by_value); without, they throw an InexactError
# (a Zeeman field or a coupling must be real).
function _label_diagonal_mpo(H::TBHamiltonian, f; Lx = nothing, check::Bool = false,
                             allow_complex::Bool = false)
    pos = position_sites(H)
    L = H.L
    build = allow_complex ? _diagonal_mpo_by_value : get_diagonal_mpo
    f isa Number && return build(L, pos, x -> f)
    f isa AbstractVector && return get_diagonal_mpo(L, pos, f)
    if applicable(f, 0, 0)
        Nx = 2^something(Lx, H.Lx)
        return build(L, pos, i -> (n = round(Int, i) - 1; f(n % Nx, n ÷ Nx)); check)
    elseif applicable(f, 0)
        return build(L, pos, i -> f(round(Int, i) - 1); check)
    end
    error("unsupported f signature: a Number, f(n), f(ix, iy) or a vector f[n+1]")
end

# ------------------------------------------------------------
# add_onsite!
# ------------------------------------------------------------

function _layout_add_onsite!(H::TBHamiltonian, f; layer = nothing, sublat = nothing,
                             Lx = nothing, tol = nothing, maxdim = nothing, check::Bool = false)
    _require_layout_mutable(H, "add_onsite!")
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_onsite!")
    (isnothing(sublat) || has_aux(H, :sublattice)) ||
        error("add_onsite! with sublat=$sublat requires H.sublattice_s to be set.")
    (isnothing(layer) || has_aux(H, :layer)) ||
        error("add_onsite!: `layer` was provided but H.layer_s is not set.")
    f isa Number && iszero(f) && return (_invalidate_cache!(H); H)
    has_aux(H, :nambu) && f isa Number && !isreal(f) && error(_BDG_COMPLEX_ONSITE_MSG)
    # on a BdG register a complex value of a profile is the error of v0.2, not a conversion error
    real_only(v) = isreal(v) ? real(v) : error(_BDG_COMPLEX_ONSITE_MSG)
    fb = !(has_aux(H, :nambu) && f isa Function) ? f :
         applicable(f, 0, 0) ? ((ix, iy) -> real_only(f(ix, iy))) : (n -> real_only(f(n)))
    D = _label_diagonal_mpo(H, fb; Lx, check, allow_complex = true)
    has_aux(H, :nambu) && !_mpo_is_real(D) && error(_BDG_COMPLEX_ONSITE_MSG)
    pairs = Pair{Symbol, Any}[]
    if !isnothing(sublat)
        n = aux_dim(H, :sublattice)
        P = zeros(Float64, n, n); P[sublat, sublat] = 1.0
        push!(pairs, :sublattice => P)
    end
    if !isnothing(layer)
        n = aux_dim(H, :layer)
        P = zeros(Float64, n, n)
        for ell in (layer isa Integer ? (layer,) : layer)
            P[ell, ell] += 1.0           # a repeated layer counts twice, as in v0.2
        end
        push!(pairs, :layer => P)
    end
    term = _layout_normal_term(H, _to_chain_positions(D, H), pairs; cutoff = cut)
    return _layout_add_term!(H, term; cutoff = cut, maxdim)
end

# ------------------------------------------------------------
# Adding a factor: add_spin! and the Nambu factor of add_superconductivity!
# ------------------------------------------------------------

# The number of chain sites before the centre of the anti-mirror layout.
_centre_offset(H::TBHamiltonian) = (site_layout(H)::AntiMirrorLayout).Ly

# Whether a factor added to H is fused with the others (the layout's choice).
_layout_fuses(H::TBHamiltonian) = (site_layout(H)::AntiMirrorLayout).fuse

# H.mpo times M on the new factor f, on the extended register (sites, register and mpo of H
# replaced; caches dropped).
function _layout_extend!(H::TBHamiltonian, f::Symbol, M::AbstractMatrix)
    _note_factor_site(H, f)
    W, sites, reg = _extend_factor(H.mpo, H.sites, getfield(H, :aux), f, M;
                                   fuse = _layout_fuses(H), nmid = _centre_offset(H))
    setfield!(H, :aux, reg)
    H.sites = sites
    H.mpo = W
    return H
end

function _layout_add_spin!(H::TBHamiltonian; cutoff = nothing, maxdim::Int = 200,
                           position = nothing)
    _require_layout_mutable(H, "add_spin!")
    _no_position_keyword(position, "add_spin!")
    has_aux(H, :spin) && return H
    _layout_extend!(H, :spin, Matrix{Float64}(I, 2, 2))
    # the binary add_spin! puts the spin first and sets aux_side = :pre (add_zeeman! adds it
    # on aux_side instead, as _layout_add_zeeman! leaves it): the binary frame and
    # to_layout(H, :binary) then place it where a binary build does
    H.aux_side = :pre
    _invalidate_cache!(H)
    return H
end

# ------------------------------------------------------------
# add_zeeman!, add_soc!
# ------------------------------------------------------------

function _spin_matrix(direction::Symbol)
    direction in (:x, :y, :z) || error("direction must be :x, :y, or :z; got :$direction")
    return 0.5 * _PAULI[direction]        # S_α = σ_α / 2, as :Sx, :Sy, :Sz of add_zeeman!
end

function _layout_add_zeeman!(H::TBHamiltonian, h; direction::Symbol = :z, tol = nothing,
                             maxdim::Int = 200, position = nothing)
    _require_layout_mutable(H, "add_zeeman!")
    _no_position_keyword(position, "add_zeeman!")
    Sα = _spin_matrix(direction)
    has_aux(H, :spin) || _layout_extend!(H, :spin, Matrix{Float64}(I, 2, 2))
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_zeeman!")
    # h(i) is 1-based (i = 1, …, N), as in the binary add_zeeman!
    D = h isa Number ? h * MPO(position_sites(H), "Id") :
        h isa AbstractVector ? _label_diagonal_mpo(H, h) : _label_diagonal_mpo(H, n -> h(n + 1))
    Sm = direction === :y ? Sα : real(Sα)
    term = _layout_normal_term(H, _to_chain_positions(D, H), Pair{Symbol, Any}[:spin => Sm];
                               cutoff = cut)
    return _layout_add_term!(H, term; cutoff = cut, maxdim)
end

function _layout_add_soc!(H::TBHamiltonian, λ; type::Symbol = :rashba, direction::Symbol = :z,
                          boundary::Symbol = :open, tol = nothing, maxdim::Int = 200,
                          position = nothing, check::Bool = true)
    _require_layout_mutable(H, "add_soc!")
    _no_position_keyword(position, "add_soc!")
    has_aux(H, :spin) || _layout_extend!(H, :spin, Matrix{Float64}(I, 2, 2))
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_soc!")
    term = if type === :ising
        D = λ isa Number ? λ * MPO(position_sites(H), "Id") :
            λ isa AbstractVector ? _label_diagonal_mpo(H, λ) : _label_diagonal_mpo(H, n -> λ(n + 1))
        _layout_normal_term(H, _to_chain_positions(D, H), Pair{Symbol, Any}[:spin => real(_spin_matrix(:z))];
                            cutoff = cut)
    elseif type === :rashba
        (λ isa Number && isreal(λ)) || error("Rashba SOC requires a real scalar λ; got $(typeof(λ)).")
        λ = real(λ)
        _require_square_lattice(H, "the 2D Rashba term")
        bnd = _layout_boundary(boundary)
        parts = MPO[]
        iσy = ComplexF64[0 1; -1 0]
        miσx = ComplexF64[0 -im; -im 0]
        for (dx, dy, M) in ((1, 0, iσy), (0, 1, miσx))
            S = axis_shift_mpo(H, dx, dy; boundary = bnd)
            A = _dsum(λ * S, (-λ) * shift_adjoint_mpo(S))
            push!(parts, _layout_normal_term(H, A, Pair{Symbol, Any}[:spin => M]; cutoff = cut))
        end
        _dsum(parts...)
    elseif type === :custom
        Sm = _spin_matrix(direction)
        Sm = direction === :y ? Sm : real(Sm)
        D = if λ isa Number
            λ * MPO(position_sites(H), "Id")
        elseif λ isa Function && applicable(λ, 1)
            _label_diagonal_mpo(H, n -> λ(n + 1))
        elseif λ isa Function
            hopping2MPO(λ, H.N, position_sites(H); tol = something(tol, 1e-8),
                        type = ComplexF64, check)
        else
            error("λ must be a Number or a Function.")
        end
        _layout_normal_term(H, _to_chain_positions(D, H), Pair{Symbol, Any}[:spin => Sm];
                            cutoff = cut)
    else
        error("Unknown SOC type :$type.  Use :rashba, :ising, or :custom.")
    end
    return _layout_add_term!(H, term; cutoff = cut, maxdim)
end

# ------------------------------------------------------------
# add_superconductivity!
# ------------------------------------------------------------

# The p-wave pairings of a spinless 2D Hamiltonian: Δ·(S† − S) along x, along y, or
# p_x + i p_y = Δ·[(S_x† − S_x) + i (S_y† − S_y)], with S the per-axis shifts
# (⟨r + ê|S|r⟩ = 1). The sign is that of the binary p-wave (pairingNNN, the SCF kernels):
# ⟨r|P|r + x̂⟩ = +Δ and ⟨r + x̂|P|r⟩ = −Δ, so one call gives the same in-row pairing in both
# layouts. In momentum space S† − S → 2i sin k: p_x + i p_y is 2iΔ(sin k_x + i sin k_y).
function _pwave_2d_pairing(H::TBHamiltonian, Δ::Number, pairing::Symbol; boundary::Symbol,
                           cutoff = nothing)      # exact sums; `cutoff` unused
    pairing in (:px, :py, :px_ipy) ||
        throw(ArgumentError("p-wave pairing on a 2D Hamiltonian needs `pairing = :px`, " *
                            "`:py` or `:px_ipy`, got :$pairing"))
    axis(dx, dy) = (S = axis_shift_mpo(H, dx, dy; boundary);
                    _dsum(shift_adjoint_mpo(S), (-1) * S))
    pairing === :px && return Δ * axis(1, 0)
    pairing === :py && return Δ * axis(0, 1)
    return _dsum(Δ * axis(1, 0), (im * Δ) * axis(0, 1))
end

function _layout_add_superconductivity!(H::TBHamiltonian, Δ; type::Symbol = :swave,
                                        pairing = nothing, boundary::Symbol = :open,
                                        tol = nothing, maxdim::Int = 200, position = nothing,
                                        check::Bool = true)
    _require_layout_mutable(H, "add_superconductivity!")
    _no_position_keyword(position, "add_superconductivity!")
    has_aux(H, :nambu) && error("BdG already applied (H.nambu_s is set). Cannot apply twice.")
    cut = _term_cutoff(tol, 2 * _site_space_dim(H.sites), "add_superconductivity!")
    _note_factor_site(H, :nambu)
    spinful = has_aux(H, :spin)
    bnd = _layout_boundary(boundary)
    if !spinful && type === :swave
        Δ isa Number || error("On-site (s-wave) pairing is forbidden for spinless fermions.  " *
                              "For spatially varying spinless pairing use type=:custom with a 2-arg Function Δ(i,j).")
        @info("On-site (s-wave) pairing is forbidden for spinless fermions " *
              "(Δ(i,i) = 0 by Fermi antisymmetry).  " *
              "Constructing nearest-neighbour p-wave instead.")
        type = :pwave
    end
    # the pairing on the current register, chain order
    Hpair = if type === :pwave
        spinful && error("type=:pwave is only for spinless Hamiltonians.")
        Δ isa Number || error("For type=:pwave, Δ must be a Number.")
        pairing === nothing &&
            throw(ArgumentError("p-wave pairing on a 2D Hamiltonian needs a chosen pairing: " *
                                "pairing = :px, :py or :px_ipy (the 1D pairing along the " *
                                "linear index is in the binary layout only)"))
        _require_square_lattice(H, "p-wave pairing")
        aux_embed(_pwave_2d_pairing(H, Δ, pairing; boundary = bnd, cutoff = cut), H)
    elseif type === :swave
        D = Δ isa Number ? Δ * MPO(position_sites(H), "Id") :
            Δ isa Function ? _label_diagonal_mpo(H, n -> Δ(n + 1); allow_complex = true) :
            error("For type=:swave, Δ must be a Number or a 1-arg Function.")
        aux_embed(_to_chain_positions(D, H), H, :spin => ComplexF64[0 1; -1 0])
    elseif type === :custom
        Δ isa Function || error("For type=:custom, Δ must be a 2-arg Function Δ(i,j).")
        P = pairing2MPO(Δ, H.N, position_sites(H); tol = something(tol, 1e-8),
                        type = ComplexF64, check)
        pairs = spinful ? (:spin => ComplexF64[0 1; -1 0],) : ()
        aux_embed(_to_chain_positions(P, H), H, pairs...)
    else
        error("Unknown pairing type :$type.  Use :swave, :pwave, or :custom.")
    end
    Hpair_adj = swapprime(dag(Hpair), 0, 1)
    # the BdG blocks on the register extended by the Nambu factor (deterministic sites)
    old_scale, old_center = H.scale, H.center
    W0, sites0, reg0 = H.mpo, H.sites, getfield(H, :aux)
    nmid = _centre_offset(H)
    fz = _layout_fuses(H)
    ext(W, M) = first(_extend_factor(W, sites0, reg0, :nambu, M; fuse = fz, nmid))
    normal = _mpo_is_real(W0) ? ext(W0, Float64[1 0; 0 -1]) :
             _dsum(ext(W0, Float64[1 0; 0 0]), ext((-1) * dag(W0), Float64[0 0; 0 1]))
    Hbdg = _sum_terms(normal, ext(Hpair, Float64[0 1; 0 0]), ext(Hpair_adj, Float64[0 0; 1 0]);
                      cutoff = cut, maxdim)
    _, sites1, reg1 = _extend_factor(W0, sites0, reg0, :nambu, Float64[1 0; 0 1]; fuse = fz, nmid)
    setfield!(H, :aux, reg1)
    H.sites = sites1
    H.mpo = Hbdg
    _invalidate_cache!(H)
    if old_scale > 0 && Δ isa Number
        # ‖Δ̂‖: |Δ| on site; max_k |2Δ sin k| = 2|Δ| along one axis, 2√2|Δ| for p_x + i p_y
        Δ_norm = type === :pwave ? 2 * abs(Δ) * (pairing === :px_ipy ? sqrt(2) : 1) : abs(Δ)
        H.scale = abs(old_center) + old_scale + 1.1 * Δ_norm
    end
    return H
end

# ------------------------------------------------------------
# add_hopping_2D!
# ------------------------------------------------------------

function _layout_add_hopping_2D!(H::TBHamiltonian, f; Lx::Int, Ly::Int, nn::Int = 1,
                                 layer = nothing, lattice = nothing, geometry = nothing,
                                 maxdim::Union{Nothing,Integer} = nothing, tol = nothing, boundary::Symbol = :open)
    _require_layout_mutable(H, "add_hopping_2D!")
    (Lx == H.Lx && Lx + Ly == H.L) ||
        throw(ArgumentError("add_hopping_2D!: Lx = $Lx, Ly = $Ly do not match H (Lx = $(H.Lx), L = $(H.L))"))
    cut = _term_cutoff(tol, _site_space_dim(H.sites), "add_hopping_2D!")
    # the geometry of the shells, as v0.2: a layered H gets a local one (H unchanged), another
    # H gets it set when it has none and `lattice`/`geometry` is given
    Hg = H
    if has_aux(H, :layer)
        Hg = TBHamiltonian(H; geometry = _resolve_2d_geometry(H, lattice, geometry, Lx, Ly))
    elseif H.geometry === nothing && (lattice !== nothing || geometry !== nothing)
        H.geometry = _resolve_2d_geometry(H, lattice, geometry, Lx, Ly)
    end
    bnd = _layout_boundary(boundary)
    n_sub = has_aux(H, :sublattice) ? aux_dim(H, :sublattice) : 1
    Nx, Ny = 2^Lx, 2^Ly
    disps = _nth_shell_disps(Hg, nn, Lx)
    max_dx = maximum(abs(dx) for (dx, _, _, _) in disps)
    max_dy = maximum(abs(dy) for (_, dy, _, _) in disps)
    max_dx < Nx || error("nn=$nn shell requires dx up to $max_dx but Nx=$Nx. Use Lx >=$(ceil(Int, log2(max_dx+1))).")
    max_dy < Ny || error("nn=$nn shell requires dy up to $max_dy but Ny=$Ny. Use Ly >=$(ceil(Int, log2(max_dy+1))).")
    fkind = f isa Number ? :scalar :
            applicable(f, 0, 0, 0, 0, 1, 1) ? :pos2d_dir :
            applicable(f, 0, 0, 0, 1, 1) ? :pos1d_dir :
            applicable(f, 0, 0, 1, 1) ? :dir :
            applicable(f, 0, 0) ? :pos2d :
            applicable(f, 0) ? :pos1d :
            error("Cannot determine f signature for add_hopping_2D!.")
    pos = position_sites(H)
    chainV(g) = _to_chain_positions(get_diagonal_mpo(H.L, pos, g; type = ComplexF64), H)
    V_shared = fkind === :pos1d ? chainV(i -> f(round(Int, i) - 1)) :
               fkind === :pos2d ? chainV(i -> (n = round(Int, i) - 1; f(n % Nx, div(n, Nx)))) :
               nothing
    apkw = (; cutoff = cut, (maxdim === nothing ? (;) : (; maxdim))...)
    layer_pairs = Pair{Symbol, Any}[]
    if !isnothing(layer)
        has_aux(H, :layer) || error("add_hopping_2D!: `layer` was provided but H.layer_s is not set.")
        P = zeros(Float64, aux_dim(H, :layer), aux_dim(H, :layer))
        for ell in (layer isa Integer ? (layer,) : layer)
            P[ell, ell] += 1.0           # a repeated layer counts twice, as in v0.2
        end
        push!(layer_pairs, :layer => P)
    end
    new_term = nothing
    for (dx, dy, from_s, to_s) in disps
        amp, V = fkind === :scalar ? (f, nothing) :
                 fkind === :dir ? (f(dx, dy, from_s, to_s), nothing) :
                 fkind in (:pos1d, :pos2d) ? (one(ComplexF64), V_shared) :
                 fkind === :pos1d_dir ? (one(ComplexF64), chainV(i -> f(round(Int, i) - 1, dx, dy, from_s, to_s))) :
                 (one(ComplexF64), chainV(i -> (n = round(Int, i) - 1; f(n % Nx, div(n, Nx), dx, dy, from_s, to_s))))
        K_fwd = axis_shift_mpo(H, dx, dy; boundary = bnd)
        K_bwd = shift_adjoint_mpo(K_fwd)
        K_fwd_m = V === nothing ? K_fwd : apply(V, K_fwd; apkw...)
        K_bwd_m = V === nothing ? K_bwd : apply(K_bwd, dag(V); apkw...)
        pf = copy(layer_pairs); pb = copy(layer_pairs)
        if n_sub > 1
            Mf = zeros(ComplexF64, n_sub, n_sub); Mf[to_s, from_s] = 1
            Mb = zeros(ComplexF64, n_sub, n_sub); Mb[from_s, to_s] = 1
            push!(pf, :sublattice => Mf); push!(pb, :sublattice => Mb)
        end
        fwd = _layout_normal_term(H, amp * K_fwd_m, pf; cutoff = cut)
        bwd = _layout_normal_term(H, conj(amp) * K_bwd_m, pb; cutoff = cut)
        pair = _dsum(fwd, bwd)
        # shells accumulate by exact sums, each truncated at the rule (bounded bonds)
        new_term = new_term === nothing ? pair : _sum_terms(new_term, pair; cutoff = cut)
    end
    H.mpo = _sum_terms(H.mpo, new_term; cutoff = cut, maxdim)      # no cap unless one is given
    _invalidate_cache!(H)
    return H
end

# ------------------------------------------------------------
# The non-Hermitian directional hops (physics/nh/model.jl)
# ------------------------------------------------------------

# t_forward·K_+ + t_backward·K_− along one axis of a position-only Hamiltonian in the
# anti-mirror layout, K_± the per-axis shifts by ±nn (open by default). As the binary
# version: a number, or f(n) (0-based cell label) applied at the destination of the forward
# hop and at the source of the backward one.
function _layout_nh_hopping_mpo(H::TBHamiltonian, t_forward, t_backward; nn::Integer,
                                axis, cut::Real, maxdim::Int, type, boundary::Symbol = :open)
    _require_layout_mutable(H, "the non-Hermitian directional hops")
    _reg_isempty(getfield(H, :aux)) ||
        error("NH_tk model-building helpers currently expect a position-only TBHamiltonian. " *
              "Add non-Hermitian terms before adding spin/Nambu/layer/sublattice auxiliaries, " *
              "or use a custom MPO term directly.")
    axis in (:x, :y) ||
        throw(ArgumentError("the non-Hermitian directional hops of a 2D Hamiltonian need " *
                            "`axis = :x` or `:y` (in the binary order they run along the " *
                            "linear index, row ends included)"))
    nn >= 1 || error("nn must be >= 1 for directional hopping.")
    n_axis = 2^(axis === :x ? H.Lx : H.L - H.Lx)
    nn < n_axis ||
        throw(ArgumentError("nn = $nn reaches past the $n_axis cells along :$axis (in the binary " *
                            "order a multiple of 2^Lx was a y hop; here pass axis = :y)"))
    dx, dy = axis === :x ? (nn, 0) : (0, nn)
    function hop(t, sgn)
        K = axis_shift_mpo(H, sgn * dx, sgn * dy; boundary)
        t isa Number && return ComplexF64(t) * K
        applicable(t, 0) || error("Directional hopping amplitude must be a Number or f(n).")
        A = to_layout(get_diagonal_mpo(H.L, position_sites(H), i -> t(round(Int, i) - 1); type), H)
        return sgn > 0 ? apply(A, K; cutoff = cut, maxdim) : apply(K, A; cutoff = cut, maxdim)
    end
    return _sum_terms(hop(t_forward, 1), hop(t_backward, -1); cutoff = cut, maxdim)
end

# `axis` belongs to the per-axis hops of a layout; the binary order runs along the linear index.
_no_axis_in_binary(axis, api::AbstractString) =
    axis === nothing ||
    throw(ArgumentError("$api: `axis` applies in the anti-mirror layout (to_layout(H, :auto)); " *
                        "in the binary order the hops run along the linear index"))
